#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU against an fp64 copy of upstream's module and upstream's own forward, forward and
backward, on gate and up given as the strided halves of a fused output, on both families' classes and through the
bound ``forward`` Halo's EP layer latches; then negative controls, repeatability and the compile count after the
load-time warm-up; and, per element at fp32 inputs up to about |60|, no further from fp64 than upstream's fp32 ops."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import softcapped_glu as kernels
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

KNOB = "HALO_INKLING2_GLU_KERNEL"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, at fp32 inputs up to |60|: upstream's fp32 output is within ~3e-7 of the fp64 function, an approximate
# exp-based sigmoid about 30 times further.
STOCK_ELEMENT_RATIO = 4.0
CONTROL_MARGIN = 10.0
CONFIG = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
# Rows and expert width: down to one row, an odd width (up off a 16-byte boundary) and one past the 1,024 block.
SHAPES = ((1, 16), (37, 17), (513, 1152), (3, 1025))
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _module(modeling, prefix: str) -> torch.nn.Module:
    return getattr(modeling, f"{prefix}SoftcappedSwiGLU")(CONFIG).cuda()


def _gate_up(rows: int, width: int, dtype: torch.dtype) -> torch.Tensor:
    """A fused ``[gate | up]`` output whose values reach both softcaps' saturation."""
    generator = torch.Generator(device="cuda").manual_seed(rows * width)
    gate_up = torch.randn(rows, 2 * width, generator=generator, device="cuda")
    gate_up[:, ::3] *= 12.0
    return gate_up.to(dtype)


def _vjp(forward, gate_up: torch.Tensor, mode: str):
    gate_up = gate_up.detach().clone().requires_grad_()
    gate, up = gate_up.chunk(2, dim=-1)
    with knob(mode):
        out = forward(gate, up)
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    return out.detach(), gate_up.grad


def _worst(candidate, reference) -> float:
    return max(fro_rel_err(c, r) for c, r in zip(candidate, reference, strict=True))


def _compare(module, gate_up):
    reference = _vjp(copy.deepcopy(module).double(), gate_up.double(), "0")
    stock = _vjp(module, gate_up, "0")
    fused = _vjp(module, gate_up, "1")
    return _worst(fused, reference), _worst(stock, reference), reference


def test_matches_fp64_no_worse_than_upstream(dtype):
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        module = _module(modeling, prefix)
        for rows, width in SHAPES:
            fused, stock, _ = _compare(module, _gate_up(rows, width, dtype))
            bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
            assert fused <= bound, f"{prefix} rows={rows} W={width} {dtype}: {fused:.2e} > {bound:.2e}"


def _fp64_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The function itself in fp64: upstream's module upcasts its inputs to fp32, so a ``.double()`` copy of it is not."""
    gate, up = gate.double(), up.double()
    gate_cap, up_cap = CONFIG.mlp_gate_softcap, CONFIG.mlp_up_softcap
    return gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate) * (up_cap * torch.tanh(up / up_cap))


def _worst_element(out: torch.Tensor, reference: torch.Tensor) -> float:
    held = reference.abs() > 1e-30
    return float(((out.double() - reference).abs()[held] / reference.abs()[held]).max())


def test_matches_fp64_per_element_at_large_activations():
    """fp32 gate and up spread to about |60|, where a looped layer's activations reach: every element of the output (a
    product, so no cancellation inflates a relative error) stays within ``STOCK_ELEMENT_RATIO`` of upstream's own
    fp32 error against the fp64 function."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    generator = torch.Generator(device="cuda").manual_seed(7)
    gate, up = (20.0 * torch.randn(257, 2 * 1152, generator=generator, device="cuda")).chunk(2, dim=-1)
    reference = _fp64_softcapped_swiglu(gate, up)
    with torch.no_grad():
        with knob("0"):
            stock = _worst_element(module(gate, up), reference)
        with knob("1"):
            fused = _worst_element(module(gate, up), reference)
    assert 0.0 < stock < 1e-5, f"upstream's own fp32 error {stock:.2e} is outside the few-ulp range this check assumes"
    assert fused <= STOCK_ELEMENT_RATIO * stock, (
        f"per element {fused:.2e} > {STOCK_ELEMENT_RATIO} x upstream {stock:.2e}"
    )


def test_the_latched_forward_runs_the_kernel_and_cpu_runs_upstream():
    """Halo's EP layer keeps ``experts.act_fn.forward``, bound when it adopts the experts after the patches apply."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    latched = module.forward
    gate_up = _gate_up(37, 17, torch.bfloat16)
    with mock.patch.object(kernels._SoftcappedSwiGLU, "apply", wraps=kernels._SoftcappedSwiGLU.apply) as apply:
        _vjp(latched, gate_up, "1")
        assert apply.call_count == 1, "the latched forward did not run the kernel"
        _vjp(latched, gate_up, "0")
        assert apply.call_count == 1, "the knob off still ran the kernel"
        with knob("1"):
            copy.deepcopy(module).cpu()(*gate_up.cpu().chunk(2, dim=-1))
        assert apply.call_count == 1, "a CPU input ran the kernel"


def test_negative_controls_fail_the_comparison():
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(513, 1152, torch.bfloat16)
    fused, stock, reference = _compare(module, gate_up)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    swapped = copy.deepcopy(module)
    swapped.gate_softcap.softcap, swapped.up_softcap.softcap = 25.0, 4.0
    wrong = _worst(_vjp(swapped, gate_up, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"swapped caps scored {wrong:.2e} against {bound:.2e}"

    original_backward = kernels._SoftcappedSwiGLU.backward

    def lost_up_gradient(ctx, grad_out):
        dgate, _, *rest = original_backward(ctx, grad_out)
        return (dgate, torch.zeros_like(dgate), *rest)

    with mock.patch.object(kernels._SoftcappedSwiGLU, "backward", lost_up_gradient):
        broken = _worst(_vjp(module, gate_up, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost up gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(513, 1152, torch.bfloat16)
    first, second = _vjp(module, gate_up, "1"), _vjp(module, gate_up, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_shape():
    model = torch.nn.ModuleList(
        [
            inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(1e-6),
            _module(inkling2_loop_modeling, "Inkling2Loop"),
            torch.nn.Linear(4, 4, dtype=torch.bfloat16),
        ]
    ).cuda()
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    module = model[1]
    for rows, width in (*SHAPES, (4096, 1152), (1, 2304)):
        _vjp(module, _gate_up(rows, width, torch.bfloat16), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "per_element_large_activations", test_matches_fp64_per_element_at_large_activations)
    record_check(checks, "latched_dispatch", test_the_latched_forward_runs_the_kernel_and_cpu_runs_upstream)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    return {"checks": checks}


if __name__ == "__main__":
    run()
