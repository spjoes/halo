#!/usr/bin/env python
"""Inkling 2's row-rescale kernels (unweighted RMS norm, L2 clip, scaled and log-scaled clip) against each function
written out in fp64 and upstream's own forward, forward and backward, on Inkling 2's and Inkling-2-Mini's classes; per
element at fp32 rows of norm in the tens to hundreds, no further from fp64 than upstream's fp32 ops; then negative
controls, repeatability and the kernels' compile count after the load-time warm-up."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import row_rescale as kernels
from halo.models.families import inkling2 as family
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import assert_no_worse_per_element, fro_rel_err, worst_element_rel_err

KNOB = "HALO_INKLING2_ROW_KERNELS"
# A kernel output or gradient holds under this or ``STOCK_ERROR_RATIO`` times what upstream's form loses at the same
# dtype against fp64, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, at fp32 rows of norm in the tens to hundreds: each output element is the input times one row factor, so
# upstream's fp32 error stays a few ulps and an approximate rsqrt or divide shows many times over.
STOCK_ELEMENT_RATIO = 4.0
# What a wrongly computed module must miss the same bound by.
CONTROL_MARGIN = 10.0
# An integer floor, as Inkling 2's config gives it (8,192 there; 8 here so short rows pass it).
CONFIG = SimpleNamespace(log_scaling_alpha=0.1, log_scaling_n_floor=8, rms_norm_eps=1e-6)
# (heads, width): Inkling 2's relative-logits width, its head dim, Mini's hidden size, one past the 1,024 block.
SHAPES = ((4, 16), (4, 128), (1, 2304), (2, 1025))
# Batch and tokens, down to one row; the position-scaled clip sees positions past its floor of 8.
ROW_SHAPES = ((1, 1), (2, 19), (1, 130))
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


def _modules(modeling, prefix: str, heads: int, width: int) -> dict[str, torch.nn.Module]:
    """One module of each patched class, with a learned scale drawn away from ones."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    modules = {
        "rms": cls("UnweightedRMSNorm")(eps=1e-6),
        "clip": cls("L2Clip")(8.0),
        "scaled": cls("ScaledL2Clip")(heads, width, 8.0),
        "log_scaled": cls("LogScaledL2Clip")(CONFIG, heads, width, 8.0),
    }
    generator = torch.Generator().manual_seed(heads * width)
    for module in modules.values():
        if isinstance(getattr(module, "scale", None), torch.nn.Parameter):
            with torch.no_grad():
                module.scale.copy_(1 + 0.5 * torch.randn(module.scale.shape, generator=generator))
    return {name: module.cuda() for name, module in modules.items()}


def _inputs(heads: int, width: int, rows: tuple[int, int], dtype: torch.dtype):
    """Rows of three magnitudes, so the clip both passes some through and scales others down, and a zero row."""
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = torch.randn(*rows, heads, width, generator=generator, device="cuda")
    x = x * torch.tensor([0.1, 1.0, 10.0], device="cuda").repeat(heads)[:heads].view(heads, 1) * 8.0 / width**0.5
    x[0, 0, 0] = 0
    positions = torch.arange(rows[1], device="cuda").expand(rows) * 3
    return x.to(dtype), positions


def _cotangent(out: torch.Tensor) -> torch.Tensor:
    return torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda").to(out.dtype)


def _vjp(module: torch.nn.Module, name: str, x: torch.Tensor, positions: torch.Tensor, mode: str):
    """Output, input gradient and scale gradient for a fixed cotangent."""
    module = copy.deepcopy(module)
    module.zero_grad()
    x = x.detach().clone().requires_grad_()
    with knob(mode):
        out = module(x, positions) if name in ("scaled", "log_scaled") else module(x)
    out.backward(_cotangent(out))
    scale = getattr(module, "scale", None)
    return out.detach(), x.grad, scale.grad if scale is not None else None


def _fp64_row_rescale(module, name: str, x: torch.Tensor, scale: torch.Tensor | None, positions: torch.Tensor):
    """``module``'s function in fp64 on fp64 ``x`` and ``scale``, its constants read off the module: upstream's
    modules upcast to fp32 inside, so a ``.double()`` copy of one is not fp64."""
    if name == "rms":
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.eps)
    if scale is not None:
        x = x * scale
    threshold = module.l2_clip.threshold if name == "log_scaled" else module.threshold
    norm = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    clipped = x * (threshold / (norm + 1e-6)).clamp(max=1.0)
    if name != "log_scaled":
        return clipped
    log_scale = module.log_scale
    ratio = ((positions + 1).double() / log_scale.log_scaling_n_floor).clamp(min=1.0)
    return clipped * (1.0 + log_scale.log_scaling_alpha * torch.log(ratio))[..., None, None]


def _fp64_vjp(module: torch.nn.Module, name: str, x: torch.Tensor, positions: torch.Tensor):
    """:func:`_vjp`'s output and gradients from :func:`_fp64_row_rescale`, under the same cotangent."""
    x = x.detach().double().requires_grad_()
    scale = getattr(module, "scale", None)
    if scale is not None:
        scale = scale.detach().double().requires_grad_(scale.requires_grad)
    out = _fp64_row_rescale(module, name, x, scale, positions)
    out.backward(_cotangent(out))
    return out.detach(), x.grad, scale.grad if scale is not None else None


def _worst(candidate, reference) -> float:
    """The worst relative error over output and gradients; a gradient the reference has and the candidate lacks is a
    total miss."""
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    return max(float("inf") if c is None else fro_rel_err(c, r) for c, r in pairs)


def _compare(module, name, x, positions):
    reference = _fp64_vjp(module, name, x, positions)
    stock = _vjp(module, name, x, positions, "0")
    fused = _vjp(module, name, x, positions, "1")
    return _worst(fused, reference), _worst(stock, reference), reference


def test_modules_match_fp64_no_worse_than_upstream(dtype):
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        for heads, width in SHAPES:
            for name, module in _modules(modeling, prefix, heads, width).items():
                for rows in ROW_SHAPES:
                    x, positions = _inputs(heads, width, rows, dtype)
                    fused, stock, _ = _compare(module, name, x, positions)
                    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                    assert fused <= bound, (
                        f"{prefix}{name} H={heads} W={width} rows={rows} {dtype}: {fused:.2e} > {bound:.2e}"
                    )


def test_modules_match_fp64_per_element_at_large_rows():
    """fp32 rows of norm in the tens to hundreds, as a looped layer's states reach, all over the clip's threshold, at
    positions far past the log scale's floor: every output element stays within ``STOCK_ELEMENT_RATIO`` of upstream's
    own fp32 error against the fp64 function."""
    heads, width = 4, 128
    generator = torch.Generator(device="cuda").manual_seed(11)
    x = torch.randn(2, 300, heads, width, generator=generator, device="cuda")
    x = x * (1.0 + 9.0 * torch.rand(2, 300, heads, 1, generator=generator, device="cuda"))
    positions = torch.arange(300, device="cuda").expand(2, 300) * 37
    for name, module in _modules(inkling2_loop_modeling, "Inkling2Loop", heads, width).items():
        scale = getattr(module, "scale", None)
        scale = None if scale is None else scale.detach().double()
        reference = _fp64_row_rescale(module, name, x.double(), scale, positions)
        errors = {}
        with torch.no_grad():
            for mode in ("0", "1"):
                with knob(mode):
                    out = module(x, positions) if name in ("scaled", "log_scaled") else module(x)
                errors[mode] = worst_element_rel_err(out, reference)
        assert_no_worse_per_element(errors["1"], errors["0"], STOCK_ELEMENT_RATIO, name)


def test_the_kernels_run_and_cpu_runs_upstream():
    for name, module in _modules(inkling2_loop_modeling, "Inkling2Loop", 4, 128).items():
        x, positions = _inputs(4, 128, (2, 19), torch.bfloat16)
        with mock.patch.object(kernels._RowRescale, "apply", wraps=kernels._RowRescale.apply) as apply:
            _vjp(module, name, x, positions, "1")
            assert apply.call_count == 1, f"{name}: the kernel path did not run"
            _vjp(module, name, x, positions, "0")
            assert apply.call_count == 1, f"{name}: the knob off still ran the kernels"
            cpu = copy.deepcopy(module).cpu()
            with knob("1"):
                cpu(x.cpu(), positions.cpu()) if name in ("scaled", "log_scaled") else cpu(x.cpu())
            assert apply.call_count == 1, f"{name}: a CPU input ran the kernels"


def test_a_frozen_scale_takes_no_gradient_and_a_trained_one_does():
    module = _modules(inkling2_loop_modeling, "Inkling2Loop", 4, 128)["scaled"]
    x, positions = _inputs(4, 128, (2, 19), torch.bfloat16)
    assert _vjp(module, "scaled", x, positions, "1")[2].abs().sum() > 0
    module.scale.requires_grad_(False)
    assert _vjp(module, "scaled", x, positions, "1")[2] is None


def test_negative_controls_fail_the_comparison():
    heads, width, dtype = 4, 128, torch.bfloat16
    module = _modules(inkling2_loop_modeling, "Inkling2Loop", heads, width)["log_scaled"]
    x, positions = _inputs(heads, width, (2, 19), dtype)
    fused, stock, reference = _compare(module, "log_scaled", x, positions)
    bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    shifted = _vjp(module, "log_scaled", x, positions + 50, "1")
    assert _worst(shifted, reference) > CONTROL_MARGIN * bound, "a shifted position scored inside the bound"

    def lost_gradients(ctx, grad_out):
        return (torch.zeros_like(ctx.saved_tensors[0]), *(None,) * 6)

    with mock.patch.object(kernels._RowRescale, "backward", lost_gradients):
        broken = _worst(_vjp(module, "log_scaled", x, positions, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost backward scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _modules(inkling2_loop_modeling, "Inkling2Loop", 2, 1025)["scaled"]
    x, positions = _inputs(2, 1025, (2, 130), torch.bfloat16)
    first, second = _vjp(module, "scaled", x, positions, "1"), _vjp(module, "scaled", x, positions, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_shape():
    # Every shape the loop below runs, so the scaled clips' widths name every tier it reaches.
    model = torch.nn.ModuleList(
        [
            module.to(torch.bfloat16)
            for heads, width in SHAPES
            for module in _modules(inkling2_loop_modeling, "Inkling2Loop", heads, width).values()
        ]
    )
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for heads, width in SHAPES:
        for dtype in (torch.bfloat16, torch.float32):
            for name, module in _modules(inkling2_loop_modeling, "Inkling2Loop", heads, width).items():
                module.to(torch.bfloat16)
                for rows in ((1, 1), (3, 513)):
                    _vjp(module, name, *_inputs(heads, width, rows, dtype), "1")
                    module.requires_grad_(False)
                    _vjp(module, name, *_inputs(heads, width, rows, dtype), "1")
                    module.requires_grad_(True)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    module = _modules(inkling2_loop_modeling, "Inkling2Loop", 4, 128)["rms"]
    _vjp(module, "rms", *_inputs(4, 128, (1, 3), torch.bfloat16), "1")
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="row_rescale_kernels", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    assert family.uses_row_rescale_kernels()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_modules_match_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "per_element_large_rows", test_modules_match_fp64_per_element_at_large_rows)
    record_check(checks, "dispatch", test_the_kernels_run_and_cpu_runs_upstream)
    record_check(checks, "scale_gradient", test_a_frozen_scale_takes_no_gradient_and_a_trained_one_does)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
