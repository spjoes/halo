#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU against the function written out in fp64 and upstream's own forward, forward and
backward, on gate and up given as the strided halves of a fused output, on both families' classes and through the
bound ``forward`` Halo's EP layer latches; the aligned and masked row tiles bit for bit on the same values; then
negative controls, repeatability and the compile count after the load-time warm-up; and, per element at fp32 inputs up
to about |60|, no further from fp64 than upstream's fp32 ops."""

import copy
import functools
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import softcapped_glu as kernels
from halo.kernels.row_tiles import ROW_TILE_CHUNK
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.inkling2.kernel_parity import (
    CONTROL_MARGIN,
    FLOORS,
    assert_kernel_dispatch,
    assert_kernel_no_worse_per_element,
    assert_matches_fp64,
    assert_runs_repeat_bitwise,
    backward_without_second_gradient,
    compiled_kernel_count,
    inkling2_knob,
    row_tiles_taken,
    seeded_cotangent,
    warmed_kernel_count,
    worst_rel_err,
)

KNOB = "HALO_INKLING2_GLU_KERNEL"
CONFIG = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
# Rows and expert width: down to one row, an odd width (up off a 16-byte boundary) and one past the 1,024 block.
SHAPES = ((1, 16), (37, 17), (513, 1152), (3, 1025))
# Rows and width for the tiles' agreement: whole column chunks (the aligned tile on a fused output) and not, each with
# rows ending off the tile's 8.
TILE_SHAPES = ((37, 1152), (37, 1000), (1, ROW_TILE_CHUNK))
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)
knob = inkling2_knob((KNOB,))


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
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return out.detach(), gate_up.grad


def _vjp_at_layout(forward, gate_up: torch.Tensor, stride: int, offset: int = 0):
    """``_vjp`` with the kernel on, on the same values as halves of rows ``stride`` elements apart, the first row
    ``offset`` elements into its allocation (one puts every pointer off a 16-byte boundary)."""
    rows, width = gate_up.shape[0], gate_up.shape[1] // 2
    flat = torch.zeros(offset + rows * stride, dtype=gate_up.dtype, device=gate_up.device)
    flat[offset:].view(rows, stride)[:, : 2 * width] = gate_up
    flat.requires_grad_()
    buffer = flat[offset:].view(rows, stride)
    with knob("1"):
        out = forward(buffer[:, :width], buffer[:, width : 2 * width])
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return out.detach(), flat.grad[offset:].view(rows, stride)[:, : 2 * width]


def _fp64_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The function itself in fp64: upstream's module upcasts its inputs to fp32, so a ``.double()`` copy of it is not."""
    gate, up = gate.double(), up.double()
    gate_cap, up_cap = CONFIG.mlp_gate_softcap, CONFIG.mlp_up_softcap
    return gate_cap * torch.tanh(gate / gate_cap) * torch.sigmoid(gate) * (up_cap * torch.tanh(up / up_cap))


def test_matches_fp64_no_worse_than_upstream(dtype):
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        module = _module(modeling, prefix)
        for rows, width in SHAPES:
            gate_up = _gate_up(rows, width, dtype)
            reference = _vjp(_fp64_softcapped_swiglu, gate_up.double(), "0")
            run = functools.partial(_vjp, module, gate_up)
            assert_matches_fp64(run, reference, FLOORS[dtype], f"{prefix} rows={rows} W={width} {dtype}")


def test_matches_fp64_per_element_at_large_activations():
    """fp32 gate and up spread to about |60|, where a looped layer's activations reach: every element of the output (a
    product, so no cancellation inflates a relative error) stays within ``STOCK_ELEMENT_RATIO`` of upstream's own
    fp32 error against the fp64 function, about 3e-7, which an approximate exp-based sigmoid exceeds some 30 times."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    generator = torch.Generator(device="cuda").manual_seed(7)
    gate, up = (20.0 * torch.randn(257, 2 * 1152, generator=generator, device="cuda")).chunk(2, dim=-1)
    reference = _fp64_softcapped_swiglu(gate, up)
    assert_kernel_no_worse_per_element(lambda: module(gate, up), reference, knob, "softcapped SwiGLU")


def test_the_latched_forward_runs_the_kernel_and_cpu_runs_upstream():
    """Halo's EP layer keeps ``experts.act_fn.forward``, bound when it adopts the experts after the patches apply."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(37, 17, torch.bfloat16)
    cpu = copy.deepcopy(module).cpu()
    assert_kernel_dispatch(
        kernels._SoftcappedSwiGLU,
        functools.partial(_vjp, module.forward, gate_up),
        knob,
        {"a CPU input": lambda: cpu(*gate_up.cpu().chunk(2, dim=-1))},
    )


def test_aligned_and_masked_tiles_agree_bitwise(dtype):
    """The fused output a whole number of column chunks wide takes the aligned tile; the same values in rows whose
    stride is off a multiple of 8 take the masked one. The aligned tile's hints are about offsets alone, so the same
    rows one element into their allocation, every pointer off 16 bytes, take it too, on a binary compiled for that
    pointer. Output and gradients match bit for bit across all three, rows ending off the tile's 8 included."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    for rows, width in TILE_SHAPES:
        gate_up = _gate_up(rows, width, dtype)
        fused, fused_tiles = row_tiles_taken(kernels, lambda: _vjp(module, gate_up, "1"))
        masked, masked_tiles = row_tiles_taken(kernels, lambda: _vjp_at_layout(module, gate_up, 2 * width + 1))
        shifted, shifted_tiles = row_tiles_taken(kernels, lambda: _vjp_at_layout(module, gate_up, 2 * width, 1))
        label = f"rows={rows} W={width} {dtype}"
        aligned = width % ROW_TILE_CHUNK == 0
        tiles = (fused_tiles, masked_tiles, shifted_tiles)
        assert tiles == ([aligned] * 2, [False] * 2, [aligned] * 2), (label, tiles)
        assert_runs_repeat_bitwise(fused, masked, f"{label} masked")
        assert_runs_repeat_bitwise(fused, shifted, f"{label} off 16 bytes")


def test_the_warm_up_compiles_both_tiles():
    """The load-time warm-up launches the aligned tile, which the experts' rows of whole column chunks take, and the
    masked one."""
    warm = functools.partial(kernels.warm_softcapped_swiglu_kernels, torch.device("cuda"), tuple(FLOORS))
    _, tiles = row_tiles_taken(kernels, warm)
    assert True in tiles and False in tiles, tiles


def test_a_shifted_column_chunk_fails_the_bitwise_check():
    """Negative control: ``up`` read one column chunk off, as a misplaced tile would read it, is not bit-equal."""
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(37, 1152, torch.bfloat16)
    gate, up = gate_up.chunk(2, dim=-1)
    shifted = torch.cat([gate, up.roll(ROW_TILE_CHUNK, dims=-1)], dim=-1)
    reference, broken = _vjp(module, gate_up, "1"), _vjp(module, shifted, "1")
    assert not all(map(torch.equal, reference, broken)), "a shifted column chunk passed the bitwise check"


def test_negative_controls_fail_the_comparison():
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(513, 1152, torch.bfloat16)
    reference = _vjp(_fp64_softcapped_swiglu, gate_up.double(), "0")
    bound = assert_matches_fp64(functools.partial(_vjp, module, gate_up), reference, FLOORS[torch.bfloat16], "control")
    swapped = copy.deepcopy(module)
    swapped.gate_softcap.softcap, swapped.up_softcap.softcap = 25.0, 4.0
    wrong = worst_rel_err(_vjp(swapped, gate_up, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"swapped caps scored {wrong:.2e} against {bound:.2e}"
    function = kernels._SoftcappedSwiGLU
    with mock.patch.object(function, "backward", backward_without_second_gradient(function)):
        broken = worst_rel_err(_vjp(module, gate_up, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost up gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _module(inkling2_loop_modeling, "Inkling2Loop")
    gate_up = _gate_up(513, 1152, torch.bfloat16)
    first, second = _vjp(module, gate_up, "1"), _vjp(module, gate_up, "1")
    assert_runs_repeat_bitwise(first, second)


def test_no_compile_after_the_warm_up_for_any_shape():
    model = torch.nn.ModuleList(
        [
            inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(1e-6),
            _module(inkling2_loop_modeling, "Inkling2Loop"),
            torch.nn.Linear(4, 4, dtype=torch.bfloat16),
        ]
    ).cuda()
    warm = warmed_kernel_count(_KERNEL_FUNCTIONS, model, knob)
    module = model[1]
    for rows, width in (*SHAPES, (4096, 1152), (1, 2304)):
        _vjp(module, _gate_up(rows, width, torch.bfloat16), "1")
    compiled = compiled_kernel_count(_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "per_element_large_activations", test_matches_fp64_per_element_at_large_activations)
    record_check(checks, "latched_dispatch", test_the_latched_forward_runs_the_kernel_and_cpu_runs_upstream)
    for dtype in FLOORS:
        record_check(checks, f"tiles_agree[{dtype}]", lambda: test_aligned_and_masked_tiles_agree_bitwise(dtype))
    record_check(checks, "warm_up_tiles", test_the_warm_up_compiles_both_tiles)
    record_check(checks, "shifted_chunk_control", test_a_shifted_column_chunk_fails_the_bitwise_check)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    return {"checks": checks}


if __name__ == "__main__":
    run()
