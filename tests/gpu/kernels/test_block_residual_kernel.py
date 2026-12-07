#!/usr/bin/env python
"""Inkling 2's fused block attention residual against the residual written out in fp64 and the toolkit's eager form,
forward and backward: the block residual of both families (one and three queries) and Mini's message residual (four),
from no finished block to eight, block states and partial block in bf16 and fp32; per element at fp32 block logits up
to about |60|, no further from fp64 than upstream's fp32 ops; then negative controls, repeatability and the compile
count after the load-time warm-up."""

import copy
import functools
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import block_residual as kernels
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
    seeded_cotangent,
    warmed_kernel_count,
    worst_rel_err,
)

KNOB = "HALO_INKLING2_RESIDUAL_KERNEL"
# The eager residual's norm runs on the row-rescale kernel unless this is off.
ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
HIDDEN = 2304
BLOCK_COUNTS = (0, 1, 5, 8)
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)
knob = inkling2_knob((KNOB,))
both_knobs = inkling2_knob((KNOB, ROW_KNOB))


def _residuals(hidden: int = HIDDEN) -> dict[str, tuple[torch.nn.Module, tuple]]:
    """Each residual kind, its learned queries drawn, with the extra call arguments it takes."""
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager", loop_layer_index_start=6,
                             loop_layer_index_end=18)  # fmt: skip
    generator = torch.Generator().manual_seed(0)
    residuals = {
        "block1": (inkling2_modeling.Inkling2BlockAttentionResidual(config, num_queries=1), ()),
        "block3": (inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual(config, num_queries=3), ()),
        "message4": (inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual(config), (2,)),
    }
    for module, _ in residuals.values():
        with torch.no_grad():
            module.query.copy_(torch.randn(module.query.shape, generator=generator))
        module.requires_grad_(False)
    return {name: (module.cuda(), extra) for name, (module, extra) in residuals.items()}


def _inputs(blocks: int, block_dtype: torch.dtype, partial_dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(blocks)
    block_states = torch.randn(2, 37, blocks, HIDDEN, generator=generator, device="cuda") * 3.0
    partial = torch.randn(2, 37, HIDDEN, generator=generator, device="cuda")
    return block_states.to(block_dtype), partial.to(partial_dtype)


def _fp64_residual(module, extra, block_states, partial, absolute: bool = False):
    """The residual in fp64: each position's queries attend over its RMS-normed blocks with a softmax over the blocks,
    laid out as the module returns it; ``absolute`` sums the terms' magnitudes instead. Upstream's modules upcast to
    fp32 inside, so a ``.double()`` copy of one is not fp64."""
    hidden_size = partial.shape[-1]
    queries = (module.query[extra[0]] if extra else module.query).double().view(-1, hidden_size)
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).double()
    normed = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + module.norm.eps)
    # [..., blocks, queries], normalized over the blocks -> [..., queries, hidden]
    weights = (normed @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    out = weights.transpose(-1, -2) @ (normed.abs() if absolute else normed)
    return out if extra else out.movedim(-2, 0)


def _forward(module, extra, block_states, partial) -> torch.Tensor:
    """The module's output, a block residual's per-query tuple stacked as :func:`_fp64_residual` lays it out."""
    out = module(block_states, partial, *extra)
    return torch.stack(out) if isinstance(out, tuple) else out


def _vjp(module, extra, block_states, partial, mode: str | None):
    """Output and the gradients of the block states and partial block; ``mode`` None runs :func:`_fp64_residual`."""
    block_states = block_states.detach().clone().requires_grad_()
    partial = partial.detach().clone().requires_grad_()
    if mode is None:
        out = _fp64_residual(module, extra, block_states, partial)
    else:
        with knob(mode):
            out = _forward(module, extra, block_states, partial)
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return out.detach(), block_states.grad, partial.grad


def test_matches_fp64_no_worse_than_the_eager_residual(block_dtype):
    for name, (module, extra) in _residuals().items():
        for blocks in BLOCK_COUNTS:
            for partial_dtype in (torch.float32, torch.bfloat16):
                block_states, partial = _inputs(blocks, block_dtype, partial_dtype)
                reference = _vjp(module, extra, block_states.double(), partial.double(), None)
                run = functools.partial(_vjp, module, extra, block_states, partial)
                label = f"{name} blocks={blocks} {block_dtype}/{partial_dtype}"
                assert_matches_fp64(run, reference, FLOORS[block_dtype], label)


def test_matches_fp64_per_element_at_large_logits():
    """Block states of row norm 512 and queries that spread the block logits to about |60|: every output element, a
    softmax-weighted sum of normed blocks, stays within ``STOCK_ELEMENT_RATIO`` of upstream's own fp32 error against
    the fp64 function, taken against the sum of its terms' magnitudes so cancellation does not inflate it. Entries of
    +-16 norm to +-1 and queries on a 1/64 grid at width 1,024, so the logits are exact in fp32 and the error left is
    the softmax's and the sum's. The stock form is the eager residual on upstream's norm, off the row-rescale kernel."""
    hidden = 1024
    generator = torch.Generator(device="cuda").manual_seed(3)

    def signs(*shape):
        return 16.0 * (2.0 * torch.randint(0, 2, shape, generator=generator, device="cuda") - 1.0)

    block_states, partial = signs(2, 37, 8, hidden), signs(2, 37, hidden)
    for name, (module, extra) in _residuals(hidden).items():
        with torch.no_grad():
            module.query.copy_(torch.randint(-2048, 2049, module.query.shape, generator=generator, device="cuda") / 64)
        reference = _fp64_residual(module, extra, block_states, partial)
        scale = _fp64_residual(module, extra, block_states, partial, absolute=True)
        run = functools.partial(_forward, module, extra, block_states, partial)
        assert_kernel_no_worse_per_element(run, reference, both_knobs, name, scale)


def test_the_kernel_runs_and_unserved_inputs_run_eager():
    module, extra = _residuals()["block3"]
    block_states, partial = _inputs(5, torch.bfloat16, torch.float32)
    trained = copy.deepcopy(module).requires_grad_(True)
    cpu = copy.deepcopy(module).cpu()
    unserved = {
        "trained queries, which take no gradient there,": lambda: _vjp(trained, extra, block_states, partial, "1"),
        "a CPU input": lambda: cpu(block_states.cpu(), partial.cpu()),
    }
    run = functools.partial(_vjp, module, extra, block_states, partial)
    assert_kernel_dispatch(kernels._BlockResidual, run, knob, unserved)


def test_negative_controls_fail_the_comparison():
    module, extra = _residuals()["block3"]
    block_states, partial = _inputs(5, torch.bfloat16, torch.float32)
    reference = _vjp(module, extra, block_states.double(), partial.double(), None)
    run = functools.partial(_vjp, module, extra, block_states, partial)
    bound = assert_matches_fp64(run, reference, FLOORS[torch.bfloat16], "control")
    # The attention is invariant to the blocks' order, so the control swaps in another row as the partial block.
    swapped = _vjp(module, extra, block_states, block_states[..., 0, :].float(), "1")
    assert worst_rel_err(swapped, reference) > CONTROL_MARGIN * bound, "a wrong partial block scored inside the bound"
    function = kernels._BlockResidual
    with mock.patch.object(function, "backward", backward_without_second_gradient(function)):
        broken = worst_rel_err(run("1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost partial gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module, extra = _residuals()["message4"]
    block_states, partial = _inputs(8, torch.bfloat16, torch.float32)
    first = _vjp(module, extra, block_states, partial, "1")
    second = _vjp(module, extra, block_states, partial, "1")
    assert_runs_repeat_bitwise(first, second)


def test_no_compile_after_the_warm_up_for_any_block_count():
    residuals = _residuals()
    model = torch.nn.ModuleList([module for module, _ in residuals.values()] + [torch.nn.Linear(4, 4).bfloat16()])
    warm = warmed_kernel_count(_KERNEL_FUNCTIONS, model.cuda(), knob)
    # A run that casts its parameters to bf16 holds the queries in bf16; upstream keeps them in fp32.
    for query_dtype in (torch.float32, torch.bfloat16):
        for module, extra in residuals.values():
            module.query.data = module.query.data.to(query_dtype)
            for blocks in (*BLOCK_COUNTS, 3):
                for dtypes in ((torch.bfloat16, torch.float32), (torch.float32, torch.float32)):
                    _vjp(module, extra, *_inputs(blocks, *dtypes), "1")
    compiled = compiled_kernel_count(_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


@gpu_test_main(exact_world_size=1, prefix="block_residual_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(
            checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_the_eager_residual(dtype)
        )
    record_check(checks, "per_element_large_logits", test_matches_fp64_per_element_at_large_logits)
    record_check(checks, "dispatch", test_the_kernel_runs_and_unserved_inputs_run_eager)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_block_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
