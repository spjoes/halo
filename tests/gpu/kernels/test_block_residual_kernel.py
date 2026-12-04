#!/usr/bin/env python
"""Inkling 2's fused block attention residual against the residual written out in fp64 and the toolkit's eager form,
forward and backward: the block residual of both families (one and three queries) and Mini's message residual (four),
from no finished block to eight, block states and partial block in bf16 and fp32; per element at fp32 block logits up
to about |60|, no further from fp64 than upstream's fp32 ops; then negative controls, repeatability and the compile
count after the load-time warm-up."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import block_residual as kernels
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import assert_no_worse_per_element, fro_rel_err, worst_element_rel_err

KNOB = "HALO_INKLING2_RESIDUAL_KERNEL"
# The eager residual's norm runs on the row-rescale kernel unless this is off.
ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, against the magnitude of the terms each output element sums: upstream's fp32 output stays a few ulps
# from the fp64 function, and an approximate exp or rsqrt shows many times over.
STOCK_ELEMENT_RATIO = 4.0
CONTROL_MARGIN = 10.0
HIDDEN = 2304
BLOCK_COUNTS = (0, 1, 5, 8)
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


def _vjp(module, extra, block_states, partial, mode: str | None):
    """Output and the gradients of the block states and partial block; ``mode`` None runs :func:`_fp64_residual`."""
    block_states = block_states.detach().clone().requires_grad_()
    partial = partial.detach().clone().requires_grad_()
    if mode is None:
        out = _fp64_residual(module, extra, block_states, partial)
    else:
        with knob(mode):
            out = module(block_states, partial, *extra)
    out = torch.stack(out) if isinstance(out, tuple) else out
    cotangent = torch.randn(out.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    out.backward(cotangent.to(out.dtype))
    return out.detach(), block_states.grad, partial.grad


def _worst(candidate, reference) -> float:
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    return max(fro_rel_err(c, r) for c, r in pairs)


def _compare(module, extra, block_states, partial):
    reference = _vjp(module, extra, block_states.double(), partial.double(), None)
    stock = _vjp(module, extra, block_states, partial, "0")
    fused = _vjp(module, extra, block_states, partial, "1")
    return _worst(fused, reference), _worst(stock, reference), reference


def test_matches_fp64_no_worse_than_the_eager_residual(block_dtype):
    for name, (module, extra) in _residuals().items():
        for blocks in BLOCK_COUNTS:
            for partial_dtype in (torch.float32, torch.bfloat16):
                block_states, partial = _inputs(blocks, block_dtype, partial_dtype)
                fused, stock, _ = _compare(module, extra, block_states, partial)
                bound = max(FLOORS[block_dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, (
                    f"{name} blocks={blocks} {block_dtype}/{partial_dtype}: {fused:.2e} > {bound:.2e}"
                )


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
        errors = {}
        with torch.no_grad():
            for mode in ("0", "1"):
                with knob(mode), mock.patch.dict(os.environ, {ROW_KNOB: mode}):
                    out = module(block_states, partial, *extra)
                out = torch.stack(out) if isinstance(out, tuple) else out
                errors[mode] = worst_element_rel_err(out, reference, scale)
        assert_no_worse_per_element(errors["1"], errors["0"], STOCK_ELEMENT_RATIO, name)


def test_the_kernel_runs_and_unserved_inputs_run_eager():
    residuals = _residuals()
    module, extra = residuals["block3"]
    block_states, partial = _inputs(5, torch.bfloat16, torch.float32)
    with mock.patch.object(kernels._BlockResidual, "apply", wraps=kernels._BlockResidual.apply) as apply:
        _vjp(module, extra, block_states, partial, "1")
        assert apply.call_count == 1, "the kernel did not run"
        _vjp(module, extra, block_states, partial, "0")
        assert apply.call_count == 1, "the knob off still ran the kernel"
        trained = copy.deepcopy(module).requires_grad_(True)
        _vjp(trained, extra, block_states, partial, "1")
        assert apply.call_count == 1, "trained queries ran the kernel, which computes no query gradient"
        with knob("1"):
            copy.deepcopy(module).cpu()(block_states.cpu(), partial.cpu())
        assert apply.call_count == 1, "a CPU input ran the kernel"


def test_negative_controls_fail_the_comparison():
    module, extra = _residuals()["block3"]
    block_states, partial = _inputs(5, torch.bfloat16, torch.float32)
    fused, stock, reference = _compare(module, extra, block_states, partial)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    # The attention is invariant to the blocks' order, so the control swaps in another row as the partial block.
    swapped = _vjp(module, extra, block_states, block_states[..., 0, :].float(), "1")
    assert _worst(swapped, reference) > CONTROL_MARGIN * bound, "a wrong partial block scored inside the bound"
    original_backward = kernels._BlockResidual.backward

    def lost_partial_gradient(ctx, grad_out):
        dblocks, dpartial, *rest = original_backward(ctx, grad_out)
        return (dblocks, torch.zeros_like(dpartial), *rest)

    with mock.patch.object(kernels._BlockResidual, "backward", lost_partial_gradient):
        broken = _worst(_vjp(module, extra, block_states, partial, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost partial gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module, extra = _residuals()["message4"]
    block_states, partial = _inputs(8, torch.bfloat16, torch.float32)
    first = _vjp(module, extra, block_states, partial, "1")
    second = _vjp(module, extra, block_states, partial, "1")
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_block_count():
    residuals = _residuals()
    model = torch.nn.ModuleList([module for module, _ in residuals.values()] + [torch.nn.Linear(4, 4).bfloat16()])
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model.cuda())
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    # A run that casts its parameters to bf16 holds the queries in bf16; upstream keeps them in fp32.
    for query_dtype in (torch.float32, torch.bfloat16):
        for module, extra in residuals.values():
            module.query.data = module.query.data.to(query_dtype)
            for blocks in (*BLOCK_COUNTS, 3):
                for dtypes in ((torch.bfloat16, torch.float32), (torch.float32, torch.float32)):
                    _vjp(module, extra, *_inputs(blocks, *dtypes), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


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
