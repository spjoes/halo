#!/usr/bin/env python
"""Inkling 2's attention epilogue kernels against fp64 and the eager forms they replace, forward and backward: the sink
rescale of ``inkling2_relative_flex`` (batch 1 and 2, padded and unpadded rows, heads and head dims off the tile, a
query with no key in reach) and the gated output projection of both families; per element at fp32 sigmoid arguments up
to about |60|, both no further from fp64 than the eager fp32 ops; the whole attention call with the kernel on and off;
then negative controls, repeatability and the compile count after the load-time warm-up."""

import copy
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import attention_epilogue as kernels
from halo.models.attention import inkling2_relative_flex as flex
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.kernel_parity import (
    assert_first_call_compiles,
    assert_runs_repeat_bitwise,
    compiled_kernel_count,
    inkling2_knob,
    warmed_kernel_count,
    worst_rel_err,
)
from tests.common.numerics import assert_no_worse_per_element, worst_element_rel_err

KNOB = "HALO_INKLING2_EPILOGUE_KERNEL"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, at fp32 sigmoid arguments up to about |60|: each output element is an input times one sigmoid, so the
# eager fp32 error stays a few ulps and an approximate exp or divide shows many times over.
STOCK_ELEMENT_RATIO = 4.0
CONTROL_MARGIN = 10.0
# (batch, length): a row shorter than the attention kernel's padded 129 tokens, and one off the 128-token tile edge.
ROWS = ((1, 37), (2, 37), (1, 300), (2, 300))
# (heads, head_dim): Inkling-2-Mini's, and heads and a head dim off the 8 x 128 tile.
HEAD_SHAPES = ((24, 128), (5, 160))
HIDDEN = 2304
_KERNEL_FUNCTIONS = (
    kernels._sink_rescale_fwd_kernel.fn,
    kernels._sink_rescale_bwd_kernel.fn,
    kernels._output_gate_fwd_kernel.fn,
    kernels._output_gate_bwd_kernel.fn,
)
knob = inkling2_knob((KNOB,))


def _cotangent(shape, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda").to(dtype)


# Sink rescale.


def _epilogue_inputs(batch: int, length: int, heads: int, head_dim: int, dtype: torch.dtype, sink_dtype: torch.dtype):
    """``out`` and ``lse`` over the attention kernel's padded row, ``sinks`` as the sink projection's transposed
    ``[B, L, H]`` output, shares spread over (0, 1), and the first query of row 0 with no key in reach."""
    generator = torch.Generator(device="cuda").manual_seed(batch * length + heads)
    padded = max(length, flex._MIN_ROW_LENGTH)
    out = torch.randn(batch, heads, padded, head_dim, generator=generator, device="cuda")
    lse = 2.0 * torch.randn(batch, heads, padded, generator=generator, device="cuda") + 3.0
    lse[0, :, 0] = float("-inf")
    sinks = 2.0 * torch.randn(batch, length, heads, generator=generator, device="cuda") + 3.0
    return out.to(dtype), lse, sinks.to(sink_dtype)


def _epilogue_reference(out, lse, sinks, length):
    share = torch.sigmoid(lse[:, :, :length] - sinks.transpose(1, 2))
    return (out[:, :, :length] * share.unsqueeze(-1)).transpose(1, 2)


def _epilogue_vjp(out, lse, sinks, length: int, mode: str | None):
    """Output and the gradients of out, lse and the sink projection's output; ``mode`` None runs the fp64 formula."""
    out, lse, sinks = (t.detach().clone().requires_grad_() for t in (out, lse, sinks))
    if mode is None:
        y = _epilogue_reference(out, lse, sinks, length)
    else:
        with knob(mode):
            y = flex._sink_rescaled_output(out, lse, sinks.transpose(1, 2).unsqueeze(-1), length)
    y.backward(_cotangent(y.shape, y.dtype))
    return y.detach(), out.grad, lse.grad, sinks.grad


def _epilogue_compare(out, lse, sinks, length):
    reference = _epilogue_vjp(out.double(), lse.double(), sinks.double(), length, None)
    stock = _epilogue_vjp(out, lse, sinks, length, "0")
    fused = _epilogue_vjp(out, lse, sinks, length, "1")
    return worst_rel_err(fused, reference), worst_rel_err(stock, reference), reference


def test_sink_rescale_matches_fp64_no_worse_than_eager(dtype):
    for batch, length in ROWS:
        for heads, head_dim in HEAD_SHAPES:
            for sink_dtype in (dtype, torch.float32):
                out, lse, sinks = _epilogue_inputs(batch, length, heads, head_dim, dtype, sink_dtype)
                fused, stock, _ = _epilogue_compare(out, lse, sinks, length)
                bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, (
                    f"B={batch} L={length} H={heads} D={head_dim} {dtype}/{sink_dtype}: {fused:.2e} > {bound:.2e}"
                )


def _on_grid(values: torch.Tensor) -> torch.Tensor:
    """``values`` rounded to multiples of 1/256: under 128 in magnitude, their sums and differences are exact in fp32."""
    return (values * 256.0).round() / 256.0


def _large_arguments(shape, generator: torch.Generator) -> torch.Tensor:
    """fp32 values spread uniformly over [-60, 60], a sigmoid's argument as a looped layer reaches it."""
    return _on_grid(120.0 * torch.rand(shape, generator=generator, device="cuda") - 60.0)


def test_sink_rescale_matches_fp64_per_element_at_large_arguments():
    """``lse - sink`` spread to about |60|, where the share runs from 1 down to about 1e-26, on a grid that keeps the
    difference exact in fp32 so the share's own error shows: every element of the fp32 output stays within
    ``STOCK_ELEMENT_RATIO`` of the eager fp32 error against the fp64 formula."""
    for heads, head_dim in HEAD_SHAPES:
        out, lse, _ = _epilogue_inputs(2, 300, heads, head_dim, torch.float32, torch.float32)
        lse = _on_grid(lse)
        generator = torch.Generator(device="cuda").manual_seed(heads)
        # The query with no key in reach keeps its lse of -inf, so a zero output the error skips.
        arguments = _large_arguments(lse[:, :, :300].shape, generator)
        sinks = (lse[:, :, :300].nan_to_num(neginf=0.0) - arguments).transpose(1, 2).contiguous()
        reference = _epilogue_reference(out.double(), lse.double(), sinks.double(), 300)
        errors = {}
        with torch.no_grad():
            for mode in ("0", "1"):
                with knob(mode):
                    y = flex._sink_rescaled_output(out, lse, sinks.transpose(1, 2).unsqueeze(-1), 300)
                errors[mode] = worst_element_rel_err(y, reference)
        assert_no_worse_per_element(errors["1"], errors["0"], STOCK_ELEMENT_RATIO, f"sink rescale H={heads}")


def test_sink_rescale_takes_a_strided_view():
    """A non-dense ``out`` (every other position of a wider buffer) runs forward and backward bit for bit as its dense
    copy does: the backward writes its gradients at the inputs' strides, which only a dense layout gives."""
    out, lse, sinks = _epilogue_inputs(1, 37, 24, 128, torch.float32, torch.float32)
    sinks = sinks.transpose(1, 2).unsqueeze(-1)
    wide = torch.zeros(*out.shape[:2], 2 * out.shape[2], out.shape[3], device="cuda")
    wide[:, :, ::2] = out
    wide.requires_grad_()
    dense = out.detach().clone().requires_grad_()
    results = []
    for leaf, view in ((wide, wide[:, :, ::2]), (dense, dense)):
        y = kernels.sink_rescale(view, lse, sinks, 37)
        y.backward(torch.ones_like(y))
        results.append((y.detach(), leaf.grad[:, :, ::2] if leaf is wide else leaf.grad))
    assert torch.equal(results[0][0], results[1][0]), "the strided view changed the output"
    assert torch.equal(results[0][1], results[1][1]), "the strided view changed the input gradient"


def test_sink_rescale_lays_out_the_eager_output():
    out, lse, sinks = _epilogue_inputs(2, 300, 24, 128, torch.bfloat16, torch.bfloat16)
    stock = _epilogue_vjp(out, lse, sinks, 300, "0")
    fused = _epilogue_vjp(out, lse, sinks, 300, "1")
    assert fused[0].shape == stock[0].shape and fused[0].is_contiguous()
    assert fused[0][0, 0].abs().sum() == 0, "a query with no key in reach kept a share of its output"
    assert torch.isfinite(fused[2]).all(), "an lse of -inf gave a non-finite gradient"


def _attention_inputs(batch: int, length: int, dtype: torch.dtype):
    """One attention call as the layers make it: transposed views of the projections' outputs."""
    generator = torch.Generator(device="cuda").manual_seed(length)

    def draw(*shape):
        return torch.randn(shape, generator=generator, device="cuda").to(dtype)

    return {
        "query": draw(batch, length, 4, 64).transpose(1, 2),
        "key": draw(batch, length, 2, 64).transpose(1, 2),
        "value": draw(batch, length, 2, 64).transpose(1, 2),
        "position_bias": draw(batch, length, 4, 16).transpose(1, 2),
        "sinks": draw(batch, length, 4).transpose(1, 2).unsqueeze(-1),
    }


def _attention_vjp(inputs: dict[str, torch.Tensor], mode: str):
    leaves = {name: t.detach().clone().requires_grad_() for name, t in inputs.items()}
    with knob(mode):
        out, _ = flex.inkling2_relative_flex_attention(
            None, leaves["query"], leaves["key"], leaves["value"], None, 64**-0.5,
            position_bias=leaves["position_bias"], sinks=leaves["sinks"],
        )  # fmt: skip
    out.backward(_cotangent(out.shape, out.dtype))
    return (out.detach(), *(leaf.grad for leaf in leaves.values()))


def test_the_attention_call_matches_with_the_kernel_off():
    for batch, length in ((1, 37), (2, 300)):
        inputs = _attention_inputs(batch, length, torch.bfloat16)
        with mock.patch.object(kernels._SinkRescale, "apply", wraps=kernels._SinkRescale.apply) as apply:
            fused = _attention_vjp(inputs, "1")
            assert apply.call_count == 1, "the attention call did not run the kernel"
        stock = _attention_vjp(inputs, "0")
        error = worst_rel_err(fused, stock)
        assert error <= FLOORS[torch.bfloat16], f"B={batch} L={length}: {error:.2e} from the eager epilogue"


# Gated output projection.


def _projections() -> dict[str, torch.nn.Module]:
    config = SimpleNamespace(hidden_size=HIDDEN)
    return {
        "Inkling2": inkling2_modeling.Inkling2GatedOutputProjection(config, 24, 128).cuda(),
        "Inkling2Loop": inkling2_loop_modeling.Inkling2LoopGatedOutputProjection(config, 24, 128).cuda(),
    }


def _gate_inputs(batch: int, length: int, dtype: torch.dtype):
    generator = torch.Generator(device="cuda").manual_seed(batch * length)
    attn = torch.randn(batch, length, 24 * 128, generator=generator, device="cuda")
    hidden = torch.randn(batch, length, HIDDEN, generator=generator, device="cuda")
    return attn.to(dtype), hidden.to(dtype)


def _gate_vjp(module, attn, hidden, mode: str | None):
    """Output and the gradients of both inputs and both weights; ``mode`` None runs the fp64 formula."""
    module = copy.deepcopy(module)
    module.zero_grad()
    attn, hidden = attn.detach().clone().requires_grad_(), hidden.detach().clone().requires_grad_()
    if mode is None:
        y = module.linear(attn * torch.sigmoid(module.gate_proj(hidden)))
    else:
        with knob(mode):
            y = module(attn, hidden)
    y.backward(_cotangent(y.shape, y.dtype))
    return y.detach(), attn.grad, hidden.grad, module.gate_proj.weight.grad, module.linear.weight.grad


def _gate_compare(module, attn, hidden):
    reference = _gate_vjp(copy.deepcopy(module).double(), attn.double(), hidden.double(), None)
    module = copy.deepcopy(module).to(attn.dtype)
    stock = _gate_vjp(module, attn, hidden, "0")
    fused = _gate_vjp(module, attn, hidden, "1")
    return worst_rel_err(fused, reference), worst_rel_err(stock, reference), reference


def test_output_gate_matches_fp64_no_worse_than_upstream(dtype):
    for prefix, module in _projections().items():
        for batch, length in ROWS:
            attn, hidden = _gate_inputs(batch, length, dtype)
            fused, stock, _ = _gate_compare(module, attn, hidden)
            bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
            assert fused <= bound, f"{prefix} B={batch} L={length} {dtype}: {fused:.2e} > {bound:.2e}"


def test_output_gate_matches_fp64_per_element_at_large_arguments():
    """fp32 gate logits spread to about |60| and attention outputs of row norm about 600: every element of the gated
    output stays within ``STOCK_ELEMENT_RATIO`` of upstream's own fp32 error against the fp64 formula. Both
    projections are identities, so the module returns the epilogue itself, through upstream's forward with the kernel
    off and the patched forward's kernel with it on."""
    module = _projections()["Inkling2Loop"]
    module.gate_proj, module.linear = torch.nn.Identity(), torch.nn.Identity()
    generator = torch.Generator(device="cuda").manual_seed(5)
    attn = 10.0 * torch.randn(2, 300, 24 * 128, generator=generator, device="cuda")
    gate = _large_arguments(attn.shape, generator)
    reference = attn.double() * torch.sigmoid(gate.double())
    errors = {}
    with torch.no_grad():
        for mode in ("0", "1"):
            with knob(mode):
                errors[mode] = worst_element_rel_err(module(attn, gate), reference)
    assert_no_worse_per_element(errors["1"], errors["0"], STOCK_ELEMENT_RATIO, "output gate")


def test_the_kernels_run_and_unserved_inputs_run_eager():
    module = _projections()["Inkling2Loop"].to(torch.bfloat16)
    attn, hidden = _gate_inputs(1, 37, torch.bfloat16)
    with mock.patch.object(kernels._OutputGate, "apply", wraps=kernels._OutputGate.apply) as apply:
        _gate_vjp(module, attn, hidden, "1")
        assert apply.call_count == 1, "the gate kernel did not run"
        _gate_vjp(module, attn, hidden, "0")
        assert apply.call_count == 1, "the knob off still ran the gate kernel"
        with knob("1"):
            copy.deepcopy(module).cpu()(attn.cpu(), hidden.cpu())
        assert apply.call_count == 1, "a CPU input ran the gate kernel"
    out, lse, sinks = _epilogue_inputs(1, 37, 24, 128, torch.bfloat16, torch.bfloat16)
    with mock.patch.object(kernels._SinkRescale, "apply", wraps=kernels._SinkRescale.apply) as apply:
        _epilogue_vjp(out, lse, sinks, 37, "1")
        assert apply.call_count == 1, "the sink-rescale kernel did not run"
        _epilogue_vjp(out, lse, sinks, 37, "0")
        assert apply.call_count == 1, "the knob off still ran the sink-rescale kernel"
        with knob("1"):
            flex._sink_rescaled_output(out.cpu(), lse.cpu(), sinks.cpu().transpose(1, 2).unsqueeze(-1), 37)
        assert apply.call_count == 1, "a CPU input ran the sink-rescale kernel"


def test_negative_controls_fail_the_comparison():
    out, lse, sinks = _epilogue_inputs(2, 300, 24, 128, torch.bfloat16, torch.bfloat16)
    fused, stock, reference = _epilogue_compare(out, lse, sinks, 300)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    shifted = _epilogue_vjp(out, lse, sinks + 1.0, 300, "1")
    assert worst_rel_err(shifted, reference) > CONTROL_MARGIN * bound, "a shifted sink scored inside the bound"
    original_backward = kernels._SinkRescale.backward

    def lost_lse_gradient(ctx, grad_y):
        dout, dlse, *rest = original_backward(ctx, grad_y)
        return (dout, torch.zeros_like(dlse), *rest)

    with mock.patch.object(kernels._SinkRescale, "backward", lost_lse_gradient):
        broken = worst_rel_err(_epilogue_vjp(out, lse, sinks, 300, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost lse gradient scored {broken:.2e} against {bound:.2e}"

    module = _projections()["Inkling2"]
    attn, hidden = _gate_inputs(2, 300, torch.bfloat16)
    fused, stock, reference = _gate_compare(module, attn, hidden)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    original_gate_backward = kernels._OutputGate.backward

    def lost_gate_gradient(ctx, grad_y):
        dattn, dgate = original_gate_backward(ctx, grad_y)
        return dattn, torch.zeros_like(dgate)

    with mock.patch.object(kernels._OutputGate, "backward", lost_gate_gradient):
        broken = worst_rel_err(_gate_vjp(module.to(torch.bfloat16), attn, hidden, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost gate gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    out, lse, sinks = _epilogue_inputs(2, 300, 5, 160, torch.bfloat16, torch.float32)
    first, second = _epilogue_vjp(out, lse, sinks, 300, "1"), _epilogue_vjp(out, lse, sinks, 300, "1")
    assert_runs_repeat_bitwise(first, second)
    module = _projections()["Inkling2Loop"].to(torch.bfloat16)
    attn, hidden = _gate_inputs(2, 300, torch.bfloat16)
    first, second = _gate_vjp(module, attn, hidden, "1"), _gate_vjp(module, attn, hidden, "1")
    assert_runs_repeat_bitwise(first, second)


def test_no_compile_after_the_warm_up_for_any_shape():
    # A bf16 model with fp32 parameters beside, as fp32 LoRA adapters leave it: both dtypes in every pairing.
    dtypes = (torch.bfloat16, torch.float32)
    model = torch.nn.ModuleList([_projections()["Inkling2Loop"].to(torch.bfloat16), torch.nn.Linear(4, 4)])
    warm = warmed_kernel_count(_KERNEL_FUNCTIONS, model.cuda(), knob)
    for dtype in dtypes:
        for other in dtypes:
            for batch, length in ROWS:
                for heads, head_dim in HEAD_SHAPES:
                    _epilogue_vjp(*_epilogue_inputs(batch, length, heads, head_dim, dtype, other), length, "1")
                attn = _gate_inputs(batch, length, dtype)[0].requires_grad_()
                gate = torch.zeros(attn.shape, dtype=other, device="cuda", requires_grad=True)
                torch.autograd.grad(kernels.output_gate(attn, gate).float().sum(), (attn, gate))
    compiled = compiled_kernel_count(_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    inputs = _epilogue_inputs(1, 37, 24, 128, torch.bfloat16, torch.bfloat16)
    assert_first_call_compiles(_KERNEL_FUNCTIONS, lambda: _epilogue_vjp(*inputs, 37, "1"))


@gpu_test_main(exact_world_size=1, prefix="attention_epilogue_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(
            checks, f"sink_rescale_fp64[{dtype}]", lambda: test_sink_rescale_matches_fp64_no_worse_than_eager(dtype)
        )
        record_check(
            checks, f"output_gate_fp64[{dtype}]", lambda: test_output_gate_matches_fp64_no_worse_than_upstream(dtype)
        )
    record_check(checks, "sink_rescale_per_element", test_sink_rescale_matches_fp64_per_element_at_large_arguments)
    record_check(checks, "output_gate_per_element", test_output_gate_matches_fp64_per_element_at_large_arguments)
    record_check(checks, "strided_view", test_sink_rescale_takes_a_strided_view)
    record_check(checks, "layout", test_sink_rescale_lays_out_the_eager_output)
    record_check(checks, "attention_call", test_the_attention_call_matches_with_the_kernel_off)
    record_check(checks, "dispatch", test_the_kernels_run_and_unserved_inputs_run_eager)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
