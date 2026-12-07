#!/usr/bin/env python
"""Each kernel wrapper ``run_function`` routes: with grad mode off, and with grad mode on over inputs that require no
gradient, it skips ``Function.apply``, builds no graph node and returns the outputs the autograd path does, bit for bit
and at the same strides, no output a view; with a trained input it builds the node. Transforms, forward-AD duals and
Tensor subclasses keep ``apply``."""

from unittest import mock

import torch
from torch.autograd import forward_ad

from halo.kernels import attention_epilogue, block_residual, grouped_mm, message_gate, row_rescale, softcapped_glu
from halo.kernels import relative_bias_attention as relative
from halo.kernels import short_convolution as conv
from tests.common.harness import gpu_test_main, record_check

BF16 = torch.bfloat16


def _randn(*shape, dtype=BF16, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, generator=generator, device="cuda").to(dtype)


def _relative_bias_attention(query, key, value, bias):
    bounds = relative.build_attention_bounds(torch.zeros(1, 65, dtype=torch.int32, device="cuda"), None)
    return relative.relative_bias_attention(query, key, value, bias, bounds, 0.18)


def _cases():
    """Name -> (the Function, the call, the tensors the graph run trains)."""
    x, dynamic, static = _randn(2, 9, 64, seed=1), _randn(2, 9, 16, seed=2), _randn(4, 64, seed=3)
    taps = _randn(64, 1, 4, seed=4)
    rows, scale = _randn(2, 7, 4, 64, seed=5), _randn(4, 64, seed=6)
    positions = torch.arange(7, device="cuda")[None]
    hidden, message = _randn(2, 7, 48, dtype=torch.float32, seed=7), _randn(2, 7, 48, dtype=torch.float32, seed=8)
    queries = _randn(4, 64, dtype=torch.float32, seed=9)
    offs = torch.tensor([16, 32, 48], dtype=torch.int32, device="cuda")
    proj = _randn(4, 17, seed=27)
    return {
        "sink_rescale": (
            attention_epilogue._SinkRescale,
            lambda out, lse, sinks: attention_epilogue.sink_rescale(out, lse, sinks, 33),
            (_randn(2, 4, 40, 64, seed=10), _randn(2, 4, 40, dtype=torch.float32, seed=11), _randn(2, 4, 33, 1, seed=12)),
        ),
        "output_gate": (
            attention_epilogue._OutputGate,
            attention_epilogue.output_gate,
            (_randn(2, 33, 64, seed=13), _randn(2, 33, 64, seed=14)),
        ),
        "block_residual": (
            block_residual._BlockResidual,
            lambda blocks, partial: block_residual.block_residual(blocks, partial, queries, 1e-6),
            (_randn(2, 5, 3, 64, dtype=torch.float32, seed=15), _randn(2, 5, 64, seed=16)),
        ),
        "message_gate_norm": (
            message_gate._MessageGateNorm,
            lambda h, m: message_gate.message_gate_norm(h, m, 1e-6, BF16),
            (hidden, message),
        ),
        "message_gate": (
            message_gate._MessageGate,
            message_gate.message_gate,
            (_randn(2, 7, 48, seed=17), _randn(2, 7, 48, seed=18), hidden, message),
        ),
        "unweighted_rms_norm": (
            row_rescale._RowRescale,
            lambda r: row_rescale.unweighted_rms_norm(r, 1e-6),
            (rows,),
        ),
        "l2_clip": (
            row_rescale._RowRescale,
            lambda r, s: row_rescale.l2_clip(r, 1.0, s, positions, (0.1, 1.0)),
            (rows, scale),
        ),
        "short_convolution": (conv._ShortConvolution, conv.short_convolution, (x, taps)),
        "dynamic_short_convolution": (
            conv._DynamicShortConvolution,
            conv.dynamic_short_convolution,
            (x, dynamic, static),
        ),
        "normed_short_convolution": (
            conv._NormedShortConvolution,
            lambda v, w: conv.normed_short_convolution(v, w, 16, 1.0, True),
            (x, taps),
        ),
        "normed_dynamic_short_convolution": (
            conv._NormedDynamicShortConvolution,
            lambda v, d, s: conv.normed_dynamic_short_convolution(v, d, s, 1.0, False),
            (x, dynamic, static),
        ),
        "softcapped_swiglu": (
            softcapped_glu._SoftcappedSwiGLU,
            lambda gate_up: softcapped_glu.softcapped_swiglu(*gate_up.chunk(2, dim=-1), 4.0, 25.0),
            (_randn(5, 96, seed=19),),
        ),
        "relative_bias_attention": (
            relative._RelativeBiasAttention,
            _relative_bias_attention,
            (_randn(1, 4, 65, 32, seed=20), _randn(1, 2, 65, 32, seed=21), _randn(1, 2, 65, 32, seed=22),
             _randn(1, 4, 65, 17, seed=23)),
        ),
        "relative_bias_attention_factored": (
            relative._RelativeBiasAttention,
            lambda q, k, v, states: _relative_bias_attention(q, k, v, relative.build_relative_logits(states, proj)),
            (_randn(1, 4, 65, 32, seed=20), _randn(1, 2, 65, 32, seed=21), _randn(1, 2, 65, 32, seed=22),
             _randn(1, 4, 65, 4, seed=26)),
        ),
        "grouped_mm": (
            grouped_mm._GroupedMMFunction,
            lambda a, b: grouped_mm.grouped_mm(a, b, offs=offs),
            (_randn(48, 32, seed=24), _randn(3, 32, 64, seed=25)),
        ),
    }  # fmt: skip


def _outputs(result) -> tuple[torch.Tensor, ...]:
    return result if isinstance(result, tuple) else (result,)


def _assert_bitwise(expected: tuple[torch.Tensor, ...], actual: tuple[torch.Tensor, ...], label: str) -> None:
    for want, got in zip(expected, actual, strict=True):
        assert got.grad_fn is None and not got.requires_grad, f"{label}: the output carries a graph node"
        assert not got._is_view() and not want._is_view(), f"{label}: an output is a view"
        assert (got.shape, got.stride(), got.dtype) == (want.shape, want.stride(), want.dtype), label
        bits = {2: torch.int16, 4: torch.int32}[want.element_size()]
        assert torch.equal(got.view(bits), want.detach().view(bits)), f"{label}: outputs differ"


def test_no_node_and_bitwise(name: str) -> None:
    function, call, trained = _cases()[name]
    graph = _outputs(call(*(t.detach().clone().requires_grad_() for t in trained)))
    assert graph[0].grad_fn is not None, f"{name}: a trained input built no node"
    refuse = mock.patch.object(function, "apply", side_effect=AssertionError(f"{function.__name__}.apply ran"))
    with refuse, torch.no_grad():
        grad_off = _outputs(call(*(t.detach().clone().requires_grad_() for t in trained)))
    with refuse:
        frozen = _outputs(call(*(t.detach() for t in trained)))
    _assert_bitwise(graph, grad_off, f"{name} grad mode off")
    _assert_bitwise(graph, frozen, f"{name} frozen inputs")


def test_negative_control_catches_a_node() -> None:
    """The check rejects an output built through ``apply`` with a trained input."""
    function, call, trained = _cases()["output_gate"]
    graph = _outputs(call(*(t.detach().clone().requires_grad_() for t in trained)))
    try:
        _assert_bitwise(graph, graph, "control")
    except AssertionError:
        return
    raise AssertionError(f"{function.__name__}: an output with a graph node passed the check")


class _Applied(Exception):
    pass


class _Subclass(torch.Tensor):
    pass


def _reaches_apply(function, run) -> bool:
    with mock.patch.object(function, "apply", side_effect=_Applied):
        try:
            run()
        except _Applied:
            return True
    return False


def test_transforms_and_subclasses_take_apply() -> None:
    """With grad mode off, a forward-AD dual over a frozen primal, a Tensor subclass and a vmap body still reach
    ``apply``, where the bare forward would drop the tangent or run under the transform; vmap is refused as ``apply``
    refuses it; a frozen ``Parameter`` takes the bare forward."""
    function, call, (attn, gate) = _cases()["output_gate"]
    batch = torch.zeros(3, 1, 1, 1, device="cuda")
    with torch.no_grad():
        with forward_ad.dual_level():
            dual = forward_ad.make_dual(attn, torch.ones_like(attn))
            assert _reaches_apply(function, lambda: call(dual, gate)), "a forward-AD dual skipped apply"
        assert _reaches_apply(function, lambda: call(attn.as_subclass(_Subclass), gate)), "a subclass skipped apply"
        vmapped = torch.func.vmap(lambda x: call(attn, gate) + x)
        assert _reaches_apply(function, lambda: vmapped(batch)), "a vmap body skipped apply"
        try:
            vmapped(batch)
        except RuntimeError as error:
            assert "setup_context" in str(error), error
        else:
            raise AssertionError("vmap ran the kernel")
        convolution, convolve, (x, taps) = _cases()["short_convolution"]
        frozen = torch.nn.Parameter(taps, requires_grad=False)
        assert not _reaches_apply(convolution, lambda: convolve(x, frozen)), "a frozen Parameter took apply"


@gpu_test_main(exact_world_size=1, prefix="function_forward", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for name in _cases():
        record_check(checks, f"no_node_and_bitwise[{name}]", lambda name=name: test_no_node_and_bitwise(name))
    record_check(checks, "negative_control", test_negative_control_catches_a_node)
    record_check(checks, "transforms_and_subclasses", test_transforms_and_subclasses_take_apply)
    return {"checks": checks}


if __name__ == "__main__":
    run()
