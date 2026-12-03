#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels against fp64 and the eager forms they replace, forward and backward: the norm
front into bf16 and fp32; the blend alone on logits in bf16 and fp32; and the whole patched
``Inkling2LoopMessageGate`` with its gate and down projections in bf16 and fp32, on hidden states and messages read as
strided views of the looped layer's stacks, rows down to one and off the tile edge; per element at fp32 rows of norm
about 150 and logits to about |60|, the norm front and the blend no further from fp64 than upstream's fp32 ops; then
dispatch, negative controls, repeatability and the compile count after the load-time warm-up. Every fp64 reference is
the formula on fp64 tensors and fp64 ``nn.Linear`` copies, which upcast nothing."""

import contextlib
import copy
import os
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import message_gate as kernels
from halo.kernels.row_rescale import unweighted_rms_norm
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import assert_no_worse_per_element, fro_rel_err, worst_element_rel_err

KNOB = "HALO_INKLING2_MESSAGE_GATE_KERNEL"
# Upstream's norm runs on the row-rescale kernel unless this is off.
ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, at fp32 rows of norm about 150 and logits to about |60|: upstream's fp32 output stays a few ulps from the
# fp64 function, and an approximate rsqrt or tanh shows many times over.
STOCK_ELEMENT_RATIO = 4.0
CONTROL_MARGIN = 10.0
# (batch, length): one row, rows whose element count ends off the 1,024 block, and two batch rows.
ROWS = ((1, 1), (1, 37), (2, 300))
# Inkling-2-Mini's hidden size, and an odd width, off a multiple of 4, that puts odd views of the stacks off 16 bytes.
WIDTHS = (2304, 1031)
# The norm front also at a width in the row-rescale kernel's 128-column tier, eight rows to a program.
NORM_WIDTHS = (*WIDTHS, 100)
GATE_RANK = 64
EPS = 1e-6
# The views a looped layer hands the gate: a full layer's key input of its three attention inputs, and the MLP message.
HIDDEN_VIEW, MESSAGE_VIEW = 1, 3
_KERNEL_FUNCTIONS = (
    kernels._fwd_kernel.fn,
    kernels._bwd_kernel.fn,
    kernels._norm_fwd_kernel.fn,
    kernels._norm_bwd_kernel.fn,
)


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


def _worst(candidate, reference) -> float:
    """The worst relative error over output and gradients; a gradient the reference has and the candidate lacks is a
    total miss."""
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    return max(float("inf") if c is None else fro_rel_err(c, r) for c, r in pairs)


def _cotangent(shape) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")


def _stacks(batch: int, length: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A full looped layer's three attention inputs and its four messages, fp32 ``[B, L, n, width]``."""
    generator = torch.Generator(device="cuda").manual_seed(batch * length + width)
    states = torch.randn(batch, length, 3, width, generator=generator, device="cuda")
    messages = torch.randn(batch, length, 4, width, generator=generator, device="cuda")
    return states, messages


# The norm front.


def _norm_vjp(states, messages, dtype: torch.dtype, mode: str | None, eps: float = EPS):
    """Output and the gradients of both stacks, under a cotangent at ``dtype``; ``mode`` None runs the formula in fp64,
    ``"0"`` the eager chain on the row-rescale kernel the knob-off gate runs, ``"1"`` the fused kernel."""
    states, messages = states.detach().clone().requires_grad_(), messages.detach().clone().requires_grad_()
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    if mode is None:
        halves = [x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) for x in (hidden, message)]
        out = torch.cat(halves, dim=-1)
    elif mode == "0":
        out = torch.cat([unweighted_rms_norm(hidden, eps), unweighted_rms_norm(message, eps)], dim=-1).to(dtype)
    else:
        out = kernels.message_gate_norm(hidden, message, eps, dtype)
    out.backward(_cotangent(out.shape).to(dtype).to(out.dtype))
    return out.detach(), states.grad, messages.grad


def test_norm_matches_fp64_no_worse_than_eager(dtype):
    for width in NORM_WIDTHS:
        for batch, length in ROWS:
            states, messages = _stacks(batch, length, width)
            reference = _norm_vjp(states.double(), messages.double(), dtype, None)
            stock = _worst(_norm_vjp(states, messages, dtype, "0"), reference)
            fused = _norm_vjp(states, messages, dtype, "1")
            assert fused[0].dtype == dtype and fused[0].shape == reference[0].shape
            error = _worst(fused, reference)
            bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
            assert error <= bound, f"B={batch} L={length} W={width} {dtype}: {error:.2e} > {bound:.2e}"


def test_norm_matches_fp64_per_element_at_large_rows():
    """fp32 rows of norm about 150 normed into fp32: every element of the front's output (a row times one factor, so no
    cancellation) stays within ``STOCK_ELEMENT_RATIO`` of upstream's ``UnweightedRMSNorm`` in fp32, off the row-rescale
    kernel, against the fp64 formula."""
    states, messages = (3.0 * t for t in _stacks(2, 300, WIDTHS[0]))
    reference = _norm_vjp(states.double(), messages.double(), torch.float32, None)[0]
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    upstream = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(EPS)
    with torch.no_grad():
        with mock.patch.dict(os.environ, {ROW_KNOB: "0"}):
            stock = worst_element_rel_err(torch.cat([upstream(hidden), upstream(message)], dim=-1), reference)
        fused = worst_element_rel_err(kernels.message_gate_norm(hidden, message, EPS, torch.float32), reference)
    assert_no_worse_per_element(fused, stock, STOCK_ELEMENT_RATIO, "norm front")


# The blend alone.


def _blend_inputs(batch: int, length: int, width: int, logit_dtype: torch.dtype):
    """Logits spread over tanh's range into saturation, and fp32 hidden states and messages as strided views."""
    generator = torch.Generator(device="cuda").manual_seed(batch * length * width)
    forget, gain = (3.0 * torch.randn(batch, length, width, generator=generator, device="cuda") for _ in range(2))
    states, messages = _stacks(batch, length, width)
    return forget.to(logit_dtype), gain.to(logit_dtype), states, messages


def _blend_vjp(forget, gain, states, messages, mode: str | None):
    """Output and the gradients of both logits and both stacks; ``mode`` None runs the formula in fp64, ``"0"`` the
    eager blend the patched forward falls back to, ``"1"`` the kernel."""
    forget, gain, states, messages = (t.detach().clone().requires_grad_() for t in (forget, gain, states, messages))
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    if mode is None:
        out = (1 - torch.tanh(forget)) * hidden + torch.tanh(gain) * message
    elif mode == "0":
        out = (1 - torch.tanh(forget.float())) * hidden + torch.tanh(gain.float()) * message
    else:
        out = kernels.message_gate(forget, gain, hidden, message)
    out.backward(_cotangent(out.shape).to(out.dtype))
    return out.detach(), forget.grad, gain.grad, states.grad, messages.grad


def _blend_compare(forget, gain, states, messages):
    reference = _blend_vjp(*(t.double() for t in (forget, gain, states, messages)), None)
    stock = _blend_vjp(forget, gain, states, messages, "0")
    fused = _blend_vjp(forget, gain, states, messages, "1")
    return _worst(fused, reference), _worst(stock, reference)


def test_blend_matches_fp64_no_worse_than_eager(logit_dtype):
    for width in WIDTHS:
        for batch, length in ROWS:
            fused, stock = _blend_compare(*_blend_inputs(batch, length, width, logit_dtype))
            bound = max(FLOORS[logit_dtype], STOCK_ERROR_RATIO * stock)
            assert fused <= bound, f"B={batch} L={length} W={width} {logit_dtype}: {fused:.2e} > {bound:.2e}"


def test_blend_matches_fp64_per_element_at_large_logits():
    """fp32 logits spread to about |60| and states of row norm about 150: every element of the blend stays within
    ``STOCK_ELEMENT_RATIO`` of upstream's fp32 blend against the fp64 formula, taken against the sum of its terms'
    magnitudes with ``1 - tanh(forget)`` expanded, so neither that difference's cancellation nor the blend's inflates
    it."""
    generator = torch.Generator(device="cuda").manual_seed(9)
    forget, gain = (20.0 * torch.randn(2, 300, WIDTHS[0], generator=generator, device="cuda") for _ in range(2))
    states, messages = (3.0 * t for t in _stacks(2, 300, WIDTHS[0]))
    inputs = (forget, gain, states, messages)
    reference = _blend_vjp(*(t.double() for t in inputs), None)[0]
    f, g = (torch.tanh(t.double()).abs() for t in (forget, gain))
    hidden, message = (
        t.unbind(-2)[view].double().abs() for t, view in ((states, HIDDEN_VIEW), (messages, MESSAGE_VIEW))
    )
    scale = (1 + f) * hidden + g * message
    stock, fused = (worst_element_rel_err(_blend_vjp(*inputs, mode)[0], reference, scale) for mode in ("0", "1"))
    assert_no_worse_per_element(fused, stock, STOCK_ELEMENT_RATIO, "blend")


def test_blend_output_is_fp32_and_takes_mixed_logit_dtypes():
    forget, gain, states, messages = _blend_inputs(1, 37, WIDTHS[1], torch.bfloat16)
    gain = gain.float()
    stock = _blend_vjp(forget, gain, states, messages, "0")
    fused = _blend_vjp(forget, gain, states, messages, "1")
    assert fused[0].dtype == torch.float32 and fused[0].shape == stock[0].shape
    assert [g.dtype for g in fused[1:]] == [torch.bfloat16, torch.float32, torch.float32, torch.float32]
    error = _worst(fused, stock)
    assert error <= FLOORS[torch.bfloat16], f"mixed logit dtypes: {error:.2e} from the eager blend"


# The patched gate.


def _gate(width: int, gate_dtype: torch.dtype, down_dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """A message gate as a run casts it, its gate projections at ``gate_dtype`` and its down projection at
    ``down_dtype``, their logits spread over tanh's range."""
    torch.manual_seed(width)
    config = SimpleNamespace(hidden_size=width, loop_gate_rank=GATE_RANK, rms_norm_eps=EPS)
    gate = inkling2_loop_modeling.Inkling2LoopMessageGate(config).cuda().to(torch.bfloat16)
    with torch.no_grad():
        for projection in (gate.forget_gate_proj, gate.message_gate_proj):
            projection.weight.normal_(std=0.5)
    gate.forget_gate_proj.to(gate_dtype)
    gate.message_gate_proj.to(gate_dtype)
    gate.down_proj.to(down_dtype)
    return gate


def _reference_forward(gate, hidden, message):
    """Upstream's gate in fp64 throughout: its norms, projections and blend."""

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + gate.norm.eps)

    gate_hidden_states = gate.down_proj(torch.cat([norm(hidden), norm(message)], dim=-1))
    forget = torch.tanh(gate.forget_gate_proj(gate_hidden_states))
    gain = torch.tanh(gate.message_gate_proj(gate_hidden_states))
    return (1 - forget) * hidden + gain * message


def _gate_vjp(gate, states, messages, mode: str | None):
    """Output and the gradients of both stacks and every gate weight; ``mode`` None runs the fp64 reference."""
    gate.zero_grad()
    states, messages = states.detach().clone().requires_grad_(), messages.detach().clone().requires_grad_()
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    if mode is None:
        out = _reference_forward(gate, hidden, message)
    else:
        with knob(mode):
            out = gate(hidden, message)
    out.backward(_cotangent(out.shape).to(out.dtype))
    return (out.detach(), states.grad, messages.grad, *(p.grad for p in gate.parameters()))


def _gate_compare(gate, states, messages):
    reference = _gate_vjp(copy.deepcopy(gate).double(), states.double(), messages.double(), None)
    stock = _gate_vjp(gate, states, messages, "0")
    fused = _gate_vjp(gate, states, messages, "1")
    return _worst(fused, reference), _worst(stock, reference), reference


def test_gate_matches_fp64_no_worse_than_eager(gate_dtype):
    for width in WIDTHS:
        for down_dtype in FLOORS:
            gate = _gate(width, gate_dtype, down_dtype)
            for batch, length in ROWS:
                fused, stock, _ = _gate_compare(gate, *_stacks(batch, length, width))
                bound = max(FLOORS[gate_dtype], FLOORS[down_dtype], STOCK_ERROR_RATIO * stock)
                assert fused <= bound, (
                    f"B={batch} L={length} W={width} gates {gate_dtype} down {down_dtype}: {fused:.2e} > {bound:.2e}"
                )


def test_the_kernels_run_and_unserved_inputs_run_eager():
    gate = _gate(WIDTHS[1], torch.bfloat16)
    states, messages = _stacks(1, 37, WIDTHS[1])
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    with (
        mock.patch.object(kernels._MessageGate, "apply", wraps=kernels._MessageGate.apply) as blend,
        mock.patch.object(kernels._MessageGateNorm, "apply", wraps=kernels._MessageGateNorm.apply) as norm,
    ):
        _gate_vjp(gate, states, messages, "1")
        assert (norm.call_count, blend.call_count) == (1, 1), "the patched gate did not run both kernels"
        _gate_vjp(_gate(WIDTHS[1], torch.bfloat16, torch.float32), states, messages, "1")
        assert norm.call_count == 2, "an fp32 down projection did not run the norm kernel"
        _gate_vjp(gate, states, messages, "0")
        assert (norm.call_count, blend.call_count) == (2, 2), "the knob off still ran a kernel"
        with knob("1"):
            copy.deepcopy(gate).cpu()(hidden.cpu(), message.cpu())
            assert (norm.call_count, blend.call_count) == (2, 2), "a CPU input ran a kernel"
            copy.deepcopy(gate).double()(hidden, message)
            assert (norm.call_count, blend.call_count) == (2, 2), "an fp64 gate ran a kernel"


def test_negative_controls_fail_the_comparison():
    gate = _gate(2304, torch.bfloat16)
    states, messages = _stacks(2, 300, 2304)
    fused, stock, reference = _gate_compare(gate, states, messages)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    original_apply = kernels._MessageGate.apply

    def swapped_gates(forget_logits, gain_logits, hidden_states, message):
        return original_apply(gain_logits, forget_logits, hidden_states, message)

    with mock.patch.object(kernels._MessageGate, "apply", swapped_gates):
        wrong = _worst(_gate_vjp(gate, states, messages, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"swapped forget and gain scored {wrong:.2e} against {bound:.2e}"

    original_backward = kernels._MessageGate.backward

    def lost_gain_gradient(ctx, grad_out):
        dforget, dgain, *rest = original_backward(ctx, grad_out)
        return (dforget, torch.zeros_like(dgain), *rest)

    with mock.patch.object(kernels._MessageGate, "backward", lost_gain_gradient):
        broken = _worst(_gate_vjp(gate, states, messages, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost gain gradient scored {broken:.2e} against {bound:.2e}"

    original_norm_apply = kernels._MessageGateNorm.apply

    def swapped_halves(hidden_states, message, eps, dtype):
        return original_norm_apply(message, hidden_states, eps, dtype)

    with mock.patch.object(kernels._MessageGateNorm, "apply", swapped_halves):
        wrong = _worst(_gate_vjp(gate, states, messages, "1"), reference)
    assert wrong > CONTROL_MARGIN * bound, f"swapped norm halves scored {wrong:.2e} against {bound:.2e}"

    original_norm_backward = kernels._MessageGateNorm.backward

    def lost_message_norm_gradient(ctx, grad_out):
        dhidden, dmessage, *rest = original_norm_backward(ctx, grad_out)
        return (dhidden, torch.zeros_like(dmessage), *rest)

    with mock.patch.object(kernels._MessageGateNorm, "backward", lost_message_norm_gradient):
        broken = _worst(_gate_vjp(gate, states, messages, "1"), reference)
    assert broken > CONTROL_MARGIN * bound, f"a lost message norm gradient scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    for down_dtype in FLOORS:
        gate = _gate(WIDTHS[1], torch.bfloat16, down_dtype)
        states, messages = _stacks(2, 300, WIDTHS[1])
        first, second = _gate_vjp(gate, states, messages, "1"), _gate_vjp(gate, states, messages, "1")
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True)), f"down {down_dtype}"


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_shape():
    # A bf16 model with fp32 parameters beside, as fp32-pinned gates or fp32 LoRA adapters leave it.
    model = torch.nn.ModuleList([_gate(width, torch.bfloat16) for width in WIDTHS] + [torch.nn.Linear(4, 4)]).cuda()
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for width in WIDTHS:
        for gate_dtype in FLOORS:
            for down_dtype in FLOORS:
                gate = _gate(width, gate_dtype, down_dtype)
                for batch, length in (*ROWS, (1, 4096)):
                    _gate_vjp(gate, *_stacks(batch, length, width), "1")
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _gate_vjp(_gate(WIDTHS[1], torch.bfloat16), *_stacks(1, 37, WIDTHS[1]), "1")
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="message_gate_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    torch.backends.cuda.matmul.allow_tf32 = False
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"norm_fp64[{dtype}]", lambda: test_norm_matches_fp64_no_worse_than_eager(dtype))
        record_check(checks, f"blend_fp64[{dtype}]", lambda: test_blend_matches_fp64_no_worse_than_eager(dtype))
        record_check(checks, f"gate_fp64[{dtype}]", lambda: test_gate_matches_fp64_no_worse_than_eager(dtype))
    record_check(checks, "norm_per_element", test_norm_matches_fp64_per_element_at_large_rows)
    record_check(checks, "blend_per_element", test_blend_matches_fp64_per_element_at_large_logits)
    record_check(checks, "mixed_logit_dtypes", test_blend_output_is_fp32_and_takes_mixed_logit_dtypes)
    record_check(checks, "dispatch", test_the_kernels_run_and_unserved_inputs_run_eager)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
