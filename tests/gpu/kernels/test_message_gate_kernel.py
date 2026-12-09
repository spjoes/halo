#!/usr/bin/env python
"""Inkling-2-Mini's message-gate kernels against fp64 and the eager forms they replace, forward and backward: the norm
front, the blend alone and the whole patched ``Inkling2LoopMessageGate``, inputs and projections in bf16 and fp32, on
strided views of the looped layer's stacks, rows down to one and off the tile edge; per element at fp32 rows of norm
about 150 and logits to about |60|, the norm front and the blend no further from fp64 than upstream's fp32 ops; the
blend's aligned and masked row tiles each bit for bit the flat-index kernel they replaced, kept here as the reference;
then dispatch, negative controls, repeatability and the compile count after the load-time warm-up."""

import copy
import functools
from types import SimpleNamespace
from unittest import mock

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels import message_gate as kernels
from halo.kernels.row_rescale import unweighted_rms_norm
from halo.kernels.row_tiles import ROW_TILE_CHUNK
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.inkling2.kernel_parity import (
    CONTROL_MARGIN,
    FLOORS,
    STOCK_ELEMENT_RATIO,
    assert_first_call_compiles,
    assert_kernel_dispatch,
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
from tests.inkling2.per_element_error import assert_no_worse_per_element, worst_element_rel_err

KNOB = "HALO_INKLING2_MESSAGE_GATE_KERNEL"
# Upstream's norm runs on the row-rescale kernel unless this is off.
ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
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
knob = inkling2_knob((KNOB,))
row_knob = inkling2_knob((ROW_KNOB,))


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
    out.backward(seeded_cotangent(out.shape, dtype).to(out.dtype))
    return out.detach(), states.grad, messages.grad


def test_norm_matches_fp64_no_worse_than_eager(dtype):
    for width in NORM_WIDTHS:
        for batch, length in ROWS:
            states, messages = _stacks(batch, length, width)
            reference = _norm_vjp(states.double(), messages.double(), dtype, None)

            def run(mode: str):
                result = _norm_vjp(states, messages, dtype, mode)
                if mode == "1":
                    assert result[0].dtype == dtype and result[0].shape == reference[0].shape
                return result

            assert_matches_fp64(run, reference, FLOORS[dtype], f"B={batch} L={length} W={width} {dtype}")


def test_norm_matches_fp64_per_element_at_large_rows():
    """fp32 rows of norm about 150 normed into fp32: every element of the front's output (a row times one factor, so no
    cancellation) stays within ``STOCK_ELEMENT_RATIO`` of upstream's ``UnweightedRMSNorm`` in fp32, off the row-rescale
    kernel, against the fp64 formula."""
    states, messages = (3.0 * t for t in _stacks(2, 300, WIDTHS[0]))
    reference = _norm_vjp(states.double(), messages.double(), torch.float32, None)[0]
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    upstream = inkling2_loop_modeling.Inkling2LoopUnweightedRMSNorm(EPS)
    with torch.no_grad():
        with row_knob("0"):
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
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return out.detach(), forget.grad, gain.grad, states.grad, messages.grad


def test_blend_matches_fp64_no_worse_than_eager(logit_dtype):
    for width in WIDTHS:
        for batch, length in ROWS:
            inputs = _blend_inputs(batch, length, width, logit_dtype)
            reference = _blend_vjp(*(t.double() for t in inputs), None)
            run = functools.partial(_blend_vjp, *inputs)
            assert_matches_fp64(run, reference, FLOORS[logit_dtype], f"B={batch} L={length} W={width} {logit_dtype}")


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


# The blend's flat-index kernels as they stood before the row tiles, verbatim but for the launch wrapper: each tiled path
# is held bit for bit to them.
_FLAT_RUNTIME_INTS = ["numel", "width", "forget_stride", "gain_stride", "hidden_stride", "message_stride"]


@triton.jit
def _flat_load_inputs(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
    message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < numel
    row, col = index // width, index % width
    forget = tl.load(forget_ptr + row * forget_stride + col, mask=valid, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + row * gain_stride + col, mask=valid, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + row * hidden_stride + col, mask=valid, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * message_stride + col, mask=valid, other=0.0).to(tl.float32)
    return index, valid, tanh(forget), tanh(gain), hidden, message


@triton.jit(do_not_specialize=_FLAT_RUNTIME_INTS)
def _flat_fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
    message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    index, valid, forget, gain, hidden, message = _flat_load_inputs(
        forget_ptr, gain_ptr, hidden_ptr, message_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
        message_stride, BLOCK,
    )  # fmt: skip
    out = (1.0 - forget) * hidden + gain * message
    tl.store(out_ptr + index, out.to(out_ptr.dtype.element_ty), mask=valid)


@triton.jit(do_not_specialize=_FLAT_RUNTIME_INTS)
def _flat_bwd_kernel(
    grad_ptr, forget_ptr, gain_ptr, hidden_ptr, message_ptr, dforget_ptr, dgain_ptr, dhidden_ptr, dmessage_ptr, numel,
    width, forget_stride, gain_stride, hidden_stride, message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    index, valid, forget, gain, hidden, message = _flat_load_inputs(
        forget_ptr, gain_ptr, hidden_ptr, message_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
        message_stride, BLOCK,
    )  # fmt: skip
    grad = tl.load(grad_ptr + index, mask=valid, other=0.0).to(tl.float32)
    tl.store(dhidden_ptr + index, (grad * (1.0 - forget)).to(dhidden_ptr.dtype.element_ty), mask=valid)
    tl.store(dmessage_ptr + index, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask=valid)
    dforget = -(grad * hidden) * (1.0 - forget * forget)
    tl.store(dforget_ptr + index, dforget.to(dforget_ptr.dtype.element_ty), mask=valid)
    dgain = (grad * message) * (1.0 - gain * gain)
    tl.store(dgain_ptr + index, dgain.to(dgain_ptr.dtype.element_ty), mask=valid)


def _flat_blend(forget, gain, states, messages):
    """The flat-index blend on contiguous copies of the four inputs the fused layout hands over, under the suite's
    cotangent: output and the four inputs' gradients, as rows."""
    width = forget.shape[-1]
    views = (forget, gain, states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW])
    rows = [t.reshape(-1, width).contiguous() for t in views]
    numel, block = rows[0].numel(), 1024
    grid = (triton.cdiv(numel, block),)
    out = torch.empty(rows[0].shape, device="cuda", dtype=torch.float32)
    _flat_fwd_kernel[grid](*rows, out, numel, width, width, width, width, width, BLOCK=block)
    grad = seeded_cotangent(forget.shape, torch.float32).reshape(-1, width)
    grads = [torch.empty_like(t) for t in rows]
    _flat_bwd_kernel[grid](grad, *rows, *grads, numel, width, width, width, width, width, BLOCK=block)
    return (out.view(forget.shape), *grads)


def _blend_view_grads(forget, gain, states, messages):
    """``_blend_vjp`` with the kernel on: output and the gradients of the four inputs the blend reads, as rows."""
    out, dforget, dgain, dstates, dmessages = _blend_vjp(forget, gain, states, messages, "1")
    views = (dforget, dgain, dstates.unbind(-2)[HIDDEN_VIEW], dmessages.unbind(-2)[MESSAGE_VIEW])
    return (out, *(grad.reshape(-1, out.shape[-1]) for grad in views))


def _blend_at_layout(forget, gain, states, messages, stride: int, offset: int = 0):
    """``_blend_view_grads`` on the same values with each of the four inputs in rows ``stride`` elements apart, the
    first row ``offset`` elements into its allocation (one puts every pointer off a 16-byte boundary)."""
    width = forget.shape[-1]
    rows = forget.numel() // width
    leaves = []
    for t in (forget, gain, states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]):
        flat = torch.zeros(offset + rows * stride, dtype=t.dtype, device=t.device)
        flat[offset:].view(rows, stride)[:, :width] = t.reshape(-1, width)
        leaves.append(flat.requires_grad_())
    views = [leaf[offset:].view(rows, stride)[:, :width] for leaf in leaves]
    with knob("1"):
        out = kernels.message_gate(*(view.unflatten(0, forget.shape[:-1]) for view in views))
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return (out.detach(), *(leaf.grad[offset:].view(rows, stride)[:, :width] for leaf in leaves))


def test_blend_tiles_match_the_flat_kernel_bitwise(logit_dtype):
    """At Inkling-2-Mini's width the logits and the stacks' views take the aligned tile; the same values in rows whose
    stride is off a multiple of 8 take the masked one. The aligned tile's hints are about offsets alone, so the same
    rows one element into their allocations, every pointer off 16 bytes, take it too, on a binary compiled for those
    pointers. Each matches the flat-index kernel bit for bit, at the odd width and row counts off the tile's 8 too. A
    single row's stride is any value its view reports, so only rows of more than one fix which tile they take."""
    for width in WIDTHS:
        for batch, length in ROWS:
            inputs = _blend_inputs(batch, length, width, logit_dtype)
            reference = _flat_blend(*inputs)
            fused, fused_tiles = row_tiles_taken(kernels, lambda: _blend_view_grads(*inputs))
            masked, masked_tiles = row_tiles_taken(kernels, lambda: _blend_at_layout(*inputs, width + 1))
            shifted, shifted_tiles = row_tiles_taken(kernels, lambda: _blend_at_layout(*inputs, width, 1))
            label = f"B={batch} L={length} W={width} {logit_dtype}"
            aligned = width % ROW_TILE_CHUNK == 0
            tiles = (fused_tiles, masked_tiles, shifted_tiles)
            assert batch * length == 1 or tiles == ([aligned] * 2, [False] * 2, [aligned] * 2), (label, tiles)
            for name, result in (("fused", fused), ("masked", masked), ("off 16 bytes", shifted)):
                assert_runs_repeat_bitwise(result, reference, f"{label} {name}")


def test_a_shifted_column_chunk_fails_the_bitwise_check():
    """Negative control: the message read one column chunk off, as a misplaced tile would read it, is not bit-equal."""
    forget, gain, states, messages = _blend_inputs(2, 300, WIDTHS[0], torch.bfloat16)
    reference = _flat_blend(forget, gain, states, messages)
    broken = _blend_view_grads(forget, gain, states, messages.roll(ROW_TILE_CHUNK, dims=-1))
    assert not all(map(torch.equal, reference, broken)), "a shifted column chunk passed the bitwise check"


def test_the_warm_up_takes_the_aligned_tile_at_mini_width():
    """The load-time warm-up, at the gate width the model reports, launches the blend on the aligned tile."""
    warm = functools.partial(kernels.warm_message_gate_kernels, torch.device("cuda"), tuple(FLOORS), (WIDTHS[0],))
    _, tiles = row_tiles_taken(kernels, warm)
    assert tiles and all(tiles), tiles


def test_blend_output_is_fp32_and_takes_mixed_logit_dtypes():
    forget, gain, states, messages = _blend_inputs(1, 37, WIDTHS[1], torch.bfloat16)
    gain = gain.float()
    stock = _blend_vjp(forget, gain, states, messages, "0")
    fused = _blend_vjp(forget, gain, states, messages, "1")
    assert fused[0].dtype == torch.float32 and fused[0].shape == stock[0].shape
    assert [g.dtype for g in fused[1:]] == [torch.bfloat16, torch.float32, torch.float32, torch.float32]
    error = worst_rel_err(fused, stock)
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
    out.backward(seeded_cotangent(out.shape, out.dtype))
    return (out.detach(), states.grad, messages.grad, *(p.grad for p in gate.parameters()))


def test_gate_matches_fp64_no_worse_than_eager(gate_dtype):
    for width in WIDTHS:
        for down_dtype in FLOORS:
            gate = _gate(width, gate_dtype, down_dtype)
            for batch, length in ROWS:
                states, messages = _stacks(batch, length, width)
                reference = _gate_vjp(copy.deepcopy(gate).double(), states.double(), messages.double(), None)
                run = functools.partial(_gate_vjp, gate, states, messages)
                label = f"B={batch} L={length} W={width} gates {gate_dtype} down {down_dtype}"
                assert_matches_fp64(run, reference, max(FLOORS[gate_dtype], FLOORS[down_dtype]), label)


def test_the_kernels_run_and_unserved_inputs_run_eager():
    gate = _gate(WIDTHS[1], torch.bfloat16)
    states, messages = _stacks(1, 37, WIDTHS[1])
    hidden, message = states.unbind(-2)[HIDDEN_VIEW], messages.unbind(-2)[MESSAGE_VIEW]
    cpu, fp64 = copy.deepcopy(gate).cpu(), copy.deepcopy(gate).double()
    unserved = {"a CPU input": lambda: cpu(hidden.cpu(), message.cpu()), "an fp64 gate": lambda: fp64(hidden, message)}
    for function in (kernels._MessageGate, kernels._MessageGateNorm):
        assert_kernel_dispatch(function, functools.partial(_gate_vjp, gate, states, messages), knob, unserved)
    norm = kernels._MessageGateNorm
    with mock.patch.object(norm, "apply", wraps=norm.apply) as apply:
        _gate_vjp(_gate(WIDTHS[1], torch.bfloat16, torch.float32), states, messages, "1")
    assert apply.call_count == 1, "an fp32 down projection did not run the norm kernel"


def test_negative_controls_fail_the_comparison():
    gate = _gate(2304, torch.bfloat16)
    states, messages = _stacks(2, 300, 2304)
    reference = _gate_vjp(copy.deepcopy(gate).double(), states.double(), messages.double(), None)
    run = functools.partial(_gate_vjp, gate, states, messages)
    bound = assert_matches_fp64(run, reference, FLOORS[torch.bfloat16], "control")
    blend, norm = kernels._MessageGate, kernels._MessageGateNorm
    blend_apply, norm_apply = blend.apply, norm.apply

    def swapped_gates(forget_logits, gain_logits, hidden_states, message):
        return blend_apply(gain_logits, forget_logits, hidden_states, message)

    def swapped_halves(hidden_states, message, eps, dtype):
        return norm_apply(message, hidden_states, eps, dtype)

    controls = (
        ("swapped forget and gain", blend, "apply", swapped_gates),
        ("a lost gain gradient", blend, "backward", backward_without_second_gradient(blend)),
        ("swapped norm halves", norm, "apply", swapped_halves),
        ("a lost message norm gradient", norm, "backward", backward_without_second_gradient(norm)),
    )
    for label, function, attribute, broken in controls:
        with mock.patch.object(function, attribute, broken):
            score = worst_rel_err(run("1"), reference)
        assert score > CONTROL_MARGIN * bound, f"{label} scored {score:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    for down_dtype in FLOORS:
        gate = _gate(WIDTHS[1], torch.bfloat16, down_dtype)
        states, messages = _stacks(2, 300, WIDTHS[1])
        first, second = _gate_vjp(gate, states, messages, "1"), _gate_vjp(gate, states, messages, "1")
        assert_runs_repeat_bitwise(first, second, f"down {down_dtype}")


def test_no_compile_after_the_warm_up_for_any_shape():
    # A bf16 model with fp32 parameters beside, as fp32-pinned gates or fp32 LoRA adapters leave it.
    model = torch.nn.ModuleList([_gate(width, torch.bfloat16) for width in WIDTHS] + [torch.nn.Linear(4, 4)]).cuda()
    warm = warmed_kernel_count(_KERNEL_FUNCTIONS, model, knob)
    for width in WIDTHS:
        for gate_dtype in FLOORS:
            for down_dtype in FLOORS:
                gate = _gate(width, gate_dtype, down_dtype)
                for batch, length in (*ROWS, (1, 4096)):
                    _gate_vjp(gate, *_stacks(batch, length, width), "1")
    compiled = compiled_kernel_count(_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    gate = _gate(WIDTHS[1], torch.bfloat16)
    assert_first_call_compiles(_KERNEL_FUNCTIONS, lambda: _gate_vjp(gate, *_stacks(1, 37, WIDTHS[1]), "1"))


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
    for dtype in FLOORS:
        record_check(
            checks, f"blend_tiles_flat[{dtype}]", lambda: test_blend_tiles_match_the_flat_kernel_bitwise(dtype)
        )
    record_check(checks, "shifted_chunk_control", test_a_shifted_column_chunk_fails_the_bitwise_check)
    record_check(checks, "warm_up_aligned_tile", test_the_warm_up_takes_the_aligned_tile_at_mini_width)
    record_check(checks, "dispatch", test_the_kernels_run_and_unserved_inputs_run_eager)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_shape)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
