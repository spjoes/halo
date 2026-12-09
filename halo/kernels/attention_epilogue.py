"""Triton kernels for Inkling 2's attention epilogue, each an autograd function: the sink rescale of the attention output
``out * sigmoid(lse - sink)``, stored transposed to ``[batch, q_len, heads, head_dim]``, and the output gate
``attn * sigmoid(gate)`` before the output projection. In fp32 with upstream's roundings to the inputs' dtypes; the
backwards recompute from the saved inputs and use no atomic, so a run is repeatable. Shapes and strides are runtime
values: one compile per dtype pair, and for the gate per pointer alignment and whether its size is whole blocks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.correctly_rounded import sigmoid_rn
from halo.kernels.function_forward import run_function
from halo.kernels.triton_launch import KERNEL_DTYPES, CachedLaunchKernel, launching_on

# The sink rescale's tile: heads by head-dim columns per step, powers of two as ``tl.arange`` takes; a program loops
# over a position's heads and, past 128, its head dim.
_HEADS = 8
_HEAD_BLOCK = 128
# Elements per program of the output gate; a gate of whole blocks takes the unmasked variant, which vectorizes.
_BLOCK = 1024
_SINK_RESCALE_INTS = [
    "length", "heads", "head_dim", "out_b", "out_h", "out_q", "lse_b", "lse_h", "lse_q", "sink_b", "sink_h", "sink_q",
]  # fmt: skip


@triton.jit
def _sink_share(lse_ptr, sinks_ptr, b, h, q, mask, lse_b, lse_h, lse_q, sink_b, sink_h, sink_q):
    """``sigmoid(lse - sink)`` per head, 0 where ``lse`` is -inf (a query with no key in reach)."""
    lse = tl.load(lse_ptr + b * lse_b + h * lse_h + q * lse_q, mask=mask, other=0.0).to(tl.float32)
    sink = tl.load(sinks_ptr + b * sink_b + h * sink_h + q * sink_q, mask=mask, other=0.0).to(tl.float32)
    return sigmoid_rn(lse - sink)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_SINK_RESCALE_INTS)
def _sink_rescale_fwd_kernel(
    out_ptr, lse_ptr, sinks_ptr, y_ptr, length, heads, head_dim, out_b, out_h, out_q, lse_b, lse_h, lse_q, sink_b,
    sink_h, sink_q, HEADS: tl.constexpr, HEAD_BLOCK: tl.constexpr,
):  # fmt: skip
    # One program per position: y[b, q, h, :] = out[b, h, q, :] * share[b, h, q], rounded to y's dtype.
    pos = tl.program_id(0).to(tl.int64)
    b, q = pos // length, pos % length
    for head_start in range(0, heads, HEADS):
        h = head_start + tl.arange(0, HEADS).to(tl.int64)
        in_head = h < heads
        share = _sink_share(lse_ptr, sinks_ptr, b, h, q, in_head, lse_b, lse_h, lse_q, sink_b, sink_h, sink_q)
        for dim_start in range(0, head_dim, HEAD_BLOCK):
            d = dim_start + tl.arange(0, HEAD_BLOCK)
            mask = in_head[:, None] & (d < head_dim)[None, :]
            out = tl.load(out_ptr + b * out_b + q * out_q + h[:, None] * out_h + d[None, :], mask=mask, other=0.0)
            y = out.to(tl.float32) * share[:, None]
            y_at = (pos * heads + h[:, None]) * head_dim + d[None, :]
            tl.store(y_ptr + y_at, y.to(y_ptr.dtype.element_ty), mask=mask)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_SINK_RESCALE_INTS)
def _sink_rescale_bwd_kernel(
    grad_ptr, out_ptr, lse_ptr, sinks_ptr, dout_ptr, dlse_ptr, dsinks_ptr, length, heads, head_dim, out_b, out_h,
    out_q, lse_b, lse_h, lse_q, sink_b, sink_h, sink_q, HEADS: tl.constexpr, HEAD_BLOCK: tl.constexpr,
):  # fmt: skip
    # With s = sigmoid(lse - sink) and y = out * s, for g = dL/dy:
    #   dout = g * s,   dlse = (sum_d g * out) * (1 - s) * s,   dsink = -dlse
    # ``dout`` and ``dlse`` share ``out``'s and ``lse``'s strides; ``dsinks`` is contiguous ``[batch, q_len, heads]``.
    pos = tl.program_id(0).to(tl.int64)
    b, q = pos // length, pos % length
    for head_start in range(0, heads, HEADS):
        h = head_start + tl.arange(0, HEADS).to(tl.int64)
        in_head = h < heads
        share = _sink_share(lse_ptr, sinks_ptr, b, h, q, in_head, lse_b, lse_h, lse_q, sink_b, sink_h, sink_q)
        dots = tl.zeros((HEADS, HEAD_BLOCK), dtype=tl.float32)
        for dim_start in range(0, head_dim, HEAD_BLOCK):
            d = dim_start + tl.arange(0, HEAD_BLOCK)
            mask = in_head[:, None] & (d < head_dim)[None, :]
            out_at = b * out_b + q * out_q + h[:, None] * out_h + d[None, :]
            grad_at = (pos * heads + h[:, None]) * head_dim + d[None, :]
            grad = tl.load(grad_ptr + grad_at, mask=mask, other=0.0).to(tl.float32)
            out = tl.load(out_ptr + out_at, mask=mask, other=0.0).to(tl.float32)
            dots += grad * out
            tl.store(dout_ptr + out_at, (grad * share[:, None]).to(dout_ptr.dtype.element_ty), mask=mask)
        # sigmoid's backward as torch writes it: grad * (1 - s) * s.
        dlogit = tl.sum(dots, axis=1) * (1.0 - share) * share
        tl.store(dlse_ptr + b * lse_b + h * lse_h + q * lse_q, dlogit.to(dlse_ptr.dtype.element_ty), mask=in_head)
        tl.store(dsinks_ptr + pos * heads + h, (-dlogit).to(dsinks_ptr.dtype.element_ty), mask=in_head)


def _is_dense(x: torch.Tensor) -> bool:
    """Whether ``x`` covers its storage span with no gap or overlap in some dimension order, the layout for which
    ``empty_like`` keeps its strides."""
    span = 1
    for size, stride in sorted(zip(x.shape, x.stride(), strict=True), key=lambda pair: pair[1]):
        if size != 1 and stride != span:
            return False
        span *= size
    return True


def _strides3(x: torch.Tensor) -> tuple[int, int, int]:
    return x.stride(0), x.stride(1), x.stride(2)


class _SinkRescale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, out, lse, sinks, length):
        batch, heads, padded, head_dim = out.shape
        if lse.shape != (batch, heads, padded) or sinks.shape != (batch, heads, length, 1) or length > padded:
            raise ValueError(
                f"sink_rescale: out {tuple(out.shape)}, lse {tuple(lse.shape)} and sinks {tuple(sinks.shape)} at "
                f"length {length} are not [B, H, P, D], [B, H, P] and [B, H, length, 1] with length <= P"
            )
        if sinks.dtype not in KERNEL_DTYPES or lse.dtype not in KERNEL_DTYPES:
            raise ValueError(f"sink_rescale: no kernel for sinks of {sinks.dtype} and lse of {lse.dtype}")
        device = out.device
        if lse.device != device or sinks.device != device:
            raise ValueError(
                f"sink_rescale launches on the attention output's device {device} and reads lse and sinks there, got "
                f"{lse.device} and {sinks.device}; move them with .to(out.device)"
            )
        # The backward writes dout and dlse at these strides, which only a dense layout gives empty_like.
        if out.stride(-1) != 1 or not _is_dense(out):
            out = out.contiguous()
        if not _is_dense(lse):
            lse = lse.contiguous()
        y = torch.empty(batch, length, heads, head_dim, device=out.device, dtype=out.dtype)
        if y.numel():
            with launching_on(device):
                _sink_rescale_fwd_kernel[(batch * length,)](
                    out, lse, sinks, y, length, heads, head_dim, *_strides3(out), *_strides3(lse), *_strides3(sinks),
                    HEADS=_HEADS, HEAD_BLOCK=_HEAD_BLOCK,
                )  # fmt: skip
        ctx.save_for_backward(out, lse, sinks)
        ctx.length = length
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        out, lse, sinks = ctx.saved_tensors
        length = ctx.length
        batch, heads, padded, head_dim = out.shape
        grad_y = grad_y.contiguous()
        # Positions past ``length`` pad the row for the attention kernel and take no gradient.
        allocate = torch.empty_like if padded == length else torch.zeros_like
        dout, dlse = allocate(out), allocate(lse)
        if dout.stride() != out.stride() or dlse.stride() != lse.stride():
            raise RuntimeError(
                f"sink_rescale: gradients laid out {dout.stride()} and {dlse.stride()} against out's {out.stride()} "
                f"and lse's {lse.stride()}; the backward writes both at the inputs' strides"
            )
        dsinks = torch.empty(batch, length, heads, device=sinks.device, dtype=sinks.dtype)
        if grad_y.numel():
            with launching_on(out.device):
                _sink_rescale_bwd_kernel[(batch * length,)](
                    grad_y, out, lse, sinks, dout, dlse, dsinks, length, heads, head_dim, *_strides3(out),
                    *_strides3(lse), *_strides3(sinks), HEADS=_HEADS, HEAD_BLOCK=_HEAD_BLOCK,
                )  # fmt: skip
        return dout, dlse, dsinks.transpose(1, 2).unsqueeze(-1), None


@CachedLaunchKernel
@triton.jit(do_not_specialize=["numel"])
def _output_gate_fwd_kernel(attn_ptr, gate_ptr, y_ptr, numel, BLOCK: tl.constexpr, ALIGNED: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if ALIGNED:
        valid, other = None, None
    else:
        valid, other = index < numel, 0.0
    attn = tl.load(attn_ptr + index, mask=valid, other=other).to(tl.float32)
    gate = sigmoid_rn(tl.load(gate_ptr + index, mask=valid, other=other).to(tl.float32))
    tl.store(y_ptr + index, (attn * gate).to(y_ptr.dtype.element_ty), mask=valid)


@CachedLaunchKernel
@triton.jit(do_not_specialize=["numel"])
def _output_gate_bwd_kernel(
    grad_ptr, attn_ptr, gate_ptr, dattn_ptr, dgate_ptr, numel, BLOCK: tl.constexpr, ALIGNED: tl.constexpr
):  # fmt: skip
    # With s = sigmoid(z) and y = a * s, for g = dL/dy:   da = g * s,   dz = (g * a) * (1 - s) * s
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if ALIGNED:
        valid, other = None, None
    else:
        valid, other = index < numel, 0.0
    grad = tl.load(grad_ptr + index, mask=valid, other=other).to(tl.float32)
    attn = tl.load(attn_ptr + index, mask=valid, other=other).to(tl.float32)
    gate = sigmoid_rn(tl.load(gate_ptr + index, mask=valid, other=other).to(tl.float32))
    tl.store(dattn_ptr + index, (grad * gate).to(dattn_ptr.dtype.element_ty), mask=valid)
    tl.store(dgate_ptr + index, (grad * attn * (1.0 - gate) * gate).to(dgate_ptr.dtype.element_ty), mask=valid)


class _OutputGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate_logits):
        if attn.shape != gate_logits.shape or gate_logits.dtype not in KERNEL_DTYPES:
            raise ValueError(
                f"output_gate: attention output {tuple(attn.shape)} and gate logits {tuple(gate_logits.shape)} "
                f"{gate_logits.dtype} must share a shape, the logits in bf16, fp16 or fp32"
            )
        attn, gate_logits = attn.contiguous(), gate_logits.contiguous()
        y = torch.empty_like(attn)
        numel = attn.numel()
        if numel:
            _output_gate_fwd_kernel[(triton.cdiv(numel, _BLOCK),)](
                attn, gate_logits, y, numel, BLOCK=_BLOCK, ALIGNED=numel % _BLOCK == 0
            )
        ctx.save_for_backward(attn, gate_logits)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        attn, gate_logits = ctx.saved_tensors
        grad_y = grad_y.contiguous()
        dattn, dgate = torch.empty_like(attn), torch.empty_like(gate_logits)
        numel = attn.numel()
        if numel:
            _output_gate_bwd_kernel[(triton.cdiv(numel, _BLOCK),)](
                grad_y, attn, gate_logits, dattn, dgate, numel, BLOCK=_BLOCK, ALIGNED=numel % _BLOCK == 0
            )
        return dattn, dgate


def sink_rescale(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> torch.Tensor:
    """``(out * sigmoid(lse - sink))`` in fp32 over the first ``length`` positions, stored in ``out``'s dtype as a
    contiguous ``[batch, length, heads, head_dim]``: ``out`` is ``[B, H, P, D]``, ``lse`` ``[B, H, P]`` and ``sinks``
    ``[B, H, length, 1]``, any strides, for ``P >= length``. Positions past ``length`` take a zero gradient."""
    return run_function(_SinkRescale, out, lse, sinks, length)


def output_gate(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate_logits)`` in fp32, stored in ``attn``'s dtype; both share a shape."""
    return run_function(_OutputGate, attn, gate_logits)


def warm_attention_epilogue_kernels(device: torch.device, dtypes: tuple[torch.dtype, ...]) -> None:
    """Compile the forward and backward of both kernels for each pair of ``dtypes`` they take: attention output and
    sinks, and attention output and gate logits, the gate both masked and on whole blocks; the sink rescale's lse is
    fp32, as FlexAttention returns it. Rank-local, no collective."""
    dtypes = tuple(dtype for dtype in dtypes if dtype in KERNEL_DTYPES)
    lse = torch.zeros(1, 2, 3, device=device, requires_grad=True)
    for dtype in dtypes:
        out = torch.zeros(1, 2, 3, 16, dtype=dtype, device=device, requires_grad=True)
        attns = [torch.zeros(1, 3, width, dtype=dtype, device=device, requires_grad=True) for width in (32, _BLOCK)]
        for other in dtypes:
            sinks = torch.zeros(1, 2, 3, 1, dtype=other, device=device, requires_grad=True)
            logits = [torch.zeros(attn.shape, dtype=other, device=device, requires_grad=True) for attn in attns]
            rescaled = sink_rescale(out, lse, sinks, 3).float().sum()
            gated = sum(output_gate(attn, gate).float().sum() for attn, gate in zip(attns, logits, strict=True))
            torch.autograd.grad(rescaled + gated, (out, lse, sinks, *attns, *logits))
