"""Triton kernels for Inkling-2-Mini's message gate, each an autograd function. The front: both states' unweighted RMS
norms on the row-rescale kernel's tiles and arithmetic, written as one concatenation rounded once to the down
projection's dtype. The blend ``(1 - tanh(forget)) * hidden + tanh(gain) * message`` over the gate projections' outputs:
fp32 with an fp32 output, each gradient rounded once to its input's dtype, on row-aligned tiles. Rows of any stride,
row counts and widths runtime values: one compile per dtype tuple, pointer alignment and width tier or tile kind."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.function_forward import run_function
from halo.kernels.row_rescale import rescale_factor, rescale_gradient_terms, resolve_row_tier
from halo.kernels.row_tiles import resolve_row_tiles, row_tile, row_tile_offsets
from halo.kernels.triton_launch import KERNEL_DTYPES, CachedLaunchKernel

_RUNTIME_INTS = ["n_rows", "width", "forget_stride", "gain_stride", "hidden_stride", "message_stride"]
_NORM_RUNTIME_INTS = ["n_rows", "width", "hidden_stride", "message_stride"]


@triton.jit
def _norm_tile(pid, n_rows, width, start, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """The tile's rows as a column, its columns from ``start`` as a row, and its element mask."""
    rows = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
    cols = start + tl.arange(0, BLOCK)
    return rows[:, None], cols[None, :], (rows < n_rows)[:, None] & (cols < width)[None, :]


@triton.jit
def _norm_into(x_ptr, x_stride, out_ptr, pid, n_rows, width, eps, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """``x * rsqrt(mean(x^2) + eps)`` of the tile's fp32 rows, summed and scaled as the row-rescale kernel does, stored
    in ``out``'s dtype into its rows of ``2 * width``."""
    squares = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        row, col, mask = _norm_tile(pid, n_rows, width, start, ROWS, BLOCK)
        x = tl.load(x_ptr + row * x_stride + col, mask=mask, other=0.0)
        squares += x * x
    _stat, factor = rescale_factor(tl.sum(squares, axis=1), width, eps, False)
    for start in range(0, width, BLOCK):
        row, col, mask = _norm_tile(pid, n_rows, width, start, ROWS, BLOCK)
        y = tl.load(x_ptr + row * x_stride + col, mask=mask, other=0.0) * factor[:, None]
        tl.store(out_ptr + row * (2 * width) + col, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _norm_grad_into(
    grad_ptr, x_ptr, x_stride, dx_ptr, pid, n_rows, width, eps, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # y = x * r for r = rsqrt(mean(x^2) + eps), dy this half of the concatenation's gradient (rows of 2 * width) upcast
    # as the eager cast's backward does: dx = r * dy - x * r^3 * mean(dy * x) in the row-rescale kernel's order, with r
    # recomputed as the forward summed it. dx lands contiguous, rows of ``width``.
    squares = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
    dot = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        row, col, mask = _norm_tile(pid, n_rows, width, start, ROWS, BLOCK)
        x = tl.load(x_ptr + row * x_stride + col, mask=mask, other=0.0)
        grad = tl.load(grad_ptr + row * (2 * width) + col, mask=mask, other=0.0).to(tl.float32)
        squares += x * x
        dot += grad * x
    stat, _factor = rescale_factor(tl.sum(squares, axis=1), width, eps, False)
    _grad_factor, coefficient = rescale_gradient_terms(stat, tl.sum(dot, axis=1), width, eps, False)
    for start in range(0, width, BLOCK):
        row, col, mask = _norm_tile(pid, n_rows, width, start, ROWS, BLOCK)
        x = tl.load(x_ptr + row * x_stride + col, mask=mask, other=0.0)
        grad = tl.load(grad_ptr + row * (2 * width) + col, mask=mask, other=0.0).to(tl.float32)
        tl.store(dx_ptr + row * width + col, grad * stat[:, None] - x * coefficient[:, None], mask=mask)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_NORM_RUNTIME_INTS)
def _norm_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, n_rows, width, hidden_stride, message_stride, eps, ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    _norm_into(hidden_ptr, hidden_stride, out_ptr, pid, n_rows, width, eps, ROWS, BLOCK)
    _norm_into(message_ptr, message_stride, out_ptr + width, pid, n_rows, width, eps, ROWS, BLOCK)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_NORM_RUNTIME_INTS)
def _norm_bwd_kernel(
    grad_ptr, hidden_ptr, message_ptr, dx_ptr, n_rows, width, hidden_stride, message_stride, eps, ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    _norm_grad_into(grad_ptr, hidden_ptr, hidden_stride, dx_ptr, pid, n_rows, width, eps, ROWS, BLOCK)
    dmessage_ptr = dx_ptr + n_rows.to(tl.int64) * width
    _norm_grad_into(grad_ptr + width, message_ptr, message_stride, dmessage_ptr, pid, n_rows, width, eps, ROWS, BLOCK)


@triton.jit
def _load_inputs(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, n_rows, width, forget_stride, gain_stride, hidden_stride,
    message_stride, ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr,
):  # fmt: skip
    """The tile's contiguous output offsets, its mask and the four inputs at it in fp32, the two gates through tanh."""
    rows, cols, valid = row_tile(n_rows, width, ROWS, CHUNK, ALIGNED)
    forget_at = row_tile_offsets(rows, cols, forget_stride, ALIGNED)
    gain_at = row_tile_offsets(rows, cols, gain_stride, ALIGNED)
    hidden_at = row_tile_offsets(rows, cols, hidden_stride, ALIGNED)
    message_at = row_tile_offsets(rows, cols, message_stride, ALIGNED)
    forget = tl.load(forget_ptr + forget_at, mask=valid, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + gain_at, mask=valid, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + hidden_at, mask=valid, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + message_at, mask=valid, other=0.0).to(tl.float32)
    index = row_tile_offsets(rows, cols, width, ALIGNED)
    return index, valid, tanh(forget), tanh(gain), hidden, message


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, n_rows, width, forget_stride, gain_stride, hidden_stride,
    message_stride, ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr,
):  # fmt: skip
    index, valid, forget, gain, hidden, message = _load_inputs(
        forget_ptr, gain_ptr, hidden_ptr, message_ptr, n_rows, width, forget_stride, gain_stride, hidden_stride,
        message_stride, ROWS, CHUNK, ALIGNED,
    )  # fmt: skip
    out = (1.0 - forget) * hidden + gain * message
    tl.store(out_ptr + index, out.to(out_ptr.dtype.element_ty), mask=valid)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _bwd_kernel(
    grad_ptr, forget_ptr, gain_ptr, hidden_ptr, message_ptr, dforget_ptr, dgain_ptr, dhidden_ptr, dmessage_ptr, n_rows,
    width, forget_stride, gain_stride, hidden_stride, message_stride, ROWS: tl.constexpr, CHUNK: tl.constexpr,
    ALIGNED: tl.constexpr,
):  # fmt: skip
    # y = (1 - F) * h + G * m for F = tanh(f), G = tanh(g), with d = dL/dy, in torch's eager order:
    #   dh = d * (1 - F),   dm = d * G,   df = -(d * h) * (1 - F^2),   dg = (d * m) * (1 - G^2)
    # The gradients land contiguous, rows of ``width``, as does ``grad``.
    index, valid, forget, gain, hidden, message = _load_inputs(
        forget_ptr, gain_ptr, hidden_ptr, message_ptr, n_rows, width, forget_stride, gain_stride, hidden_stride,
        message_stride, ROWS, CHUNK, ALIGNED,
    )  # fmt: skip
    grad = tl.load(grad_ptr + index, mask=valid, other=0.0).to(tl.float32)
    tl.store(dhidden_ptr + index, (grad * (1.0 - forget)).to(dhidden_ptr.dtype.element_ty), mask=valid)
    tl.store(dmessage_ptr + index, (grad * gain).to(dmessage_ptr.dtype.element_ty), mask=valid)
    dforget = -(grad * hidden) * (1.0 - forget * forget)
    tl.store(dforget_ptr + index, dforget.to(dforget_ptr.dtype.element_ty), mask=valid)
    dgain = (grad * message) * (1.0 - gain * gain)
    tl.store(dgain_ptr + index, dgain.to(dgain_ptr.dtype.element_ty), mask=valid)


def _rows(x: torch.Tensor, width: int) -> torch.Tensor:
    """``x`` as rows of ``width`` whose last dimension is dense; copies only a tensor whose rows cannot be a view."""
    flat = x.reshape(-1, width)
    return flat if flat.stride(-1) == 1 else flat.contiguous()


class _MessageGateNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps, dtype):
        if hidden_states.shape != message.shape:
            raise ValueError(
                f"message_gate_norm: hidden states {tuple(hidden_states.shape)} and message {tuple(message.shape)} "
                "must share a shape"
            )
        # A float always: Triton compiles one variant per argument type.
        eps = float(eps)
        shape = hidden_states.shape
        width = shape[-1]
        hidden_rows, message_rows = _rows(hidden_states, width), _rows(message, width)
        n_rows = hidden_rows.shape[0]
        out = torch.empty((*shape[:-1], 2 * width), device=hidden_states.device, dtype=dtype)
        if n_rows:
            block, per_program = resolve_row_tier(width)
            _norm_fwd_kernel[(triton.cdiv(n_rows, per_program),)](
                hidden_rows, message_rows, out, n_rows, width, hidden_rows.stride(0), message_rows.stride(0), eps,
                ROWS=per_program, BLOCK=block,
            )  # fmt: skip
        ctx.save_for_backward(hidden_rows, message_rows)
        ctx.eps = eps
        ctx.shape = shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        hidden_rows, message_rows = ctx.saved_tensors
        n_rows, width = hidden_rows.shape
        grads = torch.empty((2, *ctx.shape), device=grad_out.device, dtype=torch.float32)
        if n_rows:
            block, per_program = resolve_row_tier(width)
            _norm_bwd_kernel[(triton.cdiv(n_rows, per_program),)](
                grad_out.contiguous(), hidden_rows, message_rows, grads, n_rows, width, hidden_rows.stride(0),
                message_rows.stride(0), ctx.eps, ROWS=per_program, BLOCK=block,
            )  # fmt: skip
        dhidden, dmessage = grads.unbind()
        return dhidden, dmessage, None, None


class _MessageGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_logits, gain_logits, hidden_states, message):
        inputs = (forget_logits, gain_logits, hidden_states, message)
        if len({t.shape for t in inputs}) != 1 or any(t.dtype not in KERNEL_DTYPES for t in inputs):
            raise ValueError(
                "message_gate: forget and gain logits, hidden states and message "
                f"{[(tuple(t.shape), t.dtype) for t in inputs]} must share a shape, each bf16, fp16 or fp32"
            )
        width = hidden_states.shape[-1]
        rows = tuple(_rows(t, width) for t in inputs)
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        numel = out.numel()
        if numel:
            n_rows, strides = numel // width, tuple(t.stride(0) for t in rows)
            grid, tile = resolve_row_tiles(n_rows, width, *strides, width)
            _fwd_kernel[grid](*rows, out, n_rows, width, *strides, **tile)
        ctx.save_for_backward(*rows)
        ctx.shape = hidden_states.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        rows = ctx.saved_tensors
        shape = ctx.shape
        width, numel = shape[-1], grad_out.numel()
        grad_out = grad_out.contiguous()
        grads = tuple(torch.empty(shape, device=grad_out.device, dtype=t.dtype) for t in rows)
        if numel:
            n_rows, strides = numel // width, tuple(t.stride(0) for t in rows)
            grid, tile = resolve_row_tiles(n_rows, width, *strides, width)
            _bwd_kernel[grid](grad_out, *rows, *grads, n_rows, width, *strides, **tile)
        return grads


def is_message_gate_norm_input(hidden_states: torch.Tensor, message: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether the norm kernel takes ``hidden_states`` and ``message``, fp32 CUDA tensors, into ``dtype``, a float dtype
    it compiles for."""
    return (
        hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.dtype == message.dtype == torch.float32
        and dtype in KERNEL_DTYPES
    )


def message_gate_norm(
    hidden_states: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> torch.Tensor:
    """``cat([norm(hidden_states), norm(message)], -1).to(dtype)`` for the unweighted RMS norm ``x * rsqrt(mean(x^2, -1)
    + eps)``, each half summed and scaled as ``unweighted_rms_norm`` does and rounded once to ``dtype``. Both inputs are
    fp32 of one shape, and either may be a view whose rows are strided; their gradients are fp32."""
    return run_function(_MessageGateNorm, hidden_states, message, eps, dtype)


def message_gate(
    forget_logits: torch.Tensor, gain_logits: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(gain_logits) * message`` in fp32, stored fp32, upstream's
    order of operations on its fp32 upcasts of each input. All four share a shape, any float dtype each, and any may be
    a view whose rows are strided."""
    return run_function(_MessageGate, forget_logits, gain_logits, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device, weight_dtypes: tuple[torch.dtype, ...], widths: tuple[int, ...]
) -> None:
    """Compile the forward and backward of the norm front into each of ``weight_dtypes`` the down projection takes, and
    of the blend for each pair of them the two logits take, on fp32 hidden states and messages read as the looped
    layers hand them over: views of a ``[..., 4, width]`` stack, which for a width off a multiple of 4 puts some off a
    16-byte boundary, and Triton compiles per pointer alignment. Rank-local, no collective."""
    weight_dtypes = tuple(dtype for dtype in weight_dtypes if dtype in KERNEL_DTYPES)
    for width in widths:
        stack = torch.zeros(2, 4, width, device=device, requires_grad=True)
        views = stack.unbind(-2)[:2]
        for hidden in views:
            for message in views:
                for dtype in weight_dtypes:
                    out = message_gate_norm(hidden, message, 1e-6, dtype)
                    torch.autograd.grad(out.float().sum(), stack)
        for forget_dtype in weight_dtypes:
            for gain_dtype in weight_dtypes:
                forget = torch.zeros(2, width, dtype=forget_dtype, device=device, requires_grad=True)
                gain = torch.zeros(2, width, dtype=gain_dtype, device=device, requires_grad=True)
                for hidden in views:
                    for message in views:
                        out = message_gate(forget, gain, hidden, message)
                        torch.autograd.grad(out.sum(), (forget, gain, stack))
