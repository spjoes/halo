"""Triton kernel for Inkling-2-Mini's message-gate blend, ``(1 - tanh(forget)) * hidden + tanh(gain) * message`` over
the two gate projections' outputs, as an autograd function: one pass forward and one backward, in fp32 with an fp32
output, each gradient rounded once to its input's dtype. The backward recomputes the tanhs from the saved inputs, which
the graph holds in their own dtype only. Elementwise over rows of any stride, with the row count and widths as runtime
values: one compile per dtype tuple and pointer alignment."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.triton_launch import CachedLaunchKernel

# Elements per program, a power of two as ``tl.arange`` takes.
_BLOCK = 1024
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_RUNTIME_INTS = ["numel", "width", "forget_stride", "gain_stride", "hidden_stride", "message_stride"]


@triton.jit
def _load_inputs(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
    message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    """The block's flat output index, its mask, and the four inputs at it in fp32, the two gates through tanh."""
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < numel
    row, col = index // width, index % width
    forget = tl.load(forget_ptr + row * forget_stride + col, mask=valid, other=0.0).to(tl.float32)
    gain = tl.load(gain_ptr + row * gain_stride + col, mask=valid, other=0.0).to(tl.float32)
    hidden = tl.load(hidden_ptr + row * hidden_stride + col, mask=valid, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * message_stride + col, mask=valid, other=0.0).to(tl.float32)
    return index, valid, tanh(forget), tanh(gain), hidden, message


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
    message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    index, valid, forget, gain, hidden, message = _load_inputs(
        forget_ptr, gain_ptr, hidden_ptr, message_ptr, numel, width, forget_stride, gain_stride, hidden_stride,
        message_stride, BLOCK,
    )  # fmt: skip
    out = (1.0 - forget) * hidden + gain * message
    tl.store(out_ptr + index, out.to(out_ptr.dtype.element_ty), mask=valid)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _bwd_kernel(
    grad_ptr, forget_ptr, gain_ptr, hidden_ptr, message_ptr, dforget_ptr, dgain_ptr, dhidden_ptr, dmessage_ptr, numel,
    width, forget_stride, gain_stride, hidden_stride, message_stride, BLOCK: tl.constexpr,
):  # fmt: skip
    # y = (1 - F) * h + G * m for F = tanh(f), G = tanh(g), with d = dL/dy, in torch's eager order:
    #   dh = d * (1 - F),   dm = d * G,   df = -(d * h) * (1 - F^2),   dg = (d * m) * (1 - G^2)
    # The gradients land contiguous, rows of ``width``, as does ``grad``.
    index, valid, forget, gain, hidden, message = _load_inputs(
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


def _rows(x: torch.Tensor, width: int) -> torch.Tensor:
    """``x`` as rows of ``width`` whose last dimension is dense; copies only a tensor whose rows cannot be a view."""
    flat = x.reshape(-1, width)
    return flat if flat.stride(-1) == 1 else flat.contiguous()


class _MessageGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_logits, gain_logits, hidden_states, message):
        inputs = (forget_logits, gain_logits, hidden_states, message)
        if len({t.shape for t in inputs}) != 1 or any(t.dtype not in _KERNEL_DTYPES for t in inputs):
            raise ValueError(
                "message_gate: forget and gain logits, hidden states and message "
                f"{[(tuple(t.shape), t.dtype) for t in inputs]} must share a shape, each bf16, fp16 or fp32"
            )
        width = hidden_states.shape[-1]
        rows = tuple(_rows(t, width) for t in inputs)
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        numel = out.numel()
        if numel:
            _fwd_kernel[(triton.cdiv(numel, _BLOCK),)](
                *rows, out, numel, width, *(t.stride(0) for t in rows), BLOCK=_BLOCK
            )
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
            _bwd_kernel[(triton.cdiv(numel, _BLOCK),)](
                grad_out, *rows, *grads, numel, width, *(t.stride(0) for t in rows), BLOCK=_BLOCK
            )
        return grads


def is_message_gate_input(*tensors: torch.Tensor) -> bool:
    """Whether the kernel takes ``tensors``: CUDA tensors of float dtypes it compiles for."""
    return all(t.is_cuda and t.dtype in _KERNEL_DTYPES for t in tensors)


def message_gate(
    forget_logits: torch.Tensor, gain_logits: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(gain_logits) * message`` in fp32, stored fp32, upstream's
    order of operations on its fp32 upcasts of each input. All four share a shape, any float dtype each, and any may be
    a view whose rows are strided."""
    return _MessageGate.apply(forget_logits, gain_logits, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device, logit_dtypes: tuple[torch.dtype, ...], widths: tuple[int, ...]
) -> None:
    """Compile the forward and backward for each pair of ``logit_dtypes`` the two logits take, on fp32 hidden states and
    messages read as the looped layers hand them over: views of a ``[..., 4, width]`` stack, which for a width off a
    multiple of 4 puts some off a 16-byte boundary, and Triton compiles per pointer alignment. Rank-local, no
    collective."""
    logit_dtypes = tuple(dtype for dtype in logit_dtypes if dtype in _KERNEL_DTYPES)
    for width in widths:
        stack = torch.zeros(2, 4, width, device=device, requires_grad=True)
        views = stack.unbind(-2)[:2]
        for forget_dtype in logit_dtypes:
            for gain_dtype in logit_dtypes:
                forget = torch.zeros(2, width, dtype=forget_dtype, device=device, requires_grad=True)
                gain = torch.zeros(2, width, dtype=gain_dtype, device=device, requires_grad=True)
                for hidden in views:
                    for message in views:
                        out = message_gate(forget, gain, hidden, message)
                        torch.autograd.grad(out.sum(), (forget, gain, stack))
