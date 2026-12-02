"""Triton kernel for Inkling 2's short convolution, as an autograd function: the depthwise causal convolution over the
sequence plus the residual, scaled, ``y = (sum_w weight[:, w] * x[t - (K - 1 - w)] + x[t]) / sqrt(K + 1)``, in fp32
with upstream's one rounding to the input's dtype. The backward writes the input gradient and, when the weight trains,
per-tile partial sums of its gradient that one reduction adds, with no atomic, so a run is repeatable. One compile per
dtype pair, tap count, width class (a multiple of 16 or not) and trained weight; the length is a runtime value."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.triton_launch import CachedLaunchKernel

# Positions by channels per program, powers of two as ``tl.arange`` takes.
_BLOCK_T = 32
_BLOCK_C = 128
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _rows(ptr, row, positions, length, channels, c, in_c):
    """``[BLOCK_T, BLOCK_C]`` of a ``[length, channels]`` row block in fp32, zero outside ``0 <= position < length``."""
    valid = (positions >= 0) & (positions < length)
    at = (row + positions)[:, None] * channels + c[None, :]
    return tl.load(ptr + at, mask=valid[:, None] & in_c[None, :], other=0.0).to(tl.float32)


# ``length`` varies per batch and the weight is a view into whatever buffer holds the parameter; ``channels`` stays
# specialized, so a 16-multiple width keeps vectorized rows.
@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["weight_ptr"])
def _fwd_kernel(x_ptr, weight_ptr, y_ptr, length, channels, scale,
                TAPS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row = tl.program_id(2).to(tl.int64) * length
    in_c = c < channels
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    # Tap w reads the token TAPS - 1 - w back, in the CUDA kernel's order.
    for w in tl.static_range(TAPS):
        tap = tl.load(weight_ptr + c * TAPS + w, mask=in_c, other=0.0).to(tl.float32)
        conv += tap[None, :] * _rows(x_ptr, row, t - (TAPS - 1 - w), length, channels, c, in_c)
    x = _rows(x_ptr, row, t, length, channels, c, in_c)
    y = tl.math.div_rn(conv + x, scale)
    mask = (t < length)[:, None] & in_c[None, :]
    tl.store(y_ptr + (row + t)[:, None] * channels + c[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)


@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["weight_ptr"])
def _bwd_kernel(grad_ptr, x_ptr, weight_ptr, dx_ptr, partial_ptr, length, channels, scale,
                TAPS: tl.constexpr, WEIGHT_GRAD: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    # For g = dL/dy:   dx[t] = (g[t] + sum_w weight[w] * g[t + TAPS - 1 - w]) / scale
    #                  dweight[w] = sum_t g[t] * x[t - (TAPS - 1 - w)] / scale, this tile's sum stored unscaled
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    row = tl.program_id(2).to(tl.int64) * length
    tile = tl.program_id(2).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    in_c = c < channels
    grad = _rows(grad_ptr, row, t, length, channels, c, in_c)
    dconv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for w in tl.static_range(TAPS):
        lag = TAPS - 1 - w
        tap = tl.load(weight_ptr + c * TAPS + w, mask=in_c, other=0.0).to(tl.float32)
        dconv += tap[None, :] * _rows(grad_ptr, row, t + lag, length, channels, c, in_c)
        if WEIGHT_GRAD:
            source = _rows(x_ptr, row, t - lag, length, channels, c, in_c)
            tl.store(partial_ptr + (tile * TAPS + w) * channels + c, tl.sum(grad * source, axis=0), mask=in_c)
    dx = tl.math.div_rn(dconv + grad, scale)
    mask = (t < length)[:, None] & in_c[None, :]
    tl.store(dx_ptr + (row + t)[:, None] * channels + c[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _aligned(x: torch.Tensor) -> torch.Tensor:
    """``x`` contiguous at a 16-byte aligned pointer, the one alignment the kernels compile for."""
    x = x.contiguous()
    return x if x.data_ptr() % 16 == 0 else x.clone()


def _grid(batch: int, length: int, channels: int) -> tuple[int, int, int]:
    return triton.cdiv(length, _BLOCK_T), triton.cdiv(channels, _BLOCK_C), batch


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        batch, length, channels = x.shape
        taps = weight.shape[-1]
        if tuple(weight.shape) != (channels, 1, taps):
            raise ValueError(
                f"short_convolution: weight {tuple(weight.shape)} is not the depthwise [{channels}, 1, taps] of an "
                f"input {tuple(x.shape)}"
            )
        x = _aligned(x)
        flat_weight = weight.reshape(channels, taps).contiguous()
        scale = math.sqrt(taps + 1)
        y = torch.empty_like(x)
        if y.numel():
            _fwd_kernel[_grid(batch, length, channels)](
                x, flat_weight, y, length, channels, scale, TAPS=taps, BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C
            )
        ctx.save_for_backward(x, weight)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        x, weight = ctx.saved_tensors
        batch, length, channels = x.shape
        taps = weight.shape[-1]
        scale = math.sqrt(taps + 1)
        weight_grad = ctx.needs_input_grad[1]
        grad_y = _aligned(grad_y)
        dx = torch.empty_like(x)
        grid = _grid(batch, length, channels)
        partial = (
            torch.empty(grid[0] * batch, taps, channels, device=x.device, dtype=torch.float32) if weight_grad else dx
        )
        if dx.numel():
            _bwd_kernel[grid](
                grad_y, x, weight.reshape(channels, taps).contiguous(), dx, partial, length, channels, scale,
                TAPS=taps, WEIGHT_GRAD=weight_grad, BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C,
            )  # fmt: skip
        dweight = None
        if weight_grad:
            dweight = (partial.sum(0) / scale).t().reshape(weight.shape).to(weight.dtype)
        return dx if ctx.needs_input_grad[0] else None, dweight


def is_short_convolution_input(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether the kernel takes ``x`` ``[batch, length, channels]`` and the depthwise ``weight`` ``[channels, 1,
    taps]``: CUDA tensors on one device, of float dtypes it compiles for."""
    return (
        x.is_cuda
        and x.dim() == 3
        and x.dtype in _KERNEL_DTYPES
        and weight.dtype in _KERNEL_DTYPES
        and weight.device == x.device
        and weight.dim() == 3
        and weight.shape[0] == x.shape[-1]
        and weight.shape[1] == 1
    )


def short_convolution(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(causal_conv1d(x, weight) + x) / sqrt(taps + 1)`` over the length axis of ``x`` ``[batch, length,
    channels]`` in fp32, stored in ``x``'s dtype: the unbiased, uncached, unmasked short convolution, every row one
    document."""
    return _ShortConvolution.apply(x, weight)


def warm_short_convolution_kernels(
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[int, int], ...],
) -> None:
    """Compile the forward and backward for inputs of each of ``dtypes`` against weights of each of ``weight_dtypes``
    at each ``(channels, taps)`` of ``shapes``, the weight trained and frozen: the warm-up runs at load, before an
    adapter run freezes it. Rank-local, no collective."""
    dtypes = tuple(dtype for dtype in dtypes if dtype in _KERNEL_DTYPES)
    for channels, taps in shapes:
        for dtype in dtypes:
            x = torch.zeros(1, 2, channels, dtype=dtype, device=device, requires_grad=True)
            for weight_dtype in weight_dtypes:
                if weight_dtype not in _KERNEL_DTYPES:
                    continue
                for trained in (False, True):
                    weight = torch.zeros(channels, 1, taps, dtype=weight_dtype, device=device, requires_grad=trained)
                    inputs = (x, weight) if trained else (x,)
                    torch.autograd.grad(short_convolution(x, weight).float().sum(), inputs)
