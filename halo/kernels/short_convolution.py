"""Triton kernels for Inkling 2's short convolutions, as autograd functions, in fp32 with upstream's one rounding to the
input's dtype: the static ``y = (sum_w weight[:, w] * x[t - (K - 1 - w)] + x[t]) / sqrt(K + 1)``, and the dynamic one
whose tap at lag ``l`` adds the token's per-head projected tap to the channel's static one, ``y = (sum_l (static[l] +
dynamic[t, head, l]) * x[t - l] + x[t]) / sqrt(2K + 1)``. Backwards write the input and dynamic-tap gradients and a
trained weight's per-tile partial sums with no atomic, so a run is repeatable; the length is a runtime value."""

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


@triton.jit
def _head_taps(ptr, row, positions, length, heads, head, lag, TAPS: tl.constexpr):
    """``[BLOCK_T]`` of ``head``'s dynamic taps at ``lag`` from a ``[length, heads, TAPS]`` row block in fp32, zero
    outside ``0 <= position < length``."""
    valid = (positions >= 0) & (positions < length)
    return tl.load(ptr + ((row + positions) * heads + head) * TAPS + lag, mask=valid, other=0.0).to(tl.float32)


# A program covers one head's channels, so its dynamic taps are one value per position and lag.
@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["static_ptr"])
def _dynamic_fwd_kernel(x_ptr, dynamic_ptr, static_ptr, y_ptr, length, heads, head_dim, scale,
                        TAPS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    chunks = tl.cdiv(head_dim, BLOCK_C)
    head = tl.program_id(1) // chunks
    d = (tl.program_id(1) % chunks) * BLOCK_C + tl.arange(0, BLOCK_C)
    c = head * head_dim + d
    channels = heads * head_dim
    row = tl.program_id(2).to(tl.int64) * length
    in_c = d < head_dim
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    # Upstream's order: tap = static + dynamic in fp32, then the product, summed from the current token back.
    for lag in tl.static_range(TAPS):
        static = tl.load(static_ptr + lag * channels + c, mask=in_c, other=0.0).to(tl.float32)
        dynamic = _head_taps(dynamic_ptr, row, t, length, heads, head, lag, TAPS)
        tap = static[None, :] + dynamic[:, None]
        conv += tap * _rows(x_ptr, row, t - lag, length, channels, c, in_c)
    x = _rows(x_ptr, row, t, length, channels, c, in_c)
    y = tl.math.div_rn(conv + x, scale)
    mask = (t < length)[:, None] & in_c[None, :]
    tl.store(y_ptr + (row + t)[:, None] * channels + c[None, :], y.to(y_ptr.dtype.element_ty), mask=mask)


# One program per position tile and head walks the head's channels, so the dynamic-tap gradient, a sum over them,
# needs no atomic.
@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["static_ptr"])
def _dynamic_bwd_kernel(grad_ptr, x_ptr, dynamic_ptr, static_ptr, dx_ptr, ddynamic_ptr, partial_ptr,
                        length, heads, head_dim, scale,
                        TAPS: tl.constexpr, TAPS_POW2: tl.constexpr, STATIC_GRAD: tl.constexpr,
                        BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    # For g = dL/dy and the tap w[t, c, l] = static[l, c] + dynamic[t, head(c), l]:
    #   dx[t, c] = (g[t, c] + sum_l w[t + l, c, l] * g[t + l, c]) / scale
    #   ddynamic[t, h, l] = sum_{c in h} g[t, c] * x[t - l, c] / scale
    #   dstatic[l, c] = sum_t g[t, c] * x[t - l, c] / scale, this tile's sum stored unscaled
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    channels = heads * head_dim
    row = tl.program_id(2).to(tl.int64) * length
    tile = tl.program_id(2).to(tl.int64) * tl.num_programs(0) + tl.program_id(0)
    lags = tl.arange(0, TAPS_POW2)
    ddynamic = tl.zeros((BLOCK_T, TAPS_POW2), dtype=tl.float32)
    for start in range(0, head_dim, BLOCK_C):
        d = start + tl.arange(0, BLOCK_C)
        c = head * head_dim + d
        in_c = d < head_dim
        grad = _rows(grad_ptr, row, t, length, channels, c, in_c)
        dconv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
        for lag in tl.static_range(TAPS):
            static = tl.load(static_ptr + lag * channels + c, mask=in_c, other=0.0).to(tl.float32)
            dynamic = _head_taps(dynamic_ptr, row, t + lag, length, heads, head, lag, TAPS)
            tap = static[None, :] + dynamic[:, None]
            dconv += tap * _rows(grad_ptr, row, t + lag, length, channels, c, in_c)
            product = grad * _rows(x_ptr, row, t - lag, length, channels, c, in_c)
            ddynamic += tl.where(lags[None, :] == lag, tl.sum(product, axis=1)[:, None], 0.0)
            if STATIC_GRAD:
                tl.store(partial_ptr + (tile * TAPS + lag) * channels + c, tl.sum(product, axis=0), mask=in_c)
        dx = tl.math.div_rn(dconv + grad, scale)
        mask = (t < length)[:, None] & in_c[None, :]
        tl.store(dx_ptr + (row + t)[:, None] * channels + c[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)
    ddynamic = tl.math.div_rn(ddynamic, scale)
    at = ((row + t) * heads + head)[:, None] * TAPS + lags[None, :]
    mask = (t < length)[:, None] & (lags < TAPS)[None, :]
    tl.store(ddynamic_ptr + at, ddynamic.to(ddynamic_ptr.dtype.element_ty), mask=mask)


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


def _dynamic_layout(x: torch.Tensor, dynamic: torch.Tensor, static_weight: torch.Tensor) -> tuple[int, int, int]:
    """``(heads, head_dim, taps)`` of a dynamic short convolution; raises on shapes or dtypes the kernels do not take."""
    batch, length, channels = x.shape
    taps = static_weight.shape[0]
    heads = dynamic.shape[-1] // taps
    if (
        tuple(static_weight.shape) != (taps, channels)
        or tuple(dynamic.shape) != (batch, length, heads * taps)
        or heads == 0
        or channels % heads
    ):
        raise ValueError(
            f"dynamic_short_convolution: static weight {tuple(static_weight.shape)} and dynamic taps "
            f"{tuple(dynamic.shape)} are not the [taps, channels] and [batch, length, heads * taps] of an input "
            f"{tuple(x.shape)} whose channels split evenly over the heads"
        )
    if dynamic.dtype not in _KERNEL_DTYPES or dynamic.device != x.device:
        raise ValueError(
            f"dynamic_short_convolution: dynamic taps of dtype {dynamic.dtype} on {dynamic.device}, for an input on "
            f"{x.device}; the kernels take bf16, fp16 or fp32 taps on the input's device"
        )
    return heads, channels // heads, taps


def _channel_block(head_dim: int) -> int:
    return min(_BLOCK_C, triton.next_power_of_2(head_dim))


class _DynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dynamic, static_weight):
        heads, head_dim, taps = _dynamic_layout(x, dynamic, static_weight)
        batch, length, _ = x.shape
        x, dynamic = _aligned(x), _aligned(dynamic)
        static = static_weight.contiguous()
        block_c = _channel_block(head_dim)
        y = torch.empty_like(x)
        if y.numel():
            grid = (triton.cdiv(length, _BLOCK_T), heads * triton.cdiv(head_dim, block_c), batch)
            _dynamic_fwd_kernel[grid](
                x, dynamic, static, y, length, heads, head_dim, math.sqrt(2 * taps + 1),
                TAPS=taps, BLOCK_T=_BLOCK_T, BLOCK_C=block_c,
            )  # fmt: skip
        ctx.save_for_backward(x, dynamic, static_weight)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_y):
        x, dynamic, static_weight = ctx.saved_tensors
        batch, length, channels = x.shape
        taps = static_weight.shape[0]
        heads = dynamic.shape[-1] // taps
        scale = math.sqrt(2 * taps + 1)
        static_grad = ctx.needs_input_grad[2]
        grad_y = _aligned(grad_y)
        dx = torch.empty_like(x)
        ddynamic = torch.empty_like(dynamic)
        grid = (triton.cdiv(length, _BLOCK_T), heads, batch)
        partial = (
            torch.empty(grid[0] * batch, taps, channels, device=x.device, dtype=torch.float32) if static_grad else dx
        )
        if dx.numel():
            _dynamic_bwd_kernel[grid](
                grad_y, x, dynamic, static_weight.contiguous(), dx, ddynamic, partial, length, heads,
                channels // heads, scale, TAPS=taps, TAPS_POW2=triton.next_power_of_2(taps), STATIC_GRAD=static_grad,
                BLOCK_T=_BLOCK_T, BLOCK_C=_channel_block(channels // heads),
            )  # fmt: skip
        dstatic = (partial.sum(0) / scale).to(static_weight.dtype) if static_grad else None
        return (
            dx if ctx.needs_input_grad[0] else None,
            ddynamic if ctx.needs_input_grad[1] else None,
            dstatic,
        )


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


def is_dynamic_short_convolution_input(x: torch.Tensor, static_weight: torch.Tensor) -> bool:
    """Whether the dynamic kernel takes ``x`` ``[batch, length, channels]`` and the static taps ``static_weight``
    ``[taps, channels]``: CUDA tensors on one device, of float dtypes it compiles for."""
    return (
        x.is_cuda
        and x.dim() == 3
        and x.dtype in _KERNEL_DTYPES
        and static_weight.dtype in _KERNEL_DTYPES
        and static_weight.device == x.device
        and static_weight.dim() == 2
        and static_weight.shape[1] == x.shape[-1]
    )


def dynamic_short_convolution(x: torch.Tensor, dynamic: torch.Tensor, static_weight: torch.Tensor) -> torch.Tensor:
    """``(sum_l (static_weight[l] + dynamic[..., head, l]) * x[t - l] + x[t]) / sqrt(2 * taps + 1)`` over the length
    axis of ``x`` ``[batch, length, channels]`` in fp32, stored in ``x``'s dtype: the uncached, unmasked dynamic short
    convolution, every row one document. ``dynamic`` ``[batch, length, heads * taps]`` holds each token's per-head taps,
    head-major, a head owning ``channels / heads`` consecutive channels; ``static_weight`` ``[taps, channels]`` is
    indexed by the lag. Raises on shapes that do not fit."""
    return _DynamicShortConvolution.apply(x, dynamic, static_weight)


def warm_dynamic_short_convolution_kernels(
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[int, int, int], ...],
) -> None:
    """Compile the dynamic forward and backward for inputs of each of ``dtypes`` against dynamic and static taps of
    each of ``weight_dtypes`` at each ``(channels, heads, taps)`` of ``shapes``, the static taps trained and frozen.
    Rank-local, no collective."""
    dtypes = tuple(dtype for dtype in dtypes if dtype in _KERNEL_DTYPES)
    weight_dtypes = tuple(dtype for dtype in weight_dtypes if dtype in _KERNEL_DTYPES)
    for channels, heads, taps in shapes:
        for dtype in dtypes:
            x = torch.zeros(1, 2, channels, dtype=dtype, device=device, requires_grad=True)
            for dynamic_dtype in weight_dtypes:
                dynamic = torch.zeros(1, 2, heads * taps, dtype=dynamic_dtype, device=device, requires_grad=True)
                for static_dtype in weight_dtypes:
                    for trained in (False, True):
                        static = torch.zeros(taps, channels, dtype=static_dtype, device=device, requires_grad=trained)
                        inputs = (x, dynamic, static) if trained else (x, dynamic)
                        y = dynamic_short_convolution(x, dynamic, static)
                        torch.autograd.grad(y.float().sum(), inputs)
