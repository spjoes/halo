"""Triton kernels for Inkling 2's short convolutions, as autograd functions, in fp32 with upstream's one rounding to the
input's dtype: the static ``y = (sum_w weight[:, w] * x[t - (K - 1 - w)] + x[t]) / sqrt(K + 1)``, and the dynamic one
whose tap at lag ``l`` adds the token's per-head projected tap to the channel's static one, ``y = (sum_l (static[l] +
dynamic[t, head, l]) * x[t - l] + x[t]) / sqrt(2K + 1)``; each also with a key or value projection's per-head L2 clip or
RMS norm as its epilogue. Backwards write the input and dynamic-tap gradients and a trained weight's per-tile partial
sums with no atomic, so a run is repeatable; the length is a runtime value."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.row_rescale import rescale_factor, rescale_gradient_terms, resolve_row_tier
from halo.kernels.triton_launch import CachedLaunchKernel

# Positions by channels per program, powers of two as ``tl.arange`` takes.
_BLOCK_T = 32
_BLOCK_C = 128
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The widest head a normed kernel holds in one tile: the row-rescale kernels' widest single chunk.
_MAX_NORMED_HEAD_DIM = 1024


@triton.jit
def _rows(ptr, row, positions, length, channels, c, in_c):
    """``[BLOCK_T, BLOCK_C]`` of a ``[length, channels]`` row block in fp32, zero outside ``0 <= position < length``."""
    valid = (positions >= 0) & (positions < length)
    at = (row + positions)[:, None] * channels + c[None, :]
    return tl.load(ptr + at, mask=valid[:, None] & in_c[None, :], other=0.0).to(tl.float32)


@triton.jit
def _convolution(x_ptr, weight_ptr, row, t, length, channels, c, in_c, scale,
                 TAPS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    """``[BLOCK_T, BLOCK_C]`` of the static convolution in fp32, before its rounding."""
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    # Tap w reads the token TAPS - 1 - w back, in the CUDA kernel's order.
    for w in tl.static_range(TAPS):
        tap = tl.load(weight_ptr + c * TAPS + w, mask=in_c, other=0.0).to(tl.float32)
        conv += tap[None, :] * _rows(x_ptr, row, t - (TAPS - 1 - w), length, channels, c, in_c)
    x = _rows(x_ptr, row, t, length, channels, c, in_c)
    return tl.math.div_rn(conv + x, scale)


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
    y = _convolution(x_ptr, weight_ptr, row, t, length, channels, c, in_c, scale, TAPS, BLOCK_T, BLOCK_C)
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


@triton.jit
def _dynamic_convolution(x_ptr, dynamic_ptr, static_ptr, row, t, length, heads, head, channels, c, in_c, scale,
                         TAPS: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):  # fmt: skip
    """``[BLOCK_T, BLOCK_C]`` of the dynamic convolution of one head's channels in fp32, before its rounding."""
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    # Upstream's order: tap = static + dynamic in fp32, then the product, summed from the current token back.
    for lag in tl.static_range(TAPS):
        static = tl.load(static_ptr + lag * channels + c, mask=in_c, other=0.0).to(tl.float32)
        dynamic = _head_taps(dynamic_ptr, row, t, length, heads, head, lag, TAPS)
        tap = static[None, :] + dynamic[:, None]
        conv += tap * _rows(x_ptr, row, t - lag, length, channels, c, in_c)
    x = _rows(x_ptr, row, t, length, channels, c, in_c)
    return tl.math.div_rn(conv + x, scale)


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
    y = _dynamic_convolution(
        x_ptr, dynamic_ptr, static_ptr, row, t, length, heads, head, channels, c, in_c, scale, TAPS, BLOCK_T, BLOCK_C
    )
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


@triton.jit
def _store_normed(y, conv_ptr, out_ptr, stat_ptr, row, t, length, heads, head, head_dim, channels, c, in_c,
                  eps_or_threshold, CLIP: tl.constexpr):  # fmt: skip
    """Store the convolution ``y`` rounded to its output's dtype, then each position's head row clipped or RMS-normed
    from those rounded values as the row-rescale forward computes it, and the rows' statistics."""
    mask = (t < length)[:, None] & in_c[None, :]
    at = (row + t)[:, None] * channels + c[None, :]
    y = y.to(conv_ptr.dtype.element_ty)
    tl.store(conv_ptr + at, y, mask=mask)
    y = y.to(tl.float32)
    stat, factor = rescale_factor(tl.sum(y * y, axis=1), head_dim, eps_or_threshold, CLIP)
    tl.store(stat_ptr + (row + t) * heads + head, stat, mask=t < length)
    tl.store(out_ptr + at, (y * factor[:, None]).to(out_ptr.dtype.element_ty), mask=mask)


# A normed program holds one head's whole row at each of its positions, tiled as the row-rescale kernels tile it.
@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["weight_ptr"])
def _normed_fwd_kernel(x_ptr, weight_ptr, conv_ptr, out_ptr, stat_ptr, length, heads, head_dim, scale, eps_or_threshold,
                       TAPS: tl.constexpr, CLIP: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    c = head * head_dim + d
    channels = heads * head_dim
    row = tl.program_id(2).to(tl.int64) * length
    in_c = d < head_dim
    y = _convolution(x_ptr, weight_ptr, row, t, length, channels, c, in_c, scale, TAPS, BLOCK_T, BLOCK_D)
    _store_normed(
        y, conv_ptr, out_ptr, stat_ptr, row, t, length, heads, head, head_dim, channels, c, in_c,
        eps_or_threshold, CLIP,
    )  # fmt: skip


@CachedLaunchKernel
@triton.jit(do_not_specialize=["length"], do_not_specialize_on_alignment=["static_ptr"])
def _normed_dynamic_fwd_kernel(x_ptr, dynamic_ptr, static_ptr, conv_ptr, out_ptr, stat_ptr, length, heads, head_dim,
                               scale, eps_or_threshold, TAPS: tl.constexpr, CLIP: tl.constexpr, BLOCK_T: tl.constexpr,
                               BLOCK_D: tl.constexpr):  # fmt: skip
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    d = tl.arange(0, BLOCK_D)
    c = head * head_dim + d
    channels = heads * head_dim
    row = tl.program_id(2).to(tl.int64) * length
    in_c = d < head_dim
    y = _dynamic_convolution(
        x_ptr, dynamic_ptr, static_ptr, row, t, length, heads, head, channels, c, in_c, scale, TAPS, BLOCK_T, BLOCK_D
    )
    _store_normed(
        y, conv_ptr, out_ptr, stat_ptr, row, t, length, heads, head, head_dim, channels, c, in_c,
        eps_or_threshold, CLIP,
    )  # fmt: skip


@triton.jit
def _normed_gradient(grad_ptr, stride_b, stride_t, stride_h, conv_ptr, stat_ptr, batch, row, positions, length, heads,
                     head, head_dim, channels, d, c, in_c, eps_or_threshold, CLIP: tl.constexpr):  # fmt: skip
    """``[BLOCK_T, BLOCK_D]`` of the convolution output's gradient at ``positions``, zero past the length: the norm's
    backward from the strided ``[batch, length, heads, head_dim]`` output gradient and the saved convolution output and
    row statistics, rounded to the convolution output's dtype as the row-rescale backward stores it."""
    valid = positions < length
    mask = valid[:, None] & in_c[None, :]
    at = batch * stride_b + head * stride_h + positions.to(tl.int64)[:, None] * stride_t + d[None, :]
    grad = tl.load(grad_ptr + at, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(conv_ptr + (row + positions)[:, None] * channels + c[None, :], mask=mask, other=0.0).to(tl.float32)
    stat = tl.load(stat_ptr + (row + positions) * heads + head, mask=valid, other=1.0)
    factor, coefficient = rescale_gradient_terms(stat, tl.sum(grad * y, axis=1), head_dim, eps_or_threshold, CLIP)
    dz = grad * factor[:, None] - y * coefficient[:, None]
    return dz.to(conv_ptr.dtype.element_ty).to(tl.float32)


# The output gradient arrives as the transposed attention layout or any other with a unit last stride; its strides
# vary with the length, so none is specialized.
@CachedLaunchKernel
@triton.jit(
    do_not_specialize=["stride_b", "stride_t", "stride_h", "length"],
    do_not_specialize_on_alignment=["grad_ptr", "weight_ptr"],
)
def _normed_bwd_kernel(grad_ptr, stride_b, stride_t, stride_h, x_ptr, weight_ptr, conv_ptr, stat_ptr, dx_ptr,
                       partial_ptr, length, heads, head_dim, scale, eps_or_threshold,
                       TAPS: tl.constexpr, CLIP: tl.constexpr, WEIGHT_GRAD: tl.constexpr, BLOCK_T: tl.constexpr,
                       BLOCK_D: tl.constexpr):  # fmt: skip
    # _bwd_kernel on one head's channels, g at each position read being the norm's backward there.
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    c = head * head_dim + d
    channels = heads * head_dim
    row = batch * length
    tile = batch * tl.num_programs(0) + tl.program_id(0)
    in_c = d < head_dim
    grad = _normed_gradient(
        grad_ptr, stride_b, stride_t, stride_h, conv_ptr, stat_ptr, batch, row, t, length, heads, head, head_dim,
        channels, d, c, in_c, eps_or_threshold, CLIP,
    )  # fmt: skip
    dconv = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for w in tl.static_range(TAPS):
        lag = TAPS - 1 - w
        tap = tl.load(weight_ptr + c * TAPS + w, mask=in_c, other=0.0).to(tl.float32)
        if lag == 0:
            shifted = grad
        else:
            shifted = _normed_gradient(
                grad_ptr, stride_b, stride_t, stride_h, conv_ptr, stat_ptr, batch, row, t + lag, length, heads, head,
                head_dim, channels, d, c, in_c, eps_or_threshold, CLIP,
            )  # fmt: skip
        dconv += tap[None, :] * shifted
        if WEIGHT_GRAD:
            source = _rows(x_ptr, row, t - lag, length, channels, c, in_c)
            tl.store(partial_ptr + (tile * TAPS + w) * channels + c, tl.sum(grad * source, axis=0), mask=in_c)
    dx = tl.math.div_rn(dconv + grad, scale)
    mask = (t < length)[:, None] & in_c[None, :]
    tl.store(dx_ptr + (row + t)[:, None] * channels + c[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)


@CachedLaunchKernel
@triton.jit(
    do_not_specialize=["stride_b", "stride_t", "stride_h", "length"],
    do_not_specialize_on_alignment=["grad_ptr", "static_ptr"],
)
def _normed_dynamic_bwd_kernel(grad_ptr, stride_b, stride_t, stride_h, x_ptr, dynamic_ptr, static_ptr, conv_ptr,
                               stat_ptr, dx_ptr, ddynamic_ptr, partial_ptr, length, heads, head_dim, scale,
                               eps_or_threshold, TAPS: tl.constexpr, TAPS_POW2: tl.constexpr, CLIP: tl.constexpr,
                               STATIC_GRAD: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr):  # fmt: skip
    # _dynamic_bwd_kernel on one head's channels in one block, g at each position read being the norm's backward there.
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    c = head * head_dim + d
    channels = heads * head_dim
    row = batch * length
    tile = batch * tl.num_programs(0) + tl.program_id(0)
    in_c = d < head_dim
    lags = tl.arange(0, TAPS_POW2)
    grad = _normed_gradient(
        grad_ptr, stride_b, stride_t, stride_h, conv_ptr, stat_ptr, batch, row, t, length, heads, head, head_dim,
        channels, d, c, in_c, eps_or_threshold, CLIP,
    )  # fmt: skip
    dconv = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    ddynamic = tl.zeros((BLOCK_T, TAPS_POW2), dtype=tl.float32)
    for lag in tl.static_range(TAPS):
        static = tl.load(static_ptr + lag * channels + c, mask=in_c, other=0.0).to(tl.float32)
        dynamic = _head_taps(dynamic_ptr, row, t + lag, length, heads, head, lag, TAPS)
        tap = static[None, :] + dynamic[:, None]
        if lag == 0:
            shifted = grad
        else:
            shifted = _normed_gradient(
                grad_ptr, stride_b, stride_t, stride_h, conv_ptr, stat_ptr, batch, row, t + lag, length, heads, head,
                head_dim, channels, d, c, in_c, eps_or_threshold, CLIP,
            )  # fmt: skip
        dconv += tap * shifted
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


def _depthwise_taps(x: torch.Tensor, weight: torch.Tensor) -> int:
    """The tap count of ``weight``; raises unless it is the depthwise ``[channels, 1, taps]`` of ``x``."""
    taps = weight.shape[-1]
    if tuple(weight.shape) != (x.shape[-1], 1, taps):
        raise ValueError(
            f"short_convolution: weight {tuple(weight.shape)} is not the depthwise [{x.shape[-1]}, 1, taps] of an "
            f"input {tuple(x.shape)}"
        )
    return taps


def _depthwise_weight_gradient(partial: torch.Tensor, scale: float, weight: torch.Tensor) -> torch.Tensor:
    """The ``[channels, 1, taps]`` weight's gradient from the backward's per-tile ``[tiles, taps, channels]`` sums."""
    return (partial.sum(0) / scale).t().reshape(weight.shape).to(weight.dtype)


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        batch, length, channels = x.shape
        taps = _depthwise_taps(x, weight)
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
        dweight = _depthwise_weight_gradient(partial, scale, weight) if weight_grad else None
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


def _static_tap_gradient(partial: torch.Tensor, scale: float, static_weight: torch.Tensor) -> torch.Tensor:
    """The ``[taps, channels]`` static taps' gradient from the backward's per-tile ``[tiles, taps, channels]`` sums."""
    return (partial.sum(0) / scale).to(static_weight.dtype)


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
        dstatic = _static_tap_gradient(partial, scale, static_weight) if static_grad else None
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


def _unit_stride(x: torch.Tensor) -> torch.Tensor:
    """``x`` with a unit last stride; the normed backwards read its other strides as given."""
    return x if x.stride(-1) == 1 else x.contiguous()


def _normed_outputs(x: torch.Tensor, heads: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The rounded convolution, the normed ``[batch, length, heads, head_dim]`` output and the rows' fp32 statistics."""
    batch, length, _ = x.shape
    out = torch.empty(batch, length, heads, head_dim, device=x.device, dtype=x.dtype)
    return torch.empty_like(x), out, torch.empty(batch, length, heads, device=x.device, dtype=torch.float32)


class _NormedShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, head_dim, eps_or_threshold, clip):
        taps = _depthwise_taps(x, weight)
        batch, length, channels = x.shape
        if channels % head_dim or head_dim > _MAX_NORMED_HEAD_DIM:
            raise ValueError(
                f"normed_short_convolution: {channels} channels do not split into heads of {head_dim} channels of at "
                f"most {_MAX_NORMED_HEAD_DIM}"
            )
        heads = channels // head_dim
        x = _aligned(x)
        conv, out, stat = _normed_outputs(x, heads, head_dim)
        block_d, block_t = resolve_row_tier(head_dim)
        if x.numel():
            _normed_fwd_kernel[(triton.cdiv(length, block_t), heads, batch)](
                x, weight.reshape(channels, taps).contiguous(), conv, out, stat, length, heads, head_dim,
                math.sqrt(taps + 1), eps_or_threshold, TAPS=taps, CLIP=clip, BLOCK_T=block_t, BLOCK_D=block_d,
            )  # fmt: skip
        ctx.save_for_backward(x, weight, conv, stat)
        ctx.options = (head_dim, eps_or_threshold, clip)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, weight, conv, stat = ctx.saved_tensors
        head_dim, eps_or_threshold, clip = ctx.options
        batch, length, channels = x.shape
        heads = channels // head_dim
        taps = weight.shape[-1]
        scale = math.sqrt(taps + 1)
        weight_grad = ctx.needs_input_grad[1]
        grad_out = _unit_stride(grad_out)
        block_d, block_t = resolve_row_tier(head_dim)
        grid = (triton.cdiv(length, block_t), heads, batch)
        dx = torch.empty_like(x)
        partial = (
            torch.empty(grid[0] * batch, taps, channels, device=x.device, dtype=torch.float32) if weight_grad else dx
        )
        if dx.numel():
            _normed_bwd_kernel[grid](
                grad_out, *grad_out.stride()[:3], x, weight.reshape(channels, taps).contiguous(), conv, stat, dx,
                partial, length, heads, head_dim, scale, eps_or_threshold,
                TAPS=taps, CLIP=clip, WEIGHT_GRAD=weight_grad, BLOCK_T=block_t, BLOCK_D=block_d,
            )  # fmt: skip
        dweight = _depthwise_weight_gradient(partial, scale, weight) if weight_grad else None
        return dx if ctx.needs_input_grad[0] else None, dweight, None, None, None


class _NormedDynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dynamic, static_weight, eps_or_threshold, clip):
        heads, head_dim, taps = _dynamic_layout(x, dynamic, static_weight)
        if head_dim > _MAX_NORMED_HEAD_DIM:
            raise ValueError(
                f"normed_dynamic_short_convolution: heads of {head_dim} channels, past the {_MAX_NORMED_HEAD_DIM} one "
                "tile holds"
            )
        batch, length, _ = x.shape
        x, dynamic = _aligned(x), _aligned(dynamic)
        conv, out, stat = _normed_outputs(x, heads, head_dim)
        block_d, block_t = resolve_row_tier(head_dim)
        if x.numel():
            _normed_dynamic_fwd_kernel[(triton.cdiv(length, block_t), heads, batch)](
                x, dynamic, static_weight.contiguous(), conv, out, stat, length, heads, head_dim,
                math.sqrt(2 * taps + 1), eps_or_threshold, TAPS=taps, CLIP=clip, BLOCK_T=block_t, BLOCK_D=block_d,
            )  # fmt: skip
        ctx.save_for_backward(x, dynamic, static_weight, conv, stat)
        ctx.options = (eps_or_threshold, clip)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, dynamic, static_weight, conv, stat = ctx.saved_tensors
        eps_or_threshold, clip = ctx.options
        batch, length, channels = x.shape
        taps = static_weight.shape[0]
        heads = dynamic.shape[-1] // taps
        head_dim = channels // heads
        scale = math.sqrt(2 * taps + 1)
        static_grad = ctx.needs_input_grad[2]
        grad_out = _unit_stride(grad_out)
        block_d, block_t = resolve_row_tier(head_dim)
        grid = (triton.cdiv(length, block_t), heads, batch)
        dx = torch.empty_like(x)
        ddynamic = torch.empty_like(dynamic)
        partial = (
            torch.empty(grid[0] * batch, taps, channels, device=x.device, dtype=torch.float32) if static_grad else dx
        )
        if dx.numel():
            _normed_dynamic_bwd_kernel[grid](
                grad_out, *grad_out.stride()[:3], x, dynamic, static_weight.contiguous(), conv, stat, dx, ddynamic,
                partial, length, heads, head_dim, scale, eps_or_threshold, TAPS=taps,
                TAPS_POW2=triton.next_power_of_2(taps), CLIP=clip, STATIC_GRAD=static_grad, BLOCK_T=block_t,
                BLOCK_D=block_d,
            )  # fmt: skip
        return (
            dx if ctx.needs_input_grad[0] else None,
            ddynamic if ctx.needs_input_grad[1] else None,
            _static_tap_gradient(partial, scale, static_weight) if static_grad else None,
            None,
            None,
        )


def is_normed_short_convolution_input(x: torch.Tensor, weight: torch.Tensor, head_dim: int) -> bool:
    """Whether the normed kernel takes the call: an input :func:`is_short_convolution_input` takes, whose channels
    split into heads of ``head_dim`` that one tile holds."""
    return is_short_convolution_input(x, weight) and head_dim <= _MAX_NORMED_HEAD_DIM and x.shape[-1] % head_dim == 0


def normed_short_convolution(
    x: torch.Tensor, weight: torch.Tensor, head_dim: int, eps_or_threshold: float, clip: bool
) -> torch.Tensor:
    """:func:`short_convolution` as ``[batch, length, channels / head_dim, head_dim]``, each head's row then L2-clipped
    to ``eps_or_threshold`` (``clip``) or RMS-normed with it as epsilon, as :func:`~halo.kernels.row_rescale.l2_clip`
    and :func:`~halo.kernels.row_rescale.unweighted_rms_norm` compute it on the stored convolution: one launch each way.
    Raises on shapes that do not fit."""
    return _NormedShortConvolution.apply(x, weight, head_dim, float(eps_or_threshold), clip)


def is_normed_dynamic_short_convolution_input(x: torch.Tensor, static_weight: torch.Tensor, heads: int) -> bool:
    """Whether the normed dynamic kernel takes the call: an input :func:`is_dynamic_short_convolution_input` takes,
    whose channels split into ``heads`` heads that one tile holds."""
    return (
        is_dynamic_short_convolution_input(x, static_weight)
        and x.shape[-1] % heads == 0
        and x.shape[-1] // heads <= _MAX_NORMED_HEAD_DIM
    )


def normed_dynamic_short_convolution(
    x: torch.Tensor, dynamic: torch.Tensor, static_weight: torch.Tensor, eps_or_threshold: float, clip: bool
) -> torch.Tensor:
    """:func:`dynamic_short_convolution` as ``[batch, length, heads, channels / heads]`` for the dynamic taps' heads,
    each head's row then clipped or RMS-normed as :func:`normed_short_convolution` does: one launch each way. Raises on
    shapes that do not fit."""
    return _NormedDynamicShortConvolution.apply(x, dynamic, static_weight, float(eps_or_threshold), clip)


def warm_normed_short_convolution_kernels(
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[int, int, int], ...],
) -> None:
    """Compile the normed forward and backward, clip and RMS norm, for inputs of each of ``dtypes`` against weights of
    each of ``weight_dtypes`` at each ``(channels, head_dim, taps)`` of ``shapes``, the weight trained and frozen.
    Rank-local, no collective."""
    dtypes = tuple(dtype for dtype in dtypes if dtype in _KERNEL_DTYPES)
    weight_dtypes = tuple(dtype for dtype in weight_dtypes if dtype in _KERNEL_DTYPES)
    for channels, head_dim, taps in shapes:
        for dtype in dtypes:
            x = torch.zeros(1, 2, channels, dtype=dtype, device=device, requires_grad=True)
            for weight_dtype in weight_dtypes:
                for trained in (False, True):
                    weight = torch.zeros(channels, 1, taps, dtype=weight_dtype, device=device, requires_grad=trained)
                    inputs = (x, weight) if trained else (x,)
                    outs = [normed_short_convolution(x, weight, head_dim, 1.0, clip) for clip in (False, True)]
                    torch.autograd.grad(sum(out.transpose(1, 2).float().sum() for out in outs), inputs)


def warm_normed_dynamic_short_convolution_kernels(
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    weight_dtypes: tuple[torch.dtype, ...],
    shapes: tuple[tuple[int, int, int], ...],
) -> None:
    """Compile the normed dynamic forward and backward, clip and RMS norm, for inputs of each of ``dtypes`` against
    dynamic and static taps of each of ``weight_dtypes`` at each ``(channels, heads, taps)`` of ``shapes``, the static
    taps trained and frozen. Rank-local, no collective."""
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
                        outs = [
                            normed_dynamic_short_convolution(x, dynamic, static, 1.0, clip) for clip in (False, True)
                        ]
                        torch.autograd.grad(sum(out.transpose(1, 2).float().sum() for out in outs), inputs)
