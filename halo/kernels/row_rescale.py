"""Triton kernels for a row scaled by a function of its own norm, each an autograd function: the unweighted RMS norm
``x * rsqrt(mean(x^2) + eps)`` and the L2 clip ``x * min(1, threshold / (|x| + 1e-6))``, the clip optionally after a
learned per-head column scale and before a per-token log scale. One program per row, in fp32, stored in the input's
dtype; no atomic, so a run is repeatable. The row width is a runtime argument under one fixed block, so one compile
per dtype pair and variant serves every row count and width."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes. Fixed, so a new width compiles nothing.
_BLOCK = 1024
# Rows whose fp32 products the column scale's gradient holds at once.
_SCALE_GRAD_ROWS = 65536
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _row_factor(
    x_ptr, scale_ptr, base, scale_base, width, eps_or_threshold,
    CLIP: tl.constexpr, HAS_SCALE: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """The row's multiplier and its norm statistic: rsqrt(mean(x^2) + eps) for the RMS norm, the clamped clip factor
    and the norm itself for the clip."""
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * tl.load(scale_ptr + scale_base + cols, mask=in_col, other=0.0).to(tl.float32)
        squares += x * x
    total = tl.sum(squares, axis=0)
    if CLIP:
        norm = tl.sqrt(total)
        # Upstream's floor: threshold / (norm + 1e-6).
        factor = tl.minimum(eps_or_threshold / (norm + 1e-6), 1.0)
        return factor, norm
    rstd = tl.rsqrt(total / width + eps_or_threshold)
    return rstd, rstd


@triton.jit
def _log_scale(pos_ptr, row, heads, alpha, n_floor):
    position = tl.load(pos_ptr + row // heads).to(tl.float32)
    return 1.0 + alpha * tl.log(tl.maximum((position + 1.0) / n_floor, 1.0))


# Widths and head counts stay runtime values: a 1 or a multiple of 16 would otherwise select its own compile.
@triton.jit(do_not_specialize=["width", "heads"])
def _fwd_kernel(
    x_ptr, scale_ptr, pos_ptr, out_ptr, stat_ptr, width, heads, eps_or_threshold, alpha, n_floor,
    CLIP: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_LOG: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    base = row * width
    scale_base = (row % heads) * width
    factor, stat = _row_factor(x_ptr, scale_ptr, base, scale_base, width, eps_or_threshold, CLIP, HAS_SCALE, BLOCK)
    tl.store(stat_ptr + row, stat)
    if HAS_LOG:
        tau = _log_scale(pos_ptr, row, heads, alpha, n_floor)
    dtype = out_ptr.dtype.element_ty
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            x = x * tl.load(scale_ptr + scale_base + cols, mask=in_col, other=0.0).to(tl.float32)
        y = x * factor
        if HAS_LOG:
            # Upstream rounds the clip to the input dtype before the log scale multiplies it in fp32.
            y = y.to(dtype).to(tl.float32) * tau
        tl.store(out_ptr + base + cols, y.to(dtype), mask=in_col)


@triton.jit(do_not_specialize=["width", "heads"])
def _bwd_kernel(
    grad_ptr, x_ptr, scale_ptr, pos_ptr, stat_ptr, dx_ptr, dprime_ptr, width, heads, eps_or_threshold, alpha, n_floor,
    CLIP: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_LOG: tl.constexpr, STORE_PRIME: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # For z = x * s (s = 1 without a scale) and y = z * f(|z|):
    #   RMS norm, f = r = rsqrt(mean(z^2) + eps):   dz = r * dy - z * r^3 * mean(dy * z)
    #   clip,     f = min(1, t / (n + 1e-6)):       dz = f * dy - [clipped] * z * t / ((n + 1e-6)^2 * n) * sum(dy * z)
    # and dx = dz * s. ``clipped`` includes equality, as clamp's gradient passes at the bound.
    row = tl.program_id(0).to(tl.int64)
    base = row * width
    scale_base = (row % heads) * width
    stat = tl.load(stat_ptr + row)
    dtype = dx_ptr.dtype.element_ty
    if HAS_LOG:
        tau = _log_scale(pos_ptr, row, heads, alpha, n_floor)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_LOG:
            # The clip's output gradient as upstream's cast back to the input dtype rounds it.
            grad = (grad * tau).to(dtype).to(tl.float32)
        z = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_SCALE:
            z = z * tl.load(scale_ptr + scale_base + cols, mask=in_col, other=0.0).to(tl.float32)
        dot += grad * z
    total = tl.sum(dot, axis=0)
    if CLIP:
        bound = stat + 1e-6
        factor = tl.minimum(eps_or_threshold / bound, 1.0)
        clipped = eps_or_threshold / bound <= 1.0
        coefficient = tl.where(clipped, eps_or_threshold / (bound * bound * stat) * total, 0.0)
    else:
        factor = stat
        coefficient = stat * stat * stat * total / width
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        if HAS_LOG:
            grad = (grad * tau).to(dtype).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        z = x
        if HAS_SCALE:
            scale = tl.load(scale_ptr + scale_base + cols, mask=in_col, other=0.0).to(tl.float32)
            z = x * scale
        dz = grad * factor - z * coefficient
        if STORE_PRIME:
            tl.store(dprime_ptr + base + cols, dz, mask=in_col)
        if HAS_SCALE:
            dz = dz * scale
        tl.store(dx_ptr + base + cols, dz.to(dtype), mask=in_col)


def _rows(x: torch.Tensor, width: int) -> int:
    return x.numel() // width if width else 0


class _RowRescale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, position_ids, eps, clip, alpha, n_floor):
        # Floats always: Triton compiles one variant per argument type, and a config's integer floor would add one.
        eps, alpha, n_floor = float(eps), float(alpha), float(n_floor)
        x = x.contiguous()
        width = x.shape[-1]
        heads = scale.shape[0] if scale is not None else 1
        if scale is not None:
            scale = scale.contiguous()
        if position_ids is not None:
            position_ids = position_ids.contiguous()
        out = torch.empty_like(x)
        rows = _rows(x, width)
        stat = torch.empty(rows, device=x.device, dtype=torch.float32)
        if rows:
            _fwd_kernel[(rows,)](
                x, scale if scale is not None else x, position_ids if position_ids is not None else stat, out, stat,
                width, heads, eps, alpha, n_floor,
                CLIP=clip, HAS_SCALE=scale is not None, HAS_LOG=position_ids is not None, BLOCK=_BLOCK,
            )  # fmt: skip
        ctx.save_for_backward(x, scale, position_ids, stat)
        ctx.options = (eps, clip, alpha, n_floor, heads)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        x, scale, position_ids, stat = ctx.saved_tensors
        eps, clip, alpha, n_floor, heads = ctx.options
        width = x.shape[-1]
        rows = _rows(x, width)
        needs_scale_grad = scale is not None and ctx.needs_input_grad[1]
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        dprime = torch.empty(x.shape, device=x.device, dtype=torch.float32) if needs_scale_grad else dx
        if rows:
            _bwd_kernel[(rows,)](
                grad_out, x, scale if scale is not None else x, position_ids if position_ids is not None else stat,
                stat, dx, dprime, width, heads, eps, alpha, n_floor,
                CLIP=clip, HAS_SCALE=scale is not None, HAS_LOG=position_ids is not None, STORE_PRIME=needs_scale_grad,
                BLOCK=_BLOCK,
            )  # fmt: skip
        dscale = None
        if needs_scale_grad:
            dscale = torch.zeros(heads, width, device=x.device, dtype=torch.float32)
            flat_prime, flat_x = dprime.view(-1, heads, width), x.view(-1, heads, width)
            for start in range(0, flat_x.shape[0], _SCALE_GRAD_ROWS):
                stop = start + _SCALE_GRAD_ROWS
                dscale += (flat_prime[start:stop] * flat_x[start:stop].float()).sum(0)
            dscale = dscale.to(scale.dtype)
        return dx, dscale, None, None, None, None, None


def is_row_rescale_input(x: torch.Tensor) -> bool:
    """Whether the kernels take ``x``: a CUDA tensor of a float dtype they compile for."""
    return x.is_cuda and x.dtype in _KERNEL_DTYPES


def unweighted_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2, -1) + eps)`` in fp32, stored in ``x``'s dtype."""
    return _RowRescale.apply(x, None, None, eps, False, 0.0, 1.0)


def l2_clip(
    x: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    log_scaling: tuple[float, float] = (0.0, 1.0),
) -> torch.Tensor:
    """``z * min(1, threshold / (|z| + 1e-6))`` over the last dimension for ``z = x * scale`` in fp32, stored in
    ``x``'s dtype. ``scale`` is ``[heads, head_dim]`` for an ``x`` of ``[..., heads, head_dim]``. With
    ``position_ids`` (broadcast to ``x.shape[:-2]``), the stored clip is multiplied in fp32 by ``1 + alpha * log(max((position + 1)
    / n_floor, 1))`` for ``log_scaling = (alpha, n_floor)`` and stored again."""
    if scale is not None and tuple(x.shape[-2:]) != tuple(scale.shape):
        raise ValueError(f"l2_clip: scale {tuple(scale.shape)} does not match x's last dims {tuple(x.shape[-2:])}")
    if position_ids is not None:
        # Upstream broadcasts them, as a batch shares one [1, seq] row; a shape that does not broadcast raises here.
        position_ids = position_ids.expand(x.shape[:-2])
    return _RowRescale.apply(x, scale, position_ids, threshold, True, *log_scaling)


def warm_row_rescale_kernels(
    device: torch.device, dtypes: tuple[torch.dtype, ...], scale_dtypes: tuple[torch.dtype, ...]
) -> None:
    """Compile every variant, forward and backward, for inputs of each of ``dtypes`` and column scales of each of
    ``scale_dtypes``, trained and frozen. Rank-local, no collective."""
    position_ids = torch.zeros(1, 1, dtype=torch.long, device=device)
    for dtype in dtypes:
        x = torch.zeros(1, 1, 2, 16, dtype=dtype, device=device, requires_grad=True)
        outs = [unweighted_rms_norm(x, 1e-6), l2_clip(x, 1.0)]
        for scale_dtype in scale_dtypes:
            for trained in (True, False):
                scale = torch.ones(2, 16, dtype=scale_dtype, device=device, requires_grad=trained)
                outs.append(l2_clip(x, 1.0, scale))
                outs.append(l2_clip(x, 1.0, scale, position_ids, (0.1, 1.0)))
        torch.autograd.grad(sum(out.float().sum() for out in outs), x)
