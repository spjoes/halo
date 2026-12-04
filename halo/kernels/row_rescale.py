"""Triton kernels for a row scaled by a function of its own norm, each an autograd function: the unweighted RMS norm
``x * rsqrt(mean(x^2) + eps)`` and the L2 clip ``x * min(1, threshold / (|x| + 1e-6))``, the clip optionally after a
learned per-head column scale and before a per-token log scale. In fp32, stored in the input's dtype; no atomic, so a
run is repeatable. A program takes a tile of rows sized to the width's tier (16, 128 or 1,024 columns), so narrow rows
fill its lanes; widths, row and head counts are runtime values, so one compile per tier, dtype pair and variant."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import log

from halo.kernels.triton_launch import CachedLaunchKernel

# (columns per chunk, rows per program) per width tier, each a 1,024-element tile; a wider row loops over chunks.
_TIERS = ((16, 64), (128, 8), (1024, 1))
# Rows whose fp32 products the column scale's gradient holds at once.
_SCALE_GRAD_ROWS = 65536
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_RUNTIME_INTS = ["n_rows", "width", "heads"]


def resolve_row_tier(width: int) -> tuple[int, int]:
    """The (columns per chunk, rows per program) of ``width``'s tier."""
    return next(((block, rows) for block, rows in _TIERS if width <= block), _TIERS[-1])


@triton.jit
def _tile_rows(pid, ROWS: tl.constexpr):
    return pid * ROWS + tl.arange(0, ROWS).to(tl.int64)


@triton.jit
def _tile(pid, n_rows, width, heads, start, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """The tile's offsets in ``x`` and in the column scale, and its element mask, for columns from ``start``. Returns
    no row vector: Triton carries every assigned name across a loop, so a discarded return would change type."""
    rows = _tile_rows(pid, ROWS)
    cols = start + tl.arange(0, BLOCK)
    mask = (rows < n_rows)[:, None] & (cols < width)[None, :]
    return rows[:, None] * width + cols[None, :], (rows % heads)[:, None] * width + cols[None, :], mask


@triton.jit
def _scaled(x_ptr, scale_ptr, at, scale_at, mask, HAS_SCALE: tl.constexpr):
    x = tl.load(x_ptr + at, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        x = x * tl.load(scale_ptr + scale_at, mask=mask, other=0.0).to(tl.float32)
    return x


@triton.jit
def _log_scale(pos_ptr, rows, n_rows, heads, alpha, n_floor):
    position = tl.load(pos_ptr + rows // heads, mask=rows < n_rows, other=0).to(tl.float32)
    return 1.0 + alpha * log(tl.maximum(tl.math.div_rn(position + 1.0, n_floor), 1.0))


@triton.jit
def rescale_factor(total, width, eps_or_threshold, CLIP: tl.constexpr):
    """``(statistic, factor)`` of a row whose squares sum to ``total``: the clip's norm and ``min(1, threshold / (norm +
    1e-6))``, or the RMS norm's ``rsqrt(total / width + eps)`` as both. The backward reads the statistic."""
    if CLIP:
        stat = tl.sqrt_rn(total)
        # Upstream's floor: threshold / (norm + 1e-6).
        factor = tl.minimum(tl.math.div_rn(eps_or_threshold, stat + 1e-6), 1.0)
    else:
        stat = tl.rsqrt(tl.math.div_rn(total, width.to(tl.float32)) + eps_or_threshold)
        factor = stat
    return stat, factor


@triton.jit
def rescale_gradient_terms(stat, total, width, eps_or_threshold, CLIP: tl.constexpr):
    """``(factor, coefficient)`` of a row's input gradient ``factor * dy - z * coefficient``, from its forward statistic
    and ``total = sum(dy * z)``. ``clipped`` includes equality, as clamp's gradient passes at the bound."""
    if CLIP:
        bound = stat + 1e-6
        ratio = tl.math.div_rn(eps_or_threshold, bound)
        factor = tl.minimum(ratio, 1.0)
        clipped = ratio <= 1.0
        coefficient = tl.where(clipped, tl.math.div_rn(eps_or_threshold, bound * bound * stat) * total, 0.0)
    else:
        factor = stat
        coefficient = tl.math.div_rn(stat * stat * stat * total, width.to(tl.float32))
    return factor, coefficient


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _fwd_kernel(
    x_ptr, scale_ptr, pos_ptr, out_ptr, stat_ptr, n_rows, width, heads, eps_or_threshold, alpha, n_floor,
    CLIP: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_LOG: tl.constexpr, ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    squares = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        at, scale_at, mask = _tile(pid, n_rows, width, heads, start, ROWS, BLOCK)
        x = _scaled(x_ptr, scale_ptr, at, scale_at, mask, HAS_SCALE)
        squares += x * x
    stat, factor = rescale_factor(tl.sum(squares, axis=1), width, eps_or_threshold, CLIP)
    rows = _tile_rows(pid, ROWS)
    tl.store(stat_ptr + rows, stat, mask=rows < n_rows)
    if HAS_LOG:
        tau = _log_scale(pos_ptr, rows, n_rows, heads, alpha, n_floor)
    dtype = out_ptr.dtype.element_ty
    for start in range(0, width, BLOCK):
        at, scale_at, mask = _tile(pid, n_rows, width, heads, start, ROWS, BLOCK)
        y = _scaled(x_ptr, scale_ptr, at, scale_at, mask, HAS_SCALE) * factor[:, None]
        if HAS_LOG:
            # Upstream rounds the clip to the input dtype before the log scale multiplies it in fp32.
            y = y.to(dtype).to(tl.float32) * tau[:, None]
        tl.store(out_ptr + at, y.to(dtype), mask=mask)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _bwd_kernel(
    grad_ptr, x_ptr, scale_ptr, pos_ptr, stat_ptr, dx_ptr, dprime_ptr, n_rows, width, heads, eps_or_threshold, alpha,
    n_floor, CLIP: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_LOG: tl.constexpr, STORE_PRIME: tl.constexpr,
    ROWS: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # For z = x * s (s = 1 without a scale) and y = z * f(|z|):
    #   RMS norm, f = r = rsqrt(mean(z^2) + eps):   dz = r * dy - z * r^3 * mean(dy * z)
    #   clip,     f = min(1, t / (n + 1e-6)):       dz = f * dy - [clipped] * z * t / ((n + 1e-6)^2 * n) * sum(dy * z)
    # and dx = dz * s.
    pid = tl.program_id(0)
    rows = _tile_rows(pid, ROWS)
    stat = tl.load(stat_ptr + rows, mask=rows < n_rows, other=1.0)
    dtype = dx_ptr.dtype.element_ty
    if HAS_LOG:
        tau = _log_scale(pos_ptr, rows, n_rows, heads, alpha, n_floor)
    dot = tl.zeros((ROWS, BLOCK), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        at, scale_at, mask = _tile(pid, n_rows, width, heads, start, ROWS, BLOCK)
        grad = tl.load(grad_ptr + at, mask=mask, other=0.0).to(tl.float32)
        if HAS_LOG:
            # The clip's output gradient as upstream's cast back to the input dtype rounds it.
            grad = (grad * tau[:, None]).to(dtype).to(tl.float32)
        dot += grad * _scaled(x_ptr, scale_ptr, at, scale_at, mask, HAS_SCALE)
    factor, coefficient = rescale_gradient_terms(stat, tl.sum(dot, axis=1), width, eps_or_threshold, CLIP)
    for start in range(0, width, BLOCK):
        at, scale_at, mask = _tile(pid, n_rows, width, heads, start, ROWS, BLOCK)
        grad = tl.load(grad_ptr + at, mask=mask, other=0.0).to(tl.float32)
        if HAS_LOG:
            grad = (grad * tau[:, None]).to(dtype).to(tl.float32)
        x = tl.load(x_ptr + at, mask=mask, other=0.0).to(tl.float32)
        z = x
        if HAS_SCALE:
            scale = tl.load(scale_ptr + scale_at, mask=mask, other=0.0).to(tl.float32)
            z = x * scale
        dz = grad * factor[:, None] - z * coefficient[:, None]
        if STORE_PRIME:
            tl.store(dprime_ptr + at, dz, mask=mask)
        if HAS_SCALE:
            dz = dz * scale
        tl.store(dx_ptr + at, dz.to(dtype), mask=mask)


def _grid(rows: int, width: int) -> tuple[tuple[int], int, int]:
    block, per_program = resolve_row_tier(width)
    return (triton.cdiv(rows, per_program),), per_program, block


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
            # The warm-up compiles int64 positions at a 16-byte-aligned pointer; an offset view or int32 ids would
            # select another specialization inside a step.
            position_ids = position_ids.to(torch.int64).contiguous()
            if position_ids.data_ptr() % 16:
                position_ids = position_ids.clone()
        out = torch.empty_like(x)
        rows = x.numel() // width if width else 0
        stat = torch.empty(rows, device=x.device, dtype=torch.float32)
        if rows:
            grid, per_program, block = _grid(rows, width)
            _fwd_kernel[grid](
                x, scale if scale is not None else x, position_ids if position_ids is not None else stat, out, stat,
                rows, width, heads, eps, alpha, n_floor,
                CLIP=clip, HAS_SCALE=scale is not None, HAS_LOG=position_ids is not None, ROWS=per_program, BLOCK=block,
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
        rows = stat.numel()
        needs_scale_grad = scale is not None and ctx.needs_input_grad[1]
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(x)
        dprime = torch.empty(x.shape, device=x.device, dtype=torch.float32) if needs_scale_grad else dx
        if rows:
            grid, per_program, block = _grid(rows, width)
            _bwd_kernel[grid](
                grad_out, x, scale if scale is not None else x, position_ids if position_ids is not None else stat,
                stat, dx, dprime, rows, width, heads, eps, alpha, n_floor,
                CLIP=clip, HAS_SCALE=scale is not None, HAS_LOG=position_ids is not None, STORE_PRIME=needs_scale_grad,
                ROWS=per_program, BLOCK=block,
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
    ``x``'s dtype. ``scale`` is ``[heads, head_dim]`` for an ``x`` of ``[..., heads, head_dim]``. With ``position_ids``
    (broadcast to ``x.shape[:-2]``), the stored clip is multiplied in fp32 by ``1 + alpha * log(max((position + 1) /
    n_floor, 1))`` for ``log_scaling = (alpha, n_floor)`` and stored again."""
    if scale is not None and tuple(x.shape[-2:]) != tuple(scale.shape):
        raise ValueError(f"l2_clip: scale {tuple(scale.shape)} does not match x's last dims {tuple(x.shape[-2:])}")
    if position_ids is not None:
        # Upstream broadcasts them, as a batch shares one [1, seq] row; a shape that does not broadcast raises here.
        position_ids = position_ids.expand(x.shape[:-2])
    return _RowRescale.apply(x, scale, position_ids, threshold, True, *log_scaling)


def warm_row_rescale_kernels(
    device: torch.device,
    dtypes: tuple[torch.dtype, ...],
    scale_dtypes: tuple[torch.dtype, ...],
    widths: tuple[int, ...],
) -> None:
    """Compile every variant, forward and backward, of the width tiers ``widths`` fall in, for inputs of each of
    ``dtypes`` and column scales of each of ``scale_dtypes``, trained and frozen. Rank-local, no collective."""
    position_ids = torch.zeros(1, 1, dtype=torch.long, device=device)
    for width in sorted({resolve_row_tier(width)[0] for width in widths}):
        for dtype in dtypes:
            x = torch.zeros(1, 1, 2, width, dtype=dtype, device=device, requires_grad=True)
            outs = [unweighted_rms_norm(x, 1e-6), l2_clip(x, 1.0)]
            for scale_dtype in scale_dtypes:
                for trained in (True, False):
                    scale = torch.ones(2, width, dtype=scale_dtype, device=device, requires_grad=trained)
                    outs.append(l2_clip(x, 1.0, scale))
                    outs.append(l2_clip(x, 1.0, scale, position_ids, (0.1, 1.0)))
            torch.autograd.grad(sum(out.float().sum() for out in outs), x)
