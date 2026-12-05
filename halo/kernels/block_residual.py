"""Triton kernel for Inkling 2's block attention residual, as an autograd function: per position, the finished block
states and the partial block, each RMS-normalized without a weight, are attended by up to four learned queries with a
softmax over the blocks, ``out_q = sum_b softmax_b(n_b . q * H^-0.5) n_b`` for ``n_b = s_b * rsqrt(mean(s_b^2) + eps)``.
One program per position loops over its actual blocks, reading each twice, and keeps no normalized copy; the backward recomputes the
scalars and writes each input gradient once. In fp32; the block count and width are runtime values."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import exp

from halo.kernels.function_forward import run_function
from halo.kernels.triton_launch import KERNEL_DTYPES, CachedLaunchKernel

# Block rows (finished blocks plus the partial one) one program tracks, and queries, powers of two as ``tl.arange``
# takes. The rows run as a loop over the actual count, so only the per-row scalars are padded; Inkling-2-Small's final
# residual reads 8 blocks and the partial. One, three or four queries compile two variants (1, and 3 or 4 as 4).
_MAX_ROWS = 16
_MAX_QUERIES = 4
# Columns per chunk.
_BLOCK = 512
_RUNTIME_INTS = ["blocks", "width", "queries"]


@triton.jit
def _row(blocks_ptr, partial_ptr, pos, row, blocks, width, cols):
    """Row ``row`` of the position's stack at ``cols`` in fp32: a finished block below ``blocks``, the partial block at
    it."""
    in_col = cols < width
    from_blocks = tl.load(
        blocks_ptr + (pos * blocks + row) * width + cols, mask=in_col & (row < blocks), other=0.0
    ).to(tl.float32)
    from_partial = tl.load(partial_ptr + pos * width + cols, mask=in_col & (row == blocks), other=0.0).to(tl.float32)
    return from_blocks + from_partial


@triton.jit
def _chunk(ptr, pos, count, width, cols, QUERIES: tl.constexpr):
    """``[QUERIES, BLOCK]`` of a ``[count, width]`` matrix (``pos`` selects one such matrix), zero past ``count``."""
    lanes = tl.arange(0, QUERIES)
    mask = (lanes < count)[:, None] & (cols < width)[None, :]
    return tl.load(ptr + pos * count * width + lanes[:, None] * width + cols[None, :], mask=mask, other=0.0).to(
        tl.float32
    )


@triton.jit
def _pick(matrix, rows, row):
    """Row ``row`` of a ``[ROWS, QUERIES]`` matrix as ``[QUERIES]``."""
    return tl.sum(tl.where((rows == row)[:, None], matrix, 0.0), axis=0)


@triton.jit
def _softmax_rows(rstd, dots, blocks, scale, rows):
    logits = tl.where((rows <= blocks)[:, None], rstd[:, None] * dots * scale, float("-inf"))
    weights = exp(logits - tl.max(logits, axis=0)[None, :])
    return tl.math.div_rn(weights, tl.sum(weights, axis=0)[None, :])


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _fwd_kernel(blocks_ptr, partial_ptr, query_ptr, out_ptr, blocks, width, queries, eps, scale,
                ROWS: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pos = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    squares = tl.zeros((ROWS,), dtype=tl.float32)
    dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        query = _chunk(query_ptr, 0, queries, width, cols, QUERIES)
        for row in range(0, blocks + 1):
            stack = _row(blocks_ptr, partial_ptr, pos, row, blocks, width, cols)
            squares += tl.where(rows == row, tl.sum(stack * stack, axis=0), 0.0)
            dots += tl.where((rows == row)[:, None], tl.sum(query * stack[None, :], axis=1)[None, :], 0.0)
    rstd = tl.rsqrt(tl.math.div_rn(squares, width.to(tl.float32)) + eps)
    # out_q = sum_b w_bq rstd_b s_b: the normalization folds into the weights.
    coefficient = _softmax_rows(rstd, dots, blocks, scale, rows) * rstd[:, None]
    lanes = tl.arange(0, QUERIES)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        out = tl.zeros((QUERIES, BLOCK), dtype=tl.float32)
        for row in range(0, blocks + 1):
            stack = _row(blocks_ptr, partial_ptr, pos, row, blocks, width, cols)
            out += _pick(coefficient, rows, row)[:, None] * stack[None, :]
        mask = (lanes < queries)[:, None] & (cols < width)[None, :]
        tl.store(out_ptr + pos * queries * width + lanes[:, None] * width + cols[None, :], out, mask=mask)


@CachedLaunchKernel
@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _bwd_kernel(grad_ptr, blocks_ptr, partial_ptr, query_ptr, dblocks_ptr, dpartial_ptr, blocks, width, queries,
                eps, scale, ROWS: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    # With n_b = r_b s_b, a_bq = c n_b . q_q, w = softmax_b(a), out_q = sum_b w_bq n_b and g_q = dL/dout_q:
    #   gn_bq = g_q . n_b,  da_bq = w_bq (gn_bq - sum_b' w_b'q gn_b'q),
    #   dn_b = sum_q (w_bq g_q + c da_bq q_q),   dot_b = dn_b . n_b = sum_q (w_bq gn_bq + c da_bq (n_b . q_q)),
    #   ds_b = r_b dn_b - r_b^2 s_b dot_b / H.
    pos = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, ROWS)
    squares = tl.zeros((ROWS,), dtype=tl.float32)
    dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    grad_dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        query = _chunk(query_ptr, 0, queries, width, cols, QUERIES)
        grad = _chunk(grad_ptr, pos, queries, width, cols, QUERIES)
        for row in range(0, blocks + 1):
            stack = _row(blocks_ptr, partial_ptr, pos, row, blocks, width, cols)
            at_row = rows == row
            squares += tl.where(at_row, tl.sum(stack * stack, axis=0), 0.0)
            dots += tl.where(at_row[:, None], tl.sum(query * stack[None, :], axis=1)[None, :], 0.0)
            grad_dots += tl.where(at_row[:, None], tl.sum(grad * stack[None, :], axis=1)[None, :], 0.0)
    rstd = tl.rsqrt(tl.math.div_rn(squares, width.to(tl.float32)) + eps)
    weights = _softmax_rows(rstd, dots, blocks, scale, rows)
    grad_normed = rstd[:, None] * grad_dots
    dlogits = weights * (grad_normed - tl.sum(weights * grad_normed, axis=0)[None, :])
    query_coefficient = scale * dlogits
    dot = tl.sum(weights * grad_normed + query_coefficient * rstd[:, None] * dots, axis=1)
    # Per row: ds_b = rstd_b * (sum_q w_bq g_q + c da_bq q_q) - rstd_b^2 dot_b / H * s_b.
    grad_coefficient = weights * rstd[:, None]
    query_term = query_coefficient * rstd[:, None]
    stack_coefficient = tl.math.div_rn(rstd * rstd * dot, width.to(tl.float32))
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        query = _chunk(query_ptr, 0, queries, width, cols, QUERIES)
        grad = _chunk(grad_ptr, pos, queries, width, cols, QUERIES)
        for row in range(0, blocks + 1):
            stack = _row(blocks_ptr, partial_ptr, pos, row, blocks, width, cols)
            dnormed = tl.sum(
                _pick(grad_coefficient, rows, row)[:, None] * grad + _pick(query_term, rows, row)[:, None] * query,
                axis=0,
            )
            dstack = dnormed - tl.sum(tl.where(rows == row, stack_coefficient, 0.0), axis=0) * stack
            if row < blocks:
                tl.store(
                    dblocks_ptr + (pos * blocks + row) * width + cols,
                    dstack.to(dblocks_ptr.dtype.element_ty),
                    mask=in_col,
                )
            else:
                tl.store(dpartial_ptr + pos * width + cols, dstack.to(dpartial_ptr.dtype.element_ty), mask=in_col)


def _query_lanes(count: int) -> int:
    return 1 if count == 1 else _MAX_QUERIES


class _BlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        lead, width = partial.shape[:-1], partial.shape[-1]
        blocks, count = block_states.shape[-2], queries.shape[0]
        if blocks + 1 > _MAX_ROWS or count > _MAX_QUERIES:
            raise ValueError(
                f"block_residual: {blocks} blocks and {count} queries exceed the kernel's {_MAX_ROWS - 1} and "
                f"{_MAX_QUERIES}; raise _MAX_ROWS / _MAX_QUERIES"
            )
        # Sized from the partial block: with no finished block, ``-1`` over an empty stack is ambiguous.
        partial = partial.reshape(-1, width).contiguous()
        block_states = block_states.reshape(partial.shape[0], blocks, width).contiguous()
        queries = queries.contiguous()
        # Allocated at its final shape, so the output is no view on either side of ``run_function``.
        out = torch.empty(*lead, count, width, device=partial.device, dtype=torch.float32)
        eps, scale = float(eps), float(width) ** -0.5
        if partial.shape[0]:
            _fwd_kernel[(partial.shape[0],)](
                block_states, partial, queries, out, blocks, width, count, eps, scale,
                ROWS=_MAX_ROWS, QUERIES=_query_lanes(count), BLOCK=_BLOCK,
            )  # fmt: skip
        ctx.save_for_backward(block_states, partial, queries)
        ctx.eps, ctx.scale, ctx.lead = eps, scale, lead
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        block_states, partial, queries = ctx.saved_tensors
        if ctx.needs_input_grad[2]:
            raise NotImplementedError(
                "block_residual: the kernel computes no gradient for trained residual queries; set "
                "HALO_INKLING2_RESIDUAL_KERNEL=0 to train them on the eager path."
            )
        blocks, width, count = block_states.shape[1], partial.shape[-1], queries.shape[0]
        grad_out = grad_out.reshape(-1, count, width).contiguous()
        dblocks, dpartial = torch.empty_like(block_states), torch.empty_like(partial)
        if partial.shape[0]:
            _bwd_kernel[(partial.shape[0],)](
                grad_out, block_states, partial, queries, dblocks, dpartial, blocks, width, count, ctx.eps,
                ctx.scale, ROWS=_MAX_ROWS, QUERIES=_query_lanes(count), BLOCK=_BLOCK,
            )  # fmt: skip
        lead = ctx.lead
        return dblocks.view(*lead, blocks, width), dpartial.view(*lead, width), None, None


def is_block_residual_input(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> bool:
    """Whether the kernel takes these: CUDA tensors of float dtypes it compiles for, block and query counts within
    its tile, and queries that train no gradient (the kernel computes none for them)."""
    return (
        partial.is_cuda
        and block_states.dtype in KERNEL_DTYPES
        and partial.dtype in KERNEL_DTYPES
        and block_states.shape[-2] + 1 <= _MAX_ROWS
        and queries.shape[0] <= _MAX_QUERIES
        and not (queries.requires_grad and torch.is_grad_enabled())
    )


def block_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., Q, H]`` fp32: each of the ``[Q, H]`` ``queries`` attends over ``block_states`` (``[..., B, H]``) and the
    ``partial`` block (``[..., H]``), each normalized by ``rsqrt(mean(x^2) + eps)``, with a softmax over the ``B + 1``
    rows and logits scaled by ``H^-0.5``."""
    return run_function(_BlockResidual, block_states, partial, queries, eps)


def warm_block_residual_kernels(device: torch.device, dtypes: tuple[torch.dtype, ...]) -> None:
    """Compile the forward and backward of both query variants (one, and up to four) for queries, block states and
    partial blocks of each of ``dtypes``: a run that casts its parameters holds the queries at the run dtype. Rank-local,
    no collective."""
    for count in (1, _MAX_QUERIES):
        for query_dtype in dtypes:
            queries = torch.zeros(count, 16, dtype=query_dtype, device=device)
            for block_dtype in dtypes:
                for partial_dtype in dtypes:
                    block_states = torch.zeros(1, 2, 16, dtype=block_dtype, device=device, requires_grad=True)
                    partial = torch.zeros(1, 16, dtype=partial_dtype, device=device, requires_grad=True)
                    out = block_residual(block_states, partial, queries, 1e-6)
                    torch.autograd.grad(out.sum(), (block_states, partial))
