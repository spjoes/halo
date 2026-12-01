"""Triton kernel for Inkling 2's block attention residual, as an autograd function: per position, the finished block
states and the partial block, each RMS-normalized without a weight, are attended by up to four learned queries with a
softmax over the blocks, ``out_q = sum_b softmax_b(n_b . q * H^-0.5) n_b`` for ``n_b = s_b * rsqrt(mean(s_b^2) + eps)``.
One program per position reads each block state twice and keeps no normalized copy; the backward recomputes the
scalars and writes each input gradient once. In fp32; the block count and width are runtime values."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# Block rows (finished blocks plus the partial one) and queries one program holds, powers of two as ``tl.arange``
# takes. Fixed, so a new block count compiles nothing; Inkling-2-Small's final residual reads 8 blocks and the partial.
_MAX_ROWS = 16
_MAX_QUERIES = 4
# Columns per chunk.
_BLOCK = 128
_KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_RUNTIME_INTS = ["blocks", "width", "queries"]


@triton.jit
def _rows_chunk(blocks_ptr, partial_ptr, pos, blocks, width, start, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    """The position's ``[ROWS, BLOCK]`` stack chunk in fp32: finished blocks, then the partial block, then zeros."""
    rows = tl.arange(0, ROWS)
    cols = start + tl.arange(0, BLOCK)
    in_col = cols < width
    from_blocks = (rows < blocks)[:, None] & in_col[None, :]
    stacked = tl.load(
        blocks_ptr + pos * blocks * width + rows[:, None] * width + cols[None, :], mask=from_blocks, other=0.0
    ).to(tl.float32)
    partial = tl.load(partial_ptr + pos * width + cols, mask=in_col, other=0.0).to(tl.float32)
    return tl.where((rows == blocks)[:, None], partial[None, :], stacked)


@triton.jit
def _queries_chunk(query_ptr, queries, width, start, QUERIES: tl.constexpr, BLOCK: tl.constexpr):
    lanes = tl.arange(0, QUERIES)
    cols = start + tl.arange(0, BLOCK)
    mask = (lanes < queries)[:, None] & (cols < width)[None, :]
    return tl.load(query_ptr + lanes[:, None] * width + cols[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _scalars(blocks_ptr, partial_ptr, query_ptr, pos, blocks, width, queries, eps, scale,
             ROWS: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    """Each row's rstd, and the softmax weights ``[ROWS, QUERIES]`` over the rows (zero on padding rows)."""
    squares = tl.zeros((ROWS,), dtype=tl.float32)
    dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        stack = _rows_chunk(blocks_ptr, partial_ptr, pos, blocks, width, start, ROWS, BLOCK)
        query = _queries_chunk(query_ptr, queries, width, start, QUERIES, BLOCK)
        squares += tl.sum(stack * stack, axis=1)
        dots += tl.sum(stack[:, None, :] * query[None, :, :], axis=2)
    rstd = tl.rsqrt(squares / width + eps)
    valid = tl.arange(0, ROWS) <= blocks
    logits = tl.where(valid[:, None], rstd[:, None] * dots * scale, float("-inf"))
    weights = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    weights = weights / tl.sum(weights, axis=0)[None, :]
    return rstd, weights, dots


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _fwd_kernel(blocks_ptr, partial_ptr, query_ptr, out_ptr, blocks, width, queries, eps, scale,
                ROWS: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    pos = tl.program_id(0).to(tl.int64)
    rstd, weights, dots = _scalars(
        blocks_ptr, partial_ptr, query_ptr, pos, blocks, width, queries, eps, scale, ROWS, QUERIES, BLOCK
    )
    # out_q = sum_b w_bq rstd_b s_b: the normalization folds into the weights.
    coefficient = weights * rstd[:, None]
    lanes = tl.arange(0, QUERIES)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        stack = _rows_chunk(blocks_ptr, partial_ptr, pos, blocks, width, start, ROWS, BLOCK)
        out = tl.sum(coefficient[:, :, None] * stack[:, None, :], axis=0)
        mask = (lanes < queries)[:, None] & (cols < width)[None, :]
        tl.store(out_ptr + pos * queries * width + lanes[:, None] * width + cols[None, :], out, mask=mask)


@triton.jit(do_not_specialize=_RUNTIME_INTS)
def _bwd_kernel(grad_ptr, blocks_ptr, partial_ptr, query_ptr, dblocks_ptr, dpartial_ptr, blocks, width, queries,
                eps, scale, ROWS: tl.constexpr, QUERIES: tl.constexpr, BLOCK: tl.constexpr):  # fmt: skip
    # With n_b = r_b s_b, a_bq = c n_b . q_q, w = softmax_b(a), out_q = sum_b w_bq n_b and g_q = dL/dout_q:
    #   gn_bq = g_q . n_b,  da_bq = w_bq (gn_bq - sum_b' w_b'q gn_b'q),
    #   dn_b = sum_q (w_bq g_q + c da_bq q_q),   dot_b = dn_b . n_b = sum_q (w_bq gn_bq + c da_bq (n_b . q_q)),
    #   ds_b = r_b dn_b - r_b^2 s_b dot_b / H.
    pos = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, QUERIES)
    squares = tl.zeros((ROWS,), dtype=tl.float32)
    dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    grad_dots = tl.zeros((ROWS, QUERIES), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        stack = _rows_chunk(blocks_ptr, partial_ptr, pos, blocks, width, start, ROWS, BLOCK)
        query = _queries_chunk(query_ptr, queries, width, start, QUERIES, BLOCK)
        mask = (lanes < queries)[:, None] & (cols < width)[None, :]
        grad = tl.load(
            grad_ptr + pos * queries * width + lanes[:, None] * width + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        squares += tl.sum(stack * stack, axis=1)
        dots += tl.sum(stack[:, None, :] * query[None, :, :], axis=2)
        grad_dots += tl.sum(stack[:, None, :] * grad[None, :, :], axis=2)
    rstd = tl.rsqrt(squares / width + eps)
    valid = tl.arange(0, ROWS) <= blocks
    logits = tl.where(valid[:, None], rstd[:, None] * dots * scale, float("-inf"))
    weights = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    weights = weights / tl.sum(weights, axis=0)[None, :]
    grad_normed = rstd[:, None] * grad_dots
    dlogits = weights * (grad_normed - tl.sum(weights * grad_normed, axis=0)[None, :])
    query_coefficient = scale * dlogits
    dot = tl.sum(weights * grad_normed + query_coefficient * rstd[:, None] * dots, axis=1)
    rows = tl.arange(0, ROWS)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < width
        stack = _rows_chunk(blocks_ptr, partial_ptr, pos, blocks, width, start, ROWS, BLOCK)
        query = _queries_chunk(query_ptr, queries, width, start, QUERIES, BLOCK)
        mask = (lanes < queries)[:, None] & in_col[None, :]
        grad = tl.load(
            grad_ptr + pos * queries * width + lanes[:, None] * width + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        dnormed = tl.sum(weights[:, :, None] * grad[None, :, :] + query_coefficient[:, :, None] * query[None, :, :], 1)
        dstack = rstd[:, None] * dnormed - (rstd * rstd * dot / width)[:, None] * stack
        to_blocks = (rows < blocks)[:, None] & in_col[None, :]
        tl.store(
            dblocks_ptr + pos * blocks * width + rows[:, None] * width + cols[None, :],
            dstack.to(dblocks_ptr.dtype.element_ty),
            mask=to_blocks,
        )
        partial_grad = tl.sum(tl.where((rows == blocks)[:, None], dstack, 0.0), axis=0)
        tl.store(dpartial_ptr + pos * width + cols, partial_grad.to(dpartial_ptr.dtype.element_ty), mask=in_col)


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
        out = torch.empty(partial.shape[0], count, width, device=partial.device, dtype=torch.float32)
        eps, scale = float(eps), float(width) ** -0.5
        if partial.shape[0]:
            _fwd_kernel[(partial.shape[0],)](
                block_states, partial, queries, out, blocks, width, count, eps, scale,
                ROWS=_MAX_ROWS, QUERIES=_MAX_QUERIES, BLOCK=_BLOCK,
            )  # fmt: skip
        ctx.save_for_backward(block_states, partial, queries)
        ctx.eps, ctx.scale, ctx.lead = eps, scale, lead
        return out.view(*lead, count, width)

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
                ctx.scale, ROWS=_MAX_ROWS, QUERIES=_MAX_QUERIES, BLOCK=_BLOCK,
            )  # fmt: skip
        lead = ctx.lead
        return dblocks.view(*lead, blocks, width), dpartial.view(*lead, width), None, None


def is_block_residual_input(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor) -> bool:
    """Whether the kernel takes these: CUDA tensors of float dtypes it compiles for, block and query counts within
    its tile, and queries that train no gradient (the kernel computes none for them)."""
    return (
        partial.is_cuda
        and block_states.dtype in _KERNEL_DTYPES
        and partial.dtype in _KERNEL_DTYPES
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
    return _BlockResidual.apply(block_states, partial, queries, eps)


def warm_block_residual_kernels(device: torch.device, dtypes: tuple[torch.dtype, ...]) -> None:
    """Compile the forward and backward for block states and partial blocks of each pair of ``dtypes``. Rank-local, no
    collective."""
    queries = torch.zeros(2, 16, device=device)
    for block_dtype in dtypes:
        for partial_dtype in dtypes:
            block_states = torch.zeros(1, 2, 16, dtype=block_dtype, device=device, requires_grad=True)
            partial = torch.zeros(1, 16, dtype=partial_dtype, device=device, requires_grad=True)
            out = block_residual(block_states, partial, queries, 1e-6)
            torch.autograd.grad(out.sum(), (block_states, partial))
