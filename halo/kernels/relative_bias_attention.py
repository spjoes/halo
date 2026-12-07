"""Causal attention with compact relative logits in Triton, CUDA only: score (q, k) adds ``bias[q, q - k]`` inside the
relative extent, over grouped K/V heads, any row length, with a first key per query (its document or window) and a
valid flag per key. The forward returns the output and the softmax normalizer; the backward recomputes from the saved
inputs and writes each relative-logit gradient once, with no atomic, so a run is repeatable."""

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.kernels.function_forward import run_function
from halo.kernels.triton_launch import CachedLaunchKernel, aligned_contiguous, launching_on

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# ``tl.dot`` takes no operand under this many rows or lanes.
MIN_HEAD_DIM = 16
# Query rows and keys of one tile, for the forward and both backward kernels.
TILE = 64
WARPS = 4
# Two pipeline stages, not Triton's three: the smaller shared-memory footprint lets a second block share an SM.
STAGES = 2

_TILE = tl.constexpr(TILE)
_RCP_LN2 = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
# The first key of a row past the sequence end: no key reaches it.
_NO_KEY = tl.constexpr(1 << 30)
# The row count changes per call; specialized, each divisibility class of it would compile a binary.
_RUNTIME_ARGUMENTS = ("L", "H")


class AttentionBounds(NamedTuple):
    """Which keys each query reaches, as int32 tensors: ``first`` ``[batch, seq]``, the first key of each query;
    ``last`` ``[batch, seq]``, the last query whose first key is at or before each key; ``valid`` ``[batch, seq]``,
    nonzero for a real key; ``clean`` ``[batch]``, how many leading keys are valid."""

    first: torch.Tensor
    last: torch.Tensor
    valid: torch.Tensor
    clean: torch.Tensor


class RelativeLogits(NamedTuple):
    """The compact ``[B, H, L, rel_extent]`` relative logits as the product they are, ``states @ proj`` of ``states``
    ``[B, H, L, d_rel]`` and ``proj`` ``[d_rel, rel_extent]`` under ``autocast_dtype`` (None: autocast off). The
    attention multiplies them again in its backward rather than holding the product, ``rel_extent / d_rel`` times the
    bytes of ``states``."""

    states: torch.Tensor
    proj: torch.Tensor
    autocast_dtype: torch.dtype | None

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.states.shape[:-1], self.proj.shape[-1])

    def plane(self) -> torch.Tensor:
        """``states @ proj`` under the autocast state the factors were taken under, whatever the ambient one is."""
        enabled = self.autocast_dtype is not None
        with torch.autocast(self.states.device.type, dtype=self.autocast_dtype, enabled=enabled):
            return self.states @ self.proj


@triton.jit
def _skew(E: tl.constexpr):
    """Offset of ``bias[q0 + i, (q0 + i) - (n0 + j)]`` from ``bias[q0, q0 - n0]``: a constant per element, so each
    load's address is one base plus an immediate."""
    return tl.arange(0, _TILE)[:, None] * (E + 1) - tl.arange(0, _TILE)[None, :]


@triton.jit
def _distance(q0, n0):
    return (q0 - n0) + (tl.arange(0, _TILE)[:, None] - tl.arange(0, _TILE)[None, :])


@triton.jit
def _in_extent(q0, n0, L, E: tl.constexpr):
    """Which ``[query, key]`` cells of a tile pair hold a relative logit: a distance inside the extent, on a real row."""
    dist = _distance(q0, n0)
    return (dist >= 0) & (dist < E) & ((q0 + tl.arange(0, _TILE)) < L)[:, None]


@triton.jit
def _pair_bias(BB, q0, n0, L, E: tl.constexpr, MASKED: tl.constexpr):
    """fp32 ``[query, key]`` relative logits of one tile pair, zero outside the extent."""
    cells = BB + (q0 * (E + 1) - n0) + _skew(E)
    if MASKED:  # noqa: SIM108 - a static branch of the kernel, not a value
        bias = tl.load(cells, mask=_in_extent(q0, n0, L, E), other=0.0)
    else:
        bias = tl.load(cells)
    return bias.to(tl.float32)


@triton.jit
def _query_tile_scores(
    q,
    kT,
    BB,
    first_rows,
    VALIDB,
    q0,
    n0,
    L,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BIASED: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Log2-domain ``[query, key]`` scores of a tile pair, -inf where the query does not reach the key."""
    # The bias is loaded before the dot on purpose: Triton's layout propagation starts from the last anchor, and the
    # row reductions take the first layout that reaches them. Loaded after the dot, the bias's blocked layout wins and
    # the whole softmax is computed a second time in it.
    if BIASED:
        bias = _pair_bias(BB, q0, n0, L, E, MASKED)
    s = tl.dot(q, kT) * SCALE
    if BIASED:
        s += bias
    if MASKED:
        offs_m = q0 + tl.arange(0, _TILE)
        offs_n = n0 + tl.arange(0, _TILE)
        valid = tl.load(VALIDB + offs_n, mask=offs_n < L, other=0)
        visible = (offs_n[None, :] <= offs_m[:, None]) & (offs_n[None, :] >= first_rows[:, None])
        s = tl.where(visible & (valid[None, :] > 0), s, float("-inf"))
    return s * _RCP_LN2


@triton.jit
def _key_tile(BASE, n0, L, lane, D: tl.constexpr, MASKED: tl.constexpr):
    """``[_TILE, D]`` keys or values from ``n0``; a masked pair may reach past the sequence end, an unmasked one never."""
    offs_n = n0 + tl.arange(0, _TILE)
    cells = BASE + offs_n[:, None] * D + lane[None, :]
    if MASKED:  # noqa: SIM108 - a static branch of the kernel, not a value
        tile = tl.load(cells, mask=(offs_n < L)[:, None] & (lane < D)[None, :], other=0.0)
    else:
        tile = tl.load(cells)
    return tile


# A tile pair is BIASED when some score of it lies inside the relative extent, and MASKED when some score of it is not
# visible. Each of the four combinations has its own loop, so a pair pays only for what it needs: a pair past the
# extent loads no bias, and an unmasked pair loads its bias without a mask and skips the visibility test.
@triton.jit
def _query_tile_bounds(FIRSTB, clean, q0, L, E: tl.constexpr):
    """Key tiles of a query tile, in order: past the extent and masked ``[lo, p1)``, past it and unmasked
    ``[p1, p2)``, biased and masked ``[p2, p3)``, biased and unmasked ``[p3, p4)``, and the diagonal's, biased and
    masked, ``[p4, hi)``. A tile below ``lo`` holds no key the tile's queries reach."""
    last_row = tl.minimum(q0 + _TILE, L) - 1
    # Every key from this tile on is at or past the first key of every query of the query tile.
    unmasked_from = (tl.load(FIRSTB + last_row) + _TILE - 1) // _TILE
    hi = last_row // _TILE + 1
    # A tail tile's rows past the end, or an invalid key in reach, leave no pair unmasked.
    unmasked_from = tl.where((q0 + _TILE > L) | (clean <= last_row), hi, unmasked_from)
    # Held inside the row's tiles whatever the bounds hold, so a first key below zero reads no key before the row.
    lo = tl.minimum(tl.maximum(tl.load(FIRSTB + q0) // _TILE, 0), hi)
    extent_from = tl.maximum(q0 - E + 1, 0) // _TILE
    interior_from = (tl.maximum(q0 + _TILE - E, 0) + _TILE - 1) // _TILE
    diagonal = tl.minimum(hi, (q0 + 1) // _TILE)
    p1 = tl.minimum(tl.maximum(tl.minimum(unmasked_from, extent_from), lo), hi)
    p2 = tl.minimum(tl.maximum(extent_from, p1), hi)
    p4 = tl.maximum(diagonal, p2)
    p3 = tl.minimum(tl.maximum(tl.maximum(unmasked_from, interior_from), p2), p4)
    return lo, p1, p2, p3, p4, hi


@triton.jit
def _forward_block(
    q,
    KB,
    VB,
    BB,
    first_rows,
    VALIDB,
    lane,
    q0,
    n,
    L,
    acc,
    l_i,
    m_i,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BIASED: tl.constexpr,
    MASKED: tl.constexpr,
):
    n0 = n * _TILE
    k = _key_tile(KB, n0, L, lane, D, MASKED)
    s = _query_tile_scores(q, tl.trans(k), BB, first_rows, VALIDB, q0, n0, L, E, SCALE, BIASED, MASKED)
    m_new = tl.maximum(m_i, tl.max(s, 1))
    if MASKED:  # noqa: SIM108 - a static branch of the kernel, not a value
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_safe = m_new
    alpha = tl.math.exp2(m_i - m_safe)
    p = tl.math.exp2(s - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    v = _key_tile(VB, n0, L, lane, D, MASKED)
    acc = tl.dot(p.to(v.dtype), v, acc)
    return acc, l_i, m_new


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _forward_kernel(
    Q,
    K,
    V,
    BIAS,
    OUT,
    LSE,
    FIRST,
    VALID,
    CLEAN,
    L,
    H,
    D: tl.constexpr,
    E: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
):
    """Output and natural-log normalizer of one query tile. A query that reaches no key reads zeros and -inf."""
    q0 = tl.program_id(0) * _TILE
    bh = tl.program_id(1).to(tl.int64)
    batch = bh // H
    kvh = batch * (H // G) + (bh % H) // G
    offs_m = q0 + tl.arange(0, _TILE)
    lane = tl.arange(0, D)
    real = offs_m < L
    rows = bh * L * D + offs_m[:, None] * D + lane[None, :]
    row_cells = real[:, None] & (lane < D)[None, :]
    q = tl.load(Q + rows, mask=row_cells, other=0.0)
    KB = K + kvh * L * D
    VB = V + kvh * L * D
    BB = BIAS + bh * L * E
    FIRSTB = FIRST + batch * L
    VALIDB = VALID + batch * L
    first_rows = tl.load(FIRSTB + offs_m, mask=real, other=_NO_KEY)
    m_i = tl.full((_TILE,), float("-inf"), tl.float32)
    l_i = tl.zeros((_TILE,), tl.float32)
    acc = tl.zeros((_TILE, D), tl.float32)
    lo, p1, p2, p3, p4, hi = _query_tile_bounds(FIRSTB, tl.load(CLEAN + batch), q0, L, E)
    for n in range(lo, p1):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, first_rows, VALIDB, lane, q0, n, L, acc, l_i, m_i, D, E, SCALE, False, True
        )
    for n in range(p1, p2):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, first_rows, VALIDB, lane, q0, n, L, acc, l_i, m_i, D, E, SCALE, False, False
        )
    for n in range(p2, p3):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, first_rows, VALIDB, lane, q0, n, L, acc, l_i, m_i, D, E, SCALE, True, True
        )
    for n in range(p3, p4):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, first_rows, VALIDB, lane, q0, n, L, acc, l_i, m_i, D, E, SCALE, True, False
        )
    for n in range(p4, hi):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, first_rows, VALIDB, lane, q0, n, L, acc, l_i, m_i, D, E, SCALE, True, True
        )
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    tl.store(OUT + rows, acc.to(OUT.dtype.element_ty), mask=row_cells)
    tl.store(LSE + bh * L + offs_m, (m_i + tl.math.log2(l_safe)) * _LN2, mask=real)


@triton.jit
def _backward_q_block(
    q,
    do,
    lse2,
    delta,
    KB,
    VB,
    BB,
    DB,
    first_rows,
    VALIDB,
    lane,
    q0,
    n,
    L,
    dq,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BIASED: tl.constexpr,
    MASKED: tl.constexpr,
    BIAS_DTYPE,
):
    n0 = n * _TILE
    k = _key_tile(KB, n0, L, lane, D, MASKED)
    v = _key_tile(VB, n0, L, lane, D, MASKED)
    s = _query_tile_scores(q, tl.trans(k), BB, first_rows, VALIDB, q0, n0, L, E, SCALE, BIASED, MASKED)
    p = tl.math.exp2(s - lse2[:, None])
    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - delta[:, None])
    if BIASED:
        cells = DB + (q0 * (E + 1) - n0) + _skew(E)
        if MASKED:
            tl.store(cells, ds.to(BIAS_DTYPE), mask=_in_extent(q0, n0, L, E))
        else:
            tl.store(cells, ds.to(BIAS_DTYPE))
    return tl.dot(ds.to(k.dtype), k, dq)


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _backward_q_kernel(
    Q,
    K,
    V,
    BIAS,
    OUT,
    DOUT,
    LSE,
    DLSE,
    DQ,
    DBIAS,
    DELTA,
    FIRST,
    VALID,
    CLEAN,
    L,
    H,
    D: tl.constexpr,
    E: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
):
    """dQ and the relative-logit gradient of one query tile; also writes ``sum(out * dout) - dlse`` per query, which
    the key pass reads."""
    q0 = tl.program_id(0) * _TILE
    bh = tl.program_id(1).to(tl.int64)
    batch = bh // H
    kvh = batch * (H // G) + (bh % H) // G
    offs_m = q0 + tl.arange(0, _TILE)
    lane = tl.arange(0, D)
    real = offs_m < L
    rows = bh * L * D + offs_m[:, None] * D + lane[None, :]
    row_cells = real[:, None] & (lane < D)[None, :]
    q = tl.load(Q + rows, mask=row_cells, other=0.0)
    do = tl.load(DOUT + rows, mask=row_cells, other=0.0)
    out = tl.load(OUT + rows, mask=row_cells, other=0.0)
    delta = tl.sum(out.to(tl.float32) * do.to(tl.float32), 1)
    delta -= tl.load(DLSE + bh * L + offs_m, mask=real, other=0.0)
    tl.store(DELTA + bh * L + offs_m, delta, mask=real)
    lse = tl.load(LSE + bh * L + offs_m, mask=real, other=0.0)
    # A query that reached no key has lse -inf and every score -inf: its probabilities are zero.
    lse2 = tl.where(lse == float("-inf"), 0.0, lse) * _RCP_LN2
    KB = K + kvh * L * D
    VB = V + kvh * L * D
    BB = BIAS + bh * L * E
    DB = DBIAS + bh * L * E
    FIRSTB = FIRST + batch * L
    VALIDB = VALID + batch * L
    first_rows = tl.load(FIRSTB + offs_m, mask=real, other=_NO_KEY)
    dq = tl.zeros((_TILE, D), tl.float32)
    lo, p1, p2, p3, p4, hi = _query_tile_bounds(FIRSTB, tl.load(CLEAN + batch), q0, L, E)
    for n in range(lo, p1):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            first_rows,
            VALIDB,
            lane,
            q0,
            n,
            L,
            dq,
            D,
            E,
            SCALE,
            False,
            True,
            DBIAS.dtype.element_ty,
        )
    for n in range(p1, p2):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            first_rows,
            VALIDB,
            lane,
            q0,
            n,
            L,
            dq,
            D,
            E,
            SCALE,
            False,
            False,
            DBIAS.dtype.element_ty,
        )
    for n in range(p2, p3):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            first_rows,
            VALIDB,
            lane,
            q0,
            n,
            L,
            dq,
            D,
            E,
            SCALE,
            True,
            True,
            DBIAS.dtype.element_ty,
        )
    for n in range(p3, p4):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            first_rows,
            VALIDB,
            lane,
            q0,
            n,
            L,
            dq,
            D,
            E,
            SCALE,
            True,
            False,
            DBIAS.dtype.element_ty,
        )
    for n in range(p4, hi):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            first_rows,
            VALIDB,
            lane,
            q0,
            n,
            L,
            dq,
            D,
            E,
            SCALE,
            True,
            True,
            DBIAS.dtype.element_ty,
        )
    tl.store(DQ + rows, (dq * SCALE).to(DQ.dtype.element_ty), mask=row_cells)


@triton.jit
def _backward_k_block(
    k,
    v,
    valid,
    QB,
    DOB,
    LSEB,
    DELTAB,
    BB,
    FIRSTB,
    lane,
    n0,
    m,
    L,
    dk,
    dv,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    BIASED: tl.constexpr,
    MASKED: tl.constexpr,
):
    """One query step of a key tile. The planes are ``[key, query]``, as Hopper's dot wants 16 rows a warp."""
    q0 = m * _TILE
    offs_m = q0 + tl.arange(0, _TILE)
    rows = offs_m[:, None] * D + lane[None, :]
    if MASKED:
        real = offs_m < L
        row_cells = real[:, None] & (lane < D)[None, :]
        q = tl.load(QB + rows, mask=row_cells, other=0.0)
        do = tl.load(DOB + rows, mask=row_cells, other=0.0)
        lse = tl.load(LSEB + offs_m, mask=real, other=0.0)
        delta = tl.load(DELTAB + offs_m, mask=real, other=0.0)
    else:
        q = tl.load(QB + rows)
        do = tl.load(DOB + rows)
        lse = tl.load(LSEB + offs_m)
        delta = tl.load(DELTAB + offs_m)
    lse2 = tl.where(lse == float("-inf"), 0.0, lse) * _RCP_LN2
    if BIASED:
        # Loaded [query, key], along the bias rows, then transposed; before the dot, as in _query_tile_scores.
        bias = tl.trans(_pair_bias(BB, q0, n0, L, E, MASKED))
    s = tl.dot(k, tl.trans(q)) * SCALE
    if BIASED:
        s += bias
    if MASKED:
        offs_n = n0 + tl.arange(0, _TILE)
        first = tl.load(FIRSTB + offs_m, mask=offs_m < L, other=_NO_KEY)
        visible = (offs_m[None, :] >= offs_n[:, None]) & (first[None, :] <= offs_n[:, None])
        s = tl.where(visible & (valid[:, None] > 0), s, float("-inf"))
    p = tl.math.exp2(s * _RCP_LN2 - lse2[None, :])
    dv = tl.dot(p.to(do.dtype), do, dv)
    dp = tl.dot(v, tl.trans(do))
    ds = p * (dp - delta[None, :])
    dk = tl.dot(ds.to(q.dtype), q, dk)
    return dk, dv


@triton.jit(do_not_specialize=_RUNTIME_ARGUMENTS)
def _backward_k_kernel(
    Q,
    K,
    V,
    BIAS,
    DOUT,
    LSE,
    DELTA,
    DK,
    DV,
    FIRST,
    LAST,
    VALID,
    CLEAN,
    L,
    H,
    D: tl.constexpr,
    E: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
):
    """dK and dV of one key tile, summed over the query heads its K/V head serves. Query steps, in order: the
    diagonal's, biased and masked, ``[lo, p1)``, biased and unmasked ``[p1, p2)``, biased and masked ``[p2, p3)``, past
    the extent and unmasked ``[p3, p4)``, past it and masked ``[p4, hi)``."""
    n0 = tl.program_id(0) * _TILE
    bk = tl.program_id(1).to(tl.int64)
    kv_heads = H // G
    batch = bk // kv_heads
    first_head = batch * H + (bk % kv_heads) * G
    offs_n = n0 + tl.arange(0, _TILE)
    lane = tl.arange(0, D)
    cells = bk * L * D + offs_n[:, None] * D + lane[None, :]
    key_cells = (offs_n < L)[:, None] & (lane < D)[None, :]
    k = tl.load(K + cells, mask=key_cells, other=0.0)
    v = tl.load(V + cells, mask=key_cells, other=0.0)
    FIRSTB = FIRST + batch * L
    LASTB = LAST + batch * L
    valid = tl.load(VALID + batch * L + offs_n, mask=offs_n < L, other=0)
    dk = tl.zeros((_TILE, D), tl.float32)
    dv = tl.zeros((_TILE, D), tl.float32)
    last_key = tl.minimum(n0 + _TILE, L) - 1
    lo = n0 // _TILE
    # Held inside the row's tiles whatever the bounds hold, so a last query past the end reads no query after the row.
    hi = tl.minimum(tl.maximum(tl.load(LASTB + last_key) // _TILE + 1, lo), (L + _TILE - 1) // _TILE)
    # Every query tile before this one reaches every key of the tile, once past the diagonal.
    unmasked_until = (tl.load(LASTB + n0) + 1) // _TILE
    # A tail tile's keys past the end, or an invalid key in the tile, leave no pair unmasked.
    unmasked_until = tl.where((n0 + _TILE > L) | (tl.load(CLEAN + batch) <= last_key), lo, unmasked_until)
    # An unmasked pair loads whole query tiles, so none of them may be the row's ragged tail.
    unmasked_until = tl.minimum(unmasked_until, L // _TILE)
    below_diagonal = (n0 + 2 * _TILE - 2) // _TILE
    extent_until = (E + n0 + _TILE - 2) // _TILE + 1
    interior_until = (tl.maximum(E + n0, _TILE) - _TILE) // _TILE + 1
    p3 = tl.minimum(tl.maximum(extent_until, lo), hi)
    p1 = tl.minimum(tl.maximum(below_diagonal, lo), p3)
    p2 = tl.minimum(tl.maximum(tl.minimum(interior_until, unmasked_until), p1), p3)
    p4 = tl.minimum(tl.maximum(unmasked_until, p3), hi)
    for g in range(G):
        bh = first_head + g
        QB = Q + bh * L * D
        DOB = DOUT + bh * L * D
        LSEB = LSE + bh * L
        DELTAB = DELTA + bh * L
        BB = BIAS + bh * L * E
        for m in range(lo, p1):
            dk, dv = _backward_k_block(
                k, v, valid, QB, DOB, LSEB, DELTAB, BB, FIRSTB, lane, n0, m, L, dk, dv, D, E, SCALE, True, True
            )
        for m in range(p1, p2):
            dk, dv = _backward_k_block(
                k, v, valid, QB, DOB, LSEB, DELTAB, BB, FIRSTB, lane, n0, m, L, dk, dv, D, E, SCALE, True, False
            )
        for m in range(p2, p3):
            dk, dv = _backward_k_block(
                k, v, valid, QB, DOB, LSEB, DELTAB, BB, FIRSTB, lane, n0, m, L, dk, dv, D, E, SCALE, True, True
            )
        for m in range(p3, p4):
            dk, dv = _backward_k_block(
                k, v, valid, QB, DOB, LSEB, DELTAB, BB, FIRSTB, lane, n0, m, L, dk, dv, D, E, SCALE, False, False
            )
        for m in range(p4, hi):
            dk, dv = _backward_k_block(
                k, v, valid, QB, DOB, LSEB, DELTAB, BB, FIRSTB, lane, n0, m, L, dk, dv, D, E, SCALE, False, True
            )
    tl.store(DV + cells, dv.to(DV.dtype.element_ty), mask=key_cells)
    tl.store(DK + cells, (dk * SCALE).to(DK.dtype.element_ty), mask=key_cells)


KERNELS = (_forward_kernel, _backward_q_kernel, _backward_k_kernel)
_forward, _backward_q, _backward_k = (
    CachedLaunchKernel(kernel, num_warps=WARPS, num_stages=STAGES) for kernel in KERNELS
)


def supports_relative_bias_attention(query: torch.Tensor, kv_heads: int) -> bool:
    """Whether the kernels serve a ``[B, H, L, D]`` query over ``kv_heads`` K/V heads: CUDA, 16-bit, a power-of-two
    head_dim ``tl.dot`` takes, heads in whole K/V groups, and at least one token. The query alone decides: every other
    tensor of a call it admits must then fit it, which :func:`relative_bias_attention` checks."""
    _, heads, length, dim = query.shape
    return (
        query.is_cuda
        and query.dtype in SUPPORTED_DTYPES
        and length > 0
        and dim >= MIN_HEAD_DIM
        and dim & (dim - 1) == 0
        and kv_heads > 0
        and heads % kv_heads == 0
    )


def build_attention_bounds(first: torch.Tensor, padding_mask: torch.Tensor | None) -> AttentionBounds:
    """The bounds of ``first``, the ``[batch, seq]`` first key of each query, non-decreasing along a row and never past
    its query, and of the ``[batch, seq]`` ``padding_mask`` (None: every key valid). Raises ``ValueError`` on a mask
    of another shape."""
    batch, length = first.shape
    if padding_mask is not None and padding_mask.shape != (batch, length):
        raise ValueError(
            f"build_attention_bounds takes a [batch, seq] padding mask for {(batch, length)} first keys, got "
            f"{tuple(padding_mask.shape)}; expand a mask shared by the rows to the batch"
        )
    first = first.to(torch.int32).contiguous()
    keys = torch.arange(length, device=first.device, dtype=torch.int32).expand(batch, -1).contiguous()
    last = (torch.searchsorted(first, keys, right=True) - 1).to(torch.int32)
    if padding_mask is None:
        valid = torch.ones_like(first)
        clean = torch.full((batch,), length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32).contiguous()
        clean = valid.cumprod(dim=-1).sum(dim=-1, dtype=torch.int32)
    return AttentionBounds(first, last, valid, clean)


def build_relative_logits(states: torch.Tensor, proj: torch.Tensor) -> RelativeLogits:
    """``states @ proj`` as :class:`RelativeLogits`, under the ambient autocast state of ``states``' device."""
    device_type = states.device.type
    autocast_dtype = torch.get_autocast_dtype(device_type) if torch.is_autocast_enabled(device_type) else None
    return RelativeLogits(states, proj, autocast_dtype)


class _RelativeBiasAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, first, last, valid, clean, scale, logits=None):
        batch, heads, length, dim = q.shape
        q, k, v, bias = (aligned_contiguous(t) for t in (q, k, v, bias))
        out = torch.empty_like(q)
        lse = torch.empty(batch, heads, length, dtype=torch.float32, device=q.device)
        with launching_on(q.device):
            _forward[(triton.cdiv(length, TILE), batch * heads)](
                q, k, v, bias, out, lse, first, valid, clean, length, heads,
                dim, bias.shape[-1], heads // k.shape[1], scale,
            )  # fmt: skip
        # Where ``bias`` is ``logits``' product, the factors are kept in its place.
        held = (bias, None, None) if logits is None else (None, logits.states, logits.proj)
        ctx.save_for_backward(q, k, v, out, lse, first, last, valid, clean, *held)
        ctx.autocast_dtype = None if logits is None else logits.autocast_dtype
        ctx.scale = scale
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dlse):
        q, k, v, out, lse, first, last, valid, clean, bias, states, proj = ctx.saved_tensors
        if bias is None:
            # Grad on, as in the forward: whether matmul folds the batch into one GEMM reads whether its second operand
            # requires grad, which an autocast cast decides by the grad mode.
            with torch.enable_grad():
                bias = aligned_contiguous(RelativeLogits(states, proj, ctx.autocast_dtype).plane().detach())
        batch, heads, length, dim = q.shape
        extent, groups, scale = bias.shape[-1], heads // k.shape[1], ctx.scale
        dout = torch.zeros_like(out) if dout is None else aligned_contiguous(dout)
        dlse = torch.zeros_like(lse) if dlse is None else aligned_contiguous(dlse)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)
        # A tile pair no query reaches is never visited, so its relative logits keep this zero.
        dbias = torch.zeros_like(bias)
        with launching_on(q.device):
            _backward_q[(triton.cdiv(length, TILE), batch * heads)](
                q, k, v, bias, out, dout, lse, dlse, dq, dbias, delta, first, valid, clean, length, heads,
                dim, extent, groups, scale,
            )  # fmt: skip
            _backward_k[(triton.cdiv(length, TILE), batch * k.shape[1])](
                q, k, v, bias, dout, lse, delta, dk, dv, first, last, valid, clean, length, heads,
                dim, extent, groups, scale,
            )  # fmt: skip
        return dq, dk, dv, dbias, None, None, None, None, None, None


def _validate_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, position_bias: torch.Tensor, bounds: AttentionBounds
) -> None:
    """Raises ``ValueError`` unless every tensor has the rank, extent, dtype, device and storage the kernels index it
    with: they read raw pointers, so a short, strided or expanded tensor would be read past its end or out of order.
    Query, key, value and logits may be strided, the launch copying them contiguous; the bounds may not."""
    if not query.dim() == key.dim() == value.dim() == position_bias.dim() == 4:
        raise ValueError(
            f"relative_bias_attention takes a [B, H, L, D] query, [B, KV, L, D] key and value and [B, H, L, "
            f"rel_extent] relative logits, got {query.dim()}-, {key.dim()}-, {value.dim()}- and "
            f"{position_bias.dim()}-dimensional tensors; pass each with all four dimensions"
        )
    batch, heads, length, dim = query.shape
    key_shape, bias_shape = key.shape, position_bias.shape
    kv_heads = key_shape[1]
    if not supports_relative_bias_attention(query, kv_heads):
        raise ValueError(
            f"relative_bias_attention takes a CUDA bf16 or fp16 query with a power-of-two head_dim of at least "
            f"{MIN_HEAD_DIM} and heads in whole K/V groups, got {tuple(query.shape)} {query.dtype} on {query.device} "
            f"over {kv_heads} K/V heads; run this call on FlexAttention (HALO_INKLING2_RELATIVE_KERNEL=0)"
        )
    kv_shape = (batch, kv_heads, length, dim)
    if key_shape != kv_shape or value.shape != kv_shape or bias_shape[:3] != (batch, heads, length):
        raise ValueError(
            f"relative_bias_attention indexes key and value as {kv_shape} and the relative logits as "
            f"{(batch, heads, length, 'rel_extent')} for a {tuple(query.shape)} query, got {tuple(key.shape)}, "
            f"{tuple(value.shape)} and {tuple(position_bias.shape)}; pass tensors of the query's batch and length"
        )
    dtype, device = query.dtype, query.device
    if not key.dtype == value.dtype == position_bias.dtype == dtype:
        raise ValueError(
            f"relative_bias_attention reads key, value and relative logits at the query's dtype {dtype}, got "
            f"{key.dtype}, {value.dtype} and {position_bias.dtype}; cast them to it, or run this call on FlexAttention "
            f"(HALO_INKLING2_RELATIVE_KERNEL=0)"
        )
    first, last, valid, clean = bounds
    rows = (batch, length)
    if first.shape != rows or last.shape != rows or valid.shape != rows or clean.shape != (batch,):
        raise ValueError(
            f"relative_bias_attention reads [batch, seq] first, last and valid bounds and a [batch] clean count for "
            f"{rows} rows, got {tuple(first.shape)}, {tuple(last.shape)}, {tuple(valid.shape)} and "
            f"{tuple(clean.shape)}; build them with build_attention_bounds from this batch's first keys and mask"
        )
    if not (first.is_contiguous() and last.is_contiguous() and valid.is_contiguous() and clean.is_contiguous()):
        raise ValueError(
            "relative_bias_attention indexes each bounds tensor as contiguous storage of its shape, and an expanded "
            "or strided one holds fewer or reordered elements; pass the tensors build_attention_bounds returns, or "
            "their .contiguous() copies"
        )
    if not first.dtype == last.dtype == valid.dtype == clean.dtype == torch.int32:
        raise ValueError(
            f"relative_bias_attention reads int32 bounds, got {first.dtype}, {last.dtype}, {valid.dtype} and "
            f"{clean.dtype}; build them with build_attention_bounds, or cast with .to(torch.int32)"
        )
    if not (
        key.device == device
        and value.device == device
        and position_bias.device == device
        and first.device == device
        and last.device == device
        and valid.device == device
        and clean.device == device
    ):
        others = (key, value, position_bias, first, last, valid, clean)
        raise ValueError(
            f"relative_bias_attention launches on the query's device {device} and reads every tensor there, got "
            f"{[str(t.device) for t in others]}; move key, value, relative logits and bounds with .to(query.device)"
        )


def relative_bias_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor | RelativeLogits,
    bounds: AttentionBounds,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)`` for ``query`` ``[B, H, L, D]``, ``key``/``value`` ``[B, KV, L, D]`` and ``position_bias``, the
    compact ``[B, H, L, rel_extent]`` logits or :class:`RelativeLogits` (the backward then multiplies them again
    instead of holding them), all of one 16-bit dtype on one CUDA device, which need not be the current one: query q
    reaches the valid keys from ``bounds.first[b, q]`` to q, and score (q, k) adds ``position_bias[b, h, q, q - k]``
    where ``q - k < rel_extent``. ``bounds`` are :func:`build_attention_bounds`'s, whose ``first`` is non-decreasing
    along a row and never past its query. ``lse`` is the fp32 natural-log softmax normalizer per query; a query that
    reaches no key has zeros and -inf. Raises ``ValueError`` on a query :func:`supports_relative_bias_attention`
    refuses, on a key, value, logits or bounds tensor of another rank, extent, dtype, device or storage than the
    kernels index, and on a ``scale`` that is a tensor."""
    if isinstance(scale, torch.Tensor):
        raise ValueError(
            "relative_bias_attention compiles the scale into the kernels and takes a Python float; a tensor scale "
            "would be read back from its device on every call, so pass scale.item() once"
        )
    logits = position_bias if isinstance(position_bias, RelativeLogits) else None
    plane = position_bias if logits is None else logits.plane()
    _validate_inputs(query, key, value, plane, bounds)
    return run_function(_RelativeBiasAttention, query, key, value, plane, *bounds, float(scale), logits)


def warm_relative_bias_kernels(
    device: torch.device, dtype: torch.dtype, heads: int, kv_heads: int, head_dim: int, extent: int, scale: float
) -> None:
    """Compile the forward and both backward kernels of one attention signature; the row length, the batch and the
    bounds are runtime arguments of one binary. Rank-local; the caller fences it."""
    length = TILE + 1
    query = torch.zeros(1, heads, length, head_dim, dtype=dtype, device=device, requires_grad=True)
    key, value = (torch.zeros(1, kv_heads, length, head_dim, dtype=dtype, device=device) for _ in range(2))
    bias = torch.zeros(1, heads, length, extent, dtype=dtype, device=device)
    first = torch.zeros(1, length, dtype=torch.int32, device=device)
    out, lse = relative_bias_attention(query, key, value, bias, build_attention_bounds(first, None), scale)
    torch.autograd.grad(out.float().sum() + lse.sum(), query)
