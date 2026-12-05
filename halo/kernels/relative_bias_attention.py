"""Gated trial: causal attention with Inkling 2's relative bias as hand-written Triton kernels: forward (out + lse),
backward (dq, dk, dv, dbias). GQA, optional sliding window. No documents, padding or sinks; the row length must be a
multiple of every tile. The bias is the compact [B, H, Q, E] tensor: score (q, k) adds bias[q, q - k] where
0 <= q - k < E.

A tile pair is one of three kinds, each with its own loop, so a pair pays only for what it needs: FAR (every distance
at or past E: no bias code), INTERIOR (every score visible and in the band: one unmasked bias load, no mask) and EDGE
(the diagonal and the band's far end: masked load, masked scores). Pairs outside causality or the window are never
visited. dbias[q, d] is written by exactly one (q, k) pair, so it takes no atomics."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction

RCP_LN2 = tl.constexpr(1.4426950408889634)
LN2 = tl.constexpr(0.6931471805599453)
FAR = tl.constexpr(0)
EDGE = tl.constexpr(1)
INTERIOR = tl.constexpr(2)
_RUNTIME = ["L", "H"]


class Tile(NamedTuple):
    rows: int  # query rows of a tile
    keys: int  # keys of a tile
    warps: int
    stages: int


class Config(NamedTuple):
    """Picked from the H200 sweep in notes/out/h200-relattn2.log. Two pipeline stages beat three by a third; the
    likely reason, not verified, is that the smaller shared-memory footprint lets two blocks share an SM."""

    forward: Tile = Tile(64, 64, 4, 2)
    backward_q: Tile = Tile(64, 64, 4, 2)
    backward_k: Tile = Tile(64, 64, 4, 2)
    use_bias: bool = True


DEFAULT_CONFIG = Config()
# A row the kernels take is a multiple of every tile of the default config.
TILE = math.lcm(*(side for tile in DEFAULT_CONFIG[:3] for side in tile[:2]))
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit
def _skew(BM: tl.constexpr, BN: tl.constexpr, E: tl.constexpr):
    """Offset of bias[q0 + i, (q0 + i) - (n0 + j)] from bias[q0, q0 - n0]: a constant per element, so the address of
    each load is one base plus an immediate."""
    return tl.arange(0, BM)[:, None] * (E + 1) - tl.arange(0, BN)[None, :]


@triton.jit
def _distance(q0, n0, BM: tl.constexpr, BN: tl.constexpr):
    return (q0 - n0) + (tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :])


@triton.jit
def _pair_bias(BB, q0, n0, BM: tl.constexpr, BN: tl.constexpr, E: tl.constexpr, KIND: tl.constexpr):
    """fp32 [BM, BN] bias of one tile pair, zero outside the band."""
    cells = BB + (q0 * (E + 1) - n0) + _skew(BM, BN, E)
    if KIND == INTERIOR:
        bias = tl.load(cells)
    else:
        dist = _distance(q0, n0, BM, BN)
        bias = tl.load(cells, mask=(dist >= 0) & (dist < E), other=0.0)
    return bias.to(tl.float32)


@triton.jit
def _masked(s, dist, W: tl.constexpr, KIND: tl.constexpr):
    """Scores with -inf outside causality and the window; ``dist`` is the pair's distance plane in s's orientation."""
    if KIND == EDGE:
        if W > 0:  # noqa: SIM108 - a static branch of the kernel, not a value
            s = tl.where((dist >= 0) & (dist < W), s, float("-inf"))
        else:
            s = tl.where(dist >= 0, s, float("-inf"))
    elif KIND == FAR and W > 0:
        s = tl.where(dist < W, s, float("-inf"))
    return s


@triton.jit
def _tile_scores(
    q,
    kT,
    BB,
    q0,
    n0,
    BM: tl.constexpr,
    BN: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    USE_BIAS: tl.constexpr,
):
    """Log2-domain scores [BM, BN] of a tile pair, -inf where masked."""
    # The bias is loaded before the dot on purpose: Triton's layout propagation starts from the last anchor, and the
    # row reductions take the first layout that reaches them. Loaded after the dot, the bias's blocked layout wins and
    # the whole softmax is computed a second time in it.
    if KIND != FAR and USE_BIAS:
        bias = _pair_bias(BB, q0, n0, BM, BN, E, KIND)
    s = tl.dot(q, kT) * SCALE
    if KIND != FAR and USE_BIAS:
        s += bias
    s = _masked(s, _distance(q0, n0, BM, BN), W, KIND)
    return s * RCP_LN2


@triton.jit
def _query_tile_bounds(q0, BM: tl.constexpr, BN: tl.constexpr, E: tl.constexpr, W: tl.constexpr, X: tl.constexpr):
    """Key tiles of a query tile: FAR [lo, mid), EDGE [mid, a), INTERIOR [a, b), EDGE [b, hi). X = min(E, window)."""
    lo = 0
    if W > 0:
        lo = tl.maximum(q0 - (W - 1), 0) // BN
    hi = (q0 + BM - 1) // BN + 1
    mid = tl.maximum(lo, tl.maximum(q0 - E + 1, 0) // BN)
    b = tl.minimum(hi, (q0 + 1) // BN)
    a = tl.minimum(b, tl.maximum(mid, (tl.maximum(q0 + BM - X, 0) + BN - 1) // BN))
    return lo, mid, a, b, hi


@triton.jit
def _forward_block(
    q,
    KB,
    VB,
    BB,
    lane,
    q0,
    n,
    acc,
    l_i,
    m_i,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    USE_BIAS: tl.constexpr,
):
    n0 = n * BN
    offs_n = n0 + tl.arange(0, BN)
    k = tl.load(KB + offs_n[:, None] * D + lane[None, :])
    s = _tile_scores(q, tl.trans(k), BB, q0, n0, BM, BN, E, W, SCALE, KIND, USE_BIAS)
    m_new = tl.maximum(m_i, tl.max(s, 1))
    if KIND == INTERIOR:  # noqa: SIM108 - a static branch of the kernel, not a value
        m_safe = m_new
    else:
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.math.exp2(m_i - m_safe)
    p = tl.math.exp2(s - m_safe[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    v = tl.load(VB + offs_n[:, None] * D + lane[None, :])
    acc = tl.dot(p.to(v.dtype), v, acc)
    return acc, l_i, m_new


@triton.jit(do_not_specialize=_RUNTIME)
def _forward_kernel(
    Q,
    K,
    V,
    BIAS,
    OUT,
    LSE,
    L,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    X: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    USE_BIAS: tl.constexpr,
):
    q0 = tl.program_id(0) * BM
    bh = tl.program_id(1).to(tl.int64)
    kvh = (bh // H) * (H // G) + (bh % H) // G
    offs_m = q0 + tl.arange(0, BM)
    lane = tl.arange(0, D)
    q = tl.load(Q + bh * L * D + offs_m[:, None] * D + lane[None, :])
    KB = K + kvh * L * D
    VB = V + kvh * L * D
    BB = BIAS + bh * L * E
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    lo, mid, a, b, hi = _query_tile_bounds(q0, BM, BN, E, W, X)
    for n in range(lo, mid):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, lane, q0, n, acc, l_i, m_i, BM, BN, D, E, W, SCALE, FAR, USE_BIAS
        )
    for n in range(mid, a):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, lane, q0, n, acc, l_i, m_i, BM, BN, D, E, W, SCALE, EDGE, USE_BIAS
        )
    for n in range(a, b):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, lane, q0, n, acc, l_i, m_i, BM, BN, D, E, W, SCALE, INTERIOR, USE_BIAS
        )
    for n in range(b, hi):
        acc, l_i, m_i = _forward_block(
            q, KB, VB, BB, lane, q0, n, acc, l_i, m_i, BM, BN, D, E, W, SCALE, EDGE, USE_BIAS
        )
    acc = acc / l_i[:, None]
    tl.store(OUT + bh * L * D + offs_m[:, None] * D + lane[None, :], acc.to(OUT.dtype.element_ty))
    tl.store(LSE + bh * L + offs_m, (m_i + tl.math.log2(l_i)) * LN2)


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
    lane,
    q0,
    n,
    dq,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    USE_BIAS: tl.constexpr,
    BIAS_DTYPE,
):
    n0 = n * BN
    offs_n = n0 + tl.arange(0, BN)
    k = tl.load(KB + offs_n[:, None] * D + lane[None, :])
    v = tl.load(VB + offs_n[:, None] * D + lane[None, :])
    s = _tile_scores(q, tl.trans(k), BB, q0, n0, BM, BN, E, W, SCALE, KIND, USE_BIAS)
    p = tl.math.exp2(s - lse2[:, None])
    dp = tl.dot(do, tl.trans(v))
    ds = p * (dp - delta[:, None])
    if KIND != FAR and USE_BIAS:
        cells = DB + (q0 * (E + 1) - n0) + _skew(BM, BN, E)
        if KIND == INTERIOR:
            tl.store(cells, ds.to(BIAS_DTYPE))
        else:
            dist = _distance(q0, n0, BM, BN)
            tl.store(cells, ds.to(BIAS_DTYPE), mask=(dist >= 0) & (dist < E))
    return tl.dot(ds.to(k.dtype), k, dq)


@triton.jit(do_not_specialize=_RUNTIME)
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
    L,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    X: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    USE_BIAS: tl.constexpr,
    HAS_DLSE: tl.constexpr,
):
    """dQ and dBias of one query tile; also writes delta = sum(out * dout) - dlse for the key pass."""
    q0 = tl.program_id(0) * BM
    bh = tl.program_id(1).to(tl.int64)
    kvh = (bh // H) * (H // G) + (bh % H) // G
    offs_m = q0 + tl.arange(0, BM)
    lane = tl.arange(0, D)
    rows = bh * L * D + offs_m[:, None] * D + lane[None, :]
    q = tl.load(Q + rows)
    do = tl.load(DOUT + rows)
    delta = tl.sum(tl.load(OUT + rows).to(tl.float32) * do.to(tl.float32), 1)
    if HAS_DLSE:
        delta -= tl.load(DLSE + bh * L + offs_m)
    tl.store(DELTA + bh * L + offs_m, delta)
    lse2 = tl.load(LSE + bh * L + offs_m) * RCP_LN2
    KB = K + kvh * L * D
    VB = V + kvh * L * D
    BB = BIAS + bh * L * E
    DB = DBIAS + bh * L * E
    dq = tl.zeros((BM, D), tl.float32)
    lo, mid, a, b, hi = _query_tile_bounds(q0, BM, BN, E, W, X)
    for n in range(lo, mid):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            lane,
            q0,
            n,
            dq,
            BM,
            BN,
            D,
            E,
            W,
            SCALE,
            FAR,
            USE_BIAS,
            DBIAS.dtype.element_ty,
        )
    for n in range(mid, a):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            lane,
            q0,
            n,
            dq,
            BM,
            BN,
            D,
            E,
            W,
            SCALE,
            EDGE,
            USE_BIAS,
            DBIAS.dtype.element_ty,
        )
    for n in range(a, b):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            lane,
            q0,
            n,
            dq,
            BM,
            BN,
            D,
            E,
            W,
            SCALE,
            INTERIOR,
            USE_BIAS,
            DBIAS.dtype.element_ty,
        )
    for n in range(b, hi):
        dq = _backward_q_block(
            q,
            do,
            lse2,
            delta,
            KB,
            VB,
            BB,
            DB,
            lane,
            q0,
            n,
            dq,
            BM,
            BN,
            D,
            E,
            W,
            SCALE,
            EDGE,
            USE_BIAS,
            DBIAS.dtype.element_ty,
        )
    tl.store(DQ + rows, (dq * SCALE).to(DQ.dtype.element_ty))


@triton.jit
def _backward_k_block(
    k,
    v,
    QB,
    DOB,
    LSEB,
    DELTAB,
    BB,
    lane,
    n0,
    m,
    dk,
    dv,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    SCALE: tl.constexpr,
    KIND: tl.constexpr,
    USE_BIAS: tl.constexpr,
):
    """One query step of a key tile. The planes are [BN, BM], keys on the rows, as Hopper's dot wants 16 rows a warp."""
    q0 = m * BM
    offs_m = q0 + tl.arange(0, BM)
    rows = offs_m[:, None] * D + lane[None, :]
    q = tl.load(QB + rows)
    do = tl.load(DOB + rows)
    lse2 = tl.load(LSEB + offs_m) * RCP_LN2
    delta = tl.load(DELTAB + offs_m)
    if KIND != FAR and USE_BIAS:
        # Loaded [BM, BN], along the bias rows, then transposed; before the dot, as in _tile_scores.
        bias = tl.trans(_pair_bias(BB, q0, n0, BM, BN, E, KIND))
    s = tl.dot(k, tl.trans(q)) * SCALE
    if KIND != FAR and USE_BIAS:
        s += bias
    s = _masked(s, (q0 - n0) + (tl.arange(0, BM)[None, :] - tl.arange(0, BN)[:, None]), W, KIND)
    p = tl.math.exp2(s * RCP_LN2 - lse2[None, :])
    dv = tl.dot(p.to(do.dtype), do, dv)
    dp = tl.dot(v, tl.trans(do))
    ds = p * (dp - delta[None, :])
    dk = tl.dot(ds.to(q.dtype), q, dk)
    return dk, dv


@triton.jit(do_not_specialize=_RUNTIME)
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
    L,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    X: tl.constexpr,
    G: tl.constexpr,
    SCALE: tl.constexpr,
    USE_BIAS: tl.constexpr,
):
    """dK and dV of one key tile, summed over the query heads its K/V head serves. Query steps: EDGE [lo, a),
    INTERIOR [a, b), EDGE [b, mid), FAR [mid, hi)."""
    n0 = tl.program_id(0) * BN
    bk = tl.program_id(1).to(tl.int64)
    kv_heads = H // G
    first_head = (bk // kv_heads) * H + (bk % kv_heads) * G
    offs_n = n0 + tl.arange(0, BN)
    lane = tl.arange(0, D)
    cells = bk * L * D + offs_n[:, None] * D + lane[None, :]
    k = tl.load(K + cells)
    v = tl.load(V + cells)
    dk = tl.zeros((BN, D), tl.float32)
    dv = tl.zeros((BN, D), tl.float32)
    lo = n0 // BM
    hi = L // BM
    if W > 0:
        hi = tl.minimum(hi, (n0 + BN + W - 2) // BM + 1)
    mid = tl.minimum(hi, (E + n0 + BN - 2) // BM + 1)
    a = tl.minimum(mid, (n0 + BN + BM - 2) // BM)
    b = tl.minimum(mid, tl.maximum(a, (tl.maximum(X + n0, BM) - BM) // BM + 1))
    for g in range(G):
        bh = first_head + g
        QB = Q + bh * L * D
        DOB = DOUT + bh * L * D
        LSEB = LSE + bh * L
        DELTAB = DELTA + bh * L
        BB = BIAS + bh * L * E
        for m in range(lo, a):
            dk, dv = _backward_k_block(
                k, v, QB, DOB, LSEB, DELTAB, BB, lane, n0, m, dk, dv, BM, BN, D, E, W, SCALE, EDGE, USE_BIAS
            )
        for m in range(a, b):
            dk, dv = _backward_k_block(
                k, v, QB, DOB, LSEB, DELTAB, BB, lane, n0, m, dk, dv, BM, BN, D, E, W, SCALE, INTERIOR, USE_BIAS
            )
        for m in range(b, mid):
            dk, dv = _backward_k_block(
                k, v, QB, DOB, LSEB, DELTAB, BB, lane, n0, m, dk, dv, BM, BN, D, E, W, SCALE, EDGE, USE_BIAS
            )
        for m in range(mid, hi):
            dk, dv = _backward_k_block(
                k, v, QB, DOB, LSEB, DELTAB, BB, lane, n0, m, dk, dv, BM, BN, D, E, W, SCALE, FAR, USE_BIAS
            )
    tl.store(DV + cells, dv.to(DV.dtype.element_ty))
    tl.store(DK + cells, (dk * SCALE).to(DK.dtype.element_ty))


class _Launch:
    """Launches a kernel with every parameter positional. After the first launch of a specialization (dtype,
    constexprs, warps, stages; pointers are 16-byte aligned and the runtime ints unspecialized) it calls the compiled
    kernel's launcher directly, as halo.kernels.triton_launch does on Triton 3.6."""

    def __init__(self, fn, constexprs: int) -> None:
        self.fn = fn
        self.constexprs = constexprs
        self.compiled: dict[tuple, object] = {}

    def __call__(self, grid: tuple[int, int], args: tuple, tile: Tile) -> None:
        fn = self.fn
        if not isinstance(fn, JITFunction):  # TRITON_INTERPRET=1
            fn[grid](*args)
            return
        active = driver.active
        device = active.get_current_device()
        key = (device, args[0].dtype, tile.warps, tile.stages, *args[-self.constexprs :])
        kernel = self.compiled.get(key)
        if kernel is None:
            self.compiled[key] = fn.run(*args, grid=grid, warmup=False, num_warps=tile.warps, num_stages=tile.stages)
            return
        kernel.run(
            grid[0],
            grid[1],
            1,
            active.get_current_stream(device),
            kernel.function,
            kernel.packed_metadata,
            None,
            None,
            None,
            *args,
        )


_forward = _Launch(_forward_kernel, 9)
_backward_q = _Launch(_backward_q_kernel, 10)
_backward_k = _Launch(_backward_k_kernel, 9)


def _require_layout(*tensors: torch.Tensor) -> None:
    for t in tensors:
        if not t.is_contiguous() or t.data_ptr() % 16:
            raise ValueError("proto_relattn takes contiguous, 16-byte aligned tensors")


def launch_forward(q, k, v, bias, out, lse, window: int, scale: float, config: Config) -> None:
    batch, heads, length, dim = q.shape
    extent, tile = bias.shape[-1], config.forward
    _forward(
        (length // tile.rows, batch * heads),
        (
            q,
            k,
            v,
            bias,
            out,
            lse,
            length,
            heads,
            tile.rows,
            tile.keys,
            dim,
            extent,
            window,
            min(extent, window) if window else extent,
            heads // k.shape[1],
            scale,
            config.use_bias,
        ),
        tile,
    )


def launch_backward_q(
    q, k, v, bias, out, dout, lse, dlse, dq, dbias, delta, window: int, scale: float, config: Config
) -> None:
    batch, heads, length, dim = q.shape
    extent, tile = bias.shape[-1], config.backward_q
    _backward_q(
        (length // tile.rows, batch * heads),
        (
            q,
            k,
            v,
            bias,
            out,
            dout,
            lse,
            lse if dlse is None else dlse,
            dq,
            dbias,
            delta,
            length,
            heads,
            tile.rows,
            tile.keys,
            dim,
            extent,
            window,
            min(extent, window) if window else extent,
            heads // k.shape[1],
            scale,
            config.use_bias,
            dlse is not None,
        ),
        tile,
    )


def launch_backward_k(q, k, v, bias, dout, lse, delta, dk, dv, window: int, scale: float, config: Config) -> None:
    batch, heads, length, dim = q.shape
    extent, tile = bias.shape[-1], config.backward_k
    _backward_k(
        (length // tile.keys, batch * k.shape[1]),
        (
            q,
            k,
            v,
            bias,
            dout,
            lse,
            delta,
            dk,
            dv,
            length,
            heads,
            tile.rows,
            tile.keys,
            dim,
            extent,
            window,
            min(extent, window) if window else extent,
            heads // k.shape[1],
            scale,
            config.use_bias,
        ),
        tile,
    )


def empty_bias_grad(bias: torch.Tensor, window: int, config: Config) -> torch.Tensor:
    """The dbias buffer with every entry no tile pair writes zeroed: all of it with no bias or a window inside the
    extent; else row q holds distances up to q only, so the rows before the extent."""
    extent = bias.shape[-1]
    if not config.use_bias or 0 < window < extent:
        return torch.zeros_like(bias)
    dbias = torch.empty_like(bias)
    dbias[:, :, : extent - 1].zero_()
    return dbias


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, bias, window, scale, config):
        batch, heads, length, _ = q.shape
        window = window or 0
        tiles = [t for tile in config[:3] for t in tile[:2]]
        if any(length % t for t in tiles) or heads % k.shape[1]:
            raise ValueError(f"row length {length} must be a multiple of every tile in {tiles}")
        _require_layout(q, k, v, bias)
        out = torch.empty_like(q)
        lse = torch.empty(batch, heads, length, dtype=torch.float32, device=q.device)
        launch_forward(q, k, v, bias, out, lse, window, scale, config)
        ctx.save_for_backward(q, k, v, bias, out, lse)
        ctx.window, ctx.scale, ctx.config = window, scale, config
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, dout, dlse):
        q, k, v, bias, out, lse = ctx.saved_tensors
        window, scale, config = ctx.window, ctx.scale, ctx.config
        dout = torch.zeros_like(out) if dout is None else dout.contiguous()
        if dlse is not None:
            dlse = dlse.contiguous()
            _require_layout(dlse)
        _require_layout(dout)
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        delta = torch.empty_like(lse)
        dbias = empty_bias_grad(bias, window, config)
        launch_backward_q(q, k, v, bias, out, dout, lse, dlse, dq, dbias, delta, window, scale, config)
        launch_backward_k(q, k, v, bias, dout, lse, delta, dk, dv, window, scale, config)
        return dq, dk, dv, dbias, None, None, None


def supports_relative_attention(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Whether the kernels at the default config take this ``[B, H, L, D]`` query and ``[B, KV, L, D]`` key: CUDA,
    16-bit, a row of whole tiles, a power-of-two head_dim ``tl.dot`` takes, and heads in whole K/V groups."""
    _, heads, length, dim = query.shape
    return (
        query.is_cuda
        and query.dtype in SUPPORTED_DTYPES
        and length > 0
        and length % TILE == 0
        and dim >= 16
        and dim & (dim - 1) == 0
        and heads % key.shape[1] == 0
    )


def relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    *,
    window: int | None = None,
    scale: float,
    config: Config = DEFAULT_CONFIG,
):
    """``(out, lse)`` for ``q`` [B, H, L, D], ``k``/``v`` [B, KV, L, D] and ``bias`` [B, H, L, E]: causal attention,
    key k visible to query q when ``q - window < k <= q``; ``lse`` is the fp32 natural log-sum-exp per query."""
    return _RelativeAttention.apply(q, k, v, bias, window, scale, config)
