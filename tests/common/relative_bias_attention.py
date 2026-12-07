"""What the relative-bias attention suites share: the dense fp64 attention the kernels are held to, row layouts with
documents and padding, and the kernels' run under Triton's interpreter, which the CPU tier calls in a fresh process."""

import torch

from halo.kernels.relative_bias_attention import (
    TILE,
    _RelativeBiasAttention,
    build_attention_bounds,
    build_relative_logits,
)

# Row lengths around the kernels' tile: under one tile, one token past a tile, and several tiles with a ragged tail.
INTERPRETED_LENGTHS = (TILE - 27, TILE + 1, 3 * TILE + 8)


def first_keys(position_ids: torch.Tensor, window: int | None) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the last token at or before it whose position is 0,
    or the edge of the sliding window where that is later. Written apart from the attention's own, which it checks."""
    first = []
    for positions in position_ids.tolist():
        start, row = 0, []
        for token, position in enumerate(positions):
            if position == 0:
                start = token
            row.append(start if window is None else max(start, token - (window - 1)))
        first.append(row)
    return torch.tensor(first, dtype=torch.int32, device=position_ids.device)


def packed_layout(batch: int, length: int, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """``(padding_mask, position_ids)``: the first row right-padded, the last left-padded, and every row cut into
    documents at its own places."""
    mask = torch.ones(batch, length, dtype=torch.long, device=device)
    mask[0, length - length // 4 :] = 0
    mask[-1, : length // 3] = 0
    rows = []
    for row in range(batch):
        cuts = sorted({max(1, length * (row + 1) // (batch + 3)), max(2, length * (row + 2) // (batch + 2))})
        edges = [0, *[cut for cut in cuts if cut < length], length]
        rows.append(torch.cat([torch.arange(end - start) for start, end in zip(edges, edges[1:], strict=False)]))
    return mask, torch.stack(rows).to(device)


def dense_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)`` from the dense ``[seq, seq]`` score plane at the inputs' dtype (fp64 in the suites): query q
    reaches the valid keys from ``first[b, q]`` to q, and a score adds its relative logit inside the extent. A query
    that reaches no key has a zero output and an lse of -inf, and no gradient flows through it."""
    batch, heads, length, _ = query.shape
    groups, extent = heads // key.shape[1], position_bias.shape[-1]
    positions = torch.arange(length, device=query.device)
    distance = positions[:, None] - positions[None, :]
    reach = (distance >= 0) & (positions[None, None, :] >= first[:, :, None])
    if valid is not None:
        reach = reach & valid.bool()[:, None, :]
    index = distance.clamp(0, extent - 1).expand(batch, heads, length, length)
    relative = position_bias.gather(-1, index).masked_fill(distance >= extent, 0.0)
    scores = query @ key.repeat_interleave(groups, dim=1).transpose(-1, -2) * scale + relative
    reached = reach.any(dim=-1)[:, None, :]
    # A row with no key would make the softmax 0/0; it reads zeros instead, and its scores carry no gradient.
    scores = torch.where(reached[..., None], scores.masked_fill(~reach[:, None], float("-inf")), 0.0)
    weights = torch.softmax(scores, dim=-1) * reached[..., None]
    out = weights @ value.repeat_interleave(groups, dim=1)
    lse = torch.where(reached, torch.logsumexp(scores, dim=-1), float("-inf"))
    return out, lse


def normalizer_findings(lse: torch.Tensor, reference: torch.Tensor, label: str) -> list[str]:
    """Empty when ``lse`` is -inf exactly where the dense attention's is, the queries that reach no key, and finite
    everywhere else; else what differs. A +inf there would turn the sink share ``sigmoid(lse - sink)`` from 0 to 1."""
    findings = []
    if not torch.equal(lse.isneginf(), reference.isneginf()):
        findings.append(f"{label}: lse is not -inf exactly on the queries with no key")
    if not lse[~reference.isneginf()].isfinite().all():
        findings.append(f"{label}: lse is not finite on a query that reaches a key")
    return findings


def _interpreted_case(length: int, window: int | None, packed: bool, seed: int) -> list[str]:
    """The kernels in fp32 on CPU against :func:`dense_relative_attention` in fp64, outputs and every gradient, with a
    cotangent on the output and on the finite lse."""
    batch, heads, kv_heads, dim, extent, scale = 2, 4, 2, 16, 40, 0.25
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(shape, generator=generator)

    mask, position_ids = (
        packed_layout(batch, length, "cpu") if packed else (None, torch.arange(length).expand(batch, -1))
    )
    first = first_keys(position_ids, window)
    inputs = [draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)]
    inputs.append(draw(batch, heads, length, extent))
    cot_out, cot_lse = draw(batch, heads, length, dim), draw(batch, heads, length)

    def loss(out, lse):
        return (out * cot_out.to(out.dtype)).sum() + (
            lse.masked_fill(lse.isneginf(), 0.0) * cot_lse.to(lse.dtype)
        ).sum()

    leaves = [t.clone().requires_grad_() for t in inputs]
    out, lse = _RelativeBiasAttention.apply(*leaves, *build_attention_bounds(first, mask), scale)
    grads = torch.autograd.grad(loss(out, lse), leaves)
    doubles = [t.double().requires_grad_() for t in inputs]
    ref_out, ref_lse = dense_relative_attention(*doubles, first, mask, scale)
    ref_grads = torch.autograd.grad(loss(ref_out, ref_lse), doubles)
    label = f"L={length} window={window} packed={packed}"
    findings = normalizer_findings(lse, ref_lse, label)
    names = ("out", "lse", "d_query", "d_key", "d_value", "d_bias")
    pairs = zip(
        names,
        (out, lse.masked_fill(lse.isneginf(), 0.0), *grads),
        (ref_out, ref_lse.masked_fill(ref_lse.isneginf(), 0.0), *ref_grads),
        strict=True,
    )
    for name, got, want in pairs:
        error = float((got.detach().double() - want.detach()).abs().max())
        if not error < 2e-4:
            findings.append(f"{label}: {name} off by {error:.1e}")
    return findings


def interpreted_kernel_findings() -> list[str]:
    """Empty when the kernels, run under ``TRITON_INTERPRET=1`` set before Triton is imported, match the fp64 dense
    attention at every row length of :data:`INTERPRETED_LENGTHS`, with and without a window, documents and padding;
    else what differs."""
    findings = []
    for seed, length in enumerate(INTERPRETED_LENGTHS):
        for window in (None, 24, 90):
            for packed in (False, True):
                findings += _interpreted_case(length, window, packed, seed)
    return findings


def factored_logits_findings() -> list[str]:
    """Empty when the kernels, under ``TRITON_INTERPRET=1`` set before Triton is imported, give the output, normalizer
    and every gradient bit for bit whether handed the relative logits or their factors, ``proj`` frozen or trained, and
    the factored call's node saves no tensor on the logits' storage while the plain one does; else what differs."""
    batch, heads, kv_heads, dim, extent, d_rel, length, scale = 2, 4, 2, 16, 40, 4, TILE + 9, 0.25
    generator = torch.Generator().manual_seed(5)

    def draw(*shape):
        return torch.randn(shape, generator=generator)

    mask, position_ids = packed_layout(batch, length, "cpu")
    bounds = build_attention_bounds(first_keys(position_ids, 24), mask)
    inputs = [draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)]
    states, proj = draw(batch, length, heads, d_rel), draw(d_rel, extent)
    cot_out, cot_lse = draw(batch, heads, length, dim), draw(batch, heads, length)
    findings = []
    for trains_proj in (False, True):
        results, holds_plane = [], []
        for factored in (False, True):
            leaves = [t.clone().requires_grad_() for t in inputs]
            factor, weight = states.clone().requires_grad_(), proj.clone().requires_grad_(trains_proj)
            logits = build_relative_logits(factor.transpose(1, 2), weight)
            plane = logits.plane()
            saved = []
            with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
                out, lse = _RelativeBiasAttention.apply(*leaves, plane, *bounds, scale, logits if factored else None)
            storage = plane.untyped_storage().data_ptr()
            holds_plane.append(any(t.untyped_storage().data_ptr() == storage for t in saved))
            del plane, logits
            loss = (out * cot_out).sum() + (lse.masked_fill(lse.isneginf(), 0.0) * cot_lse).sum()
            trained = [*leaves, factor, *([weight] if trains_proj else [])]
            results.append((out.detach(), lse.detach(), *torch.autograd.grad(loss, trained)))
        label = f"proj {'trained' if trains_proj else 'frozen'}"
        if holds_plane != [True, False]:
            findings.append(f"{label}: the plain and factored calls hold the logits plane: {holds_plane}")
        names = ("out", "lse", "d_query", "d_key", "d_value", "d_states", "d_proj")
        for name, want, got in zip(names, *results, strict=False):
            if not torch.equal(want, got):
                findings.append(f"{label}: {name} differs")
    return findings
