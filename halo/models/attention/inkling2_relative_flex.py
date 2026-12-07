"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on the relative-bias Triton kernels (CUDA,
16-bit) or compiled FlexAttention, the relative logits read at their compact ``[batch, heads, q_len, rel_extent]`` size,
the sinks applied from the softmax normalizer, and causality, the sliding window, padding and packed documents as one
first key per query and one valid flag per key. A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import NamedTuple, TypeVar

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.attention_epilogue import sink_rescale
from halo.kernels.relative_bias_attention import (
    AttentionBounds,
    RelativeLogits,
    build_attention_bounds,
    relative_bias_attention,
    supports_relative_bias_attention,
    warm_relative_bias_kernels,
)
from halo.kernels.triton_launch import is_kernel_input

logger = logging.getLogger(__name__)

T = TypeVar("T")

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
# The attention epilogue kernel's knob, read per call, so a test or an A/B toggles it without reinstalling.
EPILOGUE_KNOB = "HALO_INKLING2_EPILOGUE_KERNEL"

# The relative-bias kernels' knob, read per call: off, every call takes FlexAttention.
RELATIVE_KERNEL_KNOB = "HALO_INKLING2_RELATIVE_KERNEL"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_BOUNDS_ATTR = "_inkling2_relative_flex_bounds"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Tiles of the 16-bit head_dim-128 kernels: by default the backward's, which with a score_mod reading a captured
# tensor exceed SM100's 227 KiB of shared memory per block, cut down; per SM major, a set that gives the default set's
# results bit for bit and runs faster there. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32}
_KERNEL_OPTIONS_BY_SM = {
    9: {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 128, "BLOCK_M2": 128, "BLOCK_N2": 32},
}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every row is longer than one tile: a shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none) and batch kind (one row, or several on a batch axis Dynamo leaves symbolic), so it
# compiles four graphs per signature, training and forward-only for each batch kind, all at warm-up. Dynamic, so each
# micro-batch's length and row count reuse the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _resolve_kernel_options(query: torch.Tensor) -> dict[str, int] | None:
    """The tile set of ``query``'s dtype and device; None, FlexAttention's defaults, for fp32."""
    if query.dtype == torch.float32:
        return None
    if query.device.type != "cuda":
        return _KERNEL_OPTIONS
    return _KERNEL_OPTIONS_BY_SM.get(torch.cuda.get_device_capability(query.device)[0], _KERNEL_OPTIONS)


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _build_block_mask(first: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first`` and ``valid`` are int32 ``[batch, seq]``, each row's scores reading its own bounds. One mask function
    for every call, so the window and an absent padding mask are no guard of either compiled graph. ``valid`` is no
    bool tensor: with one captured, the fp32 kernel's products round to about 1e-3 on a row of several tiles."""
    batch, length = first.shape

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (kv_idx >= first[b, q_idx]) & (valid[b, kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=batch, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _cached_per_forward(
    build: Callable[..., T],
    attr: str,
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
) -> T:
    """``build(position_ids, padding_mask, window, batch, length)``, kept on ``position_ids`` under ``attr`` so every
    layer and checkpoint recompute of a forward shares it. It keys on the forward's own ``position_ids`` and padding
    mask tensors and assumes neither is edited in place."""
    cache = getattr(position_ids, attr, None)
    if cache is None:
        cache = {}
        setattr(position_ids, attr, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    value = build(position_ids, padding_mask, window, batch, length)
    cache[key] = (padding_mask, value)
    return value


def _build_padded_block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    return _build_block_mask(first, valid)


def _block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """The batch's mask over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length`` reaches itself
    alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    return _cached_per_forward(
        _build_padded_block_mask, _BLOCK_MASKS_ATTR, position_ids, padding_mask, window, batch, length
    )


def _build_bounds(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> AttentionBounds:
    with torch.no_grad():
        return build_attention_bounds(_first_keys(position_ids, window, batch, length), padding_mask)


def _attention_bounds(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> AttentionBounds:
    """The batch's bounds for the relative-bias kernels: the keys the block mask of the same arguments admits."""
    return _cached_per_forward(_build_bounds, _BOUNDS_ATTR, position_ids, padding_mask, window, batch, length)


def _uses_relative_kernel(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Whether the relative-bias kernels serve a call on this query and key: the knob on and a query they take. The
    warm-up asks the same question, so what it leaves to FlexAttention is exactly what a call can send there."""
    return env_flag(RELATIVE_KERNEL_KNOB, True) and supports_relative_bias_attention(query, key.shape[1])


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[batch, heads, q_len, rel_extent]`` logits' entry at each score's distance, none at or past
    ``rel_extent``."""
    extent = position_bias.shape[-1]

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(distance, 0, extent - 1)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _sink_rescaled_output(out: torch.Tensor, lse: torch.Tensor, sinks: torch.Tensor, length: int) -> torch.Tensor:
    """The first ``length`` positions of the sink-free ``out`` (``[B, H, P, D]``, in the query's dtype) scaled by
    ``sigmoid(lse - sink)`` in fp32 and rounded to its dtype, as a contiguous ``[B, length, H, D]``: on CUDA the fused
    epilogue kernel, which writes the transposed layout directly. A query with no key in reach has lse -inf, so a zero
    share: it attends to the sink alone, as on the eager path."""
    if env_flag(EPILOGUE_KNOB, True) and is_kernel_input(out, sinks):
        return sink_rescale(out, lse, sinks, length)
    out, lse = out[:, :, :length], lse[:, :, :length]
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(out.dtype)
    return out.transpose(1, 2).contiguous()


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | RelativeLogits | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits or their :class:`RelativeLogits` factors, which the kernels' backward multiplies
    again in place of holding the product, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    The ``score_mod`` adds the bias entry at each score's distance, none at or past ``rel_extent``, so no
    ``[q_len, kv_len]`` bias or score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1]
    if position_bias.shape != (batch, query.shape[1], length, extent):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if attention_mask is not None and attention_mask.shape != (batch, length):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads one padding flag per key of each row, a {(batch, length)} mask, got shape "
            f"{tuple(attention_mask.shape)}: a shorter mask would be read past its end. Expand a shared row to the "
            "batch."
        )
    if value.shape != key.shape or key.shape[0] != batch:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} indexes key and value alike over the query's {batch} rows of {length} tokens, "
            f"got key {tuple(key.shape)} and value {tuple(value.shape)}."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if _uses_relative_kernel(query, key):
        # A key, value or logits tensor off the query's dtype or device raises there: no supported model produces one,
        # and a silent FlexAttention call would compile mid-run, its graphs not being warmed for a signature the
        # kernels serve.
        bounds = _attention_bounds(position_ids, attention_mask, sliding_window, batch, length)
        with torch.autocast(query.device.type, enabled=False):
            out, lse = relative_bias_attention(query, key, value, position_bias, bounds, scaling)
        return _sink_rescaled_output(out, lse, sinks, length), None
    if isinstance(position_bias, RelativeLogits):
        position_bias = position_bias.plane()
    block_mask = _block_mask(position_ids, attention_mask, sliding_window, batch, length)
    padding = max(_MIN_ROW_LENGTH - length, 0)
    if padding:
        query, key, value, position_bias = (
            torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value, position_bias)
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value = query.contiguous(), key.contiguous(), value.contiguous()
        position_bias = position_bias.contiguous()
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, position_bias))
    if records_grad:
        # A frozen input joins as a detached leaf, so the graph never depends on which projections train.
        query, key, value, position_bias = (
            t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value, position_bias)
        )
    # Views over the batch's rows, which the compiled graphs are traced on: Dynamo traces a view through its base, so a
    # call on the whole tensors would compile another graph.
    rows = slice(0, batch)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out, aux = _compiled_flex(
            query[rows],
            key[rows],
            value[rows],
            score_mod=_relative_score_mod(position_bias[rows]),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=key.shape[1] != query.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options=_resolve_kernel_options(query),
        )
    return _sink_rescaled_output(out, aux.lse, sinks, length), None


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on compiled "
            "block-sparse FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _uses_relative_kernel_at(call: _WarmupCall, dtype: torch.dtype, device: torch.device) -> bool:
    """Whether the relative-bias kernels serve the full-sequence calls of this signature at ``dtype`` on ``device``."""
    query = torch.empty(1, call.heads, 1, call.head_dim, dtype=dtype, device=device)
    return _uses_relative_kernel(query, torch.empty(1, call.kv_heads, 1, call.head_dim, dtype=dtype, device=device))


def warm_inkling2_relative_bias_kernels(
    model: torch.nn.Module, device: torch.device, dtypes: tuple[torch.dtype, ...]
) -> None:
    """Compile the relative-bias kernels of every attention signature of the model they serve at each of ``dtypes``,
    forward and backward: one binary each for any row length, batch, window, documents and padding. Rank-local; the
    caller fences it."""
    compiled = 0
    for call in sorted(_warmup_calls(model), key=str):
        for dtype in dtypes:
            if _uses_relative_kernel_at(call, dtype, device):
                warm_relative_bias_kernels(
                    device, dtype, call.heads, call.kv_heads, call.head_dim, call.extent, call.scaling
                )
                compiled += 1
    if compiled:
        logger.info(f"Compiled the {INKLING2_RELATIVE_FLEX} relative-bias kernels of {compiled} signature(s)")


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graphs and, per attention signature of the model FlexAttention serves at ``dtype``, the
    training and forward-only graphs of a one-row batch and of a batch of several rows, whose row count stays
    symbolic, so no rank compiles one mid-run. A signature the relative-bias kernels serve compiles nothing here.
    Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    calls = {call for call in calls if not _uses_relative_kernel_at(call, dtype, device)}
    if not calls:
        return
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for batch in (1, 2):
            for records_grad in (True, False):

                def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                    return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

                out, _ = inkling2_relative_flex_attention(
                    None,
                    zeros(batch, call.heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    zeros(batch, call.kv_heads, seq, call.head_dim),
                    None,
                    call.scaling,
                    position_bias=zeros(batch, call.heads, seq, call.extent),
                    sinks=zeros(batch, call.heads, seq, 1),
                    position_ids=position_ids,
                )
                if records_grad:
                    out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        "forward-only, one row and several)"
    )
