"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers on compiled FlexAttention, the relative
logits read per score at their compact ``[batch, heads, q_len, rel_extent]`` size, the sinks applied from the softmax
normalizer, and causality, the sliding window, padding and packed documents in one block mask per forward. A KV-cache
decode step runs the eager attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.env import env_flag
from halo.kernels.attention_epilogue import sink_rescale
from halo.kernels.relative_bias_attention import SUPPORTED_DTYPES as RELATIVE_KERNEL_DTYPES
from halo.kernels.relative_bias_attention import TILE as RELATIVE_KERNEL_TILE
from halo.kernels.relative_bias_attention import relative_attention, supports_relative_attention
from halo.kernels.triton_launch import aligned_contiguous, is_kernel_input

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"
# The attention epilogue kernel's knob, read per call, so a test or an A/B toggles it without reinstalling.
EPILOGUE_KNOB = "HALO_INKLING2_EPILOGUE_KERNEL"

# Gated trial: the hand-written relative-bias kernels (halo.kernels.relative_bias_attention) in place of FlexAttention
# for a single-document, unpadded row of whole tiles. Read per call.
RELATIVE_KERNEL_KNOB = "HALO_INKLING2_RELATIVE_KERNEL"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"
_SINGLE_DOCUMENT_ATTR = "_inkling2_relative_flex_single_document"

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


class _KernelWarmupCall(NamedTuple):
    """What a relative-bias kernel binary is specialized on, beside the dtype."""

    call: _WarmupCall
    window: int | None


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


def _block_mask(
    position_ids: torch.Tensor, padding_mask: torch.Tensor | None, window: int | None, batch: int, length: int
) -> BlockMask:
    """The batch's mask over ``max(length, _MIN_ROW_LENGTH)`` tokens: a padding token past ``length`` reaches itself
    alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    key = (window, batch, length)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]

    first = _first_keys(position_ids, window, batch, length)
    if padding_mask is None:
        valid = torch.ones(batch, length, dtype=torch.int32, device=first.device)
    else:
        valid = padding_mask.bool().to(torch.int32)
    if length < _MIN_ROW_LENGTH:
        tail = torch.arange(length, _MIN_ROW_LENGTH, device=first.device, dtype=first.dtype)
        first = torch.cat([first, tail.expand(batch, -1)], dim=-1)
        valid = torch.nn.functional.pad(valid, (0, _MIN_ROW_LENGTH - length), value=1)
    block_mask = _build_block_mask(first, valid)
    cache[key] = (padding_mask, block_mask)
    return block_mask


def _is_single_document(position_ids: torch.Tensor) -> bool:
    """Whether no row restarts its positions past its first token. One device read per forward: the verdict is kept
    on ``position_ids``, which every layer and the checkpoint recompute share."""
    single = getattr(position_ids, _SINGLE_DOCUMENT_ATTR, None)
    if single is None:
        single = not bool((position_ids[..., 1:] == 0).any())
        setattr(position_ids, _SINGLE_DOCUMENT_ATTR, single)
    return single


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
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent]`` logits, ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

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
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    if (
        attention_mask is None
        and env_flag(RELATIVE_KERNEL_KNOB, True)
        and supports_relative_attention(query, key)
        and (position_ids is None or _is_single_document(position_ids))
    ):
        out, lse = relative_attention(
            aligned_contiguous(query),
            aligned_contiguous(key),
            aligned_contiguous(value),
            aligned_contiguous(position_bias),
            window=sliding_window,
            scale=scaling,
        )
        return _sink_rescaled_output(out, lse, sinks, length), None
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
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


def _kernel_warmup_calls(model: torch.nn.Module) -> set[_KernelWarmupCall]:
    return {
        _KernelWarmupCall(
            _WarmupCall(
                module.num_heads, module.num_key_value_heads, module.head_dim, module.rel_extent, module.scaling
            ),
            module.sliding_window,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def _warm_relative_kernels(model: torch.nn.Module, dtype: torch.dtype, device: torch.device) -> int:
    """Compile the relative-bias kernels of every (attention signature, window) of the model, forward and backward,
    through the call the layers make; the row length and batch are runtime arguments of one binary."""
    if not env_flag(RELATIVE_KERNEL_KNOB, True) or device.type != "cuda" or dtype not in RELATIVE_KERNEL_DTYPES:
        return 0
    warmed = 0
    length = 2 * RELATIVE_KERNEL_TILE
    for call, window in sorted(_kernel_warmup_calls(model), key=str):
        for records_grad in (True, False):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, length, call.head_dim),
                zeros(1, call.kv_heads, length, call.head_dim),
                zeros(1, call.kv_heads, length, call.head_dim),
                None,
                call.scaling,
                sliding_window=window,
                position_bias=zeros(1, call.heads, length, call.extent),
                sinks=zeros(1, call.heads, length, 1),
            )
            if records_grad:
                out.sum().backward()
        warmed += 1
    return warmed


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile the block-mask graphs and, per attention signature of the model, the training and forward-only graphs
    of a one-row batch and of a batch of several rows, whose row count stays symbolic, so no rank compiles one mid-run.
    Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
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
    kernels = _warm_relative_kernels(model, dtype, device)
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} FlexAttention kernels of {len(calls)} call(s) (training and "
        f"forward-only, one row and several) and the relative-bias kernels of {kernels} (signature, window) pair(s)"
    )
