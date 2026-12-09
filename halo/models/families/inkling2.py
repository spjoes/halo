"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at each packed document's start, the residuals, norms, clips, softcapped SwiGLU, output gate and message gates on
their kernels; and the text models' training forward under a recompute-skip plan and from CUDA graphs."""

from __future__ import annotations

import functools
import inspect
import logging
import math
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
import triton
from peft.tuners.tuners_utils import BaseTunerLayer
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, inkling2_step_graphs
from halo.kernels.attention_epilogue import output_gate, warm_attention_epilogue_kernels
from halo.kernels.block_residual import block_residual, is_block_residual_input, warm_block_residual_kernels
from halo.kernels.logit_softcap import overwriting_softcap
from halo.kernels.message_gate import (
    is_message_gate_norm_input,
    message_gate,
    message_gate_norm,
    warm_message_gate_kernels,
)
from halo.kernels.padded_projection import PaddedRowsLinear, apply_padded_rows
from halo.kernels.relative_bias_attention import build_relative_logits
from halo.kernels.row_rescale import l2_clip, unweighted_rms_norm, warm_row_rescale_kernels
from halo.kernels.short_convolution import (
    dynamic_short_convolution,
    is_dynamic_short_convolution_input,
    is_normed_dynamic_short_convolution_input,
    is_normed_short_convolution_input,
    is_short_convolution_input,
    normed_dynamic_short_convolution,
    normed_short_convolution,
    short_convolution,
    warm_short_convolution_kernels,
)
from halo.kernels.softcapped_glu import softcapped_swiglu, warm_softcapped_swiglu_kernels
from halo.kernels.triton_launch import is_kernel_input, supports_direct_launch
from halo.models.attention.inkling2_relative_flex import (
    EPILOGUE_KNOB,
    INKLING2_RELATIVE_FLEX,
    RELATIVE_KERNEL_KNOB,
    warm_inkling2_relative_bias_kernels,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.recompute_skip import (
    CUDA_DEVICE_MEMORY,
    RecomputeSkip,
    find_recompute_skip,
    install_recompute_skip,
    rebuildable,
    run_layer_call,
)
from halo.models.segment_markers import positions_restart
from halo.models.step_graphs import StepGraphSpec, find_last_step_graph, is_candidate, release_graphs, run_step
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Set on a head's ``logit_softcap``, whose input is the head's own fp32 copy of its projection.
_OVERWRITES_INPUT_ATTR = "overwrites_input"
# The kernels' knobs, read per call, so a test or an A/B toggles one without reinstalling.
_RESIDUAL_KNOB = "HALO_INKLING2_RESIDUAL_KERNEL"
_MESSAGE_GATE_KNOB = "HALO_INKLING2_MESSAGE_GATE_KERNEL"
_SHORTCONV_KNOB = "HALO_INKLING2_SHORTCONV_KERNEL"
_ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
_GLU_KNOB = "HALO_INKLING2_GLU_KERNEL"
_SKIP_RECOMPUTE_KNOB = "HALO_INKLING2_SKIP_RECOMPUTE"
_TEXT_MODEL_PARAMETERS = tuple(
    "self input_ids attention_mask position_ids cache inputs_embeds use_cache kwargs".split()
)
# Every knob a decoder layer reads per call, all default on: a step graph keys on their values.
_LAYER_KNOBS = (
    _RESIDUAL_KNOB,
    _MESSAGE_GATE_KNOB,
    _SHORTCONV_KNOB,
    _ROW_KNOB,
    _GLU_KNOB,
    EPILOGUE_KNOB,
    RELATIVE_KERNEL_KNOB,
)
# The knobs a message's eager computation reads: its norm's.
_MESSAGE_KNOBS = (_ROW_KNOB,)

# While a message rebuilds, the values its forward read of ``_MESSAGE_KNOBS``.
_replayed_knobs: dict[str, bool] = {}


def _knob(name: str) -> bool:
    """A per-call kernel knob: the value a rebuilding message's forward read, else the environment's."""
    replayed = _replayed_knobs.get(name)
    return env_flag(name, True) if replayed is None else replayed


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _takes_block_residual_kernel(block_states, partial_block_states, queries) -> bool:
    return env_flag(_RESIDUAL_KNOB, True) and is_block_residual_input(block_states, partial_block_states, queries)


def _attention_residual(module, block_states, partial_block_states, queries, fused: bool):
    """``[..., queries, hidden]``: each position's ``queries`` attend over its block states with a softmax over the
    blocks, on CUDA on the fused block-residual kernel, which keeps no normalized fp32 copy of the stack, else as two
    matmuls. Under SDPA the memory-efficient kernel's backward holds a gradient tile of a whole query block per
    position, three times this peak at Inkling-2-Small's width; upstream's attention interface runs the eager attention
    for this family, the same two matmuls. ``fused`` takes the kernel (:func:`_takes_block_residual_kernel`)."""
    if fused:
        return block_residual(block_states, partial_block_states, queries, module.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = module.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = queries.float()
    # [..., blocks, queries], normalized over the blocks -> [..., queries, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _block_attention_residual_forward(self, block_states, partial_block_states):
    queries = self.query.view(-1, partial_block_states.shape[-1])
    fused = _takes_block_residual_kernel(block_states, partial_block_states, queries)
    return _attention_residual(self, block_states, partial_block_states, queries, fused).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet. The output keeps that dtype; its reader upcasts it."""
    return linear(inputs.to(linear.weight.dtype))


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, its norm front and blend on the message-gate
    kernels. Upstream runs the two gate projections on fp32 inputs against the weights it pins to fp32, which the run
    dtype casts."""
    # The upcasts stay outside the kernels, so each state's gradient sums its blend and norm terms in fp32 before the
    # one rounding to its dtype.
    hidden_states, message = hidden_states.float(), message.float()
    kernel = env_flag(_MESSAGE_GATE_KNOB, True)
    down_dtype = self.down_proj.weight.dtype
    if kernel and is_message_gate_norm_input(hidden_states, message, down_dtype):
        gate_hidden_states = message_gate_norm(hidden_states, message, self.norm.eps, down_dtype)
    else:
        gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1).to(down_dtype)
    # Cast once to the gate weights' dtype, shared by both projections: a no-op at the run dtype, and fp32-pinned gates
    # still sum their two input gradients in fp32 before the one rounding, as the fp32 round trip did.
    gate_hidden_states = self.down_proj(gate_hidden_states).to(self.forget_gate_proj.weight.dtype)
    forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
    gain_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
    # The kernel upcasts each logit as it loads it and rounds the logit's gradient once to its dtype, exactly as the
    # eager ``.float()`` and its backward do.
    if kernel and is_kernel_input(forget_logits, gain_logits, hidden_states, message):
        return message_gate(forget_logits, gain_logits, hidden_states, message)
    forget = torch.tanh(forget_logits.float())
    gain = torch.tanh(gain_logits.float())
    return (1 - forget) * hidden_states + gain * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states. Upstream hands them to the attention interface, which under ``inkling2_relative_flex`` would
    run the toolkit kernel on a call that has no heads. The fp32 messages are rebuildable from the states they read,
    which their own graph holds anyway, so a planned checkpointed call stores the recipe in their place. The recipe
    holds this call's queries, kernel choice and knob values, so a rebuild takes the forward's path whatever changed
    since (a view's grad flag follows its base's, so the choice is held, not re-made)."""
    queries = self.query[loop_layer_idx]
    fused = _takes_block_residual_kernel(block_states, partial_block_states, queries)
    knobs = {knob: env_flag(knob, True) for knob in _MESSAGE_KNOBS}

    def messages():
        _replayed_knobs.update(knobs)
        try:
            return _attention_residual(self, block_states, partial_block_states, queries, fused)
        finally:
            _replayed_knobs.clear()

    return rebuildable(messages(), messages)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds, as their two factors where the forward is admitted."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # [batch, num_heads, q_len, rel_extent] once multiplied, contiguous: a transposed product would make the logits'
        # gradient reach the matmul through a strided copy of the full logits.
        if getattr(self, "emits_factors", False):
            return build_relative_logits(relative_states.transpose(1, 2), self.proj)
        return relative_states.transpose(1, 2) @ self.proj

    return forward


def _layer_convolutions(layer: nn.Module) -> tuple[nn.Module, ...]:
    attention = layer.self_attn
    return attention.k_proj.sconv, attention.v_proj.sconv, layer.post_attention_convolution, layer.post_mlp_convolution


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact and whether
    as their factors (:func:`_is_admitted`), and on each short convolution the ``position_ids`` of a full-sequence
    forward (None under a KV cache). Set per layer call, so a gradient-checkpoint recompute, which calls the layer
    again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        skip = find_recompute_skip(self)
        attention.relative_position_bias.emits_factors = skip is not None and skip.adapter_only
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = _layer_convolutions(self)
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _input_shape(value) -> object:
    """A forward input's shape, a mask mapping's per key, or its type name where it has none."""
    if value is None:
        return None
    if isinstance(value, dict):
        return tuple(sorted((name, _input_shape(item)) for name, item in value.items()))
    shape = getattr(value, "shape", None)
    return type(value).__name__ if shape is None else tuple(shape)


def _decoder_layer_call(self, *args, **kwargs):
    """Outside FSDP2's hooks and the carrying-input wrapper, so the plan's checkpoint function holds for exactly this
    call and the call keeps the checkpoint's cache and input handling."""
    return run_layer_call(self, GradientCheckpointingLayer.__call__, *args, **kwargs)


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _row_restarts(model: nn.Module, position_ids: torch.Tensor) -> bool:
    """Whether a row of the forward restarts, as its convolutions find it: per-forward host reads, cached on
    ``position_ids`` for the layers."""
    if position_ids.dim() != 2:
        return False
    if position_ids.shape[0] != 1:
        return _has_restart(position_ids)
    sizes = {conv.conv_kernel_size for layer in model.layers for conv in _layer_convolutions(layer)}
    return any(crossing_taps(position_ids, size) for size in sizes)


def _takes_short_convolution_kernel(cache, conv_mask, kwargs) -> bool:
    """A call the short-convolution kernels compute on inputs they take: no cache, padding mask or ``seq_idx``, and the
    knob on."""
    return cache is None and conv_mask is None and kwargs.get("seq_idx") is None and env_flag(_SHORTCONV_KNOB, True)


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the short-convolution kernel where it takes the call, else the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            conv = self.conv1d
            if (
                conv.bias is None
                and _takes_short_convolution_kernel(cache, conv_mask, kwargs)
                and is_short_convolution_input(hidden_states, conv.weight)
            ):
                return short_convolution(hidden_states, conv.weight)
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the dynamic short-convolution kernel where it takes the call, else the
    upstream forward. ``weight_proj`` stays a module call, which FSDP2's unshard hooks and a PEFT adapter wrap."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            if _takes_short_convolution_kernel(cache, conv_mask, kwargs) and is_dynamic_short_convolution_input(
                hidden_states, self.static_weight
            ):
                return dynamic_short_convolution(hidden_states, self.weight_proj(dynamic_input), self.static_weight)
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _unweighted_rms_norm_kernel(self, hidden_states):
    return unweighted_rms_norm(hidden_states, self.eps)


def _l2_clip_kernel(self, hidden_states):
    return l2_clip(hidden_states, self.threshold)


def _scaled_l2_clip_kernel(self, hidden_states, position_ids=None):
    return l2_clip(hidden_states, self.threshold, self.scale)


def _log_scaled_l2_clip_kernel(self, hidden_states, position_ids):
    log_scale = self.log_scale
    log_scaling = (log_scale.log_scaling_alpha, log_scale.log_scaling_n_floor)
    return l2_clip(hidden_states, self.l2_clip.threshold, self.scale, position_ids, log_scaling)


# Class suffix -> (its kernel forward, upstream's parameters, which the kernel forward takes too).
_ROW_RESCALE_FORWARDS = {
    "UnweightedRMSNorm": (_unweighted_rms_norm_kernel, ("self", "hidden_states")),
    "L2Clip": (_l2_clip_kernel, ("self", "hidden_states")),
    "ScaledL2Clip": (_scaled_l2_clip_kernel, ("self", "hidden_states", "position_ids")),
    "LogScaledL2Clip": (_log_scaled_l2_clip_kernel, ("self", "hidden_states", "position_ids")),
}


def _row_rescale_forward(upstream, kernel):
    """``kernel`` where the row-rescale kernels take the input and the knob is on, else upstream's eager forward."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, *args, **kwargs):
        if _knob(_ROW_KNOB) and is_kernel_input(hidden_states):
            return kernel(self, hidden_states, *args, **kwargs)
        return upstream(self, hidden_states, *args, **kwargs)

    return forward


_KEY_VALUE_PARAMETERS = ("self", "hidden_states", "cache", "conv_mask", "cache_offset", "kwargs")


def _key_value_projection_forward(dynamic_convolutions: dict[type, bool], clips: dict[type, bool]):
    """Upstream's ``linear``, short convolution and per-head norm, the convolution and the norm on one normed
    short-convolution kernel each way where the short-convolution kernels take the call and the row-rescale knob is on
    too, else the modules in turn. ``dynamic_convolutions`` maps a family's convolution classes to whether they are
    dynamic, ``clips`` its norm classes to whether they are the L2 clip. ``linear`` and ``weight_proj`` stay module
    calls, which FSDP2's unshard hooks and a PEFT adapter wrap."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        states = self.linear(hidden_states)
        sconv, norm = self.sconv, self.norm
        clip = clips.get(type(norm))
        if (
            clip is not None
            and env_flag(_ROW_KNOB, True)
            and _takes_short_convolution_kernel(cache, conv_mask, kwargs)
            and not _layer_crossing_taps(sconv, states)
        ):
            bound = norm.threshold if clip else norm.eps
            if dynamic_convolutions[type(sconv)]:
                if is_normed_dynamic_short_convolution_input(states, sconv.static_weight, sconv.num_heads):
                    dynamic = sconv.weight_proj(hidden_states)
                    normed = normed_dynamic_short_convolution(states, dynamic, sconv.static_weight, bound, clip)
                    return normed.transpose(1, 2)
            else:
                weight = sconv.conv1d.weight
                if sconv.conv1d.bias is None and is_normed_short_convolution_input(states, weight, self.head_dim):
                    return normed_short_convolution(states, weight, self.head_dim, bound, clip).transpose(1, 2)
        states = sconv(states, hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
        states = states.view(*states.shape[:-1], -1, self.head_dim)
        return norm(states).transpose(1, 2)

    return forward


def _softcapped_swiglu_forward(upstream):
    """The experts' ``cap(gate) * sigmoid(gate) * cap(up)`` on the fused kernel where it takes the input and the knob is
    on, else upstream's eager forward. Halo's EP layer latches the module's bound ``forward`` when it adopts the
    experts, after this patch, so the EP path runs it too."""

    @functools.wraps(upstream)
    def forward(self, gate, up):
        if env_flag(_GLU_KNOB, True) and is_kernel_input(gate):
            return softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)
        return upstream(self, gate, up)

    return forward


def _softcap_forward(upstream):
    """A head's softcap on :func:`overwriting_softcap` where its input is the fresh fp32 cast of the projection, takes
    a gradient and its head's forward is admitted, else upstream's expression: the cap alone reads the cast, so the cast's storage holds ``tanh``
    for the backward instead of a third plane. A no-op cast hands over the projection's own output, which a hook may
    hold."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        grad_fn = hidden_states.grad_fn
        admitted = getattr(self, _OVERWRITES_INPUT_ATTR, None)
        if admitted is not None and grad_fn is not None and grad_fn.name() == "ToCopyBackward0" and admitted():
            return overwriting_softcap(hidden_states, self.softcap)
        return upstream(self, hidden_states)

    return forward


def _is_head_admitted(head: weakref.ref) -> bool:
    """Whether the head's text model admitted its latest forward, the one this head call ran (:func:`_is_admitted`),
    and its projection trains no parameter but an adapter's."""
    model = head()
    backbone = backbone_with_layers(model)
    skip = None if backbone is None else find_recompute_skip(backbone)
    projection = model.lm_head.get_base_layer() if isinstance(model.lm_head, BaseTunerLayer) else model.lm_head
    return skip is not None and skip.adapter_only and not any(p.requires_grad for p in projection.parameters())


def _pad_head_rows(head: weakref.ref, _backbone: nn.Module, _args: tuple) -> None:
    """A backbone pre-hook: before the forward allocates, pads a frozen, untied, bias-free ``nn.Linear`` head whose weight
    is a plain contiguous 16-bit CUDA matrix (no DTensor shard or quantized weight) with rows off a multiple of 8, in one
    process (FSDP2 hands a rank's forward an unsharded copy) outside inference mode, and admits it as the softcap is."""
    model = head()
    projection = None if model is None else model.lm_head
    weight = getattr(projection, "weight", None)
    if (
        type(projection) in (nn.Linear, PaddedRowsLinear)
        and (projection.bias is None and not weight.requires_grad)
        and (type(weight.data), weight.device.type, weight.dim()) == (torch.Tensor, "cuda", 2)
        and (weight.dtype in (torch.bfloat16, torch.float16) and weight.is_contiguous() and weight.shape[0] % 8 != 0)
        and not (is_multi_rank_run() or torch.is_inference_mode_enabled())
        and model.get_input_embeddings().weight is not weight
    ):
        apply_padded_rows(weight)
        if type(projection) is nn.Linear:
            projection.__class__, projection.admitted = PaddedRowsLinear, functools.partial(_is_head_admitted, head)


def _head_init(upstream):
    """Marks the head's ``logit_softcap`` as its input's only reader, with the check that admits the head's forward;
    the expert activation reads its gate again after capping it, so its softcaps keep upstream's expression."""

    @functools.wraps(upstream)
    def __init__(self, config):
        upstream(self, config)
        setattr(self.logit_softcap, _OVERWRITES_INPUT_ATTR, functools.partial(_is_head_admitted, weakref.ref(self)))
        self.model.register_forward_pre_hook(functools.partial(_pad_head_rows, weakref.ref(self)))

    return __init__


class _HeadProbeOutput:
    """A backbone's output on the head probe: its last hidden state, None for each other field a head reads."""

    def __init__(self, hidden: torch.Tensor):
        self.last_hidden_state = hidden

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return None


class _HeadProbeBackbone(nn.Module):
    def __init__(self, hidden: torch.Tensor):
        super().__init__()
        self.hidden = hidden

    def forward(self, **kwargs) -> _HeadProbeOutput:
        return _HeadProbeOutput(self.hidden)


def _probe_head(head_class: type, softcap_class: type, in_place: bool) -> list[torch.Tensor]:
    """``head_class``'s forward over a stand-in backbone and a bf16 projection, its softcap in place or not: each tensor
    it returns, then the hidden state's gradient."""
    generator = torch.Generator().manual_seed(0)
    hidden = (torch.randn(1, 4, 8, generator=generator) * 30).bfloat16().requires_grad_()
    head = head_class.__new__(head_class)
    nn.Module.__init__(head)
    head.model = _HeadProbeBackbone(hidden)
    head.lm_head = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        head.lm_head.weight.copy_(torch.randn(16, 8, generator=generator))
    head.logit_softcap = softcap_class(3.0)
    setattr(head.logit_softcap, _OVERWRITES_INPUT_ATTR, lambda: in_place)
    output = head(input_ids=torch.zeros(1, 4, dtype=torch.long), use_cache=False)
    tensors = [value.detach() for value in output.values() if isinstance(value, torch.Tensor)]
    (output.logits * torch.randn(output.logits.shape, generator=generator)).sum().backward()
    return [*tensors, hidden.grad]


def _verify_head_softcap(head_class: type, softcap_class: type) -> None:
    """Raises unless ``head_class``'s forward hands its projection's fp32 cast to ``logit_softcap`` alone, which
    overwrites it: on a probe, each output and the hidden state's gradient match those of the softcap out of place."""
    with torch.random.fork_rng(devices=[]), torch.inference_mode(False), torch.enable_grad():
        in_place, upstream = (_probe_head(head_class, softcap_class, flag) for flag in (True, False))
    if len(in_place) != len(upstream) or not all(map(torch.equal, in_place, upstream)):
        raise RuntimeError(
            f"{head_class.__name__}'s forward reads its logits' fp32 cast besides its softcap, which _softcap_forward "
            "overwrites in place; this transformers release changed the head the patch was written against."
        )


def _gated_output_projection_forward(upstream):
    """The attention output times ``sigmoid(gate_proj(hidden_states))`` on the attention epilogue kernel where it takes
    the input and the knob is on, else upstream's eager forward. Both projections stay module calls, which FSDP2's
    unshard hooks and a PEFT adapter wrap."""

    @functools.wraps(upstream)
    def forward(self, attn_output, hidden_states):
        if env_flag(EPILOGUE_KNOB, True) and is_kernel_input(attn_output):
            return self.linear(output_gate(attn_output, self.gate_proj(hidden_states)))
        return upstream(self, attn_output, hidden_states)

    return forward


# The text models' step graphs admit exactly these modules: the family's own (each modeling module's copy that exists),
# the torch leaves and containers they and PEFT's LoRA hold, and the EP layers by name, which this layer cannot import.
# The embedding runs before the graph.
STEP_GRAPHS = StepGraphSpec(
    module_types=frozenset(
        (nn.Linear, nn.Conv1d, nn.Identity, nn.Sigmoid, nn.ModuleDict, nn.ModuleList, nn.ParameterDict)
        + tuple(
            getattr(modeling, f"{prefix}{name}")
            for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop"))
            for name in (
                "TextModel SlidingDecoderLayer FullDecoderLayer SlidingLoopDecoderLayer FullLoopDecoderLayer "
                "BlockAttentionResidual MessageAttentionResidual DynamicShortConvolution FullAttention SlidingAttention "
                "GatedOutputProjection KeyValueProjection QueryProjection RelativePositionBias ShortConvolution "
                "MessageGate TopKRouter SoftcappedSwiGLU Softcap RMSNorm UnweightedRMSNorm L2Clip ScaledL2Clip "
                "LogScaledL2Clip LogScale"
            ).split()
            if hasattr(modeling, f"{prefix}{name}")
        )
    ),
    module_names=frozenset(
        f"halo.distributed.expert_parallel.families.inkling2.{name}"
        for name in ("EPInkling2MoELayer", "EPInkling2LoopMoELayer")
    ),
    # A graph of kept checkpointed calls sums its gradients in the checkpoint's grouping, one of plain calls in eager's.
    switches=lambda model: (
        model.config._attn_implementation,
        any(layer.gradient_checkpointing for layer in model.layers),
        *(env_flag(knob, True) for knob in _LAYER_KNOBS),
    ),
    host_caches=(_CROSSING_TAPS_ATTR, _RESTARTS_ATTR),
    outside=lambda model: (model.embed_tokens,),
)


def _attention_masks(modeling, config, inputs_embeds, attention_mask, position_ids) -> dict[str, torch.Tensor | None]:
    """The three masks upstream's text forward builds when it takes no cache, built the same way. Built outside a
    capture: transformers' mask helpers skip their all-ones checks while a CUDA stream captures."""
    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "cache": None,
        "position_ids": position_ids,
    }
    return {
        "full_attention": modeling.create_causal_mask(**mask_kwargs),
        "sliding_attention": modeling.create_sliding_window_causal_mask(**mask_kwargs),
        "linear_attention": modeling.create_recurrent_attention_mask(**mask_kwargs),
    }


def _is_admitted(model: nn.Module) -> bool:
    """Whether this forward of the text model may take the fast paths (the recompute skip's kept calls, the step
    graphs, the relative logits' factors, the head's in-place softcap): every parameter that trains is an adapter's,
    read now in the plans' one scan (:meth:`RecomputeSkip.scan`), installed on the first forward (reading the
    allocator on CUDA, planning nothing elsewhere). Else the base path runs."""
    skip = find_recompute_skip(model)
    if skip is None:
        reader = CUDA_DEVICE_MEMORY if model.embed_tokens.weight.is_cuda else None
        skip = install_recompute_skip(model, model.layers, reader)
    return skip.scan()


def _recompute_skip(model: nn.Module, rows: torch.Tensor | None, cache) -> RecomputeSkip | None:
    """The text model's recompute-skip plans where the knob is on and the forward is a plannable training forward,
    else None."""
    if rows is None or cache is not None or not env_flag(_SKIP_RECOMPUTE_KNOB, True):
        return None
    skip = find_recompute_skip(model)
    return skip if skip is not None and skip.is_plannable(model, rows.device) else None


def _skip_key(
    model: nn.Module, skip: RecomputeSkip, rows: torch.Tensor, attention_mask: dict, positions: torch.Tensor
) -> tuple:
    """What sets each layer call's saved activations on rows of one document each: the rows' shape, dtype and device,
    each built mask's shape or its absence (a padded row takes another convolution path than an unpadded one of its
    shape), the positions' shape, the autocast state, which parameters train (a frozen weight saves less), and the
    layer calls the config makes."""
    device = rows.device.type
    return (
        tuple(rows.shape),
        rows.dtype,
        rows.device,
        _input_shape(attention_mask),
        _input_shape(positions),
        torch.is_autocast_enabled(device),
        torch.get_autocast_dtype(device),
        skip.trained,
        sum(layer_passes(model.config)),
    )


def _text_model_forward(upstream, modeling):
    """A training forward under a recompute-skip plan and through :func:`run_step`. For a call either may take, the
    embedding, the default positions, the masks and the convolutions' per-forward host caches run eagerly and upstream's
    forward takes them, skipping its own mask build for a dictionary. A plan that keeps every call's graph, or no plan
    with nothing checkpointing, goes through the step graphs; any other plan runs upstream's forward eagerly under it. A
    row that restarts, whose convolutions gather per document start, keeps the installed checkpoints and runs upstream's
    forward, as does a call neither takes or one :func:`_is_admitted` refuses."""
    signature = inspect.signature(upstream)

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        admitted = _is_admitted(self)
        skip_on, graphs_on = env_flag(_SKIP_RECOMPUTE_KNOB, True), inkling2_step_graphs()
        if not (admitted and (skip_on or graphs_on)):
            release_graphs(self.embed_tokens.weight.device, refuse=False)
            return upstream(self, *args, **kwargs)
        outer = find_recompute_skip(self)
        if outer is not None and outer.active is not None:
            release_graphs(self.embed_tokens.weight.device, refuse=False)
            with outer.outside_plan():
                return upstream(self, *args, **kwargs)
        arguments = signature.bind(self, *args, **kwargs).arguments
        extra = arguments.get("kwargs", {})
        input_ids, inputs_embeds = arguments.get("input_ids"), arguments.get("inputs_embeds")
        attention_mask, positions = arguments.get("attention_mask"), arguments.get("position_ids")
        rows = input_ids if inputs_embeds is None else inputs_embeds
        cache, use_cache = arguments.get("cache"), arguments.get("use_cache")
        skip = _recompute_skip(self, rows, cache)
        graphed = graphs_on and is_candidate(self, STEP_GRAPHS, cache, use_cache, extra, kept_calls=skip is not None)
        if (
            (not graphed and skip is None)
            or (input_ids is None) == (inputs_embeds is None)
            or "past_key_values" in extra
        ):
            # A forward that runs no step graph (eval, no grad, a cache, an ineligible call) frees an idle pool first.
            release_graphs(self.embed_tokens.weight.device, refuse=False)
            return upstream(self, *args, **kwargs)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if positions is None:
            positions = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        if not isinstance(attention_mask, dict):
            attention_mask = _attention_masks(modeling, self.config, inputs_embeds, attention_mask, positions)
        step = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": positions,
            "use_cache": use_cache,
            **extra,
        }
        if _row_restarts(self, positions):
            release_graphs(inputs_embeds.device, refuse=False)
            return upstream(self, **step)
        if skip is None:
            return run_step(self, upstream, step, STEP_GRAPHS)
        key = _skip_key(self, skip, rows, attention_mask, positions)
        planned = skip.plan(key, rows.device, credit=graphed)
        if graphed and planned.keeps_every_call:
            kept = functools.partial(skip.run_planned, planned, upstream)
            output = run_step(self, kept, step, STEP_GRAPHS, functools.partial(skip.has_room_for, planned))
            graph = find_last_step_graph(self)
            skip.register_graph(planned, graph)
            if graph is not None:  # its activations sit in the pool, outside the plan's prediction
                return output
        else:
            with skip.planned_forward(planned):
                output = upstream(self, **step)
        skip.observe_backward(planned, output[0])
        return output

    return forward


def warm_inkling2_kernels(model: nn.Module) -> None:
    """Compile every kernel an Inkling 2 model runs, at the dtypes and shapes its modules hand them, so no step
    compiles one. Rank-local, no collective; each kernel's knob off skips it."""
    if not torch.cuda.is_available():
        return
    owners = tuple(
        getattr(modeling, f"{prefix}{name}")
        for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop"))
        for name in (
            *_ROW_RESCALE_FORWARDS,
            "SoftcappedSwiGLU",
            "BlockAttentionResidual",
            "MessageAttentionResidual",
            "GatedOutputProjection",
            "ShortConvolution",
            "MessageGate",
            "DynamicShortConvolution",
            "KeyValueProjection",
        )
        if hasattr(modeling, f"{prefix}{name}")
    )
    modules = [module for module in model.modules() if isinstance(module, owners)]
    if not modules:
        return
    run_dtypes = {param.dtype for param in model.parameters() if param.is_floating_point()}
    # A kernel also fed fp32 states (the residuals' and a looped layer's) compiles for fp32 inputs too. A weight the
    # run keeps pinned to fp32 or casts to the run dtype, and a projection's output, is in ``run_dtypes`` either way.
    with_fp32 = tuple(sorted(run_dtypes | {torch.float32}, key=str))
    run_only = tuple(sorted(run_dtypes, key=str))
    device = next(
        (param.device for param in model.parameters() if param.device.type == "cuda"),
        torch.device("cuda", torch.cuda.current_device()),
    )
    scale_dtypes = {
        module.scale.dtype for module in modules if isinstance(getattr(module, "scale", None), torch.Tensor)
    }
    if env_flag(_ROW_KNOB, True):
        # The rows the kernels see: the scaled clips' head widths, and the norms' hidden and head sizes.
        config = getattr(model, "config", None)
        text_config = getattr(config, "text_config", config)
        widths = {
            module.scale.shape[-1] for module in modules if isinstance(getattr(module, "scale", None), torch.Tensor)
        }
        widths |= {
            size
            for name in ("hidden_size", "head_dim", "swa_head_dim", "d_rel")
            if isinstance(size := getattr(text_config, name, None), int)
        }
        warm_row_rescale_kernels(
            device, with_fp32, tuple(sorted(scale_dtypes or {torch.float32}, key=str)), tuple(sorted(widths))
        )
    if env_flag(_GLU_KNOB, True):
        warm_softcapped_swiglu_kernels(device, run_only)
    if env_flag(_RESIDUAL_KNOB, True):
        warm_block_residual_kernels(device, with_fp32)
    if env_flag(EPILOGUE_KNOB, True):
        warm_attention_epilogue_kernels(device, run_only)
    # Each attention signature the relative-bias kernels serve; their knob off, or a dtype they do not take, skips it.
    warm_inkling2_relative_bias_kernels(model, device, run_only)
    if env_flag(_SHORTCONV_KNOB, True):
        convolutions = [module.conv1d for module in modules if isinstance(getattr(module, "conv1d", None), nn.Conv1d)]
        dynamic = [module for module in modules if isinstance(getattr(module, "static_weight", None), torch.Tensor)]
        # A K or V projection's convolution with its norm, in the dtypes its convolution alone compiles for.
        rows = env_flag(_ROW_KNOB, True)
        projections = [module for module in modules if rows and isinstance(getattr(module, "sconv", None), nn.Module)]
        normed = {
            (m.sconv.conv1d.weight.shape[0], m.head_dim, m.sconv.conv_kernel_size)
            for m in projections
            if isinstance(getattr(m.sconv, "conv1d", None), nn.Conv1d)
        }
        normed_dynamic = {
            (m.sconv.static_weight.shape[1], m.sconv.num_heads, m.sconv.conv_kernel_size)
            for m in projections
            if isinstance(getattr(m.sconv, "static_weight", None), torch.Tensor)
        }
        warm_short_convolution_kernels(
            device,
            with_fp32,
            run_only,
            static=tuple(sorted({(conv.weight.shape[0], conv.weight.shape[-1]) for conv in convolutions})),
            dynamic=tuple(sorted({(m.static_weight.shape[1], m.num_heads, m.conv_kernel_size) for m in dynamic})),
            normed=tuple(sorted(normed)),
            normed_dynamic=tuple(sorted(normed_dynamic)),
        )
    gate_widths = {
        module.forget_gate_proj.weight.shape[0]
        for module in modules
        if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }
    if env_flag(_MESSAGE_GATE_KNOB, True) and gate_widths:
        # The norms write the down projection's input and the logits come out at the gate weights' dtype; the states
        # are fp32.
        warm_message_gate_kernels(device, run_only, tuple(sorted(gate_widths)))
    logger.info(
        "Inkling 2 kernels warmed; later launches go %s (Triton %s).",
        "directly to each compiled kernel" if supports_direct_launch() else "through Triton's launcher",
        triton.__version__,
    )


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("KeyValueProjection").forward, _KEY_VALUE_PARAMETERS, "_key_value_projection_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    for name, (kernel, parameters) in _ROW_RESCALE_FORWARDS.items():
        verify_upstream_parameters(cls(name).forward, parameters, kernel.__name__)
    verify_upstream_parameters(cls("SoftcappedSwiGLU").forward, ("self", "gate", "up"), "_softcapped_swiglu_forward")
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(cls("TextModel").forward, _TEXT_MODEL_PARAMETERS, "_text_model_forward")
    verify_upstream_parameters(cls("Softcap").forward, ("self", "hidden_states"), "_softcap_forward")
    heads = (cls("ForCausalLM"), cls("ForConditionalGeneration"))
    for head in heads:
        verify_upstream_parameters(head.__init__, ("self", "config"), "_head_init")
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    patch_layer_forward(
        cls("KeyValueProjection"),
        _key_value_projection_forward(
            {cls("ShortConvolution"): False, cls("DynamicShortConvolution"): True},
            {cls("L2Clip"): True, cls("UnweightedRMSNorm"): False},
        ),
    )
    for name, (kernel, _) in _ROW_RESCALE_FORWARDS.items():
        patch_layer_forward(cls(name), _row_rescale_forward(cls(name).forward, kernel))
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward(cls("SoftcappedSwiGLU").forward))
    patch_layer_forward(
        cls("GatedOutputProjection"), _gated_output_projection_forward(cls("GatedOutputProjection").forward)
    )
    patch_layer_forward(cls("Softcap"), _softcap_forward(cls("Softcap").forward))
    for head in heads:
        head.__init__ = _head_init(head.__init__)
        _verify_head_softcap(head, cls("Softcap"))
    text_model = cls("TextModel")
    patch_layer_forward(text_model, _text_model_forward(text_model.forward, modeling))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
        layer.__call__ = _decoder_layer_call


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    register_kernel_warmup(warm_inkling2_kernels)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
