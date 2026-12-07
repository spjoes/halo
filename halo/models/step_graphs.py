"""CUDA graphs of a decoder stack's training step: its forward with grad and that forward's backward, captured per
call key into one private pool and replayed through one autograd function. A call is captured only when every module
of the region is of a type its family names and in a state named here, at a key's later sighting after a completed
optimizer step and with room; anything else runs eagerly, and a capture that fails or differs from eager leaves its
key eager."""

from __future__ import annotations

import contextlib
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as LoraLinear
from peft.tuners.tuners_utils import BaseTunerLayer
from torch.nn.modules import module as module_hooks
from torch.optim.optimizer import register_optimizer_step_post_hook
from torch.utils._pytree import tree_flatten, tree_unflatten

from halo.log import info_logger
from halo.models.introspection.model_classes import liger_rebranded_base
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.runtime.ranks import is_multi_rank_run

logger = info_logger(__name__)  # a capture's one INFO line shows under the trainer's WARNING root

# The device share left free past the run's peak reservation, before a capture and after it.
_HEADROOM_FRACTION = 0.1
# Per model, the graphs kept (the least recently replayed goes first), and the keys remembered pending and refused,
# each (the oldest goes first).
_GRAPHS_PER_MODEL = 4
_SEEN_KEYS = 64
# An EP MoE layer's per-call state, each admitted only unset: routing replay or capture, low-precision weights,
# balancing.
_CALL_STATE_ATTRS = ("_forced_topk_indices", "_capture_routing", "_lowp", BALANCING_BIASES_ATTR)
# The switches that record outputs through hooks, which a replay would skip.
_RECORDED_OUTPUTS = ("output_attentions", "output_hidden_states", "output_router_logits")
_SCALARS = (int, float, bool, str, type(None), torch.dtype, torch.device)

_devices: dict[int, _DeviceGraphs] = {}
_models: weakref.WeakKeyDictionary[nn.Module, _ModelGraphs] = weakref.WeakKeyDictionary()
_warned: set[str] = set()  # the reasons already logged
_step_hook: list = []  # the optimizer-step hook, registered with the first table


@dataclass(frozen=True)
class StepGraphSpec:
    """What a family declares for its decoder stack's step graphs."""

    module_types: frozenset[type]  # every module type the region may hold; a plain LoRA Linear may wrap one of them
    module_names: frozenset[str]  # ``module.qualname`` of types the models layer cannot import (the family's EP layer)
    switches: Callable[[nn.Module], tuple]  # every knob value the region's forward reads per call
    host_caches: tuple[str, ...]  # input attributes holding host-side per-forward results
    outside: Callable[[nn.Module], tuple[nn.Module, ...]]  # the model's modules the region never calls (its embedding)


@dataclass
class _DeviceGraphs:
    stream: torch.cuda.Stream
    pool: tuple
    caller: torch.cuda.Stream  # the one stream and host thread steps run on, as they share the pool
    thread: int
    graphs: weakref.WeakSet = field(default_factory=weakref.WeakSet)  # the live graphs captured into ``pool``
    window: weakref.ref | None = None  # the open replay's marker, alive from its forward until its backward
    pool_bytes: int = 0  # the reserved bytes the captures into ``pool`` added, while a graph lives


@dataclass
class _ModelGraphs:
    seen: OrderedDict = field(default_factory=OrderedDict)  # key -> (activation bytes, optimizer steps) at first sight
    graphs: OrderedDict = field(default_factory=OrderedDict)  # key -> _StepGraph
    refused: OrderedDict = field(default_factory=OrderedDict)  # key -> None
    region: tuple = ()  # the model's submodules the region calls; not the model, which the table must not keep alive
    adapters: tuple = ()
    checkpointing: tuple = ()  # the region's modules carrying a ``gradient_checkpointing`` flag
    trained: frozenset = frozenset()  # ``id`` of each trained parameter of the region
    # Completed steps of an optimizer over the region's trained parameters: a key is captured only after one since its
    # first sighting, so the high-water mark holds this model's optimizer state and an accumulating run its full step.
    steps: int = 0
    last: weakref.ref | None = None  # the graph the latest call replayed or captured


@dataclass(eq=False)  # hashed by identity, for the live set
class _StepGraph:
    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    static: list  # each input leaf's static buffer, or the scalar itself
    outputs: list
    out_spec: object
    grad_outputs: list  # per output, its static gradient, None for one that takes none
    input_sinks: list  # per input leaf needing grad, the static ``.grad`` its gradient accumulates into
    flats: list  # per dtype, the trained parameters' static ``.grad`` sinks in one buffer
    slices: list  # per trained parameter, (flat index, offset) or None for one that takes no gradient
    trainable: tuple
    guard: tuple
    generation: int = 0  # bumped by each forward replay and each backward
    replays: int = 0
    pool_bytes: int = 0  # the reserved bytes its two captures added to the pool


class _Window:
    __slots__ = ("__weakref__",)


def _count_step(optimizer, args, kwargs) -> None:
    held = {id(param) for group in optimizer.param_groups for param in group["params"]}
    for table in _models.values():
        if not held.isdisjoint(table.trained):
            table.steps += 1


def _leaf_signature(leaf) -> tuple | None:
    if type(leaf) is torch.Tensor:
        return (leaf.shape, leaf.stride(), leaf.dtype, leaf.device, leaf.requires_grad)
    return (type(leaf), leaf) if isinstance(leaf, _SCALARS) else None


def call_signature(kwargs: dict, switches: tuple) -> tuple | None:
    """The kwargs tree, each leaf's shape, strides, dtype, device and grad flag, or its value, with ``switches``,
    deterministic mode and the fp32 matmul precision (which picks eager's kernels); None for a leaf that is no plain
    tensor or scalar (a cache, a subclass)."""
    leaves, spec = tree_flatten(kwargs)
    signature = tuple(map(_leaf_signature, leaves))
    if any(entry is None for entry in signature):
        return None
    precision = torch.get_float32_matmul_precision()
    return (str(spec), signature, switches, torch.are_deterministic_algorithms_enabled(), precision)


def is_candidate(
    model: nn.Module, spec: StepGraphSpec, cache, use_cache, kwargs: dict, kept_calls: bool = False
) -> bool:
    """A training forward with grad that takes and builds no cache, records no output, returns a dictionary and
    checkpoints no module of the region, or each checkpointed call keeps its first pass's graph (``kept_calls``, a
    recompute-skip plan's, decided per forward by its caller): the calls the step graphs may take, before any per-call
    check."""
    if not model.training or not torch.is_grad_enabled() or cache is not None:
        return False
    config = model.config
    use_cache = getattr(config, "use_cache", False) if use_cache is None else use_cache
    # transformers' ``merge_with_config_defaults``: a checkpointing model's training forward builds no cache.
    if use_cache and not getattr(model, "gradient_checkpointing", False):
        return False
    if kwargs.get("return_dict", getattr(config, "return_dict", True)) is False:
        return False
    if any(kwargs.get(name, getattr(config, name, False)) for name in _RECORDED_OUTPUTS):
        return False
    return kept_calls or not any(module.gradient_checkpointing for module in _table(model, spec).checkpointing)


def _trainable(region: tuple) -> tuple:
    return tuple(dict.fromkeys(p for m in region for p in m._parameters.values() if p is not None and p.requires_grad))


def _nbytes(tensors) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _region(model: nn.Module, spec: StepGraphSpec) -> tuple:
    """The model's submodules the region calls, read live: not the model, which the table must not keep alive."""
    outside = {id(module) for root in spec.outside(model) for module in root.modules()}
    return tuple(module for module in model.modules() if id(module) not in outside and module is not model)


def _read_region(table: _ModelGraphs, region: tuple) -> None:
    """Sets ``table``'s region and what it reads off it: its adapters, checkpointing modules and trained parameters."""
    table.region = region
    table.adapters = tuple(module for module in region if isinstance(module, BaseTunerLayer))
    table.checkpointing = tuple(module for module in region if hasattr(module, "gradient_checkpointing"))
    table.trained = frozenset(map(id, _trainable(region)))


def _table(model: nn.Module, spec: StepGraphSpec) -> _ModelGraphs:
    """The model's graph table, built on its first lookup with ``spec``'s region."""
    table = _models.get(model)
    if table is None:
        table = _models[model] = _ModelGraphs()
        _read_region(table, _region(model, spec))
        if not _step_hook:
            _step_hook.append(register_optimizer_step_post_hook(_count_step))
    return table


def _is_run_admitted(kwargs: dict) -> bool:
    """One process on its current CUDA device, outside a compile trace and CUDA autocast (a capture could read a cached
    cast of a weight that a later step frees)."""
    if torch.compiler.is_compiling() or is_multi_rank_run() or not torch.cuda.is_available():
        return False
    if torch.is_autocast_enabled("cuda"):
        return False
    tensors = [leaf for leaf in tree_flatten(kwargs)[0] if isinstance(leaf, torch.Tensor)]
    return {leaf.device for leaf in tensors} == {torch.device("cuda", torch.cuda.current_device())}


def _warn_once(model: nn.Module, reason: str, message: str) -> None:
    if reason not in _warned:
        _warned.add(reason)
        logger.warning(f"{type(model).__name__}: {message}; its training steps run eagerly.")


def _holds_call_state(module: nn.Module) -> bool:
    return any((value := getattr(module, attr, None)) is not None and value is not False for attr in _CALL_STATE_ATTRS)


def _is_hooked(region: tuple) -> bool:
    """A module forward or backward hook in the region, which a replay skips."""
    if any(
        hooks
        for hooks in (
            module_hooks._global_forward_pre_hooks,
            module_hooks._global_forward_hooks,
            module_hooks._global_backward_pre_hooks,
            module_hooks._global_backward_hooks,
        )
    ):
        return True
    return any(
        module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks or module._backward_hooks
        for module in region
    )


def _adapter_state(adapters: tuple) -> tuple | None:
    """Per adapter module, what its forward branches on (disabled, the active adapter) and the scale it reads; None
    unless each is a plain LoRA Linear with one active adapter of its own, unmerged, with no variant, no dropout and
    the input cast on. Reads nothing a module of another type lacks."""
    state = []
    for module in adapters:
        if type(module) is not LoraLinear or len(module.active_adapters) != 1:
            return None
        (active,) = module.active_adapters
        dropout = module.lora_dropout[active] if active in module.lora_dropout else None  # noqa: SIM401 - no get
        if module.merged_adapters or module.lora_variant or type(dropout) is not nn.Identity:
            return None
        if not module.cast_input_dtype_enabled or active not in module.lora_A or active not in module.lora_B:
            return None
        state.append((module.disable_adapters, active, module.scaling[active]))
    return tuple(state)


def _admit(model: nn.Module, table: _ModelGraphs, spec: StepGraphSpec) -> tuple | str:
    """The replay guard of the region (see :func:`_is_unchanged`), or why it takes no graph: each module must be of a
    type ``spec`` names, Halo's Liger swap of one, or a plain LoRA Linear over one, in training mode, with no attention
    dropout and, for an EP layer, no per-call state; the region's unhooked (the model's own hooks run outside it); each
    parameter and buffer a plain tensor, and no trained one hooked (a capture would run its tensor hook once, and a
    replay hands ``.grad`` back past any post-accumulate hook)."""
    for module in (model, *table.region):  # the model's own type too: an FSDP wrap swaps it
        kind = type(module)
        named = kind in spec.module_types or f"{kind.__module__}.{kind.__qualname__}" in spec.module_names
        named = named or liger_rebranded_base(kind) in spec.module_types
        if not (named or (kind is LoraLinear and type(module.base_layer) in spec.module_types)):
            return f"a module of a type the step graphs do not admit ({kind.__qualname__})"
        if not module.training or getattr(module, "attention_dropout", 0) or _holds_call_state(module):
            return "a module in eval mode, with attention dropout, or an EP layer holding per-call state"
    if _is_hooked(table.region):
        return "a module hook in the decoder stack (router-logit recording, a metric)"
    slots, tensors, sizes = [], [], []
    for module in (model, *table.region):
        slots += [(module._modules, name, child) for name, child in module._modules.items()]
        sizes += [(owner, len(owner)) for owner in (module._modules, module._parameters, module._buffers)]
        for owner in (module._parameters, module._buffers):
            for name, tensor in owner.items():
                if tensor is None:
                    continue
                if type(tensor) not in (torch.Tensor, nn.Parameter):
                    return "a tensor subclass (DTensor) in the decoder stack"
                if tensor.requires_grad and (tensor._backward_hooks or tensor._post_accumulate_grad_hooks):
                    return "a tensor hook on a trained parameter"
                slots.append((owner, name, tensor))
                tensors.append((tensor, tensor.data_ptr(), tensor.requires_grad))
    ep_layers = tuple(m for m in table.region if hasattr(m, "_lowp"))
    # The region, not the model: the table may not hold it.
    return tuple(slots), tuple(tensors), ep_layers, tuple(sizes), table.region


def _is_unchanged(guard: tuple, region: tuple) -> bool:
    """The region as admitted: each child module, parameter and buffer the same object in its slot and no slot added,
    each module in training mode, each tensor at its address with its grad flag and a trained one unhooked, no module
    hook, no EP per-call state."""
    slots, tensors, ep_layers, sizes, modules = guard
    return (
        all(owner.get(name) is occupant for owner, name, occupant in slots)
        and all(len(owner) == size for owner, size in sizes)
        and all(module.training for module in modules)
        and all(
            tensor.data_ptr() == ptr
            and tensor.requires_grad == grad
            and not (grad and (tensor._backward_hooks or tensor._post_accumulate_grad_hooks))
            for tensor, ptr, grad in tensors
        )
        and not _is_hooked(region)
        and not any(map(_holds_call_state, ep_layers))
    )


def _fill(static: list, leaves: list) -> None:
    """Copies each input into its static buffer (same layout), one element per zero-stride (broadcast) dimension."""
    with torch.no_grad():
        for buffer, leaf in zip(static, leaves, strict=True):
            if isinstance(leaf, torch.Tensor) and buffer.data_ptr() != leaf.data_ptr():
                cut = tuple(slice(0, 1) if stride == 0 else slice(None) for stride in leaf.stride())
                buffer[cut].copy_(leaf[cut])


def _static_buffer(leaf):
    """A buffer of ``leaf``'s layout outside any pool, its grad flag kept; a broadcast dimension stays a zero-stride
    view of one element. A scalar is its own."""
    if not isinstance(leaf, torch.Tensor):
        return leaf
    shape = [1 if stride == 0 else size for size, stride in zip(leaf.shape, leaf.stride(), strict=True)]
    buffer = torch.empty_strided(shape, leaf.stride(), dtype=leaf.dtype, device=leaf.device)
    buffer = buffer.expand(leaf.shape) if list(leaf.shape) != shape else buffer
    return buffer.requires_grad_(leaf.requires_grad)


def _keep_host_caches(static: list, leaves: list, host_caches: tuple[str, ...]) -> None:
    """Each static buffer carries only its input's ``host_caches``, so a forward rebuilds any other per-forward cache
    from the buffer, and none outlives the capture that built it."""
    for buffer, leaf in zip(static, leaves, strict=True):
        if isinstance(leaf, torch.Tensor):
            buffer.__dict__.clear()
            buffer.__dict__.update({attr: getattr(leaf, attr) for attr in host_caches if hasattr(leaf, attr)})


def bits(tensor: torch.Tensor) -> torch.Tensor:
    """``tensor``'s bytes, which two equal only bit for bit."""
    return tensor.detach().reshape(-1).view(torch.uint8)


def _param_views(flats: list, slices: list, params: tuple) -> list:
    """Per parameter, its view of the flat buffer ``slices`` places it in, or None."""
    return [
        None if where is None else flats[where[0]][where[1] : where[1] + param.numel()].view(param.shape)
        for param, where in zip(params, slices, strict=True)
    ]


def _load_sinks(graph: _StepGraph, held: list) -> None:
    """Loads each trained parameter's sink with its ``.grad`` in ``held``, or with -0.0 where it has none, and each
    input's with -0.0: what eager's AccumulateGrad starts from, as ``x + (-0.0)`` is ``x`` bit for bit, signed zeros
    included, and the first gradient it steals."""
    if all(grad is None for grad in held):
        for flat in graph.flats:
            flat.fill_(-0.0)
    else:
        for grad, sink in zip(held, _param_views(graph.flats, graph.slices, graph.trainable), strict=True):
            if sink is not None:
                sink.copy_(grad) if grad is not None else sink.fill_(-0.0)
    for sink in graph.input_sinks:
        sink.fill_(-0.0)


def _store_sinks(graph: _StepGraph, held: list) -> None:
    """Hands each sink's sum back as its parameter's ``.grad``: into the one ``held`` had, else as a view of one clone
    per dtype."""
    if all(grad is None for grad in held):
        fresh = _param_views([flat.clone() for flat in graph.flats], graph.slices, graph.trainable)
        for param, grad in zip(graph.trainable, fresh, strict=True):
            if grad is not None:
                param.grad = grad
        return
    for param, grad, sink in zip(
        graph.trainable, held, _param_views(graph.flats, graph.slices, graph.trainable), strict=True
    ):
        if sink is not None:
            if grad is None:
                param.grad = sink.clone()
            else:
                grad.copy_(sink)


class _Replayed(torch.autograd.Function):
    """The forward graph on a call's inputs, its outputs cloned out of the pool; the backward graph on the outputs'
    gradients, accumulating into sinks loaded with each trained parameter's ``.grad`` as eager's backward would, which
    then hold that ``.grad``; the inputs' gradients cloned out of theirs."""

    @staticmethod
    def forward(ctx, graph: _StepGraph, state: _DeviceGraphs, leaves: list, *differentiable):
        _fill(graph.static, leaves)
        graph.forward.replay()
        graph.generation += 1
        graph.replays += 1
        ctx.graph, ctx.state, ctx.generation, ctx.window = graph, state, graph.generation, _Window()
        state.window = weakref.ref(ctx.window)
        outputs = tuple(out.clone() for out in graph.outputs)
        ctx.mark_non_differentiable(
            *(out for out, grad in zip(outputs, graph.grad_outputs, strict=True) if grad is None)
        )
        return outputs

    @staticmethod
    def backward(ctx, *grads):
        graph, state = ctx.graph, ctx.state
        if graph.generation != ctx.generation:
            raise RuntimeError(
                "A CUDA-graphed training step's backward ran after another replay of its graph, or a second time: its "
                "activations are overwritten. Run each forward's backward before the next forward of that shape "
                "(HALO_INKLING2_STEP_GRAPHS=0 runs the steps eagerly)."
            )
        for buffer, grad in zip(graph.grad_outputs, grads, strict=True):
            if buffer is not None:
                buffer.copy_(grad) if grad is not None else buffer.zero_()
        held = [param.grad for param in graph.trainable]
        _load_sinks(graph, held)
        graph.backward.replay()
        graph.generation += 1
        if state.window is not None and state.window() is ctx.window:
            state.window = None
        _store_sinks(graph, held)
        return None, None, None, *(sink.clone() for sink in graph.input_sinks), *(None for _ in graph.trainable)


def _ensure_device_graphs() -> _DeviceGraphs:
    """The current device's capture state, made on the first capture there."""
    device = torch.cuda.current_device()
    if device not in _devices:
        logger.info(f"Capturing training steps of the decoder stack as CUDA graphs on cuda:{device}.")
        stream, pool, caller = torch.cuda.Stream(device), torch.cuda.graph_pool_handle(), torch.cuda.current_stream()
        _devices[device] = _DeviceGraphs(stream, pool, caller, threading.get_ident())
    return _devices[device]


def _has_room() -> bool:
    """A tenth of the device free beyond the run's peak reservation (its completed eager steps, optimizer state
    included, and every pool)."""
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return total - torch.cuda.max_memory_reserved() >= _HEADROOM_FRACTION * total


def _release(state: _DeviceGraphs, dropped: _StepGraph | None = None) -> None:
    """Stops counting ``dropped``; once no graph lives, the next capture takes a fresh pool: the allocator refuses one
    into a pool whose graphs are all gone."""
    if dropped is not None:
        state.graphs.discard(dropped)
    if not state.graphs:
        state.pool, state.pool_bytes = torch.cuda.graph_pool_handle(), 0


def _remember(keys: OrderedDict, key: tuple, value: object = None) -> None:
    if len(keys) >= _SEEN_KEYS:
        keys.popitem(last=False)
    keys[key] = value


def _give_up(
    model: nn.Module, table: _ModelGraphs, state: _DeviceGraphs, key: tuple, reason: str, message: str
) -> None:
    """Drops ``key``'s graph, if any, and keeps the key eager from then on; logs ``message`` once per ``reason``."""
    with contextlib.suppress(Exception):
        _release(state, table.graphs.pop(key, None))
        _remember(table.refused, key)
    _warn_once(model, reason, message)


def _device_index(device: torch.device) -> int | None:
    """``device``'s CUDA index, None for a device of another kind, which holds no step graphs."""
    if device.type != "cuda":
        return None
    return torch.cuda.current_device() if device.index is None else device.index


def graph_pool_bytes(device: torch.device) -> int:
    """The reserved bytes the step graphs' pool holds on ``device`` while a graph lives: memory the allocator counts as
    reserved and, past the graphs' static outputs, not as allocated."""
    state = _devices.get(_device_index(device))
    return 0 if state is None else state.pool_bytes


def release_graphs(device: torch.device, refuse: bool = True) -> None:
    """Drops every step graph on ``device`` and returns its pool to the device. With ``refuse`` their keys stay eager
    from then on, so a run whose plans need the room does not capture and release in turn; without, an idle pool
    freed for a forward that does not use it captures again later. Keeps them while a replayed forward awaits its
    backward, whose activations the pool still holds."""
    state = _devices.get(_device_index(device))
    if state is None or not state.graphs or (state.window is not None and state.window() is not None):
        return
    for table in list(_models.values()):
        for key, graph in list(table.graphs.items()):
            if graph in state.graphs:
                del table.graphs[key]
                if refuse:
                    _remember(table.refused, key)
    state.graphs.clear()  # a graph an unfinished backward still holds frees its old pool when it dies
    _release(state)
    torch.cuda.empty_cache()
    logger.info(f"Released the step graphs' pool on cuda:{_device_index(device)} to make room.")


def find_last_step_graph(model: nn.Module) -> object | None:
    """The graph ``model``'s latest :func:`run_step` call replayed or captured, None after an eager one."""
    table = _models.get(model)
    return None if table is None or table.last is None else table.last()


def _flat_gradients(grads: tuple) -> tuple[list, list]:
    """The trained parameters' gradients as one flat buffer per dtype, and each one's (buffer, offset) or None."""
    groups: dict[torch.dtype, list] = {}
    slices = []
    for grad in grads:
        if grad is None:
            slices.append(None)
            continue
        group = groups.setdefault(grad.dtype, [])
        index = list(groups).index(grad.dtype)
        slices.append((index, sum(part.numel() for part in group)))
        group.append(grad.reshape(-1))
    return [torch.cat(group) for group in groups.values()], slices


def _captured(graph: torch.cuda.CUDAGraph, pool: tuple, run: Callable):
    """``run()`` captured into ``graph``; the capture's own error is the one raised."""
    graph.capture_begin(pool=pool, capture_error_mode="thread_local")
    try:
        result = run()
    except BaseException:
        with contextlib.suppress(RuntimeError):
            graph.capture_end()
        raise
    graph.capture_end()
    return result


def _build_graph(
    model: nn.Module, forward: Callable, kwargs: dict, state: _DeviceGraphs, guard: tuple, host_caches: tuple
) -> _StepGraph:
    """The call's two graphs: the forward with grad, and autograd's backward from its outputs with each trained
    parameter's and grad-requiring input's ``.grad`` a static sink, so the graph records eager's own accumulation into
    ``.grad``, a reentrant checkpoint's per-call one inside the region included. An eager forward and backward on the
    capture stream, every ``.grad`` unset, warms it and is the reference: one replay on the same inputs and output
    gradients must match it bit for bit. Raises what the warm-up or a capture raises (a host sync inside the step),
    and ``RuntimeError`` when the replay differs from the reference."""
    leaves, spec = tree_flatten(kwargs)
    static = [_static_buffer(leaf) for leaf in leaves]
    _fill(static, leaves)
    static_kwargs = tree_unflatten(static, spec)
    region = _models[model].region
    trainable = _trainable(region)
    grad_inputs = [buffer for buffer in static if isinstance(buffer, torch.Tensor) and buffer.requires_grad]
    targets = (*grad_inputs, *trainable)
    live: list = []  # the latest forward's outputs, which the backward runs from

    def forward_step() -> tuple[list, object]:
        outputs, out_spec = tree_flatten(forward(model, **static_kwargs))
        if not all(isinstance(out, torch.Tensor) for out in outputs):
            raise RuntimeError("the decoder stack returned a value that is no tensor")
        live[:] = outputs
        return outputs, out_spec

    def backward_step(grad_outputs: list, sinks: list) -> list:
        """Every target's ``.grad`` after autograd's backward from ``live`` into ``sinks`` (None: unset); each target's
        own ``.grad`` is put back after."""
        held = [target.grad for target in targets]
        try:
            for target, sink in zip(targets, sinks, strict=True):
                target.grad = sink
            trained = [(out, grad) for out, grad in zip(live, grad_outputs, strict=True) if grad is not None]
            if trained:
                torch.autograd.backward([out for out, _ in trained], [grad for _, grad in trained])
            return [target.grad for target in targets]
        finally:
            for target, grad in zip(targets, held, strict=True):
                target.grad = grad

    state.stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(state.stream):
            _keep_host_caches(static, leaves, host_caches)
            reference, _ = forward_step()
            seeds = [torch.ones_like(out) if out.requires_grad else None for out in reference]
            reference_grads = backward_step(seeds, [None] * len(targets))
            reference = [out.detach() for out in reference]
            input_grads = reference_grads[: len(grad_inputs)]
            if any(grad is None for grad in input_grads):
                raise RuntimeError("an input that needs a gradient took none")
            param_grads, slices = _flat_gradients(reference_grads[len(grad_inputs) :])
            del reference_grads  # the per-parameter copies: the flat ones are the reference
            input_sinks, flats = [torch.empty_like(grad) for grad in input_grads], [f.clone() for f in param_grads]
            sinks = [*input_sinks, *_param_views(flats, slices, trainable)]
            _keep_host_caches(static, leaves, host_caches)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            forward_graph, backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            reserved = torch.cuda.memory_reserved()
            try:
                outputs, out_spec = _captured(forward_graph, state.pool, forward_step)
                grad_outputs = [torch.empty_like(out) if out.requires_grad else None for out in outputs]
                _captured(backward_graph, state.pool, lambda: backward_step(grad_outputs, sinks))
            finally:
                # Kept or not, what the captures reserved stays in the pool while any graph of it lives.
                pool_bytes = max(torch.cuda.memory_reserved() - reserved, 0)
                state.pool_bytes += pool_bytes
            live.clear()  # frees the captured autograd graph, not the pool memory
            outputs = [out.detach() for out in outputs]
    finally:
        torch.cuda.current_stream().wait_stream(state.stream)
        _keep_host_caches(static, leaves, host_caches)
    built = _StepGraph(
        forward_graph, backward_graph, static, outputs, out_spec, grad_outputs, input_sinks, flats, slices, trainable,
        guard, pool_bytes=pool_bytes,
    )  # fmt: skip
    forward_graph.replay()
    for buffer, seed in zip(grad_outputs, seeds, strict=True):
        if buffer is not None:
            buffer.copy_(seed)
    _load_sinks(built, [None] * len(trainable))
    backward_graph.replay()
    expected = (*reference, *input_grads, *param_grads)
    if not all(torch.equal(bits(a), bits(b)) for a, b in zip(expected, (*outputs, *input_sinks, *flats), strict=True)):
        raise RuntimeError("the replay differs from the eager step it captured")
    return built


def _decide(model: nn.Module, kwargs: dict, spec: StepGraphSpec, fits: Callable[[int], bool] | None) -> tuple:
    """What to do with the call, with no eager forward of its own: ``("eager",)``, ``("replay", graph, state, key)``,
    ``("warm", key)`` (the first sighting) or ``("capture", key, state, guard, activation bytes)``."""
    table = _table(model, spec)
    if not _is_run_admitted(kwargs):  # a multi-rank run stops here
        return ("eager",)
    signature, adapter_state = call_signature(kwargs, spec.switches(model)), _adapter_state(table.adapters)
    if signature is None or adapter_state is None:
        return ("eager",)
    key = (signature, adapter_state)
    if key in table.refused:
        return ("eager",)
    state = _devices.get(torch.cuda.current_device())
    if state is not None:
        if torch.cuda.current_stream() != state.caller or threading.get_ident() != state.thread:
            return ("eager",)
        if state.window is not None and state.window() is not None:  # a replayed forward awaits its backward
            return ("eager",)
    graph = table.graphs.get(key)
    if graph is not None:
        if _is_unchanged(graph.guard, table.region):
            return ("replay", graph, state, key)
        _give_up(
            model, table, state, key, "changed", "a module, parameter, hook or EP state changed after the capture"
        )
        return ("eager",)
    if key not in table.seen:
        return ("warm", key)
    if table.steps == table.seen[key][1]:  # no step of this model's optimizer completed since the first sighting
        return ("eager",)
    activations, _ = table.seen.pop(key)  # one attempt per key
    state = _ensure_device_graphs()
    region = _region(model, spec)
    if region != table.region:  # a module replaced or added since the table was read: its graphs name the old ones
        for graph in table.graphs.values():
            state.graphs.discard(graph)
        table.graphs.clear()
        _release(state)
        _read_region(table, region)
    guard = _admit(model, table, spec)
    if isinstance(guard, str):
        _warn_once(model, guard, guard)
    # A capture holds its inputs' static copies, its gradient sinks and, while it builds, the eager reference's
    # gradients beside them.
    inputs = (leaf for leaf in tree_flatten(kwargs)[0] if isinstance(leaf, torch.Tensor))
    held = activations + 2 * _nbytes(_trainable(table.region)) + _nbytes(inputs)
    if isinstance(guard, str) or not (_has_room() if fits is None else fits(held)):
        _remember(table.refused, key)
        return ("eager",)
    return ("capture", key, state, guard, activations)


def _replay(graph: _StepGraph, state: _DeviceGraphs, kwargs: dict):
    leaves = tree_flatten(kwargs)[0]
    differentiable = [leaf for leaf in leaves if isinstance(leaf, torch.Tensor) and leaf.requires_grad]
    outputs = _Replayed.apply(graph, state, leaves, *differentiable, *graph.trainable)
    return tree_unflatten(list(outputs), graph.out_spec)


def _capture(model: nn.Module, forward: Callable, kwargs: dict, spec: StepGraphSpec, fits, action: tuple) -> tuple:
    """``("replay", graph, state, key)`` for a graph built and kept, else ``("eager",)`` with the key refused, logged
    once. The decision leaves this function before the eager call runs, so a failed build's traceback, which holds its
    pool, sinks and reference gradients, is gone by then."""
    _, key, state, guard, activations = action
    table = _models[model]
    peak = torch.cuda.max_memory_reserved()
    try:
        _release(state)
        graph = _build_graph(model, forward, kwargs, state, guard, spec.host_caches)
        growth = graph.pool_bytes
        total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        # Beside its pool the graph holds its sinks and static inputs, and each replay hands on a clone of its outputs.
        tensors = (*graph.flats, *graph.input_sinks, *graph.outputs, *graph.static)
        held = growth + _nbytes(tensor for tensor in tensors if isinstance(tensor, torch.Tensor))
        # The eager peak held the step's activations, which the pool now holds instead.
        if not (total - peak - (growth - activations) >= _HEADROOM_FRACTION * total if fits is None else fits(held)):
            raise RuntimeError(f"its pool of {growth / 2**30:.2f} GiB left too little memory")
        table.graphs[key] = graph
        state.graphs.add(graph)  # before an eviction, so every graph ``state`` counts lives in ``state.pool``
        if len(table.graphs) > _GRAPHS_PER_MODEL:
            _release(state, table.graphs.popitem(last=False)[1])
        return ("replay", graph, state, key)
    except Exception as error:
        failure = f"a capture failed ({error})"
    _give_up(model, table, state, key, "a capture failed", failure)
    return ("eager",)


def run_step(
    model: nn.Module, forward: Callable, kwargs: dict, spec: StepGraphSpec, fits: Callable[[int], bool] | None = None
):
    """``forward(model, **kwargs)`` for a call :func:`is_candidate` admits, from its graphs where they hold. Raises only
    what the eager call raises, and a replayed backward's own error: a decision, a capture or a forward replay that
    fails leaves the call eager and its key refused, logged once per reason; a new graph's first replay takes the same
    guarded path as a cached one's. ``fits(pool_bytes)``, a caller's memory budget, says whether the run still fits
    with that many more bytes held, in place of the headroom rule: asked before a capture of the key's measured
    activations, inputs and two copies of its trained gradients, and after it of the pool, sinks, static inputs and
    output clones the graph holds."""
    try:
        action = _decide(model, kwargs, spec, fits)
    except Exception as error:  # an unusual setup our checks did not foresee runs eagerly
        _warn_once(model, "admission", f"admitting the step raised ({type(error).__name__}: {error})")
        action = ("eager",)
    table = _models.get(model)
    if table is not None:
        table.last = None
    if action[0] == "capture":
        action = _capture(model, forward, kwargs, spec, fits, action)
    if action[0] == "replay":
        _, graph, state, key = action
        try:
            table.graphs.move_to_end(key)
            outputs = _replay(graph, state, kwargs)
            table.last = weakref.ref(graph)
            return outputs
        except Exception as error:  # the eager call below stands in; a CUDA fault it meets is raised there
            _give_up(model, table, state, key, "a replay failed", f"a replay failed ({error})")
    if action[0] == "warm":
        allocated = torch.cuda.memory_allocated()
        outputs = forward(model, **kwargs)
        _remember(table.seen, action[1], (torch.cuda.memory_allocated() - allocated, table.steps))
        return outputs
    return forward(model, **kwargs)
