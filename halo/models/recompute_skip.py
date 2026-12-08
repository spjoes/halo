"""Per training forward on one process: which checkpointed decoder-layer calls keep their first pass's graph instead of
recomputing it in the backward. The longest tail of calls whose saved activations fit the device skips; the budget
comes from one fully checkpointed step per input key, measured on the allocator, from the device's free memory at
each forward's start, and from the step graphs' pool, which it charges and releases where a step needs the room. A
checkpointed call stores no input its family marked rebuildable: the checkpoint's backward rebuilds it."""

from __future__ import annotations

import bisect
import functools
import itertools
import os
import weakref
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

import torch
import torch.utils.checkpoint
from peft.tuners.tuners_utils import BaseTunerLayer
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.log import info_logger
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import device_budget_bytes
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.step_graphs import graph_pool_bytes, release_graphs
from halo.runtime.ranks import get_global_world_size

logger = info_logger(__name__)  # the plans and measured calls show under a trainer's WARNING root

_SKIP_ATTR = "_recompute_skip"
_REBUILD_ATTR = "_halo_rebuild"
_MIB, _GIB = 2**20, 2**30

# Bumped as any module, parameter or buffer registers in the process, so a backbone's roster is read again past it.
_registrations = [0]


@dataclass(frozen=True)
class DeviceMemory:
    """Host-side allocator readings for a ``device`` of ``device_type`` (no device sync), the device's free and total
    bytes, the bytes the allocator reserves for the step graphs' pool (not counted allocated past its graphs' outputs),
    and the release of that pool; and whether its allocator maps memory page by page, under which a budget in bytes
    bounds the next allocation."""

    allocated: Callable[[torch.device], int]
    peak: Callable[[torch.device], int]
    reserved: Callable[[torch.device], int]
    reserved_peak: Callable[[torch.device], int]
    free_and_total: Callable[[torch.device], tuple[int, int]]
    held: Callable[[torch.device], int] = lambda device: 0
    release: Callable[[torch.device], None] = lambda device: None
    device_type: str = "cuda"
    pages_freely: Callable[[], bool] = lambda: True


def _pages_freely() -> bool:
    """Whether PyTorch's CUDA caching allocator runs on expandable segments. Those grow a segment page by page and
    unmap cached free blocks before a retry, so an allocation succeeds wherever the device's free and cached bytes
    cover it: a budget in bytes then bounds it, which a fragmented pool of fixed segments does not. Read off the
    allocator's own setting, fixed before the first CUDA allocation."""
    settings = os.environ.get("PYTORCH_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or ""
    return "expandable_segments:true" in settings.replace(" ", "").lower().split(",")


CUDA_DEVICE_MEMORY = DeviceMemory(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.memory_reserved,
    torch.cuda.max_memory_reserved,
    torch.cuda.mem_get_info,
    graph_pool_bytes,
    release_graphs,
    "cuda",
    _pages_freely,
)


class _KeptGraphCheckpoint(torch.autograd.Function):
    """A reentrant checkpoint whose forward keeps the graph its recompute would build: the call runs once with grad on
    detached inputs, and the backward runs that graph as the checkpoint runs its recompute's. The graph around the call
    is the checkpoint's, so every gradient sums its terms in the checkpoint's order."""

    @staticmethod
    def forward(ctx, run_function: Callable, *args):
        ctx.inputs = torch.utils.checkpoint.detach_variable(args)
        with torch.enable_grad():
            outputs = run_function(*ctx.inputs)
        ctx.outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        if isinstance(outputs, tuple):
            return tuple(out.detach() if isinstance(out, torch.Tensor) else out for out in outputs)
        return outputs.detach()

    @staticmethod
    def backward(ctx, *grads):
        if not hasattr(ctx, "outputs"):
            raise RuntimeError(
                "A second backward reached a layer call that kept its graph in place of a reentrant checkpoint: the "
                "first freed that graph, where the checkpoint would recompute it. Set the family's recompute-skip knob "
                "off to recompute in every backward."
            )
        pairs = [
            (out, grad)
            for out, grad in zip(ctx.outputs, grads, strict=True)
            if isinstance(out, torch.Tensor) and out.requires_grad
        ]
        if not pairs:
            raise RuntimeError("None of the outputs of a kept-graph checkpoint requires grad.")
        torch.autograd.backward([out for out, _ in pairs], [grad for _, grad in pairs])
        input_grads = tuple(arg.grad if isinstance(arg, torch.Tensor) else None for arg in ctx.inputs)
        del ctx.inputs, ctx.outputs
        return (None, *input_grads)


def _kept_graph(checkpoint: Callable) -> Callable:
    """In place of the reentrant ``checkpoint`` for one call, keeping its graph. ``functools.wraps`` keeps the
    ``__wrapped__`` chain to the installed ``partial``, from which the carrying-input wrapper reads the checkpoint's
    kind."""

    @functools.wraps(checkpoint)
    def kept(function: Callable, *args, **kwargs):
        return _KeptGraphCheckpoint.apply(function, *args)

    return kept


def rebuildable(tensor: torch.Tensor, rebuild: Callable[[], torch.Tensor]) -> torch.Tensor:
    """``tensor``, marked so a planned checkpointed call stores ``rebuild`` in its place; ``rebuild`` must return the
    same bits from inputs held anyway, and one call takes ``tensor`` (each call that saves it counts its bytes). It
    runs under the grad mode and autocast state of this call, which can choose a kernel."""
    device = tensor.device.type
    state = (torch.is_grad_enabled(), device, torch.is_autocast_enabled(device), torch.get_autocast_dtype(device))
    setattr(tensor, _REBUILD_ATTR, (rebuild, state))
    return tensor


def _pack(rebuilt: list[int], tensor: torch.Tensor):
    """``tensor``, or the recipe it was marked with as ``(rebuild, state, requires_grad)``, its bytes counted."""
    marked = getattr(tensor, _REBUILD_ATTR, None)
    if marked is None:
        return tensor
    rebuilt[0] += tensor.nbytes
    return (*marked, tensor.requires_grad)


def _unpack(packed):
    if isinstance(packed, torch.Tensor):
        return packed
    rebuild, (grad, device, autocast, dtype), requires_grad = packed
    with torch.set_grad_enabled(grad), torch.autocast(device, dtype, autocast):
        tensor = rebuild()
    return tensor.detach().requires_grad_(requires_grad)


def _is_rng_preserving_reentrant(layer: GradientCheckpointingLayer) -> bool:
    """Whether the layer's installed checkpoint, read through wrappers, is torch's reentrant ``checkpoint`` preserving
    the RNG state: its recompute redraws the first pass's dropout masks in a forked RNG, which a kept graph reproduces."""
    checkpoint = layer._gradient_checkpointing_func
    while (wrapped := getattr(checkpoint, "__wrapped__", None)) is not None:
        checkpoint = wrapped
    if not (isinstance(checkpoint, functools.partial) and checkpoint.func is torch.utils.checkpoint.checkpoint):
        return False  # another callable: what it does in place of a recompute is not the kept graph's to reproduce
    keywords = checkpoint.keywords
    return keywords.get("use_reentrant", True) is not False and keywords.get("preserve_rng_state", True) is not False


@dataclass(frozen=True)
class _KeyProfile:
    """One input key's fully checkpointed step: per call in forward order, its recompute's allocation growth and the
    allocation before it in the forward, above the forward's start; the step's peak less the allocation at its
    forward's start; and the step's allocated and reserved peaks."""

    call_bytes: tuple[int, ...]
    forward_at: tuple[int, ...]
    growth: int
    peak: int
    reserved_peak: int

    @functools.cached_property
    def tail_bytes(self) -> tuple[int, ...]:
        """``tail_bytes[n]``: the last ``n`` calls' bytes, ascending in ``n``."""
        return (0, *itertools.accumulate(reversed(self.call_bytes)))

    @property
    def reserve(self) -> int:
        """The bytes a plan keeps free beyond its tail: the largest call's held bytes (its measured recompute growth
        and the inputs its checkpoint rebuilt), room for a call's transient or a measurement short by a call while the
        kept calls are live."""
        return max(self.call_bytes, default=0)


@dataclass(eq=False)
class _PlannedForward:
    """One forward's plan, and what the forward in flight records."""

    key: Hashable
    device: torch.device
    start_allocated: int
    profile: _KeyProfile | None  # None: a measuring forward
    skipped: int  # the count of the last calls that keep their graph
    total: int = 0  # the device's bytes
    outside: int = 0  # the bytes held outside the allocator, the graph pool among them
    budget: int = 0
    graphed: bool = False  # credits a step graph holding the key's activations
    calls: int = 0
    checked: bool = False  # the tail was checked as it began
    call_bytes: list[int | None] = field(default_factory=list)  # a measuring forward's per-call readings
    forward_at: list[int] = field(default_factory=list)
    rebuilt: dict[int, list[int]] = field(default_factory=dict)
    backward_queued: bool = False

    @property
    def measuring(self) -> bool:
        return self.profile is None

    @property
    def keeps_every_call(self) -> bool:
        return not self.measuring and self.skipped == len(self.profile.call_bytes)

    def take_call(self) -> tuple[int, bool]:
        """The next call's index, and whether it skips its recompute."""
        index = self.calls
        self.calls += 1
        if self.measuring:
            self.call_bytes.append(None)
            return index, False
        total = len(self.profile.call_bytes)
        return index, total - self.skipped <= index < total


def _count_registration(module: torch.nn.Module, name: str, value) -> None:
    if not isinstance(module, torch.nn.ModuleList):  # upstream slices its layers into a new list on every forward
        _registrations[0] += 1


for _register in ("module", "parameter", "buffer"):
    getattr(torch.nn.modules.module, f"register_module_{_register}_registration_hook")(_count_registration)


def _adapter_flags(backbone: torch.nn.Module, parameters: tuple) -> tuple[bool, ...]:
    """Per parameter, whether a PEFT tuner layer's adapter modules in ``backbone`` hold it."""
    adapters = {
        id(parameter)
        for module in backbone.modules()
        if isinstance(module, BaseTunerLayer)
        for name in module.adapter_layer_names
        for parameter in getattr(module, name).parameters()
    }
    return tuple(id(parameter) in adapters for parameter in parameters)


class RecomputeSkip:
    """Owns one backbone's plans: per input key, the fully checkpointed step's profile, and the forward in flight. With
    no reader it plans nothing, for a run whose checkpointing another planner owns."""

    def __init__(
        self, layers: Sequence[GradientCheckpointingLayer], reader: DeviceMemory | None, backbone: torch.nn.Module
    ):
        self._layers = tuple(layers)
        self._backbone = weakref.ref(backbone)
        self._seen = -1
        self._roster: tuple[torch.Tensor, ...] = ()
        self._adapters: tuple[bool, ...] = ()
        self.trained = hash(())
        self.adapter_only = False
        self._reader = reader
        self._profiles: dict[Hashable, _KeyProfile] = {}
        self._skipped: dict[Hashable, tuple[int, bool]] = {}
        self._graphs: dict[Hashable, weakref.ref] = {}
        self._kept: dict[Callable, Callable] = {}  # per installed checkpoint function, its kept-graph stand-in
        self.active: _PlannedForward | None = None

    def scan(self) -> bool:
        """Reads which of the backbone's parameters and buffers train now, in one pass: ``trained``, one hash of them (a
        frozen weight saves less in the forward, and two sets of one size differ in where), and ``adapter_only``,
        whether each is an adapter's, which admits the family's fast paths. The roster and its adapters are read again
        once anything registered in the process since. Returns ``adapter_only``."""
        if self._seen != _registrations[0]:
            backbone, self._seen = self._backbone(), _registrations[0]
            self._roster = (*backbone.parameters(), *backbone.buffers())
            self._adapters = _adapter_flags(backbone, self._roster)
        trained = tuple(index for index, parameter in enumerate(self._roster) if parameter.requires_grad)
        self.trained = hash(trained)
        self.adapter_only = all(self._adapters[index] for index in trained)
        return self.adapter_only

    def is_plannable(self, module: torch.nn.Module, device: torch.device) -> bool:
        """A training forward with grad on, on the reader's kind of device under an allocator that maps memory page by
        page, every layer checkpointing under the reentrant, RNG-preserving checkpoint, on one process."""
        return (
            self._reader is not None
            and device.type == self._reader.device_type
            and self._reader.pages_freely()
            and module.training
            and torch.is_grad_enabled()
            and all(layer.gradient_checkpointing and _is_rng_preserving_reentrant(layer) for layer in self._layers)
            and get_global_world_size() == 1
        )

    def plan(self, key: Hashable, device: torch.device, credit: bool = True) -> _PlannedForward:
        """The forward's plan. A key without a profile measures fully checkpointed, the held bytes released first (its
        growth is not known yet). Else the budget is charged with the held bytes, and the longest tail of calls whose
        bytes fit it skips its recompute, or every call where the key's step graph holds their activations in that pool
        (``credit``). A step that would not fit with the held bytes releases them first."""
        reader = self._reader
        if key not in self._profiles:
            if reader.held(device):
                reader.release(device)
            return _PlannedForward(key, device, reader.allocated(device), None, 0)
        planned = self._fit(key, device, credit, may_release=True)
        if planned is None:
            reader.release(device)
            planned = self._fit(key, device, credit, may_release=False)
        return planned

    @contextmanager
    def planned_forward(self, planned: _PlannedForward) -> Iterator[None]:
        """Run the forward inside under ``planned``, its calls counted from the first. A forward that makes another
        number of layer calls than its key's measured step keeps the calls past that count checkpointed and drops the
        key's profile, so the next forward of the key measures again."""
        if self.active is not None:
            raise RuntimeError("A recompute-skip forward started inside another on the same backbone.")
        planned.calls, planned.call_bytes, planned.forward_at, planned.checked = 0, [], [], False
        planned.rebuilt = {}
        self.active = planned
        try:
            yield
        finally:
            self.active = None
        if not planned.measuring and planned.calls != len(planned.profile.call_bytes):
            self._profiles.pop(planned.key, None)
            logger.warning(
                f"Recompute skip: a forward under input key {planned.key!r} made {planned.calls} decoder-layer calls "
                f"where its measured step made {len(planned.profile.call_bytes)}; the key measures again."
            )

    @contextmanager
    def outside_plan(self) -> Iterator[None]:
        """A forward run inside the planned one in flight (from a layer's hook): its calls keep their installed
        checkpoints and leave that plan's count alone."""
        active, self.active = self.active, None
        try:
            yield
        finally:
            self.active = active

    def run_planned(self, planned: _PlannedForward, forward: Callable, *args, **kwargs):
        """``forward(*args, **kwargs)`` under ``planned``. A plan crediting a step graph that runs outside a CUDA graph
        capture, the graph's eager stand-in, is made again without the credit: its activations then take memory
        outside the pool."""
        if planned.graphed and not torch.cuda.is_current_stream_capturing():
            planned = self.plan(planned.key, planned.device, credit=False)
        with self.planned_forward(planned):
            return forward(*args, **kwargs)

    def has_room_for(self, planned: _PlannedForward, pool_bytes: int) -> bool:
        """Whether ``planned``'s step still keeps every call with ``pool_bytes`` more held: what a step graph of it adds,
        whose pool then holds the activations its kept calls would. False once its tail was shortened as it ran."""
        profile = planned.profile
        if not planned.keeps_every_call:
            return False
        budget = device_budget_bytes(planned.total, planned.outside + pool_bytes, profile.peak, profile.reserved_peak)
        return budget - planned.start_allocated - profile.growth - profile.reserve >= 0

    def register_graph(self, planned: _PlannedForward, graph: object | None) -> None:
        """Remember the step graph ``planned``'s forward replayed or captured: while it lives, its key's plans credit
        it."""
        if graph is not None:
            self._graphs[planned.key] = weakref.ref(graph)

    def observe_backward(self, planned: _PlannedForward, output: torch.Tensor) -> None:
        """Read the step's peak when ``output``'s backward ends, through a hook its gradient fires."""
        if output.requires_grad:
            output.register_hook(functools.partial(self._queue_backward_end, planned))

    def run_call(self, layer: GradientCheckpointingLayer, call: Callable, args: tuple, kwargs: dict):
        """``call(layer, *args, **kwargs)`` as the active plan has it: on a kept graph, measured, or as is, with only the
        layer's checkpoint function swapped, and each rebuildable input of a checkpointed call stored as its recipe. A
        plan outside a graph pool rechecks at its tail's first call (:meth:`_shorten_tail`)."""
        planned = self.active
        if planned is None:
            return call(layer, *args, **kwargs)
        index, skips = planned.take_call()
        if planned.measuring and not in_backward_pass():
            planned.forward_at.append(self._reader.allocated(planned.device) - planned.start_allocated)
        if skips and not planned.checked and not planned.graphed:
            planned.checked = True
            skips = self._shorten_tail(planned, index)
        checkpoint = layer._gradient_checkpointing_func
        if skips:
            replacement = self._kept.get(checkpoint) or self._kept.setdefault(checkpoint, _kept_graph(checkpoint))
            stored = nullcontext()
        else:
            rebuilt = planned.rebuilt.setdefault(index, [0])
            stored = torch.autograd.graph.saved_tensors_hooks(functools.partial(_pack, rebuilt), _unpack)
            replacement = self._measuring(checkpoint, planned, index) if planned.measuring else checkpoint
        layer._gradient_checkpointing_func = replacement
        try:
            with stored:
                return call(layer, *args, **kwargs)
        finally:
            layer._gradient_checkpointing_func = checkpoint

    def _shorten_tail(self, planned: _PlannedForward, index: int) -> bool:
        """At the tail's first call: the longest tail that still fits once the bytes allocated past the measured
        step's at this call, and memory taken outside the allocator since the plan (read off the device unless a CUDA
        graph is being captured), are taken off the room; whether this call is still in it."""
        reader, profile, device = self._reader, planned.profile, planned.device
        budget = planned.budget
        if not (device.type == "cuda" and torch.cuda.is_current_stream_capturing()):
            free, total = reader.free_and_total(device)
            outside = total - free - reader.reserved(device) + reader.held(device)
            if outside > planned.outside:
                budget = device_budget_bytes(total, outside, profile.peak, profile.reserved_peak)
        excess = reader.allocated(device) - planned.start_allocated - profile.forward_at[index]
        room = budget - planned.start_allocated - profile.growth - profile.reserve - max(excess, 0)
        skipped = min(max(bisect.bisect_right(profile.tail_bytes, room) - 1, 0), planned.skipped)
        if skipped < planned.skipped:
            logger.warning(
                f"Recompute skip: {excess / _MIB:.1f} MiB more was allocated before the kept calls of input key "
                f"{planned.key!r} than in its measured step; {skipped} of {planned.skipped} calls keep their graph."
            )
            planned.skipped = skipped
        return len(profile.call_bytes) - planned.skipped <= index

    def _fit(self, key: Hashable, device: torch.device, credit: bool, may_release: bool) -> _PlannedForward | None:
        """The profiled key's plan under the budget charged with the held bytes; None where ``may_release`` and the held
        bytes cost the plan a kept call: even full checkpointing does not fit beside them, or a key whose activations
        they do not hold keeps fewer calls than it would without them."""
        reader, profile = self._reader, self._profiles[key]
        start_allocated = reader.allocated(device)
        free, total = reader.free_and_total(device)
        held = reader.held(device)
        outside = total - free - reader.reserved(device) + held
        budget = device_budget_bytes(total, outside, profile.peak, profile.reserved_peak)
        room = budget - start_allocated - profile.growth - profile.reserve
        graph = self._graphs.get(key) if credit and room >= 0 else None
        graphed = graph is not None and graph() is not None
        calls = len(profile.call_bytes)
        skipped = calls if graphed else max(bisect.bisect_right(profile.tail_bytes, room) - 1, 0)
        # Freed, the pool would add its share at the allocated-to-reserved ratio to the room.
        room_free = room + held * profile.peak // max(profile.reserved_peak, profile.peak)
        kept_free = max(bisect.bisect_right(profile.tail_bytes, room_free) - 1, 0)
        if held and may_release and (room < 0 or (not graphed and skipped < kept_free)):
            return None
        if self._skipped.get(key) != (skipped, graphed):
            self._skipped[key] = (skipped, graphed)
            held_where = "in a step graph's pool" if graphed else "held"
            logger.info(
                f"Recompute skip: {skipped} of {calls} layer calls keep their graph for input key {key!r} "
                f"({profile.tail_bytes[skipped] / _GIB:.2f} GiB of activations {held_where}, {room / _GIB:.2f} GiB free "
                f"under the {budget / _GIB:.2f} GiB budget, {held / _GIB:.2f} GiB of graph pools charged)."
            )
        return _PlannedForward(key, device, start_allocated, profile, skipped, total, outside, budget, graphed)

    def _measuring(self, checkpoint: Callable, planned: _PlannedForward, index: int) -> Callable:
        """``checkpoint`` whose recompute of the call records its allocation growth, what the call holds when it keeps
        its graph; ``functools.wraps`` keeps the ``__wrapped__`` chain to the installed ``partial``."""
        allocated = functools.partial(self._reader.allocated, planned.device)

        def measured(function: Callable, *args, **kwargs):
            if not in_backward_pass():
                return function(*args, **kwargs)
            start = allocated()
            output = function(*args, **kwargs)
            planned.call_bytes[index] = max(allocated() - start, 0)
            return output

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(measured, function), *args, **kwargs)

        return measuring

    def _queue_backward_end(self, planned: _PlannedForward, grad: torch.Tensor) -> None:
        if not planned.backward_queued:
            planned.backward_queued = True
            torch.autograd.Variable._execution_engine.queue_callback(functools.partial(self._finish, planned))

    def _finish(self, planned: _PlannedForward) -> None:
        """At the end of the backward: a measuring step stores its key's profile; a planned one raises its key's growth
        to what it saw when its prediction was low, so a later step never repeats an underestimate."""
        reader = self._reader
        peak = reader.peak(planned.device)
        growth = peak - planned.start_allocated
        if planned.measuring:
            if None in planned.call_bytes or len(planned.forward_at) != len(planned.call_bytes):
                logger.warning(
                    f"Recompute skip: a call under input key {planned.key!r} did not recompute in its backward, so "
                    "the key stays fully checkpointed."
                )
                return
            # A kept call holds the inputs its checkpoint rebuilt in the measured step.
            held = (grown + planned.rebuilt[index][0] for index, grown in enumerate(planned.call_bytes))
            profile = self._profiles[planned.key] = _KeyProfile(
                tuple(held),
                tuple(planned.forward_at),
                growth,
                peak,
                reader.reserved_peak(planned.device),
            )
            logger.info(
                f"Recompute skip: input key {planned.key!r} measured: step growth {growth / _MIB:.0f} MiB, reserve "
                f"{profile.reserve / _MIB:.0f} MiB, per call MiB {[round(size / _MIB, 1) for size in profile.call_bytes]}."
            )
            return
        profile = self._profiles.get(planned.key)
        if profile is None:  # dropped by a forward that made another number of calls
            return
        predicted = profile.growth + profile.tail_bytes[planned.skipped]
        if growth > predicted:
            logger.warning(
                f"Recompute skip: input key {planned.key!r} grew {(growth - predicted) / _MIB:.1f} MiB past its "
                "prediction; later steps budget for it."
            )
            self._profiles[planned.key] = replace(profile, growth=growth - profile.tail_bytes[planned.skipped])


def _attach(
    backbone: torch.nn.Module, layers: Sequence[GradientCheckpointingLayer], reader: DeviceMemory | None
) -> RecomputeSkip:
    """A :class:`RecomputeSkip` over ``backbone``, set on it and each of ``layers``."""
    skip = RecomputeSkip(layers, reader, backbone)
    for module in (backbone, *layers):
        setattr(module, _SKIP_ATTR, skip)
    return skip


def find_recompute_skip(module: torch.nn.Module) -> RecomputeSkip | None:
    """The plans ``module`` (a backbone or one of its decoder layers) shares, None where none is installed."""
    return getattr(module, _SKIP_ATTR, None)


def install_recompute_skip(
    backbone: torch.nn.Module, layers: Sequence[GradientCheckpointingLayer], reader: DeviceMemory | None
) -> RecomputeSkip:
    """Attach one :class:`RecomputeSkip` to ``backbone`` and each of its ``layers``; the one in place if there is."""
    return find_recompute_skip(backbone) or _attach(backbone, layers, reader)


def suspend_recompute_skip(model: torch.nn.Module) -> None:
    """Keep every call of ``model``'s text decoder layers checkpointed, for a run whose checkpointing another planner
    owns: a skip would change the step that planner measures."""
    backbone = backbone_with_layers(base_transformers_model(model))
    if backbone is None:
        return
    _attach(backbone, tuple(decoder_layers(backbone)), None)


def run_layer_call(layer: GradientCheckpointingLayer, call: Callable, *args, **kwargs):
    """A decoder layer's ``__call__`` through its backbone's plan (:meth:`RecomputeSkip.run_call`), ``call(layer, *args,
    **kwargs)`` itself where it has none; returns what the call returns."""
    skip = find_recompute_skip(layer)
    if skip is None:
        return call(layer, *args, **kwargs)
    return skip.run_call(layer, call, args, kwargs)
