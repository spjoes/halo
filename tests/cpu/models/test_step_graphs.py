"""Step graphs on CPU: the call key, the run checks, which calls are candidates, the region's allowlist and the adapter
states a capture admits, the guard a replay checks, the decision flow (one attempt per key after an optimizer step,
room, a replayed forward awaiting its backward, failures falling back to eager, the pool's lifetime), the replay's
autograd function on stand-in graphs (gradients accumulated as eager does, a stale backward refused), the knob, and
Inkling 2's opt-in: its eager path with the masks built outside equals upstream's forward, its calls and refusals, and
its declaration admits the whole text model at EP1 under the row's LoRA, the release's included."""

import contextlib
import gc
import textwrap
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from peft import IA3Config, LoraConfig, get_peft_model
from transformers import PretrainedConfig

import halo.models.families.inkling2 as inkling2
import halo.models.step_graphs as graphs
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.env import inkling2_step_graphs
from halo.models.families.inkling2 import STEP_GRAPHS, apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.model_classes import LIGER_ROLE_ATTR
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.repo import probe_findings
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LENGTH = 24
# The reference row's LoRA targets, on the text model's names.
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
_KNOB = "HALO_INKLING2_STEP_GRAPHS"


def test_the_key_holds_each_leafs_layout_value_and_the_tree():
    def key(hidden, positions, offset=0, switches=("a", True), name="position_ids", masks=None):
        return graphs.call_signature({"hidden": hidden, name: positions, "offset": offset, "masks": masks}, switches)

    hidden, positions = torch.zeros(1, 8, 4), torch.zeros(1, 8, dtype=torch.long)
    base = key(hidden, positions)
    assert base is not None and base == key(torch.ones(1, 8, 4), torch.ones(1, 8, dtype=torch.long))
    variants = [
        key(hidden.transpose(1, 2).contiguous().transpose(1, 2), positions),
        key(hidden.double(), positions),
        key(hidden.clone().requires_grad_(), positions),
        key(torch.zeros(1, 9, 4), torch.zeros(1, 9, dtype=torch.long)),
        key(hidden, positions, offset=8),
        key(hidden, positions, switches=("a", False)),
        key(hidden, positions, name="positions"),
        key(hidden, positions, masks={"full": None, "linear": None}),
        key(hidden, positions, masks={"full": torch.ones(1, 8), "linear": None}),
    ]
    assert all(variant is not None and variant != base for variant in variants)
    assert len(set(variants)) == len(variants)


def test_the_key_holds_the_fp32_matmul_precision_and_deterministic_mode():
    """A replay keeps the kernels of its capture, and both pick eager's (TF32 under ``high``)."""
    precision, deterministic = torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled()
    keys = set()
    try:
        for value in ("highest", "high", "medium"):
            torch.set_float32_matmul_precision(value)
            keys.add(graphs.call_signature({"x": torch.zeros(2)}, ()))
        torch.use_deterministic_algorithms(not deterministic)
        keys.add(graphs.call_signature({"x": torch.zeros(2)}, ()))
    finally:
        torch.set_float32_matmul_precision(precision)
        torch.use_deterministic_algorithms(deterministic)
    assert len(keys) == 4


def test_a_leaf_that_is_no_plain_tensor_or_scalar_has_no_key():
    for unkeyable in (object(), nn.Parameter(torch.zeros(2)), torch.zeros(2).as_subclass(_Sharded)):
        assert graphs.call_signature({"x": torch.zeros(2), "cache": unkeyable}, ()) is None, type(unkeyable)


def test_cpu_inputs_ranks_autocast_and_compile_traces_are_not_admitted(monkeypatch):
    assert not graphs._is_run_admitted({"x": torch.zeros(2)})
    monkeypatch.setattr(graphs.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(graphs.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda", 0)))
    cuda = {"x": torch.empty(0, device="meta"), "masks": {"full": None}}
    assert graphs._is_run_admitted(cuda)
    for target, name, value in (
        (graphs, "is_multi_rank_run", lambda: True),
        (graphs.torch, "is_autocast_enabled", lambda device: device == "cuda"),
        (graphs.torch.compiler, "is_compiling", lambda: True),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(target, name, value)
            assert not graphs._is_run_admitted(cuda), name


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))
        self._forced_topk_indices = None
        self._capture_routing = False
        self._lowp = None


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2)
        self.expert = _Expert()
        self.gradient_checkpointing = False


class _Stack(nn.Module):
    """A text model's shape: an embedding the region never calls, layers, and a config."""

    def __init__(self):
        super().__init__()
        self.config = PretrainedConfig(use_cache=False)
        self.embed = nn.Embedding(4, 2)
        self.layers = nn.ModuleList([_Layer(), _Layer()])
        self.gradient_checkpointing = False


# What a family declares for ``_Stack``: its own types, and the leaves and containers PEFT's LoRA holds.
_SPEC = graphs.StepGraphSpec(
    module_types=frozenset(
        {_Stack, _Layer, _Expert, nn.Linear, nn.ModuleList, nn.ModuleDict, nn.ParameterDict, nn.Identity}
    ),
    module_names=frozenset(),
    switches=lambda model: (),
    host_caches=(),
    outside=lambda model: (model.embed,),
)


def _stack() -> _Stack:
    """A fresh model, its graph table built from ``_SPEC``."""
    model = _Stack().train()
    graphs._table(model, _SPEC)
    return model


def _guard(model: nn.Module) -> tuple:
    guard = graphs._admit(model, graphs._table(model, _SPEC), _SPEC)
    assert not isinstance(guard, str), guard
    return guard


def test_the_region_leaves_out_what_the_family_runs_before_it():
    model = _stack()
    region = graphs._table(model, _SPEC).region
    assert model not in region and model.embed not in region and model.layers[1].expert in region
    model.embed.register_forward_hook(lambda *_: None)  # the embedding's input-grad hook runs eagerly, outside
    assert not isinstance(graphs._admit(model, graphs._table(model, _SPEC), _SPEC), str)


@pytest.mark.parametrize(
    ("change", "candidate"),
    [
        (lambda model, call: None, True),
        (lambda model, call: model.eval(), False),
        (lambda model, call: call.update(cache=object()), False),
        (lambda model, call: call.update(use_cache=True), False),
        (lambda model, call: setattr(model.config, "use_cache", True), False),
        (lambda model, call: (setattr(model.config, "use_cache", True), call.update(use_cache=False)), True),
        (
            lambda model, call: (
                setattr(model.config, "use_cache", True),
                setattr(model, "gradient_checkpointing", True),
            ),
            True,
        ),
        (lambda model, call: call["kwargs"].update(output_router_logits=True), False),
        (lambda model, call: setattr(model.config, "output_hidden_states", True), False),
        (lambda model, call: call["kwargs"].update(return_dict=False), False),
        (lambda model, call: setattr(model.layers[1], "gradient_checkpointing", True), False),
    ],
    ids=[
        "plain",
        "eval",
        "cache",
        "use_cache",
        "config_cache",
        "cache_off",
        "gc_model",
        "record",
        "config_record",
        "tuple",
        "ckpt",
    ],
)
def test_a_candidate_trains_with_grad_and_takes_no_cache_recording_or_checkpoint(change, candidate):
    model, call = _stack(), {"cache": None, "use_cache": None, "kwargs": {}}
    change(model, call)
    assert graphs.is_candidate(model, _SPEC, call["cache"], call["use_cache"], call["kwargs"]) is candidate
    with torch.no_grad():
        assert not graphs.is_candidate(model, _SPEC, call["cache"], call["use_cache"], call["kwargs"])


def test_the_replay_guard_sees_modules_parameters_hooks_and_call_state():
    model = _stack()
    guard, region = _guard(model), graphs._table(model, _SPEC).region
    assert graphs._is_unchanged(guard, region)
    with torch.no_grad():
        model.layers[0].proj.weight.add_(1.0)  # an in-place step keeps the address the graph reads
    assert graphs._is_unchanged(guard, region)
    for register in ("register_forward_pre_hook", "register_forward_hook", "register_full_backward_hook"):
        handle = getattr(model.layers[0].proj, register)(lambda *_: None)
        assert not graphs._is_unchanged(guard, region), register
        handle.remove()
    for attr, value in (
        ("_forced_topk_indices", torch.zeros(4, 2, dtype=torch.long)),
        ("_capture_routing", True),
        ("_lowp", object()),
        (graphs.BALANCING_BIASES_ATTR, torch.zeros(4)),
    ):
        previous = getattr(model.layers[1].expert, attr, None)
        setattr(model.layers[1].expert, attr, value)
        assert not graphs._is_unchanged(guard, region), attr
        setattr(model.layers[1].expert, attr, previous)
    assert graphs._is_unchanged(guard, region)
    for change in (
        lambda model: setattr(model.layers[0].proj, "weight", nn.Parameter(model.layers[0].proj.weight.detach() + 0)),
        lambda model: setattr(model.layers[0].proj.bias, "data", torch.zeros(2)),
        lambda model: model.layers[0].proj.weight.requires_grad_(False),
        lambda model: setattr(model.layers[1], "proj", nn.Linear(2, 2)),  # a child swapped, its old one still alive
        lambda model: model.layers[0].proj.weight.register_hook(lambda grad: grad * 2),  # a tensor hook after capture
        lambda model: model.layers[0].proj.weight.register_post_accumulate_grad_hook(lambda param: None),
        lambda model: model.layers[1].eval(),
        lambda model: model.layers[0].register_module("extra", nn.Identity()),  # a slot added, none replaced
    ):
        model = _stack()
        guard = _guard(model)
        change(model)
        assert not graphs._is_unchanged(guard, graphs._table(model, _SPEC).region)


@pytest.mark.parametrize(
    "unadmitted",
    [
        lambda model: setattr(model.layers[0], "dropout", nn.Dropout(0.0)),  # a type the spec does not name
        lambda model: model.layers[0].proj.eval(),
        lambda model: setattr(model.layers[0].expert, "attention_dropout", 0.1),
        lambda model: model.layers[0].register_full_backward_pre_hook(lambda *_: None),
        lambda model: setattr(model.layers[0].expert, "_capture_routing", True),
        lambda model: model.layers[0].expert.register_buffer("shard", torch.zeros(2).as_subclass(_Sharded)),
        lambda model: model.layers[0].proj.weight.register_hook(lambda grad: grad * 2),
        lambda model: setattr(model, "__class__", type("FSDPStack", (_Stack,), {})),  # as an FSDP wrap swaps it
    ],
    ids=[
        "unnamed_type",
        "eval_mode",
        "attention_dropout",
        "backward_hook",
        "ep_state",
        "subclass",
        "tensor_hook",
        "wrap",
    ],
)
def test_a_region_holding_anything_unnamed_is_not_admitted(unadmitted):
    model = _stack()
    assert not isinstance(graphs._admit(model, graphs._table(model, _SPEC), _SPEC), str)
    unadmitted(model)
    graphs._models.pop(model)
    assert isinstance(graphs._admit(model, graphs._table(model, _SPEC), _SPEC), str)


class _Sharded(torch.Tensor):  # stands in for a DTensor, which this layer cannot import
    pass


def _liger_rebrand(base: type) -> type:
    """A class as Halo's Liger role swap makes it: a subclass carrying its base's name and the role marker."""
    rebrand = type(base.__name__, (base,), {"__module__": base.__module__})
    setattr(rebrand, LIGER_ROLE_ATTR, "rms_norm")
    return rebrand


def test_halos_liger_swap_of_a_named_class_is_admitted_and_no_other_subclass():
    rebrand = _liger_rebrand(_Expert)
    for kind, admitted in (
        (rebrand, True),
        (type("_Expert", (_Expert,), {"__module__": _Expert.__module__}), False),  # a lookalike without the marker
        (type("_Expert", (rebrand,), {"__module__": _Expert.__module__}), False),  # a subclass of the swap
    ):
        model = _Stack().train()
        model.layers[0].expert.__class__ = kind
        assert isinstance(graphs._admit(model, graphs._table(model, _SPEC), _SPEC), str) is not admitted, kind


def _lora_stack(**config):
    """A ``_Stack`` with LoRA on its projections, B moved off zero so the adapters change the output."""
    peft_model = get_peft_model(_Stack(), LoraConfig(r=2, target_modules=["proj"], **config))
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)
    return peft_model, peft_model.base_model.model.train()


def test_the_key_holds_each_adapters_switch_and_scale():
    peft_model, model = _lora_stack()
    adapters = graphs._table(model, _SPEC).adapters
    assert len(adapters) == 2 and not isinstance(graphs._admit(model, graphs._table(model, _SPEC), _SPEC), str)
    enabled = graphs._adapter_state(adapters)
    assert enabled is not None
    with peft_model.disable_adapter():
        assert graphs._adapter_state(adapters) not in (None, enabled)
    assert graphs._adapter_state(adapters) == enabled
    adapters[0].scale_layer(2.0)
    assert graphs._adapter_state(adapters) not in (None, enabled)


@pytest.mark.parametrize("variant", ["dora", "dropout", "two_active", "merged", "cast_off", "ia3"])
def test_an_adapter_other_than_one_plain_lora_has_no_key(variant):
    if variant == "ia3":
        model = get_peft_model(_Stack(), IA3Config(target_modules=["proj"], feedforward_modules=[])).base_model.model
    else:
        config = {"use_dora": True} if variant == "dora" else {"lora_dropout": 0.1} if variant == "dropout" else {}
        peft_model, model = _lora_stack(**config)
        if variant == "two_active":
            peft_model.add_adapter("second", LoraConfig(r=2, target_modules=["proj"]))
            peft_model.base_model.set_adapter(["default", "second"])
        elif variant == "merged":
            peft_model.base_model.merge_adapter()
        elif variant == "cast_off":
            model.layers[0].proj.cast_input_dtype_enabled = False
    adapters = graphs._table(model, _SPEC).adapters
    assert adapters and graphs._adapter_state(adapters) is None


@pytest.fixture
def knob(monkeypatch):
    inkling2_step_graphs.cache_clear()
    yield monkeypatch
    inkling2_step_graphs.cache_clear()


@pytest.mark.parametrize(("value", "expected"), [(None, True), ("1", True), ("0", False), ("off", False)])
def test_the_knob_defaults_on_and_is_read_once(knob, value, expected):
    if value is None:
        knob.delenv(_KNOB, raising=False)
    else:
        knob.setenv(_KNOB, value)
    assert inkling2_step_graphs() is expected
    knob.setenv(_KNOB, "1" if not expected else "0")
    assert inkling2_step_graphs() is expected


@pytest.mark.parametrize(
    "make",
    [
        lambda v: torch.full((), v, dtype=torch.long).expand(6, 6),
        lambda v: (torch.arange(5) + v).unsqueeze(0).expand(3, 5),
        lambda v: (torch.arange(24.0) + v).reshape(4, 6).t(),
        lambda v: (torch.arange(24.0).reshape(2, 3, 4) + v).requires_grad_(),
    ],
    ids=["broadcast_scalar", "broadcast_row", "transposed", "trained"],
)
def test_a_static_buffer_keeps_its_inputs_layout_and_takes_its_values(make):
    leaf = make(1)
    buffer = graphs._static_buffer(leaf)
    assert buffer.shape == leaf.shape and buffer.stride() == leaf.stride() and buffer.dtype == leaf.dtype
    assert buffer.requires_grad == leaf.requires_grad and buffer.is_leaf
    for value in (1, 5):
        graphs._fill([buffer], [make(value)])
        assert torch.equal(buffer.detach(), make(value).detach())


def test_a_static_buffer_carries_only_its_inputs_host_caches():
    leaf, buffer = torch.zeros(1, 4), torch.zeros(1, 4)
    leaf._taps, leaf._bounds = (), object()
    buffer._bounds = object()  # a per-forward cache a capture hung on the buffer
    graphs._keep_host_caches([buffer, 3], [leaf, 3], ("_taps", "_missing"))
    assert buffer.__dict__ == {"_taps": ()}


@pytest.fixture
def staged(monkeypatch):
    """``run_step`` on CPU past the run checks, the device state and the memory gate, with the build and the replay
    stood in for: the device state, and the counts of builds and replays."""
    state = graphs._DeviceGraphs(None, None, "caller", threading.get_ident())
    counts = {"built": 0, "replayed": 0}

    def build(model, forward, kwargs, state_, guard, host_caches):
        counts["built"] += 1
        pool = graphs.torch.cuda.memory_reserved()  # the stand-in reports the reserved reading as its pool
        state_.pool_bytes += pool  # as the build counts what its captures reserve, kept or not
        return graphs._StepGraph(None, None, [], [], None, [], [], [], [], (), guard, pool_bytes=pool)

    def replay(graph, state_, kwargs):
        counts["replayed"] += 1
        graph.replays += 1
        return ("replayed", graph)

    monkeypatch.setattr(graphs, "_is_run_admitted", lambda kwargs: True)
    for name, value in (("current_device", 0), ("current_stream", "caller")):
        monkeypatch.setattr(graphs.torch.cuda, name, lambda value=value: value)
    for name in ("memory_allocated", "memory_reserved", "max_memory_reserved"):
        monkeypatch.setattr(graphs.torch.cuda, name, lambda: 0)
    monkeypatch.setattr(graphs.torch.cuda, "get_device_properties", lambda device: SimpleNamespace(total_memory=100))
    monkeypatch.setitem(graphs._devices, 0, state)
    monkeypatch.setattr(graphs, "_ensure_device_graphs", lambda: state)
    pools = iter(range(1, 1000))
    monkeypatch.setattr(graphs.torch.cuda, "graph_pool_handle", lambda: (next(pools), 0))
    monkeypatch.setattr(graphs, "_build_graph", build)
    monkeypatch.setattr(graphs, "_replay", replay)
    monkeypatch.setattr(graphs, "_warned", set())
    return state, counts


def _doubled(model, x):
    return x * 2


def _call(model, x, forward=_doubled, fits=None):
    return graphs.run_step(model, forward, {"x": x}, _SPEC, fits)


def _optimizer_step(model: nn.Module) -> None:
    """One step of an optimizer over ``model``'s trained parameters (none takes a gradient here)."""
    torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.0).step()


def _sighted_twice(model, x, forward=_doubled, fits=None):
    """A first sighting, an optimizer step, and the sighting that may capture."""
    _call(model, x, forward, fits)
    _optimizer_step(model)
    return _call(model, x, forward, fits)


def _warnings(caplog, text: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and text in r.getMessage()]


def test_no_capture_before_an_optimizer_step_completes_since_the_first_sighting(staged):
    """Gradient accumulation over four micro-batches: the key waits for the step, then one call captures and the next
    replays."""
    state, counts = staged
    model, x = _stack(), torch.ones(3)
    for _ in range(4):
        assert torch.equal(_call(model, x), x * 2)
    assert counts == {"built": 0, "replayed": 0}
    _optimizer_step(_stack())  # another model's optimizer step does not count for this one
    assert torch.equal(_call(model, x), x * 2) and counts == {"built": 0, "replayed": 0}
    _optimizer_step(model)
    assert _call(model, x)[0] == "replayed"
    assert counts == {"built": 1, "replayed": 1} and len(state.graphs) == 1
    assert _call(model, x)[0] == "replayed" and counts == {"built": 1, "replayed": 2}
    assert torch.equal(_call(model, torch.ones(4)), torch.ones(4) * 2)  # another shape is its own key


def test_a_failed_capture_runs_eager_refuses_its_key_and_logs_once(staged, monkeypatch, caplog):
    state, counts = staged

    def failing(*args):
        counts["built"] += 1
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(graphs, "_build_graph", failing)
    for model in (_stack(), _stack()):
        x = torch.ones(3)
        assert torch.equal(_sighted_twice(model, x), x * 2)
        assert torch.equal(_call(model, x), x * 2)
    assert counts == {"built": 2, "replayed": 0} and not state.graphs
    assert len(_warnings(caplog, "a capture failed")) == 1


def test_a_failed_capture_runs_eager_once_its_build_is_freed(staged, monkeypatch):
    """The eager stand-in runs after the handler: inside it, the error's traceback would keep the failed build's state
    (its pool, sinks and reference gradients) alive beside the eager step's own activations."""
    builds = []

    class _Build:
        pass

    def failing(*args):
        build = _Build()
        builds.append(weakref.ref(build))
        raise RuntimeError("CUDA out of memory")

    alive = []

    def forward(model, x):
        if builds:
            alive.append(builds[0]() is not None)
        return x * 2

    monkeypatch.setattr(graphs, "_build_graph", failing)
    assert torch.equal(_sighted_twice(_stack(), torch.ones(3), forward), torch.ones(3) * 2)
    assert alive == [False]


def test_a_decision_that_raises_runs_eager_and_logs_once(staged, monkeypatch, caplog):
    def raising(model):
        raise KeyError("config")

    spec = graphs.StepGraphSpec(_SPEC.module_types, frozenset(), raising, (), _SPEC.outside)
    model, x = _stack(), torch.ones(3)
    for _ in range(3):
        assert torch.equal(graphs.run_step(model, _doubled, {"x": x}, spec), x * 2)
    assert len(_warnings(caplog, "admitting the step raised")) == 1


def test_a_full_device_refuses_the_capture(staged, monkeypatch):
    _, counts = staged
    monkeypatch.setattr(graphs.torch.cuda, "max_memory_reserved", lambda: 95)
    model, x = _stack(), torch.ones(3)
    assert torch.equal(_sighted_twice(model, x), x * 2)
    assert counts["built"] == 0 and graphs._table(model, _SPEC).refused


def test_a_capture_whose_pool_leaves_too_little_room_is_dropped(staged, monkeypatch, caplog):
    state, counts = staged
    monkeypatch.setattr(graphs.torch.cuda, "memory_reserved", lambda: 95)  # the pool took most of the device
    model, x = _stack(), torch.ones(3)
    assert torch.equal(_sighted_twice(model, x), x * 2)
    assert counts == {"built": 1, "replayed": 0} and not state.graphs and not graphs._table(model, _SPEC).graphs
    assert _warnings(caplog, "left too little memory")


@pytest.mark.parametrize("refusing", [None, "before", "after"])
def test_a_callers_budget_replaces_the_headroom_rule_before_and_after_a_capture(staged, monkeypatch, refusing):
    """The budget is asked of the activations the first sighting measured with the capture's two copies of the trained
    gradients, then of the pool the capture grew with its sinks, and the headroom rule is not: a device the run's peak
    reservation fills still captures when the budget says it fits."""
    state, counts = staged
    model, x = _stack(), torch.ones(3)
    gradients = graphs._nbytes(
        graphs._trainable(graphs._table(model, _SPEC).region)
    )  # the stack, not what precedes it
    before, pool, asked = 3 + 2 * gradients + x.numel() * x.element_size(), 7, []
    allocated = iter((0, 3))
    monkeypatch.setattr(graphs.torch.cuda, "memory_allocated", lambda: next(allocated))
    monkeypatch.setattr(graphs.torch.cuda, "memory_reserved", lambda: pool)
    monkeypatch.setattr(graphs.torch.cuda, "max_memory_reserved", lambda: 99)

    def fits(pool_bytes):
        asked.append(pool_bytes)
        return {"before": before, "after": pool}.get(refusing) != pool_bytes

    result = _sighted_twice(model, x, fits=fits)
    assert asked == ([before] if refusing == "before" else [before, pool])
    if refusing is None:
        assert result[0] == "replayed" and state.pool_bytes == pool and graphs._table(model, _SPEC).graphs
    else:
        assert torch.equal(result, x * 2) and counts["replayed"] == 0 and not state.graphs and state.pool_bytes == 0
        assert counts["built"] == (refusing == "after") and graphs._table(model, _SPEC).refused


def test_the_pool_counts_while_a_graph_lives_and_a_release_returns_it(staged, monkeypatch):
    state, _ = staged
    emptied = []
    monkeypatch.setattr(graphs.torch.cuda, "memory_reserved", lambda: 7)
    monkeypatch.setattr(graphs.torch.cuda, "empty_cache", lambda: emptied.append(True))
    device = torch.device("cuda", 0)
    model, x = _stack(), torch.ones(3)
    assert graphs.graph_pool_bytes(device) == 0 and graphs.find_last_step_graph(model) is None
    _, graph = _sighted_twice(model, x)
    assert graphs.graph_pool_bytes(device) == 7 and graphs.find_last_step_graph(model) is graph
    _call(model, torch.ones(4))  # another key, eager
    assert graphs.find_last_step_graph(model) is None
    window = graphs._Window()  # a replayed forward awaiting its backward keeps the pool
    state.window = graphs.weakref.ref(window)
    graphs.release_graphs(device)
    assert graphs.graph_pool_bytes(device) == 7 and state.graphs and not emptied
    del window
    graphs.release_graphs(device)
    assert (
        graphs.graph_pool_bytes(device) == 0
        and not state.graphs
        and not graphs._table(model, _SPEC).graphs
        and emptied
    )
    assert torch.equal(_call(model, x), x * 2) and graphs._table(model, _SPEC).refused  # released keys stay eager


def test_a_new_graphs_first_replay_takes_the_guarded_path(staged, monkeypatch, caplog):
    """A capture's first live replay that fails runs the call eagerly and refuses its key, as a cached graph's does."""
    state, counts = staged

    def failing(graph, state_, kwargs):
        raise RuntimeError("CUDA out of memory cloning the outputs")

    monkeypatch.setattr(graphs, "_replay", failing)
    model, x = _stack(), torch.ones(3)
    assert torch.equal(_sighted_twice(model, x), x * 2)
    assert counts["built"] == 1 and graphs._table(model, _SPEC).refused and _warnings(caplog, "a replay failed")


def test_the_budget_after_a_capture_charges_what_the_graph_holds_beside_its_pool(staged, monkeypatch):
    """The sinks, the static inputs and the clone of the outputs each replay hands on, beside the pool's growth."""
    held = [torch.zeros(2), torch.zeros(3), torch.zeros(4), torch.zeros(5)]

    def build(model, forward, kwargs, state_, guard, host_caches):
        return graphs._StepGraph(
            None, None, [held[0], 7], [held[1]], None, [], [held[2]], [held[3]], [], (), guard, 0, 0, 9
        )

    monkeypatch.setattr(graphs, "_build_graph", build)
    asked = []
    _sighted_twice(_stack(), torch.ones(3), fits=lambda pool: asked.append(pool) or True)
    assert asked[-1] == 9 + 4 * (2 + 3 + 4 + 5)


def test_a_failed_capture_leaves_its_pool_growth_counted_while_another_graph_lives(monkeypatch):
    """The pool keeps what a failed capture reserved while any graph of it lives, so the budget counts it."""
    stream = SimpleNamespace(wait_stream=lambda other: None)
    state = graphs._DeviceGraphs(stream, (0, 0), stream, threading.get_ident())
    live = graphs._StepGraph(None, None, [], [], None, [], [], [], [], (), ())
    state.graphs.add(live)
    reserved = [10]
    for name, value in (
        ("stream", lambda s: contextlib.nullcontext()),
        ("synchronize", lambda: None),
        ("empty_cache", lambda: None),
        ("CUDAGraph", object),
        ("current_stream", lambda: stream),
        ("memory_reserved", lambda: reserved[0]),
    ):
        monkeypatch.setattr(graphs.torch.cuda, name, value)

    def captured(graph, pool, run):
        reserved[0] += 5
        raise RuntimeError("operation not permitted when stream is capturing")

    monkeypatch.setattr(graphs, "_captured", captured)
    model = _stack()
    graphs._table(model, _SPEC)
    with pytest.raises(RuntimeError, match="stream is capturing"):
        graphs._build_graph(model, _doubled, {"x": torch.ones(3)}, state, (), ())
    assert state.pool_bytes == 5 and live in state.graphs


def test_graphs_past_the_cap_are_dropped(staged, monkeypatch):
    state, _ = staged
    monkeypatch.setattr(graphs, "_GRAPHS_PER_MODEL", 2)
    model = _stack()
    for length in (1, 2, 3):
        _sighted_twice(model, torch.ones(length))
    assert len(graphs._table(model, _SPEC).graphs) == 2 and len(state.graphs) == 2


def test_a_pool_is_shared_while_a_graph_lives_and_fresh_once_none_does(staged):
    state, _ = staged
    first_pool = state.pool
    model = _stack()
    _sighted_twice(model, torch.ones(3))
    pool = state.pool
    _sighted_twice(model, torch.ones(4))
    assert state.pool is pool and pool != first_pool
    del model
    gc.collect()
    _sighted_twice(_stack(), torch.ones(3))
    assert state.pool != pool


def test_a_hooked_region_refuses_and_says_so_once(staged, monkeypatch, caplog):
    _, counts = staged
    for _ in range(2):
        model = _stack()
        model.layers[0].register_forward_hook(lambda *_: None)
        _sighted_twice(model, torch.ones(3))
    assert counts["built"] == 0 and len(_warnings(caplog, "module hook")) == 1


def test_a_capture_reads_the_region_live_after_a_block_is_replaced(staged):
    """A block replaced after the table was built: the next capture builds its region, adapters and targets from the
    live modules, and the graphs that named the old block go."""
    state, _ = staged
    model = _stack()
    _sighted_twice(model, torch.ones(3))
    old, model.layers[1] = model.layers[1], _Layer()
    _sighted_twice(model, torch.ones(4))
    region = graphs._table(model, _SPEC).region
    assert model.layers[1] in region and old not in region and len(graphs._table(model, _SPEC).graphs) == 1


def test_a_changed_region_drops_its_graph_and_refuses_its_key(staged, caplog):
    state, counts = staged
    model, x = _stack(), torch.ones(3)
    _sighted_twice(model, x)
    model.layers[0].proj = nn.Linear(2, 2)
    assert torch.equal(_call(model, x), x * 2)
    assert counts["replayed"] == 1 and not state.graphs and _warnings(caplog, "changed after the capture")


def test_a_call_while_a_replayed_forward_awaits_its_backward_runs_eager(staged):
    """Two forwards before one backward: the second must not overwrite the first's activations in the pool."""
    state, counts = staged
    model, x = _stack(), torch.ones(3)
    _sighted_twice(model, x)
    window = graphs._Window()
    state.window = graphs.weakref.ref(window)
    assert torch.equal(_call(model, x), x * 2) and counts["replayed"] == 1
    del window  # the first forward's autograd graph is gone
    assert _call(model, x)[0] == "replayed"


@pytest.mark.parametrize("elsewhere", ["stream", "thread"])
def test_a_call_from_another_stream_or_thread_runs_eager(staged, monkeypatch, elsewhere):
    _, counts = staged
    model, x = _stack(), torch.ones(3)
    _sighted_twice(model, x)
    if elsewhere == "stream":
        monkeypatch.setattr(graphs.torch.cuda, "current_stream", lambda: "another")
        assert torch.equal(_call(model, x), x * 2)
    else:
        result = []
        thread = threading.Thread(target=lambda: result.append(_call(model, x)))
        thread.start()
        thread.join()
        assert torch.equal(result[0], x * 2)
    assert counts["replayed"] == 1


class _StandIn:
    """A graph that runs ``run`` on each replay, in place of the recorded kernels."""

    def __init__(self, run):
        self.run = run

    def replay(self):
        self.run()


def _product_graph(weight: torch.Tensor, shape=(3,)) -> graphs._StepGraph:
    """Stand-in graphs of ``y = x * weight`` over static buffers, the gradients accumulated as the backward graph's
    AccumulateGrad adds them: into the input's sink and the weight's, in a flat buffer, each loaded before."""
    x = torch.zeros(shape, requires_grad=True)
    out, grad_out, sink_x, flat = (
        torch.zeros(shape),
        torch.zeros(shape),
        torch.zeros(shape),
        torch.zeros(weight.numel()),
    )

    def forward():
        out.copy_(x.detach() * weight.detach())

    def backward():
        sink_x.add_(grad_out * weight.detach())
        flat.add_((grad_out * x.detach()).reshape(-1))

    return graphs._StepGraph(
        _StandIn(forward), _StandIn(backward), [x], [out], None, [grad_out], [sink_x], [flat], [(0, 0)], (weight,), ()
    )


def _replayed(graph, x, state):
    return graphs._Replayed.apply(graph, state, [x], x, *graph.trainable)[0]


def test_a_replays_gradients_accumulate_as_eager_and_alias_no_static_buffer():
    state, weight = graphs._DeviceGraphs(None, None, "caller", 0), torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    graph = _product_graph(weight)
    inputs = [torch.tensor([1.0, 1.0, 1.0], requires_grad=True), torch.tensor([2.0, 0.5, 4.0], requires_grad=True)]
    for x in inputs:  # two micro-batches into one step
        _replayed(graph, x, state).pow(2).sum().backward()
        assert state.window is None
    eager_weight = weight.detach().clone().requires_grad_()
    for x in inputs:
        (x.detach() * eager_weight).pow(2).sum().backward()
    assert torch.equal(weight.grad, eager_weight.grad)
    assert torch.equal(inputs[1].grad, 2 * inputs[1].detach() * weight.detach() ** 2)
    assert (
        weight.grad.data_ptr() != graph.flats[0].data_ptr()
        and inputs[1].grad.data_ptr() != graph.input_sinks[0].data_ptr()
    )


def test_a_replay_adds_into_the_held_gradient_and_keeps_a_first_gradients_signed_zeros():
    """A held ``.grad`` takes the replay's terms in place, as eager's AccumulateGrad adds them; with none, the sink
    starts at -0.0, so a gradient of -0.0 comes back as eager's stolen -0.0, not +0.0."""
    state, weight = graphs._DeviceGraphs(None, None, "caller", 0), torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    graph = _product_graph(weight)
    held = torch.tensor([0.5, -1.0, 2.0])
    weight.grad = held
    x = torch.tensor([1.0, 3.0, -2.0], requires_grad=True)
    _replayed(graph, x, state).sum().backward()
    assert weight.grad is held and torch.equal(held, torch.tensor([1.5, 2.0, 0.0]))
    weight.grad = None
    _replayed(graph, torch.tensor([-0.0, 1.0, -0.0], requires_grad=True), state).sum().backward()
    assert torch.equal(graphs.bits(weight.grad), graphs.bits(torch.tensor([-0.0, 1.0, -0.0])))


def test_a_backward_after_another_replay_or_a_second_time_raises():
    state, weight = graphs._DeviceGraphs(None, None, "caller", 0), torch.ones(3, requires_grad=True)
    graph = _product_graph(weight)
    first = _replayed(graph, torch.ones(3, requires_grad=True), state).sum()
    assert state.window is not None and state.window() is not None
    _replayed(graph, torch.ones(3, requires_grad=True), state)
    with pytest.raises(RuntimeError, match="activations are overwritten"):
        first.backward()
    loss = _replayed(graph, torch.ones(3, requires_grad=True), state).sum()
    loss.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="activations are overwritten"):
        loss.backward()


def test_flat_gradients_group_by_dtype_and_skip_the_unused():
    grads = (torch.ones(2, 2), None, torch.zeros(3, dtype=torch.float64), torch.full((2,), 2.0))
    flats, slices = graphs._flat_gradients(grads)
    assert [flat.dtype for flat in flats] == [torch.float32, torch.float64]
    assert slices == [(0, 0), None, (1, 0), (0, 4)]
    assert torch.equal(flats[0], torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0, 2.0]))


def _tiny_mini(*, ep: bool = True, tuner=None):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.config.use_cache = False
    if ep:
        apply_ep_layers(model, single_process_ep_config())
    return (get_peft_model(model, tuner) if tuner is not None else model).train()


def _text_model(model):
    return next(module for module in model.modules() if type(module).__name__.endswith("TextModel"))


def test_inkling2_admits_its_whole_text_model_at_ep1_under_the_rows_lora():
    text = _text_model(_tiny_mini(tuner=LoraConfig(r=4, target_modules=LORA_TARGETS)))
    table = graphs._table(text, STEP_GRAPHS)
    assert (
        text.embed_tokens not in table.region
        and len(table.adapters) == 5 * TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
    )
    assert not isinstance(graphs._admit(text, table, STEP_GRAPHS), str), graphs._admit(text, table, STEP_GRAPHS)
    assert graphs._adapter_state(table.adapters) is not None


def test_inkling2_does_not_admit_upstreams_experts_or_another_tuner():
    text = _text_model(_tiny_mini(ep=False))  # upstream's experts read their routing to the host
    assert "SparseMoeBlock" in graphs._admit(text, graphs._table(text, STEP_GRAPHS), STEP_GRAPHS)
    text = _text_model(_tiny_mini(tuner=IA3Config(target_modules=["q_proj.linear"], feedforward_modules=[])))
    assert graphs._adapter_state(graphs._table(text, STEP_GRAPHS).adapters) is None


# The release's own config (Inkling-2-Mini at the revision the reference row pins), which the offline image cache lacks.
_RELEASE_CONFIG = Path(__file__).parents[2] / "common" / "inkling2_mini_release_config.json"


def test_the_release_text_model_is_admitted_after_the_loads_class_swaps():
    """The reference row's load, on the meta device in a fresh interpreter (its patches rebind transformers' classes
    for the process): the family patches, Liger's default roles (which rebrand the RMSNorm), EP1 layers and the row's
    LoRA. The release's whole text model is then admitted, its Liger norms among the modules."""
    script = textwrap.dedent(
        f"""
        import json
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers.models.inkling2_loop import configuration_inkling2_loop, modeling_inkling2_loop
        import halo.distributed.expert_parallel.moe_layer.layer as ep_layer_module
        import halo.models.step_graphs as graphs
        from halo.distributed.expert_parallel.parallelize import apply_ep_layers
        from halo.model_loading.liger.dispatch import apply_liger_kernel
        from halo.model_loading.model_preparation import apply_family_patches
        from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
        from halo.models.families.inkling2 import STEP_GRAPHS
        from halo.models.introspection.model_classes import liger_rebranded_base
        from tests.common.parallelism import single_process_ep_config

        release = json.loads(open({str(_RELEASE_CONFIG)!r}).read())
        release.pop("quantization_config")  # the load dequantizes the experts and drops it
        config = configuration_inkling2_loop.Inkling2LoopConfig(**release)
        apply_family_patches(config, INKLING2_RELATIVE_FLEX)
        apply_liger_kernel(config, needs_ep_layers=True)
        with torch.device("meta"):
            model = modeling_inkling2_loop.Inkling2LoopForConditionalGeneration(config)
        ep_layer_module.current_device = lambda: torch.device("meta")  # keep the meta build on meta
        apply_ep_layers(model, single_process_ep_config())
        model = get_peft_model(model, LoraConfig(r=16, target_modules={LORA_TARGETS!r})).train()
        text = model.base_model.model.model.language_model
        table = graphs._table(text, STEP_GRAPHS)
        guard = graphs._admit(text, table, STEP_GRAPHS)
        problems = [guard] if isinstance(guard, str) else []
        layers = release["text_config"]["num_hidden_layers"]
        if len(table.adapters) != 5 * layers or graphs._adapter_state(table.adapters) is None:
            problems.append(f"{{len(table.adapters)}} adapters, keyed: {{graphs._adapter_state(table.adapters) is not None}}")
        if not any(liger_rebranded_base(type(m)) for m in table.region):
            problems.append("no Liger rebrand in the region, so the case this guards did not arise")
        print("PROBLEMS:" + "|".join(problems))
        """
    )
    assert probe_findings(script, "PROBLEMS:") == []


def _ids(batch: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (batch, LENGTH), generator=generator)


@pytest.mark.parametrize(
    "inputs",
    [
        lambda: {"input_ids": _ids(1)},
        lambda: {
            "input_ids": _ids(2),
            "attention_mask": torch.ones(2, LENGTH, dtype=torch.long).index_fill_(1, torch.arange(5), 0),
        },
        lambda: {"input_ids": _ids(2), "position_ids": (torch.arange(LENGTH) + 3).expand(2, LENGTH)},
        lambda: {"input_ids": _ids(1), "attention_mask": torch.ones(1, LENGTH, dtype=torch.long)},
    ],
    ids=["one_row", "left_padded", "offset_positions", "all_ones_mask"],
)
def test_inkling2s_eager_path_with_the_masks_built_outside_is_upstreams_forward(knob, inputs):
    """On CPU every candidate runs eagerly through the opt-in, its masks and positions built before upstream's
    forward; the text model's output and every gradient match the knob-off forward bit for bit."""
    results, handed = [], []
    real = inkling2.run_step

    def recording(model, forward, kwargs, spec):
        handed.append(kwargs)
        return real(model, forward, kwargs, spec)

    knob.setattr(inkling2, "run_step", recording)
    for value in ("1", "0"):
        knob.setenv(_KNOB, value)
        inkling2_step_graphs.cache_clear()
        model = _tiny_mini(ep=False, tuner=LoraConfig(r=4, target_modules=LORA_TARGETS))
        hidden = _text_model(model)(**inputs()).last_hidden_state
        hidden.float().pow(2).sum().backward()
        grads = [param.grad for param in model.parameters() if param.requires_grad]
        results.append((hidden.detach(), grads))
    assert len(handed) == 1 and isinstance(handed[0]["attention_mask"], dict)
    assert set(handed[0]["attention_mask"]) == {"full_attention", "sliding_attention", "linear_attention"}
    (on, on_grads), (off, off_grads) = results
    assert torch.equal(graphs.bits(on), graphs.bits(off))
    assert all(torch.equal(graphs.bits(a), graphs.bits(b)) for a, b in zip(on_grads, off_grads, strict=True))


@pytest.mark.parametrize(
    "refused",
    [
        lambda model, call: call.update(
            position_ids=torch.cat([torch.arange(10), torch.arange(LENGTH - 10)]).unsqueeze(0)
        ),
        lambda model, call: enable_scoped_gradient_checkpointing(
            model, gradient_checkpointing_kwargs={"use_reentrant": True}
        ),
        lambda model, call: call.update(use_cache=True),
        lambda model, call: model.eval(),
        lambda model, call: call.update(output_hidden_states=True),
    ],
    ids=["packed", "checkpointing", "use_cache", "eval", "recorded"],
)
def test_inkling2_hands_the_graphs_no_packed_checkpointed_cached_eval_or_recording_step(knob, refused):
    knob.delenv(_KNOB, raising=False)
    handed = []
    knob.setattr(inkling2, "run_step", lambda *args: handed.append(args) or pytest.fail("handed to the graphs"))
    model, call = _tiny_mini(ep=False, tuner=LoraConfig(r=4, target_modules=LORA_TARGETS)), {"input_ids": _ids(1)}
    refused(model, call)
    _text_model(model)(**call)
    assert not handed


def test_inkling2s_key_switches_are_the_attention_the_checkpointing_and_every_layer_knob(knob):
    knob.delenv(_KNOB, raising=False)
    model = _tiny_mini()
    text = _text_model(model)
    assert STEP_GRAPHS.switches(text) == (
        text.config._attn_implementation,
        False,
        *(True,) * len(inkling2._LAYER_KNOBS),
    )
    knob.setenv(inkling2._LAYER_KNOBS[0], "0")
    assert STEP_GRAPHS.switches(text)[2] is False
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    assert STEP_GRAPHS.switches(text)[1] is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
