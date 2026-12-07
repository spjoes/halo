"""Inkling 2's recompute skip and step graphs together, on CPU: the step graphs record the skip's kept-graph step, each
reentrant call's own backward included, through the real capture and replay code on a graph stand-in whose replay runs
again what its capture ran, on the same static buffers and gradient sinks. Every loss, gradient and update matches the
fully checkpointed run with both knobs off bit for bit, one micro-batch a step or two accumulated, LoRA or full; a replay
adding its summed terms to the held gradient at once is caught."""

from __future__ import annotations

import contextlib
import threading
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils._pytree import tree_flatten

import halo.models.families.inkling2 as inkling2
import halo.models.step_graphs as graphs
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.recompute_skip import DeviceMemory, find_recompute_skip, install_recompute_skip
from tests.common.inkling2 import TINY_INKLING2_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

LENGTH = 24
STEPS = 5
# The reference row's LoRA targets, on the text model's names.
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
# A device every plan fits on: each call keeps its graph once its key is measured.
ROOMY = DeviceMemory(
    lambda d: 0, lambda d: 1, lambda d: 0, lambda d: 1, lambda d: (1 << 40, 1 << 40), device_type="cpu"
)


class _Stream:
    def wait_stream(self, other) -> None:
        pass


class _Rerun:
    """A CUDA graph stand-in: a replay runs again what the capture ran, with grad as the recorded forward had it, and
    writes the result into the tensors the capture returned, as a replay rewrites the recorded tensors in place."""

    capturing = False

    def capture(self, run):
        self.run = run
        _Rerun.capturing = True
        try:
            self.recorded = run()
        finally:
            _Rerun.capturing = False
        return self.recorded

    def replay(self) -> None:
        with torch.enable_grad():
            fresh = self.run()
        with torch.no_grad():
            for old, new in zip(tree_flatten(self.recorded)[0], tree_flatten(fresh)[0], strict=True):
                if isinstance(old, torch.Tensor) and old is not new:
                    old.copy_(new)


@pytest.fixture
def stand_in(monkeypatch):
    """``run_step`` on CPU past the run checks, with the device, streams and memory readings stubbed and
    :class:`_Rerun` for every graph; the build, the capture's self-check and the replay are the real ones."""
    stream = _Stream()
    state = graphs._DeviceGraphs(stream, (0, 0), stream, threading.get_ident())
    monkeypatch.setattr(graphs, "_is_run_admitted", lambda kwargs: True)
    monkeypatch.setattr(graphs, "_captured", lambda graph, pool, run: graph.capture(run))
    monkeypatch.setattr(graphs, "_device_graphs", lambda: state)
    monkeypatch.setitem(graphs._devices, 0, state)
    monkeypatch.setattr(graphs, "_optimizer_steps", [0])
    monkeypatch.setattr(graphs, "_device_index", lambda device: 0)
    stubs = {
        "current_device": lambda: 0,
        "current_stream": lambda: stream,
        "stream": lambda s: contextlib.nullcontext(),
        "synchronize": lambda: None,
        "empty_cache": lambda: None,
        "CUDAGraph": _Rerun,
        "graph_pool_handle": lambda: (0, 0),
        "is_current_stream_capturing": lambda: _Rerun.capturing,
        "memory_allocated": lambda *args: 0,
        "memory_reserved": lambda *args: 0,
        "max_memory_reserved": lambda *args: 0,
        "get_device_properties": lambda device: SimpleNamespace(total_memory=1 << 40),
    }
    for name, value in stubs.items():
        monkeypatch.setattr(torch.cuda, name, value)
    return state


def _build(family: str, lora: bool):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    if family == "inkling2_loop_text":
        excite_messages(model)
    model.config.use_cache = False
    apply_ep_layers(model, single_process_ep_config())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    if lora:
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS))
    return model.train()


def _text_model(model):
    return next(module for module in model.modules() if type(module).__name__.endswith("TextModel"))


def _batch(seed: int) -> dict:
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(3, TINY_INKLING2_TEXT["vocab_size"], (1, LENGTH), generator=generator)
    return {"input_ids": ids, "labels": ids.clone()}


def _train(model, micro_batches: int) -> tuple[list, list]:
    """Each step's losses and gradients over ``micro_batches`` accumulated micro-batches, and the trained values."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=1e-1)
    steps = []
    for step in range(STEPS):
        losses = []
        for micro in range(micro_batches):
            loss = model(**_batch(step * micro_batches + micro)).loss
            loss.backward()
            losses.append(loss.detach())
        steps.append((losses, [None if p.grad is None else p.grad.clone() for p in params]))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return steps, [p.detach().clone() for p in params]


def _same(mine: torch.Tensor | None, theirs: torch.Tensor | None) -> bool:
    return mine is theirs is None or (
        mine is not None and theirs is not None and torch.equal(graphs.bits(mine), graphs.bits(theirs))
    )


@pytest.mark.parametrize("family", ["inkling2_loop_text", "inkling2_text"])
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
@pytest.mark.parametrize("micro_batches", [1, 2])
def test_graphed_kept_steps_train_bit_for_bit_as_full_checkpointing(
    stand_in, monkeypatch, family, lora, micro_batches
):
    """The skip measures the key, keeps every call from the next forward on, and the graphs warm on it, capture it
    after the optimizer step and replay it after; the run matches both knobs off at every step."""
    monkeypatch.setenv("HALO_INKLING2_SKIP_RECOMPUTE", "0")
    monkeypatch.setattr(inkling2, "inkling2_step_graphs", lambda: False)
    reference, reference_params = _train(_build(family, lora), micro_batches)
    monkeypatch.setenv("HALO_INKLING2_SKIP_RECOMPUTE", "1")
    monkeypatch.setattr(inkling2, "inkling2_step_graphs", lambda: True)
    model = _build(family, lora)
    text = _text_model(model)
    install_recompute_skip(text, text.layers, ROOMY)
    graphed, graphed_params = _train(model, micro_batches)
    held = list(graphs._table(text, inkling2.STEP_GRAPHS).graphs.values())
    forwards = STEPS * micro_batches
    # The measuring forward and the first sighting run eagerly; the capturing forward replays, as every later one.
    assert len(held) == 1 and held[0].replays == forwards - 2, (len(held), held and held[0].replays)
    assert find_recompute_skip(text).active is None
    for step, ((losses, grads), (eager_losses, eager_grads)) in enumerate(zip(graphed, reference, strict=True)):
        assert all(_same(a, b) for a, b in zip(losses, eager_losses, strict=True)), f"step {step}: a loss differs"
        differing = [i for i, (a, b) in enumerate(zip(grads, eager_grads, strict=True)) if not _same(a, b)]
        assert not differing, f"step {step}: gradients {differing} differ"
    assert all(_same(a, b) for a, b in zip(graphed_params, reference_params, strict=True))


def test_a_forward_that_runs_no_graph_frees_the_idle_pool_and_training_captures_again(stand_in, monkeypatch):
    """An eval forward under no_grad (and any other call the graphs do not take) releases the idle pool before it
    runs, without refusing the key: the next training steps warm and capture it again."""
    model = _build("inkling2_loop_text", lora=True)
    text = _text_model(model)
    install_recompute_skip(text, text.layers, ROOMY)
    _train(model, 1)  # measured, warmed, captured, replayed
    table = graphs._table(text, inkling2.STEP_GRAPHS)
    assert len(table.graphs) == 1 and stand_in.graphs
    model.eval()
    with torch.no_grad():
        model(**_batch(99))
    model.train()
    assert not table.graphs and not stand_in.graphs and not table.refused
    _train(model, 1)
    assert len(table.graphs) == 1


def test_adding_a_replays_sum_to_the_held_gradient_at_once_is_caught(stand_in, monkeypatch):
    """Adding a replay's summed terms to the held gradient at once (``G + (g_3 + g_2 + g_1)``), in place of the
    checkpoint's per-call adds (``((G + g_3) + g_2) + g_1``), differs from full checkpointing on Mini's looped calls
    once a micro-batch's gradient is held."""
    load = graphs._load_sinks

    def summed_apart(graph, held):
        load(graph, [None] * len(held))

    def added_at_once(graph, held):
        fresh = graphs._param_views([flat.clone() for flat in graph.flats], graph.slices, graph.trainable)
        for param, grad, step in zip(graph.trainable, held, fresh, strict=True):
            if step is not None:
                param.grad = step if grad is None else grad.add_(step)

    monkeypatch.setattr(graphs, "_load_sinks", summed_apart)
    monkeypatch.setattr(graphs, "_store_sinks", added_at_once)
    monkeypatch.setenv("HALO_INKLING2_SKIP_RECOMPUTE", "0")
    monkeypatch.setattr(inkling2, "inkling2_step_graphs", lambda: False)
    reference, _ = _train(_build("inkling2_loop_text", True), 2)
    monkeypatch.setenv("HALO_INKLING2_SKIP_RECOMPUTE", "1")
    monkeypatch.setattr(inkling2, "inkling2_step_graphs", lambda: True)
    model = _build("inkling2_loop_text", True)
    install_recompute_skip(_text_model(model), _text_model(model).layers, ROOMY)
    graphed, _ = _train(model, 2)
    assert any(
        not _same(a, b)
        for (_, grads), (_, eager_grads) in zip(graphed, reference, strict=True)
        for a, b in zip(grads, eager_grads, strict=True)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
