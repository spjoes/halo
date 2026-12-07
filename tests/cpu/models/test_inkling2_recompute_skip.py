#!/usr/bin/env python
"""Inkling 2's recompute skip: a training forward runs the tail of its layer calls the memory budget covers unchecked.
A skipped call's backward reads the same grad-mode activations its recompute would build, so every loss, gradient,
gradient norm and update matches full checkpointing bit for bit, whichever calls skip and however the plan changes
between steps. The budget is read on scripted allocator readings: the measured step, the tail it allows, and what
another allocation, a stale peak or a low prediction take from it."""

from __future__ import annotations

import logging
import math
from dataclasses import replace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2 as inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import in_backward_pass, install_recompute_scopes
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION
from halo.models.recompute_skip import (
    CUDA_DEVICE_MEMORY,
    DeviceMemory,
    find_recompute_skip,
    install_recompute_skip,
    suspend_recompute_skip,
)
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

KNOB = "HALO_INKLING2_SKIP_RECOMPUTE"
SEQ = 24
# Large enough that the fp32 messages a kept looped call holds past its scripted bytes (a few dozen KiB on the tiny
# Mini) stay inside half a call of slack.
CALL_BYTES = 1 << 24
BASE_BYTES = 1 << 30
GROWTH_BYTES = 1 << 24
# Two pre-loop layers, four looped three times, two after: 16 calls on Mini's tiny layout.
LOOP_CALLS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"] + (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * (
    TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
)
SMALL_CALLS = TINY_INKLING2_TEXT["num_hidden_layers"]
# Mini as a text model and as the composite the release is, and Small.
FAMILIES = {"inkling2_loop_text": LOOP_CALLS, "inkling2_loop": LOOP_CALLS, "inkling2_text": SMALL_CALLS}
# Per step, the calls the budget leaves room for; step 1 measures, fully checkpointed, whatever the room. The rest
# skip all, then some, then none, then some reaching into the second and third passes, then all again.
ROOMS = (None, "all", 5, 0, 9, "all")


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


@pytest.fixture(autouse=True)
def _knob_unset(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)


class ScriptedMemory:
    """Allocator readings for a CPU run: each call's recompute grows the allocation by ``CALL_BYTES``, the measured step
    peaks ``GROWTH_BYTES`` above its start, and the device leaves room for ``room_calls`` calls' activations above that
    peak, less ``held`` bytes another allocation holds, ``other_process`` bytes outside the allocator and ``pool`` bytes
    the step graphs' pool holds, which a release frees; a forward's reading adds ``retained`` bytes, which a test
    raises as kept calls hold more than their measured recompute."""

    def __init__(self):
        self.room_calls = 0
        self.held = 0
        self.other_process = 0
        self.peak_bytes = BASE_BYTES + GROWTH_BYTES
        self.pool = 0
        self.released = 0
        self.retained = 0
        self.reserve_calls = 1  # the plan keeps one call's bytes free beyond its tail
        self._backward_reads = 0
        self.reader = DeviceMemory(
            self._allocated,
            self._peak,
            lambda device: 0,
            self._peak,
            self._free_and_total,
            lambda device: self.pool,
            self._release,
            "cpu",
        )

    def _allocated(self, device) -> int:
        if not in_backward_pass():
            return BASE_BYTES + self.held + self.retained
        self._backward_reads += 1
        return BASE_BYTES + self.held + CALL_BYTES * (self._backward_reads // 2)

    def _release(self, device) -> None:
        self.released += 1
        self.pool = 0

    def _peak(self, device) -> int:
        return self.peak_bytes + self.held

    def _free_and_total(self, device) -> tuple[int, int]:
        need = BASE_BYTES + GROWTH_BYTES + (self.room_calls + self.reserve_calls) * CALL_BYTES + CALL_BYTES // 2
        total = math.ceil(need / DENSE_BUDGET_FRACTION)
        return total - self.other_process, total


def _text_model(model):
    return next(
        m
        for m in model.modules()
        if isinstance(m, (loop_modeling.Inkling2LoopTextModel, inkling2_modeling.Inkling2TextModel))
    )


def _build(family: str, *, lora: bool, reentrant: bool, scoped: bool, preserve_rng: bool = True, dropout: float = 0.0):
    torch.manual_seed(0)
    model = tiny_family_model({**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[family])
    if family.startswith("inkling2_loop"):
        excite_messages(model)
    kwargs = {"use_reentrant": reentrant, "preserve_rng_state": preserve_rng}
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
    if scoped:
        install_recompute_scopes(model)
    if lora:
        targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]
        config = LoraConfig(r=4, lora_alpha=8, lora_dropout=dropout, target_modules=targets, init_lora_weights=False)
        model = get_peft_model(model, config)
    return model.train()


def _batch(shape: str, step: int) -> dict:
    vocab = TINY_INKLING2_TEXT["vocab_size"]
    generator = torch.Generator().manual_seed(100 + step)
    rows = 2 if shape in ("padded", "batch", "ones") else 1
    input_ids = torch.randint(0, vocab, (rows, SEQ), generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if shape in ("padded", "ones"):
        mask = torch.ones_like(input_ids)
        if shape == "padded":
            mask[1, -7:] = 0
            batch["labels"][1, -7:] = -100
        batch["attention_mask"] = mask
    elif shape == "packed":
        batch["position_ids"] = torch.cat([torch.arange(10), torch.arange(SEQ - 10)]).unsqueeze(0)
    return batch


def _count_layer_runs(model) -> list[int]:
    """Each decoder layer's forward runs: its calls plus its checkpoint recomputes."""
    runs = [0]
    for layer in _text_model(model).layers:
        layer.mlp.register_forward_hook(lambda *_: runs.__setitem__(0, runs[0] + 1))
    return runs


def _train(model, shape: str, rooms, memory: ScriptedMemory | None, total_calls: int) -> list:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    runs = _count_layer_runs(model)
    steps = []
    for step, room in enumerate(rooms):
        if memory is not None:
            memory.room_calls = total_calls if room == "all" else (room or 0)
        before = runs[0]
        loss = model(**_batch(shape, step)).loss
        loss.backward()
        # A composite's vision tower trains in a full fine-tune and takes no gradient from text rows.
        grads = [None if p.grad is None else p.grad.clone() for p in params]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps.append((loss.detach(), norm, grads, runs[0] - before))
    return steps, [p.detach().clone() for p in params]


def _same(mine: torch.Tensor | None, theirs: torch.Tensor | None) -> bool:
    return mine is theirs is None or (mine is not None and theirs is not None and torch.equal(mine, theirs))


def _skipped(room, total_calls: int) -> int:
    if room is None:
        return 0
    return total_calls if room == "all" else min(room, total_calls)


@pytest.mark.parametrize("family", list(FAMILIES))
@pytest.mark.parametrize("shape", ["row", "padded", "packed", "batch"])
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_every_skip_plan_trains_bit_for_bit_as_full_checkpointing(family, shape, lora):
    total_calls = FAMILIES[family]
    reference, reference_params = _train(
        _build(family, lora=lora, reentrant=True, scoped=False), shape, ROOMS, None, total_calls
    )
    memory = ScriptedMemory()
    model = _build(family, lora=lora, reentrant=True, scoped=False)
    install_recompute_skip(_text_model(model), _text_model(model).layers, memory.reader)
    planned, planned_params = _train(model, shape, ROOMS, memory, total_calls)
    for step, (room, ref, got) in enumerate(zip(ROOMS, reference, planned, strict=True)):
        assert ref[3] == 2 * total_calls, f"step {step}: the reference checkpoints every call"
        # A packed row keeps every checkpoint: its convolutions gather per document start, which its key cannot bound.
        skipped = 0 if shape == "packed" else _skipped(room, total_calls)
        assert got[3] == 2 * total_calls - skipped, f"step {step}: the plan skipped other calls"
        assert torch.equal(got[0], ref[0]), f"step {step}: loss {got[0]} != {ref[0]}"
        assert torch.equal(got[1], ref[1]), f"step {step}: grad norm {got[1]} != {ref[1]}"
        for index, (mine, theirs) in enumerate(zip(got[2], ref[2], strict=True)):
            assert _same(mine, theirs), f"step {step}: gradient {index} differs"
    for mine, theirs in zip(planned_params, reference_params, strict=True):
        assert torch.equal(mine, theirs)


@pytest.mark.parametrize(
    ("reentrant", "preserve_rng"),
    [(True, True), (False, True), (True, False)],
    ids=["reentrant", "non_reentrant", "rng_not_preserved"],
)
@pytest.mark.parametrize("scoped", [True, False], ids=["scoped", "bare"])
def test_only_the_reentrant_rng_preserving_checkpoint_skips_and_every_kind_stays_exact(
    reentrant, preserve_rng, scoped
):
    """The kept graph reproduces the reentrant checkpoint that preserves the RNG state; under any other the calls keep
    their installed checkpoint, so training is exact either way."""
    family = "inkling2_loop_text"
    built = {"lora": True, "reentrant": reentrant, "scoped": scoped, "preserve_rng": preserve_rng}
    reference, _ = _train(_build(family, **built), "row", ROOMS, None, LOOP_CALLS)
    memory = ScriptedMemory()
    model = _build(family, **built)
    install_recompute_skip(_text_model(model), _text_model(model).layers, memory.reader)
    planned, _ = _train(model, "row", ROOMS, memory, LOOP_CALLS)
    skips = reentrant and preserve_rng
    for room, ref, got in zip(ROOMS, reference, planned, strict=True):
        assert got[3] == ref[3] - (_skipped(room, LOOP_CALLS) if skips else 0)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])
        assert all(_same(mine, theirs) for mine, theirs in zip(got[2], ref[2], strict=True))


def test_a_checkpoint_callable_other_than_torchs_keeps_every_call():
    """Only torch's reentrant checkpoint in transformers' ``partial`` plans: a layer whose checkpoint is another callable
    keeps it for every call."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    for layer in _text_model(model).layers:
        installed = layer._gradient_checkpointing_func
        layer._gradient_checkpointing_func = lambda function, *args, installed=installed, **kwargs: installed(
            function, *args, **kwargs
        )
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS]


def test_dropout_under_a_checkpoint_that_does_not_preserve_the_rng_trains_as_it_does_and_draws_alike():
    """With LoRA dropout on and ``preserve_rng_state=False`` the stock recompute draws a fresh mask in the backward and
    advances the RNG; the skip keeps that checkpoint, so gradients and the RNG state after each step match it."""
    family, built = "inkling2_loop_text", {"lora": True, "reentrant": True, "scoped": False, "preserve_rng": False}
    runs = []
    for planned in (False, True):
        model = _build(family, dropout=0.25, **built)
        memory = ScriptedMemory()
        memory.room_calls = LOOP_CALLS
        if planned:
            install_recompute_skip(_text_model(model), _text_model(model).layers, memory.reader)
        torch.manual_seed(7)
        steps = []
        for step in range(3):
            model(**_batch("row", step)).loss.backward()
            grads = [p.grad.clone() for p in model.parameters() if p.requires_grad]
            model.zero_grad(set_to_none=True)
            steps.append((grads, torch.get_rng_state()))
        runs.append(steps)
    for (grads, rng), (eager_grads, eager_rng) in zip(runs[1], runs[0], strict=True):
        assert torch.equal(rng, eager_rng) and all(torch.equal(a, b) for a, b in zip(grads, eager_grads, strict=True))


def _recomputes_per_step(model, memory: ScriptedMemory, steps: int = 2, shape: str = "row") -> list[int]:
    runs = _count_layer_runs(model)
    recomputes = []
    for step in range(steps):
        before = runs[0]
        model(**_batch(shape, step)).loss.backward()
        model.zero_grad(set_to_none=True)
        recomputes.append(runs[0] - before - LOOP_CALLS)
    return recomputes


def _planned_loop_model(memory: ScriptedMemory):
    model = _build("inkling2_loop_text", lora=True, reentrant=True, scoped=False)
    install_recompute_skip(_text_model(model), _text_model(model).layers, memory.reader)
    return model


def test_the_knob_is_on_by_default_and_off_checkpoints_every_call(monkeypatch):
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    assert _recomputes_per_step(_planned_loop_model(memory), memory) == [LOOP_CALLS, 0]
    monkeypatch.setenv(KNOB, "0")
    assert _recomputes_per_step(_planned_loop_model(memory), memory) == [LOOP_CALLS, LOOP_CALLS]


def test_memory_held_elsewhere_shrinks_the_skipped_tail():
    """Bytes another allocation of this process holds are allocated at the forward's start, and another process's are
    outside the allocator: either takes its calls' worth from the tail."""
    memory = ScriptedMemory()
    model = _planned_loop_model(memory)
    memory.room_calls = 10
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 10]
    memory.held = 3 * CALL_BYTES
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS - 7]
    memory.held, memory.other_process = 0, 4 * CALL_BYTES
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS - 6]
    memory.other_process = 20 * CALL_BYTES
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS]


def test_memory_taken_before_the_kept_tail_shortens_it_to_what_still_fits():
    """At the tail's first call the plan reads the allocation once more: bytes past the measured step's at that call
    (here another allocation taken during the forward) come off its room, and the tail shortens to what still fits."""
    memory = ScriptedMemory()
    model = _planned_loop_model(memory)
    memory.room_calls = 10
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 10]
    text = _text_model(model)

    def take(module, args):
        memory.held = 4 * CALL_BYTES  # after the forward's start, before the tail's first call (call 6)

    handle = text.layers[1].register_forward_pre_hook(take)
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS - 6]
    handle.remove()


def test_the_plan_keeps_the_largest_calls_bytes_free_beyond_its_tail():
    """The measured reserve: room for ten calls and no more keeps nine, one call's bytes left free."""
    memory = ScriptedMemory()
    memory.reserve_calls = 0
    model = _planned_loop_model(memory)
    memory.room_calls = 10
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 9]


def test_memory_taken_outside_the_allocator_before_the_tail_shortens_it():
    """The tail check reads the device again: bytes another process or library took since the plan come off it."""
    memory = ScriptedMemory()
    model = _planned_loop_model(memory)
    memory.room_calls = 10
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 10]

    def take(module, args):
        memory.other_process = 4 * CALL_BYTES

    handle = _text_model(model).layers[1].register_forward_pre_hook(take)
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS - 6]
    handle.remove()


def test_what_the_forward_allocates_before_the_tail_is_not_charged_twice():
    """The forward's own growth up to the tail (each checkpointed call's saved inputs) is in the measured step's
    growth already: allocated that far as in the measured step, the plan keeps its whole tail."""
    memory = ScriptedMemory()
    model = _planned_loop_model(memory)
    text = _text_model(model)

    def grow(module, args):
        if not in_backward_pass():
            memory.retained += CALL_BYTES  # each call's input, saved by its checkpoint or held by its kept graph

    for layer in text.layers:
        layer.register_forward_pre_hook(grow)
    memory.room_calls = 10
    recomputes = []
    for step in range(3):
        memory.retained = 0
        recomputes += _recomputes_per_step(model, memory, steps=1)
    assert recomputes == [LOOP_CALLS, LOOP_CALLS - 10, LOOP_CALLS - 10]


def test_a_step_above_its_prediction_raises_the_next_ones_budget():
    memory = ScriptedMemory()
    model = _planned_loop_model(memory)
    memory.room_calls = 10
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 10]
    # The skipping step peaks four calls' worth above what the plan predicted for it.
    memory.peak_bytes += 10 * CALL_BYTES + 4 * CALL_BYTES
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS - 10, LOOP_CALLS - 6]


def test_a_stale_peak_above_the_step_keeps_every_call_checkpointed():
    """A peak the step did not reset counts as the step's own, which the budget then cannot cover."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    memory.peak_bytes = 10 * BASE_BYTES
    assert _recomputes_per_step(_planned_loop_model(memory), memory, steps=3) == [LOOP_CALLS] * 3


def test_each_input_key_is_measured_before_it_skips():
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2, shape="row") == [LOOP_CALLS, 0]
    assert _recomputes_per_step(model, memory, steps=2, shape="batch") == [LOOP_CALLS, 0]
    assert _recomputes_per_step(model, memory, steps=1, shape="row") == [0]


@pytest.mark.parametrize("graphs_on", [True, False], ids=["graphs_on", "graphs_off"])
def test_a_packed_row_keeps_every_checkpoint_and_a_padded_batch_is_its_own_key(monkeypatch, graphs_on):
    """A packed row's convolutions gather per document start, so two rows of one length differ in what they hold: it
    keeps every call checkpointed. A padded batch takes another convolution path than an unpadded one of its shape, so
    the key reads the built masks, with the step graphs on or off."""
    monkeypatch.setattr(inkling2, "inkling2_step_graphs", lambda: graphs_on)
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=3, shape="packed") == [LOOP_CALLS] * 3
    assert _recomputes_per_step(model, memory, steps=2, shape="ones") == [LOOP_CALLS, 0]
    assert _recomputes_per_step(model, memory, steps=2, shape="padded") == [LOOP_CALLS, 0]


def test_no_plan_where_a_layer_does_not_checkpoint_or_the_world_is_larger(monkeypatch):
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    _text_model(model).layers[-1].gradient_checkpointing = False
    # The last layer runs unchecked as its flag says; no other call skips.
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS - 1] * 2
    _text_model(model).layers[-1].gradient_checkpointing = True
    monkeypatch.setattr("halo.models.recompute_skip.get_global_world_size", lambda: 2)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS] * 2


def test_eval_and_no_grad_forwards_take_no_plan():
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    with torch.no_grad():
        model(**_batch("row", 0))
    model.eval()
    model(**_batch("row", 0)).loss.backward()
    model.train()
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]


def test_another_call_schedule_is_its_own_key_and_a_mismatch_measures_again():
    """The key holds the layer calls the config makes, so fewer loop passes measure afresh; a forward whose calls
    still differ from its measured step's keeps the calls past that count checkpointed and drops the profile."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]
    text = _text_model(model)
    text.config.loop_num_passes = 2
    calls = LOOP_CALLS - (
        TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
    )
    runs = _count_layer_runs(model)
    model(**_batch("row", 1)).loss.backward()
    assert runs[0] == 2 * calls, "a new schedule takes a measured, fully checkpointed step"
    skip = find_recompute_skip(text)
    key = next(key for key in skip._profiles if key[-1] == calls)
    planned = skip.plan(key, torch.device("cpu"))
    with skip.planned_forward(planned):
        for _ in range(calls - 1):
            skip.active.take_call()
    assert key not in skip._profiles and skip.active is None


def test_autocast_and_trained_parameters_are_part_of_the_key():
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]
    next(p for p in model.parameters() if p.requires_grad).requires_grad_(False)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]


def test_two_trained_sets_of_one_size_are_two_keys():
    """Freezing one adapter weight and training another of its size keeps the count and size of the trained set, not
    the set: the key measures again."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    first, second = [p for name, p in model.named_parameters() if "lora_A" in name][:2]
    assert first.shape == second.shape
    second.requires_grad_(False)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]
    first.requires_grad_(False)
    second.requires_grad_(True)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]


def test_a_forward_inside_a_planned_one_and_one_off_the_readers_device_keep_their_checkpoints():
    """A text-model forward run inside another's (from a layer's hook) and a forward on another kind of device than
    the reader's take no plan and no reading: their calls keep the installed checkpoints."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    text = _text_model(model)
    inner = []

    def nested(module, args):
        if not inner:
            inner.append(True)
            text(input_ids=_batch("row", 9)["input_ids"])

    handle = text.layers[0].register_forward_pre_hook(nested)
    # The first step also runs the inner forward's calls, unchecked by the plan; the second skips every call.
    assert _recomputes_per_step(model, memory, steps=2) == [2 * LOOP_CALLS, 0]
    handle.remove()

    def unread(device):
        raise AssertionError("a CPU forward read a CUDA reader")

    cuda_only = DeviceMemory(unread, unread, unread, unread, unread)
    other = _build("inkling2_loop_text", lora=True, reentrant=True, scoped=False)
    install_recompute_skip(_text_model(other), _text_model(other).layers, cuda_only)
    assert _recomputes_per_step(other, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS]


def test_a_suspended_skip_checkpoints_every_call_whatever_the_room():
    """``gradient_checkpointing_plan: auto`` suspends the skip, which would change the step the plan measures."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0]
    suspend_recompute_skip(model)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS]


class _Graph:
    """Stands in for a step graph, which a plan holds by weak reference."""


def _measured_loop_skip(memory: ScriptedMemory, room_calls: int = 10):
    """A planned Mini past its measured step, its backbone's plans and the measured key."""
    memory.room_calls = room_calls
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - room_calls]
    skip = find_recompute_skip(_text_model(model))
    return model, skip, next(iter(skip._profiles))


def test_a_graph_pool_is_charged_against_the_plans_and_credited_to_its_own_key():
    """The step graphs' pool comes off every plan's budget (here a sliver that costs no kept call); a key whose graph
    holds its activations there keeps every call while its step fits without them, and plans as any other once the
    graph is gone."""
    memory = ScriptedMemory()
    model, skip, key = _measured_loop_skip(memory)
    device, graph = torch.device("cpu"), _Graph()
    skip.register_graph(skip.plan(key, device), graph)
    memory.pool = 4 * CALL_BYTES
    planned = skip.plan(key, device)
    assert planned.graphed and planned.keeps_every_call and memory.released == 0
    del graph
    memory.pool = CALL_BYTES // 4
    planned = skip.plan(key, device)
    assert not planned.graphed and planned.skipped == 10 and memory.released == 0
    assert planned.outside == memory.pool  # charged: the budget left it out


def test_the_pool_is_released_before_an_unmeasured_key_and_where_a_step_needs_its_room():
    memory = ScriptedMemory()
    model, _, _ = _measured_loop_skip(memory)
    memory.pool = 4 * CALL_BYTES
    assert _recomputes_per_step(model, memory, steps=1, shape="padded") == [LOOP_CALLS]  # measured, pool released
    assert (memory.released, memory.pool) == (1, 0)
    memory.pool = 11 * CALL_BYTES  # not even full checkpointing fits beside it
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS - 10]
    assert (memory.released, memory.pool) == (2, 0)


def test_a_pool_that_costs_another_key_a_kept_call_is_released_and_its_own_key_keeps_it():
    """Skips win over graphs: a key whose activations the pool does not hold, and which would keep fewer calls with it
    charged, releases it; the key whose graph it holds plans on its credit and keeps it."""
    memory = ScriptedMemory()
    model, skip, row = _measured_loop_skip(memory)
    assert _recomputes_per_step(model, memory, steps=2, shape="batch") == [LOOP_CALLS, LOOP_CALLS - 10]
    batch = next(key for key in skip._profiles if key != row)
    device, graph = torch.device("cpu"), _Graph()
    skip.register_graph(skip.plan(row, device), graph)
    memory.pool = 4 * CALL_BYTES
    assert skip.plan(row, device).graphed and memory.released == 0
    planned = skip.plan(batch, device)
    assert (memory.released, memory.pool, planned.skipped) == (1, 0, 10)


def test_a_graphs_eager_stand_in_plans_without_its_credit_and_a_pool_is_checked_against_the_budget(monkeypatch):
    """Outside a CUDA graph capture, a forward under a credited plan (the graph's eager stand-in) is planned again
    without the credit, as its activations take memory outside the pool; a pool fits while the step does beside it."""
    memory = ScriptedMemory()
    _, skip, key = _measured_loop_skip(memory)
    device, graph = torch.device("cpu"), _Graph()
    skip.register_graph(skip.plan(key, device), graph)
    memory.pool = 4 * CALL_BYTES
    planned = skip.plan(key, device)

    def calls():
        for _ in range(LOOP_CALLS):
            skip.active.take_call()
        return skip.active.skipped, skip.active.graphed

    # Planned again without the credit, the pool would cost it four calls, so it is released and the tail is whole.
    for capturing, expected in ((True, (LOOP_CALLS, True)), (False, (10, False))):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda capturing=capturing: capturing)
        assert skip.run_planned(planned, calls) == expected
    assert memory.released == 1
    assert skip.has_room_for(planned, 6 * CALL_BYTES) and not skip.has_room_for(planned, 7 * CALL_BYTES)
    # A step graph is kept only for a step that kept every call: one whose tail shortened as it ran records fewer.
    planned.skipped -= 1
    assert not skip.has_room_for(planned, 0)


def test_a_second_backward_through_kept_calls_fails_loudly():
    """A retained graph's second backward would recompute under the stock checkpoint; a kept call's graph is freed by
    the first, so the second raises what happened and how to turn the skip off."""
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=1) == [LOOP_CALLS]
    loss = model(**_batch("row", 1)).loss
    loss.backward(retain_graph=True)
    with pytest.raises(RuntimeError, match="second backward reached a layer call that kept its graph"):
        loss.backward()


@pytest.mark.parametrize(
    ("name", "settings", "pages_freely"),
    [
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True", True),
        ("PYTORCH_ALLOC_CONF", "max_split_size_mb:512, expandable_segments:true", True),
        ("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False", False),
        (None, None, False),
    ],
)
def test_only_an_allocator_on_expandable_segments_bounds_the_next_allocation_by_bytes(
    monkeypatch, name, settings, pages_freely
):
    """Fixed segments can leave enough free bytes in pieces no allocation fits, so the skip plans only where the
    allocator maps memory page by page; elsewhere every call keeps its checkpoint."""
    for variable in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(variable, raising=False)
    if name is not None:
        monkeypatch.setenv(name, settings)
    assert CUDA_DEVICE_MEMORY.pages_freely() is pages_freely
    memory = ScriptedMemory()
    memory.room_calls = LOOP_CALLS
    memory.reader = replace(memory.reader, pages_freely=CUDA_DEVICE_MEMORY.pages_freely)
    model = _planned_loop_model(memory)
    assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, 0 if pages_freely else LOOP_CALLS]


def test_the_measured_calls_and_each_plan_are_logged_under_a_warning_root(caplog):
    """A trainer leaves the root at WARNING: the skip's own logger stays at INFO, so its measured per-call bytes (once
    per key) and each plan's kept count (when it changes) reach the run's log."""
    root, level = logging.getLogger(), logging.getLogger().level
    root.setLevel(logging.WARNING)  # clears the loggers' cached levels
    try:
        memory = ScriptedMemory()
        memory.room_calls = 10
        model = _planned_loop_model(memory)
        assert _recomputes_per_step(model, memory, steps=2) == [LOOP_CALLS, LOOP_CALLS - 10]
    finally:
        root.setLevel(level)
    lines = [record.getMessage() for record in caplog.records if record.name == "halo.models.recompute_skip"]
    measured = [line for line in lines if "measured: step growth" in line]
    assert len(measured) == 1 and "per call MiB" in measured[0]
    assert any(f"10 of {LOOP_CALLS} layer calls keep their graph" in line for line in lines)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
