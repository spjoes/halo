#!/usr/bin/env python
"""Inkling-2-Mini's fp32 messages under a recompute-skip plan: a checkpointed looped call stores the recipe of its
messages, not the messages, and its backward rebuilds them bit for bit, so every loss, gradient, gradient norm and
update matches full checkpointing whichever calls keep their graph. No message a checkpointed call takes outlives the
forward; a kept call still holds its messages, so its measured bytes count them."""

from __future__ import annotations

import gc

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from peft import LoraConfig, get_peft_model
from torch.multiprocessing.reductions import StorageWeakRef

from halo.models import recompute_skip
from halo.models.families import inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.recompute_skip import find_recompute_skip, install_recompute_skip
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model
from tests.inkling2.scripted_memory import ScriptedMemory

KNOB = "HALO_INKLING2_SKIP_RECOMPUTE"
SEQ = 24
CALL_BYTES = 1 << 24
LOOP = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
CALLS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"] + (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * LOOP
# The looped calls of the passes after the first, which take messages.
MESSAGED = range(START + LOOP, START + LOOP * TINY_INKLING2_LOOP_TEXT["loop_num_passes"])
# Per step, the calls the room keeps (a tail); step 1 measures. Each tail beyond the post-loop calls reaches messaged
# calls, whose bytes then count their messages.
KEPT = (None, 0, 5, CALLS, 9, 0)


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


@pytest.fixture(autouse=True)
def _knob_unset(monkeypatch):
    monkeypatch.delenv(KNOB, raising=False)


def _text_model(model):
    return next(m for m in model.modules() if isinstance(m, loop_modeling.Inkling2LoopTextModel))


def _build(family: str, *, lora: bool):
    torch.manual_seed(0)
    model = tiny_family_model({**TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[family])
    excite_messages(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    if lora:
        targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False))
    return model.train()


def _batch(shape: str, step: int) -> dict:
    generator = torch.Generator().manual_seed(100 + step)
    rows = 2 if shape in ("batch", "padded") else 1
    input_ids = torch.randint(0, TINY_INKLING2_TEXT["vocab_size"], (rows, SEQ), generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if shape == "padded":
        batch["attention_mask"] = torch.ones_like(input_ids)
        batch["attention_mask"][1, -7:] = 0
        batch["labels"][1, -7:] = -100
    return batch


def _message_bytes(shape: str) -> int:
    rows = 2 if shape in ("batch", "padded") else 1
    return rows * SEQ * 4 * TINY_INKLING2_TEXT["hidden_size"] * 4


def _room(kept: int, shape: str) -> int:
    """Room for the last ``kept`` calls with their messages, past the reserve (the largest call, a messaged one)."""
    message = _message_bytes(shape)
    tail = sum(CALL_BYTES + (message if index in MESSAGED else 0) for index in range(CALLS - kept, CALLS))
    return tail + CALL_BYTES + message + CALL_BYTES // 2


def _planned(model) -> ScriptedMemory:
    memory = ScriptedMemory({"attention": 0, "moe": 0, "rest": CALL_BYTES})
    text = _text_model(model)
    install_recompute_skip(text, text.layers, memory.reader)
    memory.attach(text)
    return memory


def _messages_alive(model) -> list:
    """Weak references to the storage of every message a forward makes, in call order: a kept call holds a detached
    alias of its messages, not the tensor itself."""
    refs = []
    hook = lambda *args: refs.append(StorageWeakRef(args[-1].untyped_storage()))  # noqa: E731
    _text_model(model).message_input.register_forward_hook(hook)
    return refs


def _train(model, shape: str, memory: ScriptedMemory | None) -> list:
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    refs = _messages_alive(model)
    steps = []
    for step, kept in enumerate(KEPT):
        if memory is not None:
            memory.room = _room(kept or 0, shape)
        refs.clear()
        loss = model(**_batch(shape, step)).loss
        gc.collect()
        alive = sum(not ref.expired() for ref in refs)
        loss.backward()
        grads = [None if p.grad is None else p.grad.clone() for p in params]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps.append((loss.detach(), norm, grads, alive))
    return steps


def _same(mine: torch.Tensor | None, theirs: torch.Tensor | None) -> bool:
    return mine is theirs is None or (mine is not None and theirs is not None and torch.equal(mine, theirs))


@pytest.mark.parametrize("family", ["inkling2_loop_text", "inkling2_loop"])
@pytest.mark.parametrize("shape", ["row", "batch", "padded"])
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_rebuilt_messages_train_bit_for_bit_and_only_kept_calls_hold_theirs(monkeypatch, family, shape, lora):
    monkeypatch.setenv(KNOB, "0")
    reference = _train(_build(family, lora=lora), shape, None)
    monkeypatch.delenv(KNOB)
    model = _build(family, lora=lora)
    planned = _train(model, shape, _planned(model))
    for step, (kept, ref, got) in enumerate(zip(KEPT, reference, planned, strict=True)):
        assert ref[3] == len(MESSAGED), f"step {step}: full checkpointing holds every message ({ref[3]})"
        held = sum(index >= CALLS - (kept or 0) for index in MESSAGED)
        assert got[3] == held, f"step {step}: {got[3]} messages outlived the forward where {held} calls keep theirs"
        assert torch.equal(got[0], ref[0]), f"step {step}: loss {got[0]} != {ref[0]}"
        assert torch.equal(got[1], ref[1]), f"step {step}: grad norm {got[1]} != {ref[1]}"
        for index, (mine, theirs) in enumerate(zip(got[2], ref[2], strict=True)):
            assert _same(mine, theirs), f"step {step}: gradient {index} differs"


def test_a_kept_calls_measured_bytes_count_the_messages_its_checkpoint_rebuilt():
    """The measured step stores no message, so its recompute growth leaves them out; a kept call holds them again."""
    model = _build("inkling2_loop_text", lora=True)
    memory = _planned(model)
    model(**_batch("row", 0)).loss.backward()
    skip = find_recompute_skip(_text_model(model))
    ((key, profile),) = skip._profiles.items()
    message = _message_bytes("row")
    assert profile.call_bytes == tuple(CALL_BYTES + (message if i in MESSAGED else 0) for i in range(CALLS))
    assert profile.reserve == CALL_BYTES + message
    # Past the reserve, room for five calls' bytes and two messages: the last five calls take three messages, so four
    # keep their graph; counted without their messages, five would, and hold three messages the plan never charged.
    memory.room = 5 * CALL_BYTES + 2 * message + profile.reserve
    assert skip.plan(key, torch.device("cpu")).skipped == 4


def test_without_a_plan_every_message_stays_stored(monkeypatch):
    """The skip's knob off is full checkpointing as before: each checkpoint stores its messages."""
    monkeypatch.setenv(KNOB, "0")
    model = _build("inkling2_loop_text", lora=True)
    refs = _messages_alive(model)
    loss = model(**_batch("row", 0)).loss
    gc.collect()
    assert sum(not ref.expired() for ref in refs) == len(MESSAGED)
    loss.backward()


def _zero_messages(block_states, partial, queries, eps):
    return partial.new_zeros(*partial.shape[:-1], queries.shape[0], partial.shape[-1], dtype=torch.float32)


@pytest.mark.parametrize("change", ["residual_knob", "row_knob", "queries_train"])
def test_a_message_rebuilds_on_its_forwards_kernel_whatever_changed_since(monkeypatch, change):
    """A knob flip or a query's grad flag changed between a message's forward and its rebuild leaves the rebuild on
    the forward's path. The kernels stand in as zero planes here, which the eager path never makes."""
    model = _build("inkling2_loop_text", lora=False)
    module = _text_model(model).message_input
    inputs = []
    module.register_forward_hook(lambda _module, args, _out: inputs.append(args))
    model(**_batch("row", 0))
    if change == "row_knob":
        monkeypatch.setenv("HALO_INKLING2_RESIDUAL_KERNEL", "0")
        monkeypatch.setattr(inkling2, "is_kernel_input", lambda *tensors: True)
        monkeypatch.setattr(inkling2, "unweighted_rms_norm", lambda states, eps: torch.zeros_like(states))
    else:
        fused = lambda states, partial, queries: not (queries.requires_grad and torch.is_grad_enabled())  # noqa: E731
        monkeypatch.setattr(inkling2, "is_block_residual_input", fused)
        monkeypatch.setattr(inkling2, "block_residual", _zero_messages)
    module.query.requires_grad_(False)
    messages = module(*inputs[-1])
    assert not messages.any(), "the forward ran its kernel"
    if change == "queries_train":
        module.query.requires_grad_(True)
    else:
        monkeypatch.setenv(
            "HALO_INKLING2_ROW_KERNELS" if change == "row_knob" else "HALO_INKLING2_RESIDUAL_KERNEL", "0"
        )
    rebuild, _state = getattr(messages, recompute_skip._REBUILD_ATTR)
    assert torch.equal(rebuild(), messages), f"after the {change} change the rebuild left the forward's kernel"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
