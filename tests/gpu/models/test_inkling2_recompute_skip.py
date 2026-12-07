#!/usr/bin/env python
"""Inkling 2's recompute skip on CUDA, on the allocator's own readings: the tiny Inkling-2-Mini in bf16 with LoRA on
``inkling2_relative_flex`` (the relative-bias kernels) trains a padded batch bit for bit as full checkpointing does,
every step after the measured one skipping every call, and a packed row bit for bit with every call checkpointed; and a
block another allocation of the process holds, sized so the budget covers the checkpointed step and no more, keeps
every call checkpointed with no out-of-memory, while its release lets the next step skip again. The attention handed
the relative logits' factors trains bit for bit as with their product, and each call's measured recompute growth drops
by the logits plane."""

import os
from unittest import mock

import torch
from peft import LoraConfig, get_peft_model

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2 as inkling2_family
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing_plan import device_budget_bytes
from halo.models.recompute_skip import find_recompute_skip
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.kernel_parity import inkling2_knob
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# The recompute skip plans only where the allocator maps memory page by page; set before the first CUDA allocation.
for _variable in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    os.environ[_variable] = "expandable_segments:True"

DEV = "cuda"
SEQ = 96
STEPS = 4
CALLS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"] + (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * (
    TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
)
knob = inkling2_knob(("HALO_INKLING2_SKIP_RECOMPUTE",))


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    model = model.to(DEV, torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]
    return get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False)
    ).train()


def _batch(shape: str, step: int) -> dict:
    generator = torch.Generator().manual_seed(100 + step)
    rows = 2 if shape == "padded" else 1
    input_ids = torch.randint(0, TINY_INKLING2_TEXT["vocab_size"], (rows, SEQ), generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone()}
    if shape == "padded":
        batch["attention_mask"] = torch.ones_like(input_ids)
        batch["attention_mask"][1, -17:] = 0
        batch["labels"][1, -17:] = -100
    elif shape == "packed":
        batch["position_ids"] = torch.cat([torch.arange(40), torch.arange(SEQ - 40)]).unsqueeze(0)
    return {name: value.to(DEV) for name, value in batch.items()}


def _layer_runs(model) -> list[int]:
    runs = [0]
    for name, module in model.named_modules():
        if name.endswith(".mlp") and ".layers." in name:
            module.register_forward_hook(lambda *_: runs.__setitem__(0, runs[0] + 1))
    return runs


def _train(shape: str) -> list:
    model = _model()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    runs = _layer_runs(model)
    steps = []
    for step in range(STEPS):
        before = runs[0]
        loss = model(**_batch(shape, step)).loss
        loss.backward()
        grads = [p.grad.clone() for p in params]
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps.append((loss.detach(), norm, grads, runs[0] - before - CALLS))
    return steps


def check_bit_for_bit(shape: str) -> None:
    with knob("0"):
        reference = _train(shape)
    with knob("1"):
        planned = _train(shape)
    for step, (ref, got) in enumerate(zip(reference, planned, strict=True)):
        assert ref[3] == CALLS, f"step {step}: the reference recomputed {ref[3]} calls"
        # A packed row keeps every checkpoint: its convolutions gather per document start.
        expected = CALLS if step == 0 or shape == "packed" else 0
        assert got[3] == expected, f"step {step}: the plan recomputed {got[3]} calls"
        assert torch.equal(got[0], ref[0]), f"step {step}: loss {got[0].item()} != {ref[0].item()}"
        assert torch.equal(got[1], ref[1]), f"step {step}: grad norm {got[1].item()} != {ref[1].item()}"
        assert all(torch.equal(a, b) for a, b in zip(got[2], ref[2], strict=True)), f"step {step}: gradients differ"
    log(f"  {shape}: {STEPS} steps bit for bit, recomputes {[s[3] for s in planned]}")


def check_held_memory_keeps_every_call_checkpointed() -> None:
    with knob("1"):
        model = _model()
        runs = _layer_runs(model)

        def step(index: int) -> int:
            torch.cuda.reset_peak_memory_stats()
            before = runs[0]
            model(**_batch("row", index)).loss.backward()
            model.zero_grad(set_to_none=True)
            return runs[0] - before - CALLS

        start = torch.cuda.memory_allocated()
        assert step(0) == CALLS
        peak, reserved_peak = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        assert step(1) == 0, "nothing held: the measured key skips every call"
        free, total = torch.cuda.mem_get_info()
        non_torch = total - free - torch.cuda.memory_reserved()
        budget = device_budget_bytes(total, non_torch, peak, reserved_peak)
        # The budget less the measured, fully checkpointed step's growth: no room for one call's activations.
        held = torch.empty(budget - (peak - start) - torch.cuda.memory_allocated(), dtype=torch.uint8, device=DEV)
        recomputed = [step(index) for index in (2, 3)]
        log(f"  held {held.numel() / 2**30:.2f} GiB of {total / 2**30:.1f}: recomputes {recomputed}")
        assert recomputed == [CALLS, CALLS], f"memory held elsewhere still let calls skip: {recomputed}"
        del held
        assert step(4) == 0, "the released memory did not let the next step skip"




def _plane_logits(states: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """The producer as it was before the attention took the logits' factors: the product itself, which the kernels'
    Function then holds for its backward."""
    return states @ proj


def check_factored_logits_train_as_the_plane() -> None:
    """Handing the attention the logits' factors in place of their product trains bit for bit as the product does,
    with every call checkpointed and with every call after the measured one kept."""
    for mode in ("0", "1"):
        with knob(mode):
            factored = _train("row")
            with mock.patch.object(inkling2_family, "build_relative_logits", _plane_logits):
                plane = _train("row")
        for step, (want, got) in enumerate(zip(plane, factored, strict=True)):
            assert torch.equal(got[0], want[0]), f"skip {mode} step {step}: loss {got[0].item()} != {want[0].item()}"
            assert torch.equal(got[1], want[1]), f"skip {mode} step {step}: grad norm differs"
            assert all(torch.equal(a, b) for a, b in zip(got[2], want[2], strict=True)), f"skip {mode} step {step}"
            assert got[3] == want[3], f"skip {mode} step {step}: {got[3]} recomputes, the plane's {want[3]}"
    log(f"  factored logits: {STEPS} steps bit for bit with the skip off and on")


def _measured_call_bytes() -> tuple[int, ...]:
    """The per-call recompute growth the measuring step of one row records."""
    with knob("1"):
        model = _model()
        model(**_batch("row", 0)).loss.backward()
    skips = {find_recompute_skip(module) for module in model.modules()} - {None}
    assert len(skips) == 1, f"premise: one plan, found {len(skips)}"
    (profile,) = skips.pop()._profiles.values()
    return profile.call_bytes


def check_measured_call_bytes_drop_by_the_plane() -> None:
    """Each call's measured recompute growth, which prices a kept call and sizes the plan's reserve, drops by the
    ``[batch, heads, seq, rel_extent]`` logits plane less at most the factor its backward keeps instead."""
    factored = _measured_call_bytes()
    with mock.patch.object(inkling2_family, "build_relative_logits", _plane_logits):
        plane = _measured_call_bytes()
    config = TINY_INKLING2_LOOP_TEXT
    heads, extent, d_rel = config["num_attention_heads"], config["rel_extent"], config["d_rel"]
    assert config["swa_num_attention_heads"] == heads and config["sliding_window_size"] == extent, "premise"

    def blocks(nbytes: int) -> int:  # the caching allocator's 512-byte rounding
        return -(-nbytes // 512) * 512

    plane_bytes, states_bytes = blocks(heads * SEQ * extent * 2), blocks(heads * SEQ * d_rel * 2)
    drops = [p - f for p, f in zip(plane, factored, strict=True)]
    log(f"  call bytes: plane {plane}, factored {factored}; logits plane {plane_bytes} B")
    assert len(drops) == CALLS, f"{len(drops)} calls measured"
    assert all(plane_bytes - states_bytes <= drop <= plane_bytes for drop in drops), f"drops {drops}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_recompute_skip", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "packed_row_bit_for_bit", lambda: check_bit_for_bit("packed"))
    record_check(checks, "padded_batch_bit_for_bit", lambda: check_bit_for_bit("padded"))
    record_check(checks, "held_memory_keeps_every_call_checkpointed", check_held_memory_keeps_every_call_checkpointed)
    record_check(checks, "factored_logits_bit_for_bit", check_factored_logits_train_as_the_plane)
    record_check(checks, "call_bytes_drop_by_the_plane", check_measured_call_bytes_drop_by_the_plane)
    return {"checks": checks}


if __name__ == "__main__":
    run()
