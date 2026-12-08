#!/usr/bin/env python
"""Inkling-2-Mini's rebuilt messages on CUDA: the tiny Mini in bf16 on ``inkling2_relative_flex`` under LoRA (frozen
message queries: the block-residual kernel builds the messages) trains bit for bit as full checkpointing does over
forced tails of none, some and every call (step graphs off, so each step runs eagerly). Every message a checkpointed
call's backward rebuilds equals the one its forward made, and the calls a plan checkpoints rebuild theirs while kept
calls hold them. A full fine-tune trains parameters no adapter holds, so it takes no plan and rebuilds nothing: it is
full checkpointing, bit for bit."""

import os

import torch
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2 as inkling2
from halo.models import recompute_skip
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT, excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model
from tests.inkling2.kernel_parity import inkling2_knob

# The recompute skip plans only where the allocator maps memory page by page; set before the first CUDA allocation.
for _variable in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    os.environ[_variable] = "expandable_segments:True"
os.environ["HALO_INKLING2_STEP_GRAPHS"] = "0"

DEV = "cuda"
SEQ = 96
LOOP = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"] - TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
CALLS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"] + (TINY_INKLING2_LOOP_TEXT["loop_num_passes"] - 1) * LOOP
MESSAGED = range(START + LOOP, START + LOOP * TINY_INKLING2_LOOP_TEXT["loop_num_passes"])
# Per step after the measured one: the tail of calls kept.
TAILS = (0, 5, 9, CALLS, 0)
knob = inkling2_knob(("HALO_INKLING2_SKIP_RECOMPUTE",))


def _model(lora: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    model = model.to(DEV, torch.bfloat16)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    if not lora:
        return model.train()
    targets = ["q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear"]
    return get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False)
    ).train()


def _batch(step: int) -> dict:
    generator = torch.Generator().manual_seed(100 + step)
    input_ids = torch.randint(0, TINY_INKLING2_TEXT["vocab_size"], (2, SEQ), generator=generator)
    batch = {"input_ids": input_ids, "labels": input_ids.clone(), "attention_mask": torch.ones_like(input_ids)}
    batch["attention_mask"][1, -17:] = 0
    batch["labels"][1, -17:] = -100
    return {name: value.to(DEV) for name, value in batch.items()}


class _Checked:
    """``rebuildable`` whose recipe checks each rebuilt message against a copy of the one the forward made."""

    def __init__(self, rebuildable):
        self.rebuildable, self.rebuilt = rebuildable, 0

    def __call__(self, tensor, rebuild):
        made = tensor.detach().clone()

        def checked():
            again = rebuild()
            assert torch.equal(again, made), "a rebuilt message differs from the one its forward made"
            self.rebuilt += 1
            return again

        return self.rebuildable(tensor, checked)


def _train(lora: bool, forced: bool) -> tuple[list, list[int]]:
    model = _model(lora)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-3)
    plan, rebuildable = recompute_skip.RecomputeSkip.plan, inkling2.rebuildable
    tails = iter(TAILS)

    def forced_plan(self, *args, **kwargs):
        planned = plan(self, *args, **kwargs)
        if not planned.measuring:
            planned.skipped = next(tails)
        return planned

    checked = _Checked(rebuildable)
    if forced:
        recompute_skip.RecomputeSkip.plan, inkling2.rebuildable = forced_plan, checked
    steps, rebuilt = [], []
    try:
        for step in range(len(TAILS) + 1):
            before = checked.rebuilt
            model(**_batch(step)).loss.backward()
            grads = [p.grad.clone() for p in params]
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps.append((grads, norm))
            rebuilt.append(checked.rebuilt - before)
    finally:
        recompute_skip.RecomputeSkip.plan, inkling2.rebuildable = plan, rebuildable
    return steps, rebuilt


def check_bit_for_bit(lora: bool) -> None:
    with knob("0"):
        reference, _ = _train(lora, forced=False)
    with knob("1"):
        planned, rebuilt = _train(lora, forced=True)
    expected = [len(MESSAGED)] + [sum(index < CALLS - tail for index in MESSAGED) for tail in TAILS]
    if not lora:
        expected = [0] * len(expected)
    assert rebuilt == expected, f"messages rebuilt per step {rebuilt}, expected {expected}"
    for step, (ref, got) in enumerate(zip(reference, planned, strict=True)):
        assert torch.equal(got[1], ref[1]), f"step {step}: grad norm {got[1].item()} != {ref[1].item()}"
        assert all(torch.equal(a, b) for a, b in zip(got[0], ref[0], strict=True)), f"step {step}: gradients differ"
    log(f"  {'LoRA' if lora else 'full'}: {len(planned)} steps bit for bit, messages rebuilt {rebuilt}")


@gpu_test_main(exact_world_size=1, prefix="inkling2_rebuilt_messages", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "lora_bit_for_bit", lambda: check_bit_for_bit(lora=True))
    record_check(checks, "full_fine_tune_bit_for_bit", lambda: check_bit_for_bit(lora=False))
    return {"checks": checks}


if __name__ == "__main__":
    run()
