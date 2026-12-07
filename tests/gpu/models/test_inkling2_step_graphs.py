#!/usr/bin/env python
"""Inkling-2-Mini's step graphs on the tiny model as the reference row trains it: bf16 with the release's fp32 pins,
Liger's rebranded RMSNorm, EP1 on the grouped GEMM, the relative-bias kernels, LoRA on the attention over a frozen
base. With checkpointing off, a run with the graphs and one without, side by side, give every step's loss and every
LoRA gradient bit for bit alike: over steps that vary the batch, the length (one seen once), the padding and the
positions, with accumulated micro-batches, and with two forwards before their backwards. With reentrant checkpointing,
the recompute skip with the graphs (which record its kept-graph calls) matches both off, full checkpointing, bit for
bit, over shapes whose measuring step releases another's graph and over accumulated micro-batches. A corrupted static
buffer makes them differ; a packed row, a checkpointed model with the skip off and an autocast step leave the graphs
untouched; and a capture that fails on a host sync leaves the run eager, logged once, equal to a run without graphs."""

import logging
import os
import time
from typing import NamedTuple

import torch
from peft import LoraConfig, get_peft_model

import halo.models.families.inkling2 as inkling2
import halo.models.step_graphs as graphs
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.introspection.model_classes import liger_rebranded_base
from halo.models.introspection.param_roles import fp32_pinned_names
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# The recompute skip plans only where the allocator maps memory page by page; set before the first CUDA allocation.
for _variable in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
    os.environ[_variable] = "expandable_segments:True"

DEV = "cuda"
SKIP_KNOB = "HALO_INKLING2_SKIP_RECOMPUTE"
# The reference row's LoRA targets, on the text model's names.
LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
# (name, batch, length, left padding of the last row, position offset): each shape's second step captures it, later
# ones replay it under other padding or positions, and the 320-token step is seen once, so it runs eager.
SCHEDULE = (
    ("one_row", 1, 256, 0, 0),
    ("one_row_captured", 1, 256, 0, 0),
    ("padded_batch", 2, 192, 7, 0),
    ("padded_batch_captured", 2, 192, 7, 0),
    ("one_row_shifted_positions", 1, 256, 0, 5),
    ("seen_once", 1, 320, 0, 0),
    ("padded_batch_other_padding", 2, 192, 3, 0),
    ("one_row_again", 1, 256, 0, 0),
)
REPLAYED = {"one_row_captured", "padded_batch_captured", "one_row_shifted_positions", "padded_batch_other_padding"}
REPLAYED |= {"one_row_again"}


def _model(checkpointed: bool = False):
    """The tiny Inkling-2-Mini as the row loads it, LoRA r16 on the attention, checkpointing off or (``checkpointed``)
    reentrant, and an SGD over the adapters."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    pinned = fp32_pinned_names(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in pinned:
                param.data = param.data.to(torch.bfloat16)
    model = model.to(DEV)
    assert any(liger_rebranded_base(type(module)) for module in model.modules()), "no Liger norm to capture"
    apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    warm_inkling2_kernels(model)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_TARGETS))
    if checkpointed:
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    adapters = [param for param in model.parameters() if param.requires_grad]
    return model.train(), torch.optim.SGD(adapters, lr=1e-1)


def _text(model):
    return next(module for module in model.modules() if type(module).__name__ == "Inkling2LoopTextModel")


def _batch(seed: int, batch: int, length: int, padding: int = 0, offset: int = 0):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    ids = torch.randint(3, TINY_INKLING2_LOOP_TEXT["vocab_size"], (batch, length), device=DEV, generator=generator)
    mask = torch.ones_like(ids)
    mask[-1, :padding] = 0
    positions = (torch.arange(length, device=DEV) + offset).repeat(batch, 1) if offset else None
    return {
        "input_ids": ids,
        "attention_mask": mask,
        "labels": ids.masked_fill(mask == 0, -100),
        "position_ids": positions,
    }


def _grads(optimizer) -> list[torch.Tensor]:
    return [param.grad.detach().clone() for group in optimizer.param_groups for param in group["params"]]


def _step(model, optimizer, batches: list[dict]) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """One optimizer step over ``batches`` as accumulated micro-batches: their summed loss and the adapters'
    gradients, then the update."""
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for batch in batches:
        loss = model(**batch, use_cache=False).loss
        loss.backward()
        losses.append(loss.detach())
    grads = _grads(optimizer)
    optimizer.step()
    return torch.stack(losses), grads


class _Counts(NamedTuple):
    graphs: int
    replays: int


def _counts(model) -> _Counts:
    table = graphs._models.get(_text(model))
    held = list(table.graphs.values()) if table is not None else []
    return _Counts(len(held), sum(graph.replays for graph in held))


def _arms(steps, *, enabled=(True, False), checkpointed: bool = False) -> dict:
    """Per arm (step graphs on, off), each of ``steps(model, optimizer)``'s results and the model's counts after it.
    A ``checkpointed`` model (reentrant) runs its on arm under the recompute skip and its off arm with the skip off,
    full checkpointing as the base commit trains."""
    knob, runs, skip = inkling2.inkling2_step_graphs, {}, os.environ.get(SKIP_KNOB)
    try:
        for on in enabled:
            inkling2.inkling2_step_graphs = lambda on=on: on
            os.environ[SKIP_KNOB] = "1" if on else "0"
            model, optimizer = _model(checkpointed=checkpointed)
            runs[on] = [(result, _counts(model)) for result in steps(model, optimizer)]
    finally:
        inkling2.inkling2_step_graphs = knob
        os.environ.pop(SKIP_KNOB) if skip is None else os.environ.__setitem__(SKIP_KNOB, skip)
    return runs


def _differing(graphed: list, eager: list) -> list[int]:
    """The steps whose loss or any gradient differs in a bit between the two arms."""
    differing = []
    for index, (((loss, grads), _), ((eager_loss, eager_grads), _)) in enumerate(zip(graphed, eager, strict=True)):
        same = torch.equal(graphs.bits(loss), graphs.bits(eager_loss))
        same = same and all(
            torch.equal(graphs.bits(a), graphs.bits(b)) for a, b in zip(grads, eager_grads, strict=True)
        )
        if not same:
            differing.append(index)
    return differing


def _scheduled(model, optimizer):
    for seed, (name, batch, length, padding, offset) in enumerate(SCHEDULE):
        before = _counts(model)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        result = _step(model, optimizer, [_batch(seed, batch, length, padding, offset)])
        torch.cuda.synchronize()
        log(f"  {name}: {(time.perf_counter() - begin) * 1e3:.1f} ms, {_counts(model)}")
        replays = _counts(model).replays - before.replays
        assert replays == (name in REPLAYED and inkling2.inkling2_step_graphs()), f"{name}: {replays} replays"
        yield result


def check_steps_match_eager_bit_for_bit() -> None:
    runs = _arms(lambda model, optimizer: list(_scheduled(model, optimizer)))
    differing = _differing(runs[True], runs[False])
    graphed = runs[True][-1][1]
    log(f"  graphs on: {graphed}; steps differing from eager: {differing}")
    assert graphed.graphs == 2 and graphed.replays == len(REPLAYED), graphed
    assert runs[False][-1][1] == (0, 0)
    assert not differing


def _captured_then(after):
    """Two one-row steps (the second captures), then ``after(model, optimizer)``'s steps."""

    def steps(model, optimizer):
        results = [_step(model, optimizer, [_batch(seed, 1, 256)]) for seed in (1, 2)]
        return results + list(after(model, optimizer))

    return steps


def check_a_corrupted_static_buffer_is_caught() -> None:
    fill = graphs._fill

    def corrupting(static, leaves):
        fill(static, leaves)
        with torch.no_grad():
            next(buffer for buffer in static if isinstance(buffer, torch.Tensor) and buffer.is_floating_point()).add_(
                1.0
            )

    def corrupted(model, optimizer):
        graphs._fill = corrupting
        try:
            yield _step(model, optimizer, [_batch(3, 1, 256)])
        finally:
            graphs._fill = fill

    runs = _arms(_captured_then(corrupted))
    differing = _differing(runs[True], runs[False])
    log(f"  corrupted: steps differing {differing}, {runs[True][-1][1]}")
    assert runs[True][-1][1].replays >= 2 and differing == [2], "the comparison missed a corrupted static buffer"


def check_accumulated_microbatches_match_eager() -> None:
    """Two micro-batches a step: nothing is captured before the first optimizer step, then each micro-batch replays,
    the gradients accumulating as eager's do."""

    def steps(model, optimizer):
        for seed in range(4):
            yield _step(model, optimizer, [_batch(2 * seed, 1, 256), _batch(2 * seed + 1, 1, 256)])
            if seed == 0:
                assert _counts(model).graphs == 0, "captured before the first optimizer step"

    runs = _arms(steps)
    log(f"  accumulated: {runs[True][-1][1]}, differing {_differing(runs[True], runs[False])}")
    assert runs[True][-1][1] == (1, 6) and not _differing(runs[True], runs[False])


def check_two_forwards_before_their_backwards_match_eager() -> None:
    """The second forward runs eagerly while the first's replayed activations await their backward. Each loss takes
    its own backward: under one shared backward, the replayed forward's per-parameter sum over the loop passes is
    complete before the other forward's terms join it, a different association from eager's."""

    def both(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        losses = [model(**_batch(seed, 1, 256), use_cache=False).loss for seed in (3, 4)]
        for loss in losses:
            loss.backward()
        yield torch.stack([loss.detach() for loss in losses]), _grads(optimizer)
        optimizer.step()
        yield _step(model, optimizer, [_batch(5, 1, 256)])

    runs = _arms(_captured_then(both))
    log(f"  two forwards: {runs[True][-1][1]}, differing {_differing(runs[True], runs[False])}")
    assert runs[True][-1][1].replays == 3 and not _differing(runs[True], runs[False])


def check_a_packed_row_frees_the_pool_and_a_checkpointed_or_autocast_step_runs_eager() -> None:
    model, optimizer = _model()
    for seed in (1, 2):
        _step(model, optimizer, [_batch(seed, 1, 256)])
    assert _counts(model).graphs == 1, f"the plain row was not captured: {_counts(model)}"
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _step(model, optimizer, [_batch(3, 1, 256)])
    assert _counts(model).graphs == 1, f"an autocast step moved the graphs: {_counts(model)}"
    packed = torch.cat([torch.arange(100), torch.arange(156)]).unsqueeze(0).to(DEV)
    _step(model, optimizer, [{**_batch(4, 1, 256), "position_ids": packed}])
    assert _counts(model) == (0, 0), f"a packed row, which runs no graph, did not free the idle pool: {_counts(model)}"
    for seed in (5, 6):  # the plain row warms again, then captures and replays
        _step(model, optimizer, [_batch(seed, 1, 256)])
    assert _counts(model) == (1, 1), f"the plain row did not capture again after the release: {_counts(model)}"
    skip = os.environ.get(SKIP_KNOB)
    os.environ[SKIP_KNOB] = "0"
    try:
        model, optimizer = _model(checkpointed=True)
        for seed in range(3):
            _step(model, optimizer, [_batch(seed, 1, 256)])
    finally:
        os.environ.pop(SKIP_KNOB) if skip is None else os.environ.__setitem__(SKIP_KNOB, skip)
    assert _counts(model) == (0, 0), f"a checkpointed model with the skip off took graphs: {_counts(model)}"


# (name, batch, length, left padding): under the skip a new shape's first step measures it, its second warms the graphs
# on the plan that keeps every call, its third captures; the padded batch's measuring step releases the row's graph, so
# the row warms again after it.
CHECKPOINTED_SCHEDULE = (
    ("row_measured", 1, 256, 0),
    ("row_warm", 1, 256, 0),
    ("row_captured", 1, 256, 0),
    ("row_replayed", 1, 256, 0),
    ("padded_measured", 2, 192, 7),
    ("padded_warm", 2, 192, 7),
    ("padded_captured", 2, 192, 7),
    ("row_warm_again", 1, 256, 0),
)
CHECKPOINTED_GRAPHED = {"row_captured", "row_replayed", "padded_captured"}


def check_skip_and_graphs_match_full_checkpointing_bit_for_bit() -> None:
    """Reentrant checkpointing: the skip with the graphs against both off, which is full checkpointing as the base
    commit trains it. The graphs record the skip's kept-graph calls, each one's own backward included."""

    def scheduled(model, optimizer):
        for seed, (name, batch, length, padding) in enumerate(CHECKPOINTED_SCHEDULE):
            result = _step(model, optimizer, [_batch(seed, batch, length, padding)])
            graphed = graphs.find_last_step_graph(_text(model)) is not None
            assert graphed == (name in CHECKPOINTED_GRAPHED and inkling2.inkling2_step_graphs()), name
            yield result

    runs = _arms(lambda model, optimizer: list(scheduled(model, optimizer)), checkpointed=True)
    differing = _differing(runs[True], runs[False])
    log(f"  skip and graphs on: {runs[True][-1][1]}; steps differing from full checkpointing: {differing}")
    assert runs[True][-1][1].graphs == 1 and runs[False][-1][1] == (0, 0)
    assert not differing


def check_skip_and_graphs_accumulate_as_full_checkpointing() -> None:
    """Two micro-batches a step: the second of each replayed step adds into the gradient the first left, per call as
    the checkpoint does."""

    def steps(model, optimizer):
        for seed in range(4):
            yield _step(model, optimizer, [_batch(2 * seed, 1, 256), _batch(2 * seed + 1, 1, 256)])

    runs = _arms(steps, checkpointed=True)
    differing = _differing(runs[True], runs[False])
    log(f"  skip and graphs, accumulated: {runs[True][-1][1]}, differing {differing}")
    assert runs[True][-1][1] == (1, 6) and not differing


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def check_a_failed_capture_runs_eager_as_without_graphs() -> None:
    """A host sync inside the experts' activation, legal eagerly and refused under capture, in both runs."""
    original, records = inkling2.softcapped_swiglu, _Records()

    def syncing(gate, *args):
        float(gate.float().sum())
        return original(gate, *args)

    graphs.logger.addHandler(records)
    graphs._warned.clear()
    inkling2.softcapped_swiglu = syncing
    try:
        runs = _arms(lambda model, optimizer: [_step(model, optimizer, [_batch(seed, 1, 256)]) for seed in range(4)])
    finally:
        inkling2.softcapped_swiglu = original
        graphs.logger.removeHandler(records)
    failures = [message for message in records.messages if "capture failed" in message]
    log(f"  {runs[True][-1][1]}; logged: {failures}")
    assert runs[True][-1][1] == (0, 0) and len(failures) == 1, (runs[True][-1][1], records.messages)
    assert not _differing(runs[True], runs[False])


@gpu_test_main(exact_world_size=1, prefix="inkling2_step_graphs", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    # As the loader does before the build: Liger's default roles, which swap in a rebranded RMSNorm.
    apply_liger_kernel(tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).config, needs_ep_layers=True)
    checks: dict[str, bool] = {}
    record_check(checks, "steps_match_eager_bit_for_bit", check_steps_match_eager_bit_for_bit)
    record_check(checks, "corrupted_static_buffer_is_caught", check_a_corrupted_static_buffer_is_caught)
    record_check(checks, "accumulated_microbatches_match_eager", check_accumulated_microbatches_match_eager)
    record_check(checks, "two_forwards_before_backwards", check_two_forwards_before_their_backwards_match_eager)
    record_check(
        checks,
        "packed_checkpointed_autocast_eager",
        check_a_packed_row_frees_the_pool_and_a_checkpointed_or_autocast_step_runs_eager,
    )
    record_check(checks, "failed_capture_runs_eager", check_a_failed_capture_runs_eager_as_without_graphs)
    record_check(
        checks, "skip_and_graphs_match_full_checkpointing", check_skip_and_graphs_match_full_checkpointing_bit_for_bit
    )
    record_check(checks, "skip_and_graphs_accumulate", check_skip_and_graphs_accumulate_as_full_checkpointing)
    return {"checks": checks}


if __name__ == "__main__":
    run()
