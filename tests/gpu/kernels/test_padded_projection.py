#!/usr/bin/env python
"""The padded-row head projection on CUDA. At Inkling-2-Mini's head (hidden 2,304, vocabulary 200,058, bf16 outside
autocast, as the reference row trains it) the head's chain from its projection through the fp32 cast, the in-place
softcap and the causal-LM loss gives ``nn.Linear``'s logits, loss and hidden-state gradient bit for bit at token counts
from 8 to 16,384, odd ones among them (cuBLAS picks its kernel by the row count), and the padding costs its six zeroed
rows and no copy of the weight; calls the padded GEMM does not take run ``nn.Linear``. On the tiny Inkling-2-Mini at a
500-row head (EP1 on the grouped GEMM, whose combine has no atomics) the backbone's pre-hook pads a frozen head and
leaves a trained one, and an admitted head gives the same logits, loss and final-norm gradient. Negative control: a
padding that lost the weight's last row."""

import copy
from unittest import mock

import torch
import torch.nn as nn
from transformers.loss import loss_utils

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.kernels import padded_projection as kernels
from halo.kernels.logit_softcap import overwriting_softcap
from halo.kernels.padded_projection import PaddedRowsLinear, apply_padded_rows, find_padded_rows
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.introspection.param_roles import fp32_pinned_names
from tests.common.harness import gpu_test_main, record_check
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

HIDDEN, VOCAB = 2304, 200_058
# The rows the padding adds: 200,058 up to 200,064.
PAD_ROWS = 6
CAP = 30.0
TOKENS = (8, 37, 1000, 1024, 3000, 7777, 16_384)
# The tiny model's vocabulary, off a multiple of 8 (its head keeps every row).
TINY_VOCAB = 500


def _heads() -> tuple[nn.Linear, PaddedRowsLinear]:
    """A frozen bf16 ``nn.Linear`` at the head's shape, and a padded copy of it admitted on every call."""
    torch.manual_seed(0)
    reference = nn.Linear(HIDDEN, VOCAB, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    padded = copy.deepcopy(reference)
    padded.__class__ = PaddedRowsLinear
    padded.admitted = lambda: True
    apply_padded_rows(padded.weight)
    return reference, padded


def _inputs(tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A bf16 hidden state whose logits reach the cap's saturation, and labels with a fifth of them ignored."""
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    hidden = (torch.randn(1, tokens, HIDDEN, generator=generator, device="cuda") * 20).to(torch.bfloat16)
    labels = torch.randint(0, VOCAB, (1, tokens), generator=generator, device="cuda")
    labels[torch.rand(labels.shape, generator=generator, device="cuda") < 0.2] = -100
    return hidden, labels


def _head_step(projection: nn.Module, hidden: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The head's chain from its projection as an admitted training step runs it: the fp32 cast, the in-place cap and
    the causal-LM loss; the capped logits, the loss and the hidden state's gradient."""
    leaf = hidden.detach().clone().requires_grad_()
    logits = overwriting_softcap(projection(leaf).float(), CAP)
    loss = loss_utils.ForCausalLMLoss(
        logits=logits, labels=labels, vocab_size=VOCAB, num_items_in_batch=(labels[:, 1:] != -100).sum()
    )
    loss.backward()
    return logits.detach(), loss.detach(), leaf.grad


def test_head_chain_bitwise(tokens: int):
    assert not torch.is_autocast_enabled("cuda")
    reference, padded = _heads()
    hidden, labels = _inputs(tokens)
    expected = _head_step(reference, hidden, labels)
    function = kernels._PaddedProjection
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        result = _head_step(padded, hidden, labels)
    assert apply.call_count == 1, "the padded GEMM did not run"
    for name, value, reference_value in zip(("logits", "loss", "hidden gradient"), result, expected, strict=True):
        assert torch.equal(value, reference_value), f"{tokens} tokens: the {name} differs"


def _requested_bytes() -> int:
    return torch.cuda.memory_stats()["requested_bytes.all.current"]


def test_padding_costs_its_rows_alone():
    linear = nn.Linear(HIDDEN, VOCAB, bias=False, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    torch.cuda.synchronize()
    # Requested bytes: the allocator rounds both copies to one 2 MiB-aligned block, so its block count would not move.
    before, pointer = _requested_bytes(), linear.weight.data_ptr()
    apply_padded_rows(linear.weight)
    grown = _requested_bytes() - before
    assert grown == PAD_ROWS * HIDDEN * 2, f"the padding grew allocated memory by {grown} bytes"
    assert linear.weight.shape == (VOCAB, HIDDEN) and linear.weight.data_ptr() != pointer
    assert find_padded_rows(linear.weight) is not None
    padding = linear.weight.as_strided((VOCAB + PAD_ROWS, HIDDEN), (HIDDEN, 1))[VOCAB:]
    assert not padding.any(), "the padding rows are not zero"
    apply_padded_rows(linear.weight)
    assert _requested_bytes() - before == grown, "a second padding allocated again"


def test_unserved_calls_run_linear():
    reference, padded = _heads()
    hidden, _ = _inputs(64)
    unpadded = copy.deepcopy(reference)
    unpadded.__class__ = PaddedRowsLinear
    unpadded.admitted = lambda: True
    function = kernels._PaddedProjection
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        assert torch.equal(padded(hidden), reference(hidden)) and apply.call_count == 1, "the padded GEMM did not run"
        pairs = {"an unpadded weight": (unpadded(hidden), reference(hidden))}
        pairs["a strided input"] = (padded(hidden[:, ::2]), reference(hidden[:, ::2]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pairs["autocast"] = (padded(hidden), reference(hidden))
        padded.admitted = lambda: False
        pairs["the admission refusing"] = (padded(hidden), reference(hidden))
        padded.admitted = lambda: True
        padded.weight.requires_grad_(True)
        pairs["a trained weight"] = (padded(hidden).detach(), reference(hidden))
        assert apply.call_count == 1, "an unserved call ran the padded GEMM"
    for reason, (value, reference_value) in pairs.items():
        assert torch.equal(value, reference_value), f"{reason}: nn.Linear's output differs"


def _tiny_model() -> nn.Module:
    """The tiny Inkling-2-Mini (vocabulary 500, off a multiple of 8) in bf16 with the release's fp32 pins, at EP1."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides={"vocab_size": TINY_VOCAB})
    pinned = fp32_pinned_names(model)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name not in pinned:
                param.data = param.data.to(torch.bfloat16)
    model = model.cuda()
    apply_ep_layers(model, single_process_ep_config(use_grouped_gemm=True))
    return model


def _logits_and_grads(model: nn.Module, ids: torch.Tensor) -> list[torch.Tensor]:
    """Logits, loss and the final norm's gradient, the one parameter trained: no backward reaches the attention."""
    model.zero_grad(set_to_none=True)
    output = model(input_ids=ids, labels=ids, use_cache=False)
    output.loss.backward()
    return [output.logits.detach(), output.loss.detach(), model.model.norm.weight.grad]


def test_the_backbone_pads_a_frozen_head():
    """The pre-hook leaves a trained head a plain unpadded ``nn.Linear`` and, at its next forward, pads a frozen one and
    makes it a ``PaddedRowsLinear``; the head admitted on that padding gives the unadmitted head's logits, loss and
    final-norm gradient bit for bit."""
    model = _tiny_model()
    head = model.lm_head
    assert type(head) is nn.Linear and head.weight.shape[0] == TINY_VOCAB
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(3, TINY_VOCAB, (2, 64), generator=generator).cuda()
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    assert type(head) is nn.Linear and find_padded_rows(head.weight) is None, "a trained head was padded"
    model.requires_grad_(False)
    model.model.norm.weight.requires_grad_(True)
    expected = _logits_and_grads(model, ids)
    assert type(head) is PaddedRowsLinear and find_padded_rows(head.weight) is not None, "a frozen head was not padded"
    head.admitted = lambda: True
    function = kernels._PaddedProjection
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        result = _logits_and_grads(model, ids)
    assert apply.call_count == 1, "the admitted head did not run the padded GEMM"
    assert len(result) == len(expected) > 2 and all(map(torch.equal, result, expected)), "the padded head differs"


def test_a_lost_row_fails_the_comparison():
    """Negative control: a padding that lost the weight's last row changes a logit column and the hidden gradient."""
    reference, padded = _heads()
    padded.weight.data[-1].zero_()
    hidden, labels = _inputs(1024)
    expected, result = _head_step(reference, hidden, labels), _head_step(padded, hidden, labels)
    assert not torch.equal(result[0], expected[0]), "a lost row left the logits equal"
    assert not torch.equal(result[2], expected[2]), "a lost row left the hidden gradient equal"


@gpu_test_main(exact_world_size=1, prefix="padded_projection", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    patch_loss_utils_cross_entropy()
    checks: dict[str, bool] = {}
    for tokens in TOKENS:
        record_check(checks, f"head_chain_bitwise[{tokens}]", lambda: test_head_chain_bitwise(tokens))
    record_check(checks, "padding_costs_its_rows_alone", test_padding_costs_its_rows_alone)
    record_check(checks, "unserved_calls_run_linear", test_unserved_calls_run_linear)
    record_check(checks, "backbone_pads_a_frozen_head", test_the_backbone_pads_a_frozen_head)
    record_check(checks, "lost_row_control", test_a_lost_row_fails_the_comparison)
    return {"checks": checks}


if __name__ == "__main__":
    run()
