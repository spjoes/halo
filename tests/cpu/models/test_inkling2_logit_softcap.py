#!/usr/bin/env python
"""The Inkling 2 head's softcap computed in place: bit for bit upstream's ``tanh(x / cap) * cap`` in value and gradient,
with ``tanh`` held in the input's storage and the gradient rewritten in the incoming one, on the function and on both
families' heads."""

from __future__ import annotations

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.kernels.logit_softcap import overwriting_softcap
from halo.models.families import inkling2
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

CAP = 30.0
LENGTH = 24


def _plane(seed: int) -> torch.Tensor:
    """fp32 logits over five decades, both signs, so the cap saturates on some positions and stays linear on others."""
    generator = torch.Generator().manual_seed(seed)
    magnitude = torch.logspace(-3.0, 3.0, 4099).repeat(37, 1)
    sign = torch.randint(0, 2, magnitude.shape, generator=generator) * 2 - 1
    return magnitude * sign * torch.rand(magnitude.shape, generator=generator)


def test_the_value_and_gradient_are_upstreams_bit_for_bit():
    source = _plane(0)
    grad = torch.randn(source.shape, generator=torch.Generator().manual_seed(1))

    reference_input = source.clone().requires_grad_()
    reference = torch.tanh(reference_input / CAP) * CAP
    reference.backward(grad)

    leaf = source.clone().requires_grad_()
    # ``* 1.0`` is exact, and hands the function a non-leaf input whose own gradient reaches the leaf unchanged.
    capped = overwriting_softcap(leaf * 1.0, CAP)
    capped.backward(grad.clone())

    assert torch.equal(capped, reference)
    assert torch.equal(leaf.grad, reference_input.grad)


def test_tanh_lives_in_the_input_and_the_gradient_in_the_incoming_one():
    leaf = _plane(2).requires_grad_()
    logits = leaf * 1.0
    storage = logits.data_ptr()
    capped = overwriting_softcap(logits, CAP)
    (saved,) = capped.grad_fn.saved_tensors
    assert saved.data_ptr() == storage
    assert torch.equal(saved, torch.tanh(_plane(2) / CAP))

    incoming = torch.randn(capped.shape, generator=torch.Generator().manual_seed(3))
    expected = torch.ops.aten.tanh_backward(incoming * CAP, saved) / CAP
    capped.backward(incoming)
    # Rewritten where it arrived: an out-of-place backward would leave the caller's gradient as it was.
    assert torch.equal(incoming, expected)
    assert torch.equal(leaf.grad, expected)


def test_a_gradient_hook_on_the_capped_logits_reads_their_gradient():
    """The hook runs before the backward rewrites the buffer, so it reads what it reads on upstream's expression."""
    weights = torch.randn(_plane(4).shape, generator=torch.Generator().manual_seed(5))

    def hooked(softcap) -> torch.Tensor:
        seen = []
        capped = softcap(_plane(4).requires_grad_() * 1.0)
        capped.register_hook(lambda grad: seen.append(grad.clone()))
        (capped * weights).sum().backward()
        return seen[0]

    assert torch.equal(hooked(lambda x: overwriting_softcap(x, CAP)), hooked(lambda x: torch.tanh(x / CAP) * CAP))


def test_a_second_derivative_refuses_by_name():
    leaf = _plane(6).requires_grad_()
    (grad,) = torch.autograd.grad((overwriting_softcap(leaf * 1.0, CAP) ** 2).sum(), leaf, create_graph=True)
    with pytest.raises(RuntimeError, match="once_differentiable"):
        grad.sum().backward()


class _HeadReadingItsCastTwice(inkling2_modeling.Inkling2ForCausalLM):
    def forward(self, input_ids=None, use_cache=None, **kwargs):
        cast = self.lm_head(self.model(input_ids=input_ids).last_hidden_state).float()
        return CausalLMOutputWithPast(logits=self.logit_softcap(cast) + cast.mean())


def test_a_head_reading_its_cast_past_the_softcap_fails_at_patch_time():
    apply_inkling2_patches()
    with pytest.raises(RuntimeError, match="reads its logits' fp32 cast besides its softcap"):
        inkling2._verify_head_softcap(_HeadReadingItsCastTwice, inkling2_modeling.Inkling2Softcap)
    inkling2._verify_head_softcap(inkling2_modeling.Inkling2ForCausalLM, inkling2_modeling.Inkling2Softcap)


def _head_run(model, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
    outputs.loss.backward()
    grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    return outputs.loss.detach(), outputs.logits.detach(), grads


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_head_trains_bit_for_bit_as_upstreams(family):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family]).to(torch.bfloat16).train()
    excite_messages(model)
    with torch.no_grad():
        # Logits of tens, so the cap bends them.
        model.lm_head.weight.normal_(std=2.0)
    head_softcap = model.logit_softcap
    assert [module for module in model.modules() if getattr(module, "overwrites_input", False)] == [head_softcap]
    input_ids = torch.randint(3, model.config.vocab_size, (2, LENGTH), generator=torch.Generator().manual_seed(4))

    head_softcap.overwrites_input = lambda: False
    reference = _head_run(model, input_ids)
    head_softcap.overwrites_input = lambda: True
    loss, logits, grads = _head_run(model, input_ids)

    assert reference[1].abs().max() > CAP / 2, "premise: the cap bends the logits"
    assert torch.equal(loss, reference[0])
    assert torch.equal(logits, reference[1])
    assert grads.keys() == reference[2].keys() and "lm_head.weight" in grads
    assert not [name for name, grad in grads.items() if not torch.equal(grad, reference[2][name])]


def test_the_head_takes_the_in_place_path_only_on_its_own_cast():
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).train()
    model.logit_softcap.overwrites_input = lambda: True  # admitted: only the cast decides here
    input_ids = torch.randint(3, model.config.vocab_size, (1, LENGTH), generator=torch.Generator().manual_seed(5))
    # An fp32 head's cast is a no-op that hands over the projection's own output.
    assert type(model(input_ids=input_ids, use_cache=False).logits.grad_fn).__name__ == "MulBackward0"
    model.to(torch.bfloat16)
    assert type(model(input_ids=input_ids, use_cache=False).logits.grad_fn).__name__ == "_OverwritingSoftcapBackward"
    with torch.no_grad():
        assert model(input_ids=input_ids, use_cache=False).logits.grad_fn is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
