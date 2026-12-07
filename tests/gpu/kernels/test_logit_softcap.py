#!/usr/bin/env python
"""The in-place logit softcap on CUDA: at Inkling-2-Mini's head width, its value and fp32 gradient equal upstream's
``tanh(x / cap) * cap`` bit for bit, and the head's chain into transformers' causal-LM loss on Liger's cross-entropy
gives the same loss and projection gradient at a peak one fp32 plane lower."""

from __future__ import annotations

import torch
from transformers.loss import loss_utils

from halo.kernels.logit_softcap import overwriting_softcap
from halo.model_loading.liger.cross_entropy import patch_loss_utils_cross_entropy
from tests.common.harness import gpu_test_main, record_check

CAP = 30.0
VOCAB = 200_058
# The kit's 16k-token points: one plane is 12.2 GiB.
TOKENS = 16_384


def _projection(*shape: int, seed: int) -> torch.Tensor:
    """A bf16 head output of logits around the cap, so it saturates on some positions and stays linear on others."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(*shape, VOCAB, generator=generator, device="cuda") * 20).to(torch.bfloat16)


def test_value_and_gradient_bitwise():
    source = _projection(2048, seed=0).float()
    grad = torch.randn(source.shape, generator=torch.Generator(device="cuda").manual_seed(1), device="cuda")
    reference_input = source.clone().requires_grad_()
    reference = torch.tanh(reference_input / CAP) * CAP
    reference.backward(grad)
    leaf = source.requires_grad_()
    # ``* 1.0`` is exact, and hands the function a non-leaf input whose gradient reaches the leaf unchanged.
    capped = overwriting_softcap(leaf * 1.0, CAP)
    capped.backward(grad)
    assert torch.equal(capped, reference), "softcap values differ"
    assert torch.equal(leaf.grad, reference_input.grad), "softcap gradients differ"


def _head_loss(projection: torch.Tensor, labels: torch.Tensor, softcap) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Upstream's head from its bf16 projection on: the fp32 cast, the cap and the causal-LM loss normalized by the
    supervised count, as a training step runs it; the loss, the projection's gradient and the chain's peak bytes."""
    leaf = projection.clone().requires_grad_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    logits = softcap(leaf.float())
    loss = loss_utils.ForCausalLMLoss(
        logits=logits, labels=labels, vocab_size=VOCAB, num_items_in_batch=(labels[:, 1:] != -100).sum()
    )
    # The trainer holds the loss alone into the backward.
    del logits
    loss.backward()
    torch.cuda.synchronize()
    return loss.detach(), leaf.grad, torch.cuda.max_memory_allocated() - start


def test_head_chain_bitwise_one_plane_lower():
    patch_loss_utils_cross_entropy()
    projection = _projection(1, TOKENS, seed=2)
    generator = torch.Generator(device="cuda").manual_seed(3)
    labels = torch.randint(0, VOCAB, (1, TOKENS), generator=generator, device="cuda")
    labels[torch.rand(labels.shape, generator=generator, device="cuda") < 0.2] = -100

    reference_loss, reference_grad, reference_peak = _head_loss(
        projection, labels, lambda logits: torch.tanh(logits / CAP) * CAP
    )
    loss, grad, peak = _head_loss(projection, labels, lambda logits: overwriting_softcap(logits, CAP))
    assert torch.equal(loss, reference_loss), f"loss {loss.item()!r} vs {reference_loss.item()!r}"
    assert torch.equal(grad, reference_grad), "projection gradients differ"
    plane = TOKENS * VOCAB * 4
    # Each direction drops one plane; what else either run allocates is under a few MiB.
    assert reference_peak - peak >= plane - (64 << 20), (
        f"peak {peak / 2**30:.2f} GiB against {reference_peak / 2**30:.2f}, plane {plane / 2**30:.2f}"
    )


@gpu_test_main(exact_world_size=1, prefix="logit_softcap", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "value_and_gradient_bitwise", test_value_and_gradient_bitwise)
    record_check(checks, "head_chain_bitwise_one_plane_lower", test_head_chain_bitwise_one_plane_lower)
    return {"checks": checks}


if __name__ == "__main__":
    run()
