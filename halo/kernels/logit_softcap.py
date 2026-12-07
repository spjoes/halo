"""``tanh(x / cap) * cap`` over a logits plane its caller hands over. The forward writes ``tanh(x / cap)`` into the
input's storage and the backward rewrites its incoming gradient in place, so the pair holds two planes in each
direction where autograd's chain of the same expression holds three. Each step is the ATen op that expression runs,
taken in place, so the values and the gradient are that expression's bit for bit."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable


class _OverwritingSoftcap(torch.autograd.Function):
    """Returns ``(capped, tanh)``; ``tanh`` is the input, rewritten and marked dirty, and is saved for the backward."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, cap: float) -> tuple[torch.Tensor, torch.Tensor]:
        tanh = logits.div_(cap).tanh_()
        ctx.mark_dirty(logits)
        # The dirty second output takes no gradient; a materialized zero would be a third plane.
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(tanh)
        ctx.cap = cap
        return tanh * cap, tanh

    @staticmethod
    @once_differentiable
    def backward(ctx, grad: torch.Tensor | None, _tanh_grad: None) -> tuple[torch.Tensor | None, None]:
        if grad is None:
            return None, None
        (tanh,) = ctx.saved_tensors
        grad = grad.contiguous().mul_(ctx.cap)
        torch.ops.aten.tanh_backward.grad_input(grad, tanh, grad_input=grad)
        return grad.div_(ctx.cap), None


def overwriting_softcap(logits: torch.Tensor, cap: float) -> torch.Tensor:
    """``torch.tanh(logits / cap) * cap``, bit for bit in value and gradient, differentiable once. ``logits`` is
    overwritten with ``tanh(logits / cap)``, so the caller holds its only reader. The backward rewrites the gradient it
    receives into ``logits``' gradient: a tensor hook on the result reads the result's gradient while it runs, and a
    reference it keeps past the backward reads ``logits``'."""
    return _OverwritingSoftcap.apply(logits, cap)[0]
