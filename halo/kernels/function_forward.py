"""A custom ``torch.autograd.Function`` run as its bare forward where nothing needs a gradient: the same ops and
outputs, with no graph node and nothing saved."""

import torch
from torch.autograd import forward_ad

# Tensor types whose ``requires_grad`` is the flag ``apply`` reads; a dual among them is caught by the level check.
_PLAIN_TENSORS = (torch.Tensor, torch.nn.Parameter)
# The ambient-state queries are private PyTorch 2.11 APIs: the forward-AD level, and the functorch predicate
# ``Function.apply`` itself calls. Any other torch, or one without either, keeps every call on ``apply``.
_STATE_QUERIES = torch.__version__.startswith("2.11.") and (
    hasattr(forward_ad, "_current_level") and hasattr(torch._C, "_are_functorch_transforms_active")
)


class _DiscardingContext:
    """The ``ctx`` a forward gets when no backward will run: it keeps nothing."""

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        pass

    def set_materialize_grads(self, value: bool) -> None:
        pass


def run_function(function: type[torch.autograd.Function], *args):
    """``function.forward`` on a context that keeps nothing where no gradient can flow: grad mode off or no argument
    requiring grad, no forward-AD level or functorch transform active, and every tensor argument a plain ``Tensor``
    or ``Parameter``; ``function.apply(*args)`` otherwise. A reentrant checkpoint's first pass runs each layer with
    grad mode off, where ``apply`` would still build a context and save its tensors. The bare forward emits no
    per-Function profiler range."""
    if not _STATE_QUERIES:
        return function.apply(*args)
    grad = torch.is_grad_enabled()
    for arg in args:
        if isinstance(arg, torch.Tensor) and (type(arg) not in _PLAIN_TENSORS or (grad and arg.requires_grad)):
            return function.apply(*args)
    if forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
        return function.apply(*args)
    return function.forward(_DiscardingContext(), *args)
