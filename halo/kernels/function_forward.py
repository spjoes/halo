"""A custom ``torch.autograd.Function`` run as its bare forward where nothing needs a gradient: the same ops and
outputs, with no graph node and nothing saved."""

import torch


class _DiscardingContext:
    """The ``ctx`` a forward gets when no backward will run: it keeps nothing."""

    def save_for_backward(self, *tensors: torch.Tensor) -> None:
        pass

    def set_materialize_grads(self, value: bool) -> None:
        pass


def run_function(function: type[torch.autograd.Function], *args):
    """``function.apply(*args)`` while grad mode is on and a tensor argument requires grad, else ``function.forward``
    on a context that keeps nothing. A reentrant checkpoint's first pass runs each layer with grad mode off, where
    ``apply`` would still build a context and save its tensors."""
    if torch.is_grad_enabled() and any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return function.apply(*args)
    return function.forward(_DiscardingContext(), *args)
