"""Scaffolding the Inkling 2 kernel parity suites share: the HALO_INKLING2_* env-switch context manager, the
compiled-binary count their warm-up and dispatch checks read, and the assertions their fp64, negative-control and
bitwise-repeat checks make. Each kernel's suite keeps its own fixtures, fp64 references and ``run`` entry."""

import contextlib
import math
import os
from collections.abc import Callable, Iterable

import torch

from halo.models.families.inkling2 import warm_inkling2_kernels
from tests.common.numerics import fro_rel_err


def inkling2_knob(names: tuple[str, ...]) -> Callable[[str], contextlib.AbstractContextManager[None]]:
    """A ``knob(value)`` context manager that sets each HALO_INKLING2_* env switch in ``names`` to ``value`` for its
    body and restores each switch's previous state on exit."""

    @contextlib.contextmanager
    def knob(value: str):
        previous = {name: os.environ.get(name) for name in names}
        os.environ.update(dict.fromkeys(names, value))
        try:
            yield
        finally:
            for name, old in previous.items():
                if old is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old

    return knob


def worst_rel_err(candidate, reference) -> float:
    """The worst relative error over output and gradients; a gradient the reference has and the candidate lacks, or a
    non-finite error (a NaN that ``max`` would pass over), is a total miss."""
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    errors = (float("inf") if c is None else fro_rel_err(c, r) for c, r in pairs)
    return max(error if math.isfinite(error) else float("inf") for error in errors)


def assert_runs_repeat_bitwise(first, second, label: str | None = None) -> None:
    """Every output and gradient of the two runs is bit-identical, as a repeatable launch guarantees; ``label`` names
    the case in the failure message."""
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True)), label


def compiled_kernel_count(functions: Iterable) -> int:
    """The compiled binaries the Triton kernel ``functions`` hold for the current device."""
    device = torch.cuda.current_device()
    return sum(len(function.device_caches[device][0]) for function in functions)


def warmed_kernel_count(functions: Iterable, model: torch.nn.Module, knob) -> int:
    """The compiled binaries the family's load-time warm-up leaves on ``model`` for ``functions``: each cache cleared
    first and the warm-up run with ``knob`` on, so a suite's no-compile test holds its runs to exactly what the
    warm-up compiled."""
    for function in functions:
        function.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = compiled_kernel_count(functions)
    assert warm > 0, "the warm-up compiled nothing"
    return warm


def assert_first_call_compiles(functions: Iterable, run: Callable[[], None]) -> None:
    """Negative control for the warm-up count: with no warm-up ``run``'s first call compiles, so the no-compile test
    above would fail were its warm-up removed."""
    for function in functions:
        function.device_caches.clear()
    run()
    assert compiled_kernel_count(functions) > 0
