"""Scaffolding the Inkling 2 kernel parity suites share: the HALO_INKLING2_* env-switch context manager, the bounds and
seeded cotangent of their fp64 checks, the compiled-binary count their warm-up checks read, the row tiles a run's
launches took, and the assertions their fp64, per-element, dispatch, negative-control and bitwise-repeat checks make.
Each kernel's suite keeps its own fixtures, fp64 references and ``run`` entry."""

import contextlib
import math
import os
from collections.abc import Callable, Iterable
from unittest import mock

import torch

from halo.kernels.row_tiles import resolve_row_tiles
from halo.models.families.inkling2 import warm_inkling2_kernels
from tests.common.numerics import fro_rel_err
from tests.inkling2.per_element_error import assert_no_worse_per_element, worst_element_rel_err

# A kernel's outputs and gradients hold within their dtype's floor of fp64, or ``STOCK_ERROR_RATIO`` times what the
# form it replaces loses at the same dtype, whichever is larger.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
# Per element, at a looped layer's large activations: the replaced fp32 form stays a few ulps from the fp64 function,
# and an approximate exp, rsqrt, divide or tanh shows many times over.
STOCK_ELEMENT_RATIO = 4.0
# What a wrongly computed kernel must miss the same bound by.
CONTROL_MARGIN = 10.0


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


def seeded_cotangent(shape, dtype: torch.dtype, *, seed: int = 1, device: torch.device | str = "cuda") -> torch.Tensor:
    """A standard normal ``shape`` drawn in fp32 from a fresh generator seeded ``seed``, then cast to ``dtype``, so every
    path a check compares takes the same cotangent."""
    return torch.randn(shape, generator=torch.Generator(device=device).manual_seed(seed), device=device).to(dtype)


def worst_rel_err(candidate, reference) -> float:
    """The worst relative error over output and gradients; a gradient the reference has and the candidate lacks, or a
    non-finite error (a NaN that ``max`` would pass over), is a total miss."""
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    errors = (float("inf") if c is None else fro_rel_err(c, r) for c, r in pairs)
    return max(error if math.isfinite(error) else float("inf") for error in errors)


def assert_matches_fp64(run: Callable[[str], tuple], reference: tuple, floor: float, label: str) -> float:
    """Holds ``run("1")``, the kernel's outputs and gradients, within ``floor`` of the fp64 ``reference`` or
    ``STOCK_ERROR_RATIO`` times the error of ``run("0")``, the form it replaces, whichever is larger. Returns that
    bound, which a negative control must miss."""
    stock = worst_rel_err(run("0"), reference)
    fused = worst_rel_err(run("1"), reference)
    bound = max(floor, STOCK_ERROR_RATIO * stock)
    assert fused <= bound, f"{label}: {fused:.2e} > {bound:.2e}"
    return bound


def assert_kernel_no_worse_per_element(run: Callable[[], torch.Tensor], reference, knob, label: str, scale=None):
    """``run()``'s worst per-element error against ``reference``, relative to ``scale`` (by default the reference's
    magnitude), with ``knob`` on stays within ``STOCK_ELEMENT_RATIO`` of its error with the knob off."""
    errors = {}
    with torch.no_grad():
        for mode in ("0", "1"):
            with knob(mode):
                errors[mode] = worst_element_rel_err(run(), reference, scale)
    assert_no_worse_per_element(errors["1"], errors["0"], STOCK_ELEMENT_RATIO, label)


def assert_kernel_dispatch(function, run: Callable[[str], object], knob, unserved: dict[str, Callable[[], object]]):
    """The autograd ``function``'s kernel runs once for ``run("1")``, not for ``run("0")``, and not for any call of
    ``unserved``, each keyed by what it holds that the kernel does not take, with ``knob`` on."""
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        run("1")
        assert apply.call_count == 1, f"{function.__name__}: the kernel did not run"
        run("0")
        assert apply.call_count == 1, f"{function.__name__}: the knob off still ran the kernel"
        for reason, call in unserved.items():
            with knob("1"):
                call()
            assert apply.call_count == 1, f"{function.__name__}: {reason} ran the kernel"


def backward_without_second_gradient(function) -> Callable:
    """A negative control's stand-in for the autograd ``function``'s backward: its own, with the second input's
    gradient zeroed."""
    original = function.backward

    def backward(ctx, *grads):
        first, second, *rest = original(ctx, *grads)
        return (first, torch.zeros_like(second), *rest)

    return backward


def assert_runs_repeat_bitwise(first, second, label: str | None = None) -> None:
    """Every output and gradient of the two runs is bit-identical, as a repeatable launch guarantees; ``label`` names
    the case in the failure message."""
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True)), label


def row_tiles_taken(kernel_module, run: Callable[[], tuple]) -> tuple[tuple, list[bool]]:
    """``run()``'s result and, per launch it made through ``kernel_module``'s ``resolve_row_tiles``, whether that launch
    took the aligned row tile."""
    taken = []

    def resolve(*args):
        grid, tile = resolve_row_tiles(*args)
        taken.append(tile["ALIGNED"])
        return grid, tile

    with mock.patch.object(kernel_module, "resolve_row_tiles", resolve):
        result = run()
    return result, taken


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
