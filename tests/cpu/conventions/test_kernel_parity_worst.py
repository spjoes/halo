#!/usr/bin/env python
"""``tests.inkling2.kernel_parity.worst_rel_err``, the score the GPU kernel suites compare a kernel's output and gradients
by: a missing or non-finite gradient must score as a total miss, since ``max`` passes over a NaN that follows a finite
error and a NaN backward would otherwise pass."""

import math

import pytest
import torch

from tests.inkling2.kernel_parity import worst_rel_err


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    return torch.randn(64), torch.randn(64)


def test_an_exact_candidate_scores_zero():
    out, grad = _pair()
    assert worst_rel_err((out, grad), (out, grad)) == 0.0


@pytest.mark.parametrize("broken", [float("nan"), float("inf")])
def test_a_non_finite_gradient_after_an_exact_output_is_a_total_miss(broken):
    out, grad = _pair()
    assert math.isinf(worst_rel_err((out, torch.full_like(grad, broken)), (out, grad)))


def test_a_missing_gradient_is_a_total_miss():
    out, grad = _pair()
    assert math.isinf(worst_rel_err((out, None), (out, grad)))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
