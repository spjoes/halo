#!/usr/bin/env python
"""``tests.inkling2.per_element_error.worst_element_rel_err`` and ``assert_no_worse_per_element``, the per-element
bound the GPU kernel suites hold a kernel's fp32 output to against the fp64 function. An approximate transcendental
moves a few elements by many ulps, which a Frobenius error over the whole tensor dissolves; the worst element
decides."""

import math

import pytest
import torch

from tests.common.numerics import fro_rel_err
from tests.inkling2.per_element_error import assert_no_worse_per_element, worst_element_rel_err


def _reference() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(4096, dtype=torch.float64) * 20


def test_identical_tensors_differ_by_zero():
    reference = _reference()
    assert worst_element_rel_err(reference.clone(), reference) == 0.0


def test_one_element_off_is_the_worst_where_the_frobenius_error_barely_moves():
    reference = _reference()
    smallest = reference.abs().argmin()
    actual = reference.clone()
    actual[smallest] *= 1 + 1e-3
    assert worst_element_rel_err(actual, reference) == pytest.approx(1e-3)
    assert fro_rel_err(actual, reference) < 1e-7, "premise: the Frobenius error hides the element"


def test_fp32_rounding_stays_within_half_an_ulp():
    reference = _reference()
    error = worst_element_rel_err(reference.float(), reference)
    assert 0.0 < error <= 2.0**-24


def test_a_scale_of_absolute_terms_keeps_cancellation_from_inflating_the_error():
    terms = torch.tensor([[1.0, -1.0 + 1e-6], [3.0, 4.0]], dtype=torch.float64)
    reference = terms.sum(-1)
    actual = reference + 1e-7
    assert worst_element_rel_err(actual, reference) == pytest.approx(0.1)
    assert worst_element_rel_err(actual, reference, terms.abs().sum(-1)) == pytest.approx(5e-8)


def test_elements_of_scale_near_fp32_subnormals_are_skipped_and_none_held_raises():
    reference = torch.tensor([0.0, 1e-32, 2.0], dtype=torch.float64)
    assert worst_element_rel_err(torch.tensor([5.0, 1.0, 2.0]), reference) == 0.0
    tiny = torch.tensor([1e-29], dtype=torch.float64)
    assert worst_element_rel_err(2 * tiny, tiny) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no element"):
        worst_element_rel_err(torch.ones(2), torch.zeros(2, dtype=torch.float64))


def test_a_nan_propagates():
    reference = _reference()
    actual = reference.clone()
    actual[7] = math.nan
    assert math.isnan(worst_element_rel_err(actual, reference))


@pytest.mark.parametrize(
    ("candidate", "stock", "match"),
    [
        pytest.param(5e-7, 1e-7, "per element", id="over_the_ratio"),
        pytest.param(math.nan, 1e-7, "per element", id="a_nan_candidate"),
        pytest.param(0.0, 0.0, "few-ulp", id="a_stock_of_zero_means_the_reference_is_the_stock_form"),
        pytest.param(1e-6, 1e-4, "few-ulp", id="a_stock_too_far_means_the_reference_is_not_the_function"),
    ],
)
def test_the_bound_fails(candidate, stock, match):
    with pytest.raises(AssertionError, match=match):
        assert_no_worse_per_element(candidate, stock, 4.0, "case")


def test_the_bound_holds_within_the_ratio():
    assert_no_worse_per_element(4e-7, 1e-7, 4.0, "case")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
