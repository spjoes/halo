#!/usr/bin/env python
"""The relative-bias attention kernels under Triton's interpreter, in a fresh process since ``TRITON_INTERPRET`` is read
at kernel definition: forward and backward against the dense fp64 attention at row lengths off the tile, with a window,
documents, padding and queries that reach no key; the bounds the kernels read against the mask they stand for; and the
attention's refusal of a mask or a value shorter than the rows the kernels index."""

import pytest
import torch

from halo.kernels.relative_bias_attention import build_attention_bounds
from halo.models.attention.inkling2_relative_flex import _first_keys, inkling2_relative_flex_attention
from tests.common.relative_bias_attention import first_keys, normalizer_findings, packed_layout
from tests.common.repo import probe_findings

_MARKER = "RELATIVE_BIAS_ATTENTION_FINDINGS:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.relative_bias_attention import interpreted_kernel_findings
print({_MARKER!r} + "|".join(interpreted_kernel_findings()))
"""


def test_the_interpreted_kernels_match_the_dense_attention():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)


@pytest.mark.parametrize("window", [None, 5, 40])
def test_the_bounds_are_the_mask(window):
    """``last[k]`` is the last query whose first key is at or before k, ``clean`` the leading valid keys, and the
    attention's first keys are the loop-written ones."""
    batch, length = 3, 61
    mask, position_ids = packed_layout(batch, length, "cpu")
    first = _first_keys(position_ids, window, batch, length)
    assert torch.equal(first, first_keys(position_ids, window))
    bounds = build_attention_bounds(first, mask)
    for row in range(batch):
        for key in range(length):
            reaching = [q for q in range(length) if first[row, q] <= key]
            assert bounds.last[row, key] == max(reaching)
        leading = next((k for k in range(length) if not mask[row, k]), length)
        assert bounds.clean[row] == leading
    assert torch.equal(bounds.valid.bool(), mask.bool())
    unpadded = build_attention_bounds(first, None)
    assert bool(unpadded.valid.all()) and unpadded.clean.tolist() == [length] * batch


def _attention(batch: int = 2, length: int = 9, mask=None, value_length: int | None = None):
    heads, kv_heads, dim, extent = 4, 2, 16, 8
    return inkling2_relative_flex_attention(
        None,
        torch.zeros(batch, heads, length, dim),
        torch.zeros(batch, kv_heads, length, dim),
        torch.zeros(batch, kv_heads, value_length or length, dim),
        mask,
        dim**-0.5,
        position_bias=torch.zeros(batch, heads, length, extent),
        sinks=torch.zeros(batch, heads, length, 1),
    )


@pytest.mark.parametrize("shape", [(1, 9), (2, 8), (9,), (2, 1, 1, 9)])
def test_a_mask_off_the_rows_is_refused(shape):
    """A mask of fewer rows or keys than the batch would be read past its end by the kernels."""
    with pytest.raises(ValueError, match="one padding flag per key of each row"):
        _attention(mask=torch.ones(shape, dtype=torch.long))


def test_a_value_shorter_than_the_key_is_refused():
    with pytest.raises(ValueError, match="indexes key and value alike"):
        _attention(value_length=8)


def test_the_bounds_refuse_a_mask_off_the_first_keys():
    first = torch.zeros(2, 9, dtype=torch.int32)
    with pytest.raises(ValueError, match="padding mask"):
        build_attention_bounds(first, torch.ones(1, 9, dtype=torch.long))


def test_a_normalizer_of_the_wrong_sign_is_a_finding():
    """Negative control for the normalizer check: +inf where the dense attention has -inf, or an infinity on a query
    that reaches a key, each show."""
    reference = torch.tensor([[0.5, float("-inf"), 2.0]])
    assert not normalizer_findings(reference.clone(), reference, "same")
    assert normalizer_findings(torch.tensor([[0.5, float("inf"), 2.0]]), reference, "flipped")
    assert normalizer_findings(torch.tensor([[float("inf"), float("-inf"), 2.0]]), reference, "infinite")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
