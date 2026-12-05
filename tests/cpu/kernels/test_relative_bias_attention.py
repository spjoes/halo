#!/usr/bin/env python
"""The relative-bias attention kernels under Triton's interpreter, in a fresh process since ``TRITON_INTERPRET`` is read
at kernel definition: forward and backward against the dense fp64 attention at row lengths off the tile, with a window,
documents, padding and queries that reach no key; and the bounds the kernels read against the mask they stand for."""

import pytest
import torch

from halo.kernels.relative_bias_attention import build_attention_bounds
from halo.models.attention.inkling2_relative_flex import _first_keys
from tests.common.relative_bias_attention import first_keys, packed_layout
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
