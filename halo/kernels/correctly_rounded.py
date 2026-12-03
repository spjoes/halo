"""Correctly rounded Triton helpers for the Inkling 2 kernels. Triton's ``/``, ``tl.sigmoid``, ``tl.sqrt`` and
``tl.rsqrt`` are approximate; at the large activations of Inkling-2-Mini's looped layers their error, carried through the
loop, turns the trained gradients away from the fp32 path upstream's torch ops take, so the kernels use these."""

import triton
import triton.language as tl
from triton.language.extra.libdevice import exp


@triton.jit
def sigmoid_rn(x):
    """``1 / (1 + exp(-x))`` from libdevice's exp and a round-to-nearest divide."""
    return tl.math.div_rn(1.0, 1.0 + exp(-x))


@triton.jit
def rsqrt_rn(x):
    """``1 / sqrt(x)`` from a round-to-nearest square root and divide."""
    return tl.math.div_rn(1.0, tl.sqrt_rn(x))
