"""Triton helpers that round as the torch ops upstream's Inkling 2 modules call. Triton's ``/``, ``tl.sigmoid`` and
``tl.exp`` are approximate where torch's are not; at the large activations of Inkling-2-Mini's looped layers their error,
carried through the loop, turns the trained gradients away from the fp32 path, so the kernels use these. ``tl.rsqrt``
already rounds as ``torch.rsqrt`` does."""

import triton
import triton.language as tl
from triton.language.extra.libdevice import exp


@triton.jit
def sigmoid_rn(x):
    """``1 / (1 + exp(-x))`` from libdevice's exp and a round-to-nearest divide, bit for bit ``torch.sigmoid``."""
    return tl.math.div_rn(1.0, 1.0 + exp(-x))
