"""The per-element error a kernel parity check holds against upstream's fp32 form: each element's distance from
the fp64 function, relative to its own magnitude."""

import torch


def worst_element_rel_err(actual: torch.Tensor, reference: torch.Tensor, scale: torch.Tensor | None = None) -> float:
    """The largest ``|actual - reference| / scale`` (fp64) over the elements whose ``scale`` exceeds 1e-30, ``scale``
    defaulting to ``|reference|``. An output with no cancellation takes the default; a sum passes the sum of its terms'
    magnitudes, so cancellation does not inflate the error. NaN propagates; no element held raises."""
    reference = reference.detach().double()
    scale = reference.abs() if scale is None else scale.detach().double()
    # Well clear of fp32's subnormals (under 1.2e-38), where a product's fp32 factor loses its precision.
    held = scale > 1e-30
    if not held.any():
        raise ValueError("per-element relative error with no element of scale over 1e-30 is undefined")
    return float(((actual.detach().double() - reference).abs()[held] / scale[held]).max())


def assert_no_worse_per_element(candidate: float, stock: float, ratio: float, label: str) -> None:
    """Holds a kernel's worst per-element error against the fp64 function within ``ratio`` times ``stock``, upstream's
    fp32 form's against the same function. ``stock`` must sit in an fp32 form's few-ulp range: zero means the reference
    is the stock form itself, more than 1e-5 a reference that is not the function."""
    assert 0.0 < stock < 1e-5, (
        f"{label}: upstream's own fp32 error {stock:.2e} is outside the few-ulp range this check assumes"
    )
    assert candidate <= ratio * stock, f"{label}: per element {candidate:.2e} > {ratio} x upstream {stock:.2e}"
