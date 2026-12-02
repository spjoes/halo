#!/usr/bin/env python
"""Inkling 2's short-convolution kernel against fp64 and upstream's forward, forward and backward: both families'
``ShortConvolution``, inputs in bf16 and fp32 against fp32 and run-dtype weights, frozen and trained, batch 1 and 2,
lengths and widths off the tile edges; packed rows, a padding mask, a KV cache, a CPU input and the knob off on the
old path; then negative controls, repeatability and the compile count after the load-time warm-up."""

import contextlib
import copy
import math
import os
from unittest import mock

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import short_convolution as kernels
from halo.models.families.inkling2 import apply_inkling2_patches, warm_inkling2_kernels
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err

KNOB = "HALO_INKLING2_SHORTCONV_KERNEL"
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 4e-3}
STOCK_ERROR_RATIO = 1.5
CONTROL_MARGIN = 10.0
# (batch, length): one token, and lengths inside and off the kernel's 32-position tile.
ROWS = ((1, 1), (1, 37), (2, 37), (1, 300), (2, 300))
# (channels, taps): Inkling-2-Mini's hidden width on the 128-channel tile, and a width off it and off a multiple of 16
# (the causal-conv1d package upstream runs takes multiples of 8).
SHAPES = ((2304, 4), (200, 3))
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)


@contextlib.contextmanager
def knob(value: str):
    previous = os.environ.get(KNOB)
    os.environ[KNOB] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(KNOB)
        else:
            os.environ[KNOB] = previous


def _convolution(prefix: str, channels: int, taps: int, weight_dtype: torch.dtype) -> torch.nn.Module:
    modeling = inkling2_modeling if prefix == "Inkling2" else inkling2_loop_modeling
    module = getattr(modeling, f"{prefix}ShortConvolution")(channels, taps, layer_idx=0, conv_idx=2)
    generator = torch.Generator().manual_seed(channels * taps)
    with torch.no_grad():
        module.conv1d.weight.copy_(0.5 * torch.randn(module.conv1d.weight.shape, generator=generator))
    return module.to(device="cuda", dtype=weight_dtype)


def _input(batch: int, length: int, channels: int, dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(batch * length + channels)
    return torch.randn(batch, length, channels, generator=generator, device="cuda").to(dtype)


def _reference(module, x):
    """Upstream's formula in the module's dtype: the depthwise causal convolution plus the residual, scaled."""
    weight = module.conv1d.weight
    taps = weight.shape[-1]
    conv = F.conv1d(x.transpose(1, 2), weight, padding=taps - 1, groups=x.shape[-1])[..., : x.shape[1]]
    return (conv.transpose(1, 2) + x) / math.sqrt(taps + 1)


def _vjp(module, x, mode: str | None, trained: bool, **call):
    """Output and the gradients of the input and, trained, the weight; ``mode`` None runs the formula."""
    module = copy.deepcopy(module).requires_grad_(trained)
    x = x.detach().clone().requires_grad_()
    if mode is None:
        y = _reference(module, x)
    else:
        with knob(mode):
            y = module(x, **call)
    cotangent = torch.randn(y.shape, generator=torch.Generator(device=y.device).manual_seed(1), device=y.device)
    y.backward(cotangent.to(y.dtype))
    return y.detach(), x.grad, module.conv1d.weight.grad


def _worst(candidate, reference) -> float:
    """The worst relative error over output and gradients; a gradient the reference has and the candidate lacks is a
    total miss."""
    pairs = [(c, r) for c, r in zip(candidate, reference, strict=True) if r is not None and r.norm() > 0]
    return max(float("inf") if c is None else fro_rel_err(c, r) for c, r in pairs)


def _compare(module, x, trained: bool):
    reference = _vjp(copy.deepcopy(module).double(), x.double(), None, trained)
    stock = _vjp(module, x, "0", trained)
    fused = _vjp(module, x, "1", trained)
    return _worst(fused, reference), _worst(stock, reference), reference


def test_matches_fp64_no_worse_than_upstream(dtype):
    for prefix in ("Inkling2", "Inkling2Loop"):
        for channels, taps in SHAPES:
            for weight_dtype in sorted({torch.float32, dtype}, key=str):
                module = _convolution(prefix, channels, taps, weight_dtype)
                for batch, length in ROWS:
                    x = _input(batch, length, channels, dtype)
                    for trained in (False, True):
                        fused, stock, _ = _compare(module, x, trained)
                        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                        assert fused <= bound, (
                            f"{prefix} C={channels} K={taps} B={batch} L={length} {dtype}/{weight_dtype} "
                            f"trained={trained}: {fused:.2e} > {bound:.2e}"
                        )


def _apply_count(module, x, mode: str = "1", **call) -> int:
    with mock.patch.object(kernels._ShortConvolution, "apply", wraps=kernels._ShortConvolution.apply) as apply:
        _vjp(module, x, mode, False, **call)
    return apply.call_count


def test_the_kernel_runs_and_other_calls_keep_the_old_path():
    module = _convolution("Inkling2Loop", 256, 4, torch.float32)
    x = _input(1, 37, 256, torch.bfloat16)
    assert _apply_count(module, x) == 1, "a plain call did not run the kernel"
    assert _apply_count(module, x, "0") == 0, "the knob off still ran the kernel"
    one_document = copy.deepcopy(module)
    one_document.document_positions = torch.arange(37, device="cuda")[None]
    assert _apply_count(one_document, x) == 1, "a row holding one document did not run the kernel"

    packed = copy.deepcopy(module)
    packed.document_positions = torch.cat([torch.arange(20), torch.arange(17)]).cuda()[None]
    assert _apply_count(packed, x) == 0, "a packed row ran the kernel, whose taps cross the document start"
    on, off = _vjp(packed, x, "1", True), _vjp(packed, x, "0", True)
    assert all(torch.equal(a, b) for a, b in zip(on, off, strict=True)), "a packed row left the document-start path"

    mask = torch.ones(1, 37, dtype=torch.bool, device="cuda")
    assert _apply_count(module, x, conv_mask=mask) == 0, "a padding mask ran the kernel"
    cache = mock.MagicMock()
    cache.get_conv_state.return_value = None
    cache.update_conv_state.side_effect = lambda states, *args, **kwargs: states
    assert _apply_count(module, x, cache=cache) == 0, "a KV cache ran the kernel"
    cached, stock = _vjp(module, x, "1", False, cache=cache), _vjp(module, x, "0", False)
    # A frozen weight has no gradient on either side; every tensor present matches.
    assert all(
        (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in zip(cached, stock, strict=True)
    ), "a cached call left upstream's path"
    with mock.patch.object(kernels._ShortConvolution, "apply", wraps=kernels._ShortConvolution.apply) as apply:
        with knob("1"):
            copy.deepcopy(module).cpu()(x.cpu())
    assert apply.call_count == 0, "a CPU input ran the kernel"


def test_negative_controls_fail_the_comparison():
    module = _convolution("Inkling2", 2304, 4, torch.float32)
    x = _input(2, 300, 2304, torch.bfloat16)
    fused, stock, reference = _compare(module, x, True)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    flipped = copy.deepcopy(module)
    with torch.no_grad():
        flipped.conv1d.weight.copy_(flipped.conv1d.weight.flip(-1))
    shifted = _worst(_vjp(flipped, x, "1", True), reference)
    assert shifted > CONTROL_MARGIN * bound, f"taps read in reverse scored {shifted:.2e} against {bound:.2e}"
    original_backward = kernels._ShortConvolution.backward

    def lost_convolution_gradient(ctx, grad_y):
        dweight = original_backward(ctx, grad_y)[1]
        saved_x, weight = ctx.saved_tensors
        return (grad_y.float() / math.sqrt(weight.shape[-1] + 1)).to(saved_x.dtype), dweight

    def lost_weight_gradient(ctx, grad_y):
        dx, dweight = original_backward(ctx, grad_y)
        return dx, torch.zeros_like(dweight)

    for broken_backward in (lost_convolution_gradient, lost_weight_gradient):
        with mock.patch.object(kernels._ShortConvolution, "backward", broken_backward):
            broken = _worst(_vjp(module, x, "1", True), reference)
        assert broken > CONTROL_MARGIN * bound, f"{broken_backward.__name__} scored {broken:.2e} against {bound:.2e}"


def test_runs_repeat_bitwise():
    module = _convolution("Inkling2Loop", 200, 3, torch.bfloat16)
    x = _input(2, 300, 200, torch.bfloat16)
    first, second = _vjp(module, x, "1", True), _vjp(module, x, "1", True)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in _KERNEL_FUNCTIONS)


def test_no_compile_after_the_warm_up_for_any_length():
    # A bf16 model whose pinned parameters stay fp32: weights and inputs in both dtypes, the weight trained or frozen.
    convolutions = [
        _convolution("Inkling2Loop", 2304, 4, torch.bfloat16),
        _convolution("Inkling2", 256, 3, torch.bfloat16),
    ]
    model = torch.nn.ModuleList([*convolutions, torch.nn.Linear(4, 4)]).cuda()
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = _compiled_binaries()
    assert warm > 0, "the warm-up compiled nothing"
    for module in convolutions:
        channels, _, taps = module.conv1d.weight.shape
        for dtype in (torch.bfloat16, torch.float32):
            for weight_dtype in (torch.bfloat16, torch.float32):
                for batch, length in ROWS:
                    x = _input(batch, length, channels, dtype).requires_grad_()
                    for trained in (False, True):
                        weight = torch.randn(channels, 1, taps, device="cuda").to(weight_dtype).requires_grad_(trained)
                        inputs = (x, weight) if trained else (x,)
                        torch.autograd.grad(kernels.short_convolution(x, weight).float().sum(), inputs)
    assert _compiled_binaries() == warm, f"{_compiled_binaries() - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    _vjp(_convolution("Inkling2", 256, 3, torch.bfloat16), _input(1, 37, 256, torch.bfloat16), "1", False)
    assert _compiled_binaries() > 0


@gpu_test_main(exact_world_size=1, prefix="short_convolution_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "dispatch", test_the_kernel_runs_and_other_calls_keep_the_old_path)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_length)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
