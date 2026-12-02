#!/usr/bin/env python
"""Inkling 2's short-convolution kernels against fp64 and upstream's forward, forward and backward: both families'
``ShortConvolution`` and ``DynamicShortConvolution``, inputs in bf16 and fp32 against fp32 and run-dtype weights,
frozen and trained, batch 1 and 2, lengths and widths off the tile edges; packed rows, a padding mask, a KV cache, a CPU
input and the knob off on the old path; then negative controls, repeatability and the compile count after the
load-time warm-up."""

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
# (channels, heads, taps) of a DynamicShortConvolution: 8 heads of 128 channels, heads wider than the 128-channel
# block, and heads of 50 channels, off a power of two and a multiple of 16.
DYNAMIC_SHAPES = ((1024, 8, 4), (512, 2, 4), (200, 4, 3))
# The width of the dynamic module's ``dynamic_input``, the layer's hidden states.
DYNAMIC_INPUT_SIZE = 96
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)
_DYNAMIC_KERNEL_FUNCTIONS = (kernels._dynamic_fwd_kernel.fn, kernels._dynamic_bwd_kernel.fn)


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


def _compiled_binaries(functions=_KERNEL_FUNCTIONS) -> int:
    device = torch.cuda.current_device()
    return sum(len(fn.device_caches[device][0]) for fn in functions)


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


def _dynamic_convolution(prefix: str, channels: int, heads: int, taps: int, weight_dtype: torch.dtype):
    modeling = inkling2_modeling if prefix == "Inkling2" else inkling2_loop_modeling
    module = getattr(modeling, f"{prefix}DynamicShortConvolution")(
        channels, DYNAMIC_INPUT_SIZE, heads, taps, layer_idx=0, conv_idx=0
    )
    generator = torch.Generator().manual_seed(channels * heads * taps)
    with torch.no_grad():
        module.static_weight.copy_(0.5 * torch.randn(module.static_weight.shape, generator=generator))
        # Dynamic taps of about the static ones' size, so dropping either moves the output.
        projection = torch.randn(module.weight_proj.weight.shape, generator=generator)
        module.weight_proj.weight.copy_(0.5 * projection / math.sqrt(DYNAMIC_INPUT_SIZE))
    return module.to(device="cuda", dtype=weight_dtype)


def _dynamic_inputs(module, batch: int, length: int, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """The convolution input in ``dtype`` and the ``dynamic_input`` at the projection's dtype, as the layer feeds it."""
    channels = module.static_weight.shape[1]
    generator = torch.Generator(device="cuda").manual_seed(batch * length + channels + 7)
    x = torch.randn(batch, length, channels, generator=generator, device="cuda").to(dtype)
    dynamic_input = torch.randn(batch, length, DYNAMIC_INPUT_SIZE, generator=generator, device="cuda")
    return x, dynamic_input.to(module.weight_proj.weight.dtype)


def _dynamic_reference(module, x, dynamic_input):
    """The formula in the module's dtype, lag by lag: ``(sum_l (static[l] + dynamic[t, head, l]) * x[t - l] + x[t]) /
    sqrt(2K + 1)``, a head's dynamic tap repeated over its channels."""
    batch, length, channels = x.shape
    taps, heads = module.conv_kernel_size, module.num_heads
    dynamic = module.weight_proj(dynamic_input).view(batch, length, heads, taps)
    out = x
    for lag in range(taps):
        source = F.pad(x, (0, 0, lag, 0))[:, :length]
        tap = module.static_weight[lag] + dynamic[..., lag].repeat_interleave(channels // heads, dim=-1)
        out = out + tap * source
    return out / math.sqrt(2 * taps + 1)


def _dynamic_vjp(module, x, dynamic_input, mode: str | None, trained: bool, **call):
    """Output and the gradients of the input, ``dynamic_input`` (through ``weight_proj``) and, trained, the static
    taps; ``weight_proj`` frozen, as in an adapter run. ``mode`` None runs the formula."""
    module = copy.deepcopy(module).requires_grad_(False)
    module.static_weight.requires_grad_(trained)
    x = x.detach().clone().requires_grad_()
    dynamic_input = dynamic_input.detach().clone().requires_grad_()
    if mode is None:
        y = _dynamic_reference(module, x, dynamic_input)
    else:
        with knob(mode):
            y = module(x, dynamic_input, **call)
    cotangent = torch.randn(y.shape, generator=torch.Generator(device=y.device).manual_seed(1), device=y.device)
    y.backward(cotangent.to(y.dtype))
    return y.detach(), x.grad, dynamic_input.grad, module.static_weight.grad


def _dynamic_compare(module, x, dynamic_input, trained: bool):
    reference = _dynamic_vjp(copy.deepcopy(module).double(), x.double(), dynamic_input.double(), None, trained)
    stock = _dynamic_vjp(module, x, dynamic_input, "0", trained)
    fused = _dynamic_vjp(module, x, dynamic_input, "1", trained)
    return _worst(fused, reference), _worst(stock, reference), reference


def test_dynamic_matches_fp64_no_worse_than_upstream(dtype):
    for prefix in ("Inkling2", "Inkling2Loop"):
        for channels, heads, taps in DYNAMIC_SHAPES:
            for weight_dtype in sorted({torch.float32, dtype}, key=str):
                module = _dynamic_convolution(prefix, channels, heads, taps, weight_dtype)
                for batch, length in ROWS:
                    x, dynamic_input = _dynamic_inputs(module, batch, length, dtype)
                    for trained in (False, True):
                        fused, stock, _ = _dynamic_compare(module, x, dynamic_input, trained)
                        bound = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock)
                        assert fused <= bound, (
                            f"{prefix} dynamic C={channels} H={heads} K={taps} B={batch} L={length} "
                            f"{dtype}/{weight_dtype} trained={trained}: {fused:.2e} > {bound:.2e}"
                        )


def _dynamic_apply_count(module, x, dynamic_input, mode: str = "1", **call) -> int:
    function = kernels._DynamicShortConvolution
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        _dynamic_vjp(module, x, dynamic_input, mode, False, **call)
    return apply.call_count


def test_the_dynamic_kernel_runs_and_other_calls_keep_the_old_path():
    module = _dynamic_convolution("Inkling2Loop", 256, 2, 4, torch.bfloat16)
    x, dynamic_input = _dynamic_inputs(module, 1, 37, torch.bfloat16)
    assert _dynamic_apply_count(module, x, dynamic_input) == 1, "a plain call did not run the kernel"
    assert _dynamic_apply_count(module, x, dynamic_input, "0") == 0, "the knob off still ran the kernel"
    one_document = copy.deepcopy(module)
    one_document.document_positions = torch.arange(37, device="cuda")[None]
    assert _dynamic_apply_count(one_document, x, dynamic_input) == 1, "a one-document row did not run the kernel"

    packed = copy.deepcopy(module)
    packed.document_positions = torch.cat([torch.arange(20), torch.arange(17)]).cuda()[None]
    assert _dynamic_apply_count(packed, x, dynamic_input) == 0, "a packed row ran the kernel"
    on, off = _dynamic_vjp(packed, x, dynamic_input, "1", True), _dynamic_vjp(packed, x, dynamic_input, "0", True)
    assert all(torch.equal(a, b) for a, b in zip(on, off, strict=True)), "a packed row left the document-start path"

    mask = torch.ones(1, 37, dtype=torch.bool, device="cuda")
    assert _dynamic_apply_count(module, x, dynamic_input, conv_mask=mask) == 0, "a padding mask ran the kernel"
    cache = mock.MagicMock()
    cache.update_conv_state.side_effect = lambda states, *args, **kwargs: states
    assert _dynamic_apply_count(module, x, dynamic_input, cache=cache) == 0, "a KV cache ran the kernel"
    cached = _dynamic_vjp(module, x, dynamic_input, "1", False, cache=cache)
    stock = _dynamic_vjp(module, x, dynamic_input, "0", False)
    # A frozen static weight has no gradient on either side; every tensor present matches.
    assert all(
        (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
        for a, b in zip(cached, stock, strict=True)
    ), "a cached call left upstream's path"
    function = kernels._DynamicShortConvolution
    with mock.patch.object(function, "apply", wraps=function.apply) as apply:
        with knob("1"):
            copy.deepcopy(module).cpu()(x.cpu(), dynamic_input.cpu())
    assert apply.call_count == 0, "a CPU input ran the kernel"


def test_dynamic_negative_controls_fail_the_comparison():
    module = _dynamic_convolution("Inkling2", 1024, 8, 4, torch.bfloat16)
    x, dynamic_input = _dynamic_inputs(module, 2, 300, torch.bfloat16)
    fused, stock, reference = _dynamic_compare(module, x, dynamic_input, True)
    bound = max(FLOORS[torch.bfloat16], STOCK_ERROR_RATIO * stock)
    assert fused <= bound
    function = kernels._DynamicShortConvolution
    original_forward, original_backward = function.forward, function.backward

    def dropped_dynamic_taps(ctx, x, dynamic, static_weight):
        return original_forward(ctx, x, torch.zeros_like(dynamic), static_weight)

    def lost_convolution_gradient(ctx, grad_y):
        _, ddynamic, dstatic = original_backward(ctx, grad_y)
        saved_x, _, static_weight = ctx.saved_tensors
        return (grad_y.float() / math.sqrt(2 * static_weight.shape[0] + 1)).to(saved_x.dtype), ddynamic, dstatic

    def lost_dynamic_tap_gradient(ctx, grad_y):
        dx, ddynamic, dstatic = original_backward(ctx, grad_y)
        return dx, torch.zeros_like(ddynamic), dstatic

    def lost_static_gradient(ctx, grad_y):
        dx, ddynamic, dstatic = original_backward(ctx, grad_y)
        return dx, ddynamic, torch.zeros_like(dstatic)

    controls = (
        ("forward", dropped_dynamic_taps),
        ("backward", lost_convolution_gradient),
        ("backward", lost_dynamic_tap_gradient),
        ("backward", lost_static_gradient),
    )
    for attribute, broken in controls:
        with mock.patch.object(function, attribute, broken):
            score = _worst(_dynamic_vjp(module, x, dynamic_input, "1", True), reference)
        assert score > CONTROL_MARGIN * bound, f"{broken.__name__} scored {score:.2e} against {bound:.2e}"


def test_dynamic_runs_repeat_bitwise():
    module = _dynamic_convolution("Inkling2Loop", 200, 4, 3, torch.bfloat16)
    x, dynamic_input = _dynamic_inputs(module, 2, 300, torch.bfloat16)
    first = _dynamic_vjp(module, x, dynamic_input, "1", True)
    second = _dynamic_vjp(module, x, dynamic_input, "1", True)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_dynamic_no_compile_after_the_warm_up_for_any_length():
    # A bf16 model with fp32 parameters elsewhere: inputs, dynamic and static taps in both dtypes, the static taps
    # trained or frozen.
    convolutions = [
        _dynamic_convolution("Inkling2Loop", 1024, 8, 4, torch.bfloat16),
        _dynamic_convolution("Inkling2", 200, 4, 3, torch.bfloat16),
    ]
    model = torch.nn.ModuleList([*convolutions, torch.nn.Linear(4, 4)]).cuda()
    for fn in _DYNAMIC_KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    with knob("1"):
        warm_inkling2_kernels(model)
    warm = _compiled_binaries(_DYNAMIC_KERNEL_FUNCTIONS)
    assert warm > 0, "the warm-up compiled nothing"
    for module in convolutions:
        taps, channels = module.static_weight.shape
        for dtype in (torch.bfloat16, torch.float32):
            for dynamic_dtype in (torch.bfloat16, torch.float32):
                for batch, length in ROWS:
                    x = _input(batch, length, channels, dtype).requires_grad_()
                    shape = (batch, length, module.num_heads * taps)
                    dynamic = torch.randn(shape, device="cuda").to(dynamic_dtype).requires_grad_()
                    for static_dtype in (torch.bfloat16, torch.float32):
                        for trained in (False, True):
                            static = torch.randn(taps, channels, device="cuda").to(static_dtype)
                            inputs = (x, dynamic, static.requires_grad_(trained)) if trained else (x, dynamic)
                            y = kernels.dynamic_short_convolution(x, dynamic, static)
                            torch.autograd.grad(y.float().sum(), inputs)
    compiled = _compiled_binaries(_DYNAMIC_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


def test_a_removed_dynamic_warm_up_is_caught_by_the_count():
    """Negative control: with no warm-up the first call compiles, so the count above would fail."""
    for fn in _DYNAMIC_KERNEL_FUNCTIONS:
        fn.device_caches.clear()
    module = _dynamic_convolution("Inkling2", 200, 4, 3, torch.bfloat16)
    _dynamic_vjp(module, *_dynamic_inputs(module, 1, 37, torch.bfloat16), "1", False)
    assert _compiled_binaries(_DYNAMIC_KERNEL_FUNCTIONS) > 0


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
    for dtype in FLOORS:
        record_check(
            checks, f"dynamic_matches_fp64[{dtype}]", lambda: test_dynamic_matches_fp64_no_worse_than_upstream(dtype)
        )
    record_check(checks, "dynamic_dispatch", test_the_dynamic_kernel_runs_and_other_calls_keep_the_old_path)
    record_check(checks, "dynamic_negative_controls", test_dynamic_negative_controls_fail_the_comparison)
    record_check(checks, "dynamic_repeatable", test_dynamic_runs_repeat_bitwise)
    record_check(checks, "dynamic_no_compile_after_warm_up", test_dynamic_no_compile_after_the_warm_up_for_any_length)
    record_check(
        checks, "dynamic_no_warm_up_compiles_in_a_step", test_a_removed_dynamic_warm_up_is_caught_by_the_count
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
