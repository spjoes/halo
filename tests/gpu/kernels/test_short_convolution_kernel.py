#!/usr/bin/env python
"""Inkling 2's short-convolution kernels against fp64 and upstream's forward, forward and backward: both families'
``ShortConvolution`` and ``DynamicShortConvolution``, inputs in bf16 and fp32 against fp32 and run-dtype weights,
frozen and trained, lengths and widths off the tile edges; packed rows, a padding mask, a KV cache and a CPU input on
the old path; per element at fp32 rows of norm in the hundreds, no further from fp64 than upstream's fp32 ops; negative
controls, repeatability and the compile count after the warm-up. The same for both families' ``KeyValueProjection``,
whose convolution and per-head norm run on one normed kernel, also held against the two kernels run in turn."""

import contextlib
import copy
import functools
import math
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels import row_rescale
from halo.kernels import short_convolution as kernels
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log
from tests.inkling2.kernel_parity import (
    CONTROL_MARGIN,
    FLOORS,
    assert_first_call_compiles,
    assert_kernel_no_worse_per_element,
    assert_matches_fp64,
    assert_runs_repeat_bitwise,
    backward_without_second_gradient,
    compiled_kernel_count,
    inkling2_knob,
    seeded_cotangent,
    warmed_kernel_count,
    worst_rel_err,
)

KNOB = "HALO_INKLING2_SHORTCONV_KERNEL"
ROW_KNOB = "HALO_INKLING2_ROW_KERNELS"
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
# (heads, head_dim) of a KeyValueProjection: both families' 8 heads of 128 channels, heads of 50 channels (off a power
# of two and a multiple of 16) and of 16 (the row-rescale kernels' narrowest tile, 64 positions a program).
PROJECTION_SHAPES = ((8, 128), (4, 50), (2, 16))
# The keys' clip threshold, which the projections' rows straddle (see ``_hidden``).
THRESHOLD = 8.0
_KERNEL_FUNCTIONS = (kernels._fwd_kernel.fn, kernels._bwd_kernel.fn)
_DYNAMIC_KERNEL_FUNCTIONS = (kernels._dynamic_fwd_kernel.fn, kernels._dynamic_bwd_kernel.fn)
_NORMED_KERNEL_FUNCTIONS = (kernels._normed_fwd_kernel.fn, kernels._normed_bwd_kernel.fn)
knob = inkling2_knob((KNOB,))
row_knob = inkling2_knob((ROW_KNOB,))
both_knobs = inkling2_knob((KNOB, ROW_KNOB))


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
    y.backward(seeded_cotangent(y.shape, y.dtype, device=y.device))
    return y.detach(), x.grad, module.conv1d.weight.grad


def test_matches_fp64_no_worse_than_upstream(dtype):
    for prefix in ("Inkling2", "Inkling2Loop"):
        for channels, taps in SHAPES:
            for weight_dtype in sorted({torch.float32, dtype}, key=str):
                module = _convolution(prefix, channels, taps, weight_dtype)
                for batch, length in ROWS:
                    x = _input(batch, length, channels, dtype)
                    for trained in (False, True):
                        reference = _vjp(copy.deepcopy(module).double(), x.double(), None, trained)
                        run = functools.partial(_vjp, module, x, trained=trained)
                        label = (
                            f"{prefix} C={channels} K={taps} B={batch} L={length} {dtype}/{weight_dtype} "
                            f"trained={trained}"
                        )
                        assert_matches_fp64(run, reference, FLOORS[dtype], label)


def _fp64_convolution(sconv, x, dynamic=None, absolute: bool = False):
    """``sconv``'s convolution in fp64 on ``x`` and, for a dynamic one, on the taps ``dynamic`` its projection gave, so
    the reference shares the projection's rounding; ``absolute`` sums the terms' magnitudes instead."""
    magnitude = torch.abs if absolute else torch.positive
    x = magnitude(x.double())
    if dynamic is None:
        return _reference(SimpleNamespace(conv1d=SimpleNamespace(weight=magnitude(sconv.conv1d.weight.double()))), x)
    stand_in = SimpleNamespace(
        conv_kernel_size=sconv.conv_kernel_size,
        num_heads=sconv.num_heads,
        static_weight=magnitude(sconv.static_weight.double()),
        weight_proj=lambda _: magnitude(dynamic.double()),
    )
    return _dynamic_reference(stand_in, x, None)


def test_convolutions_match_fp64_per_element_at_large_rows():
    """fp32 inputs of row norm in the hundreds through both static and dynamic convolutions: every output element, a
    sum, stays within ``STOCK_ELEMENT_RATIO`` of upstream's own fp32 error against the fp64 function, each error taken
    against the sum of its terms' magnitudes so cancellation does not inflate it."""
    for channels, taps in SHAPES:
        module = _convolution("Inkling2Loop", channels, taps, torch.float32)
        x = 10.0 * _input(2, 300, channels, torch.float32)
        reference, scale = (_fp64_convolution(module, x, absolute=absolute) for absolute in (False, True))
        assert_kernel_no_worse_per_element(lambda: module(x), reference, knob, f"C={channels} K={taps}", scale)
    for channels, heads, taps in DYNAMIC_SHAPES:
        module = _dynamic_convolution("Inkling2Loop", channels, heads, taps, torch.float32)
        x, dynamic_input = _dynamic_inputs(module, 2, 300, torch.float32)
        x = 10.0 * x
        with torch.no_grad():
            dynamic = module.weight_proj(dynamic_input)
        reference, scale = (_fp64_convolution(module, x, dynamic, absolute) for absolute in (False, True))
        label = f"dynamic C={channels} H={heads}"
        assert_kernel_no_worse_per_element(lambda: module(x, dynamic_input), reference, knob, label, scale)


def test_negative_controls_fail_the_comparison():
    module = _convolution("Inkling2", 2304, 4, torch.float32)
    x = _input(2, 300, 2304, torch.bfloat16)
    reference = _vjp(copy.deepcopy(module).double(), x.double(), None, True)
    run = functools.partial(_vjp, module, x, trained=True)
    bound = assert_matches_fp64(run, reference, FLOORS[torch.bfloat16], "control")
    flipped = copy.deepcopy(module)
    with torch.no_grad():
        flipped.conv1d.weight.copy_(flipped.conv1d.weight.flip(-1))
    shifted = worst_rel_err(_vjp(flipped, x, "1", True), reference)
    assert shifted > CONTROL_MARGIN * bound, f"taps read in reverse scored {shifted:.2e} against {bound:.2e}"
    function = kernels._ShortConvolution
    original_backward = function.backward

    def lost_convolution_gradient(ctx, grad_y):
        dweight = original_backward(ctx, grad_y)[1]
        saved_x, weight = ctx.saved_tensors
        return (grad_y.float() / math.sqrt(weight.shape[-1] + 1)).to(saved_x.dtype), dweight

    controls = (
        ("a lost convolution gradient", lost_convolution_gradient),
        ("a lost weight gradient", backward_without_second_gradient(function)),
    )
    for label, broken_backward in controls:
        with mock.patch.object(function, "backward", broken_backward):
            broken = worst_rel_err(run("1"), reference)
        assert broken > CONTROL_MARGIN * bound, f"{label} scored {broken:.2e} against {bound:.2e}"


def test_no_compile_after_the_warm_up_for_any_length():
    # A bf16 model whose pinned parameters stay fp32: weights and inputs in both dtypes, the weight trained or frozen.
    convolutions = [
        _convolution("Inkling2Loop", 2304, 4, torch.bfloat16),
        _convolution("Inkling2", 256, 3, torch.bfloat16),
    ]
    model = torch.nn.ModuleList([*convolutions, torch.nn.Linear(4, 4)]).cuda()
    warm = warmed_kernel_count(_KERNEL_FUNCTIONS, model, knob)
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
    compiled = compiled_kernel_count(_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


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
    y.backward(seeded_cotangent(y.shape, y.dtype, device=y.device))
    return y.detach(), x.grad, dynamic_input.grad, module.static_weight.grad


def test_dynamic_matches_fp64_no_worse_than_upstream(dtype):
    for prefix in ("Inkling2", "Inkling2Loop"):
        for channels, heads, taps in DYNAMIC_SHAPES:
            for weight_dtype in sorted({torch.float32, dtype}, key=str):
                module = _dynamic_convolution(prefix, channels, heads, taps, weight_dtype)
                for batch, length in ROWS:
                    x, dynamic_input = _dynamic_inputs(module, batch, length, dtype)
                    for trained in (False, True):
                        double = copy.deepcopy(module).double()
                        reference = _dynamic_vjp(double, x.double(), dynamic_input.double(), None, trained)
                        run = functools.partial(_dynamic_vjp, module, x, dynamic_input, trained=trained)
                        label = (
                            f"{prefix} dynamic C={channels} H={heads} K={taps} B={batch} L={length} "
                            f"{dtype}/{weight_dtype} trained={trained}"
                        )
                        assert_matches_fp64(run, reference, FLOORS[dtype], label)


def test_the_kernels_run_and_other_calls_keep_the_old_path():
    """Both convolutions: a plain call and a one-document row run the kernel; the knob off, a packed row, a padding
    mask, a KV cache and a CPU input keep upstream's path, a packed row and a cached call bit for bit."""
    static = _convolution("Inkling2Loop", 256, 4, torch.float32)
    dynamic = _dynamic_convolution("Inkling2Loop", 256, 2, 4, torch.bfloat16)
    static_inputs = (_input(1, 37, 256, torch.bfloat16),)
    dynamic_inputs = _dynamic_inputs(dynamic, 1, 37, torch.bfloat16)
    # (name, autograd function, module, vjp, inputs, whether the KV cache mock holds no conv state)
    variants = (
        ("static", kernels._ShortConvolution, static, _vjp, static_inputs, True),
        ("dynamic", kernels._DynamicShortConvolution, dynamic, _dynamic_vjp, dynamic_inputs, False),
    )
    for name, function, module, vjp, inputs, no_conv_state in variants:

        def count(module, mode: str = "1", **call) -> int:
            with mock.patch.object(function, "apply", wraps=function.apply) as apply:
                vjp(module, *inputs, mode, False, **call)
            return apply.call_count

        assert count(module) == 1, f"{name}: a plain call did not run the kernel"
        assert count(module, "0") == 0, f"{name}: the knob off still ran the kernel"
        one_document = copy.deepcopy(module)
        one_document.document_positions = torch.arange(37, device="cuda")[None]
        assert count(one_document) == 1, f"{name}: a row holding one document did not run the kernel"

        packed = copy.deepcopy(module)
        packed.document_positions = torch.cat([torch.arange(20), torch.arange(17)]).cuda()[None]
        assert count(packed) == 0, f"{name}: a packed row ran the kernel, whose taps cross the document start"
        on, off = vjp(packed, *inputs, "1", True), vjp(packed, *inputs, "0", True)
        assert all(torch.equal(a, b) for a, b in zip(on, off, strict=True)), f"{name}: a packed row left its path"

        mask = torch.ones(1, 37, dtype=torch.bool, device="cuda")
        assert count(module, conv_mask=mask) == 0, f"{name}: a padding mask ran the kernel"
        cache = mock.MagicMock()
        if no_conv_state:
            cache.get_conv_state.return_value = None
        cache.update_conv_state.side_effect = lambda states, *args, **kwargs: states
        assert count(module, cache=cache) == 0, f"{name}: a KV cache ran the kernel"
        cached, stock = vjp(module, *inputs, "1", False, cache=cache), vjp(module, *inputs, "0", False)
        # A frozen weight has no gradient on either side; every tensor present matches.
        assert all(
            (a is None and b is None) or (a is not None and b is not None and torch.equal(a, b))
            for a, b in zip(cached, stock, strict=True)
        ), f"{name}: a cached call left upstream's path"
        with mock.patch.object(function, "apply", wraps=function.apply) as apply:
            with knob("1"):
                copy.deepcopy(module).cpu()(*(t.cpu() for t in inputs))
        assert apply.call_count == 0, f"{name}: a CPU input ran the kernel"


def test_dynamic_negative_controls_fail_the_comparison():
    module = _dynamic_convolution("Inkling2", 1024, 8, 4, torch.bfloat16)
    x, dynamic_input = _dynamic_inputs(module, 2, 300, torch.bfloat16)
    reference = _dynamic_vjp(copy.deepcopy(module).double(), x.double(), dynamic_input.double(), None, True)
    run = functools.partial(_dynamic_vjp, module, x, dynamic_input, trained=True)
    bound = assert_matches_fp64(run, reference, FLOORS[torch.bfloat16], "control")
    function = kernels._DynamicShortConvolution
    original_forward, original_backward = function.forward, function.backward

    def dropped_dynamic_taps(ctx, x, dynamic, static_weight):
        return original_forward(ctx, x, torch.zeros_like(dynamic), static_weight)

    def lost_convolution_gradient(ctx, grad_y):
        _, ddynamic, dstatic = original_backward(ctx, grad_y)
        saved_x, _, static_weight = ctx.saved_tensors
        return (grad_y.float() / math.sqrt(2 * static_weight.shape[0] + 1)).to(saved_x.dtype), ddynamic, dstatic

    def lost_static_gradient(ctx, grad_y):
        dx, ddynamic, dstatic = original_backward(ctx, grad_y)
        return dx, ddynamic, torch.zeros_like(dstatic)

    controls = (
        ("forward", dropped_dynamic_taps),
        ("backward", lost_convolution_gradient),
        ("backward", backward_without_second_gradient(function)),
        ("backward", lost_static_gradient),
    )
    for attribute, broken in controls:
        with mock.patch.object(function, attribute, broken):
            score = worst_rel_err(run("1"), reference)
        assert score > CONTROL_MARGIN * bound, f"{attribute} {broken.__name__} scored {score:.2e} against {bound:.2e}"


def test_dynamic_no_compile_after_the_warm_up_for_any_length():
    # A bf16 model with fp32 parameters elsewhere: inputs, dynamic and static taps in both dtypes, the static taps
    # trained or frozen.
    convolutions = [
        _dynamic_convolution("Inkling2Loop", 1024, 8, 4, torch.bfloat16),
        _dynamic_convolution("Inkling2", 200, 4, 3, torch.bfloat16),
    ]
    model = torch.nn.ModuleList([*convolutions, torch.nn.Linear(4, 4)]).cuda()
    warm = warmed_kernel_count(_DYNAMIC_KERNEL_FUNCTIONS, model, knob)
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
    compiled = compiled_kernel_count(_DYNAMIC_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


def _projection(prefix: str, is_key: bool, dynamic: bool, heads: int, head_dim: int, dtype, weight_dtype):
    """A KeyValueProjection whose projections run in ``dtype`` and whose convolution taps are ``weight_dtype``."""
    modeling = inkling2_modeling if prefix == "Inkling2" else inkling2_loop_modeling
    config = SimpleNamespace(
        hidden_size=DYNAMIC_INPUT_SIZE, sconv_kernel_size=4, qk_l2_clip_threshold=THRESHOLD, rms_norm_eps=1e-6
    )
    module = getattr(modeling, f"{prefix}KeyValueProjection")(
        config, heads, head_dim, layer_idx=0, conv_idx=0 if is_key else 1, is_key=is_key, dynamic=dynamic
    )
    generator = torch.Generator().manual_seed(heads * head_dim + 2 * dynamic + is_key)
    sconv = module.sconv
    with torch.no_grad():
        # Unit-variance projections, so a token's magnitude sets its rows' norms.
        module.linear.weight.copy_(
            torch.randn(module.linear.weight.shape, generator=generator) / DYNAMIC_INPUT_SIZE**0.5
        )
        if dynamic:
            sconv.static_weight.copy_(0.5 * torch.randn(sconv.static_weight.shape, generator=generator))
            projection = torch.randn(sconv.weight_proj.weight.shape, generator=generator)
            sconv.weight_proj.weight.copy_(0.5 * projection / DYNAMIC_INPUT_SIZE**0.5)
        else:
            sconv.conv1d.weight.copy_(0.5 * torch.randn(sconv.conv1d.weight.shape, generator=generator))
    module = module.to(device="cuda", dtype=dtype)
    taps = _taps(module)
    taps.data = taps.data.to(weight_dtype)
    return module


def _taps(module) -> torch.nn.Parameter:
    sconv = module.sconv
    return sconv.static_weight if hasattr(sconv, "static_weight") else sconv.conv1d.weight


def _hidden(batch: int, length: int, dtype: torch.dtype) -> torch.Tensor:
    """Tokens of magnitudes 0.1, 1 and 10 in turn: against ``THRESHOLD`` the keys' rows run from far under the clip to
    far over it, and the values' norms see rows of every size."""
    generator = torch.Generator(device="cuda").manual_seed(batch * length + 11)
    magnitudes = torch.tensor([0.1, 1.0, 10.0], device="cuda").repeat(length)[:length]
    hidden = torch.randn(batch, length, DYNAMIC_INPUT_SIZE, generator=generator, device="cuda")
    return (hidden * magnitudes[:, None]).to(dtype)


def _convolution_reference(module, hidden):
    states = module.linear(hidden)
    if hasattr(module.sconv, "static_weight"):
        return _dynamic_reference(module.sconv, states, hidden)
    return _reference(module.sconv, states)


def _two_kernel_chain(module, hidden):
    """The convolution kernel, then the row-rescale kernel: the launches the normed kernel replaces."""
    states, sconv = module.linear(hidden), module.sconv
    if hasattr(sconv, "static_weight"):
        conv = kernels.dynamic_short_convolution(states, sconv.weight_proj(hidden), sconv.static_weight)
    else:
        conv = kernels.short_convolution(states, sconv.conv1d.weight)
    conv = conv.view(*conv.shape[:-1], -1, module.head_dim)
    norm = module.norm
    if hasattr(norm, "threshold"):
        return row_rescale.l2_clip(conv, norm.threshold).transpose(1, 2)
    return row_rescale.unweighted_rms_norm(conv, norm.eps).transpose(1, 2)


def _fp64_norm_factor(norm, rows: torch.Tensor) -> torch.Tensor:
    """The factor the projection's per-head ``norm`` scales each fp64 row by: the L2 clip's or the RMS norm's."""
    if hasattr(norm, "threshold"):
        return (norm.threshold / (torch.linalg.vector_norm(rows, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    return torch.rsqrt(rows.square().mean(-1, keepdim=True) + norm.eps)


def _projection_vjp(module, hidden, mode: str | None, trained: bool, row_mode: str | None = None, **call):
    """Output and the gradients of the input and, trained, the convolution taps; ``linear`` and ``weight_proj``
    frozen, as in an adapter run. ``mode`` sets both knobs unless ``row_mode`` sets the row-rescale one; ``"chain"``
    runs the two kernels in turn and None the fp64 formula, its norm too."""
    module = copy.deepcopy(module).requires_grad_(False)
    taps = _taps(module).requires_grad_(trained)
    hidden = hidden.detach().clone().requires_grad_()
    if mode is None:
        conv = _convolution_reference(module, hidden)
        rows = conv.view(*conv.shape[:-1], -1, module.head_dim)
        y = (rows * _fp64_norm_factor(module.norm, rows)).transpose(1, 2)
    elif mode == "chain":
        y = _two_kernel_chain(module, hidden)
    else:
        with knob(mode), row_knob(mode if row_mode is None else row_mode):
            y = module(hidden, **call)
    y.backward(seeded_cotangent(y.shape, y.dtype, device=y.device))
    return y.detach(), hidden.grad, taps.grad


def _projection_cases():
    for prefix in ("Inkling2", "Inkling2Loop"):
        for dynamic in (False, True):
            for is_key in (True, False):
                for heads, head_dim in PROJECTION_SHAPES:
                    yield prefix, dynamic, is_key, heads, head_dim


def test_projections_match_fp64_no_worse_than_upstream(dtype):
    for prefix, dynamic, is_key, heads, head_dim in _projection_cases():
        for weight_dtype in sorted({torch.float32, dtype}, key=str):
            module = _projection(prefix, is_key, dynamic, heads, head_dim, dtype, weight_dtype)
            for batch, length in ROWS:
                hidden = _hidden(batch, length, dtype)
                for trained in (False, True):
                    reference = _projection_vjp(copy.deepcopy(module).double(), hidden.double(), None, trained)
                    run = functools.partial(_projection_vjp, module, hidden, trained=trained)
                    label = (
                        f"{prefix} {'key' if is_key else 'value'} dynamic={dynamic} H={heads} D={head_dim} B={batch} "
                        f"L={length} {dtype}/{weight_dtype} trained={trained}"
                    )
                    assert_matches_fp64(run, reference, FLOORS[dtype], label)


def test_projections_match_fp64_per_element_at_large_rows():
    """fp32 tokens of magnitude 1, 10 and 100 through every projection, so the keys' rows run from under the clip to far
    over it: every output element stays within ``STOCK_ELEMENT_RATIO`` of upstream's own fp32 error against the fp64
    function, taken against the normed sum of its terms' magnitudes. The reference convolves the states and dynamic
    taps the module's own fp32 projections give, which both paths share."""
    hidden = 10.0 * _hidden(2, 300, torch.float32)
    for prefix, dynamic, is_key, heads, head_dim in _projection_cases():
        module = _projection(prefix, is_key, dynamic, heads, head_dim, torch.float32, torch.float32)
        with torch.no_grad():
            states = module.linear(hidden)
            taps = module.sconv.weight_proj(hidden) if dynamic else None
        rows = [
            _fp64_convolution(module.sconv, states, taps, absolute).view(2, 300, heads, head_dim)
            for absolute in (False, True)
        ]
        factor = _fp64_norm_factor(module.norm, rows[0])
        reference, scale = ((r * factor).transpose(1, 2) for r in rows)
        label = f"{prefix} {'key' if is_key else 'value'} dynamic={dynamic} H={heads} D={head_dim}"
        assert_kernel_no_worse_per_element(lambda: module(hidden), reference, both_knobs, label, scale)


def test_projections_match_the_two_kernel_chain():
    """The convolution is the same per-element arithmetic as the convolution kernel's, and the norm's that of the
    row-rescale kernel on the same tile shape; a row's statistic is an fp32 sum whose order Triton's reduction sets.
    Each tensor is held within the fp64 floor of the chain's and logged where it is bit-identical."""
    for prefix, dynamic, is_key, heads, head_dim in _projection_cases():
        for dtype in FLOORS:
            module = _projection(prefix, is_key, dynamic, heads, head_dim, dtype, torch.float32)
            hidden = _hidden(2, 300, dtype)
            fused, chain = _projection_vjp(module, hidden, "1", True), _projection_vjp(module, hidden, "chain", True)
            for name, a, b in zip(("output", "input gradient", "tap gradient"), fused, chain, strict=True):
                identical = torch.equal(a, b)
                error = 0.0 if identical else fro_rel_err(a, b)
                log(
                    f"  {prefix} {'key' if is_key else 'value'} dynamic={dynamic} D={head_dim} {dtype} {name}: "
                    f"{'bit-identical' if identical else f'{error:.2e} from'} the two-kernel chain"
                )
                assert error <= FLOORS[dtype], f"{name} {error:.2e} from the chain"


def _kernel_counts(dynamic: bool, projection, hidden, mode="1", row_mode=None, **call) -> tuple[int, int, int]:
    """Calls of the normed kernel, the convolution kernel alone and the row-rescale kernel alone in one step."""
    normed = kernels._NormedDynamicShortConvolution if dynamic else kernels._NormedShortConvolution
    plain = kernels._DynamicShortConvolution if dynamic else kernels._ShortConvolution
    with contextlib.ExitStack() as stack:
        functions = (normed, plain, row_rescale._RowRescale)
        applies = [stack.enter_context(mock.patch.object(f, "apply", wraps=f.apply)) for f in functions]
        if hidden.is_cuda:
            _projection_vjp(projection, hidden, mode, False, row_mode, **call)
        else:
            with both_knobs(mode):
                projection(hidden)
    return tuple(apply.call_count for apply in applies)


def test_the_projection_runs_one_normed_kernel_and_other_calls_keep_the_old_path():
    for dynamic in (False, True):
        module = _projection("Inkling2Loop", True, dynamic, 8, 128, torch.bfloat16, torch.float32)
        hidden = _hidden(1, 37, torch.bfloat16)
        counts = functools.partial(_kernel_counts, dynamic)
        assert counts(module, hidden) == (1, 0, 0), "a plain call did not run the normed kernel alone"
        assert counts(module, hidden, "0") == (0, 0, 0), "both knobs off still ran a kernel"
        assert counts(module, hidden, "1", "0") == (0, 1, 0), "the row knob off did not run the convolution kernel"
        assert counts(module, hidden, "0", "1") == (0, 0, 1), "the convolution knob off did not run the norm kernel"
        one_document = copy.deepcopy(module)
        one_document.sconv.document_positions = torch.arange(37, device="cuda")[None]
        assert counts(one_document, hidden) == (1, 0, 0), "a row holding one document did not run the normed kernel"
        packed = copy.deepcopy(module)
        packed.sconv.document_positions = torch.cat([torch.arange(20), torch.arange(17)]).cuda()[None]
        assert counts(packed, hidden) == (0, 0, 1), "a packed row left the document-start convolution"
        mask = torch.ones(1, 37, dtype=torch.bool, device="cuda")
        assert counts(module, hidden, conv_mask=mask)[0] == 0, "a padding mask ran the normed kernel"
        cache = mock.MagicMock()
        cache.get_conv_state.return_value = None
        cache.update_conv_state.side_effect = lambda states, *args, **kwargs: states
        assert counts(module, hidden, cache=cache)[0] == 0, "a KV cache ran the normed kernel"
        assert counts(copy.deepcopy(module).cpu(), hidden.cpu()) == (0, 0, 0), "a CPU input ran a kernel"


def _projection_negative_controls(dynamic: bool) -> None:
    module = _projection("Inkling2", True, dynamic, 8, 128, torch.bfloat16, torch.float32)
    hidden = _hidden(2, 300, torch.bfloat16)
    reference = _projection_vjp(copy.deepcopy(module).double(), hidden.double(), None, True)
    run = functools.partial(_projection_vjp, module, hidden, trained=True)
    bound = assert_matches_fp64(run, reference, FLOORS[torch.bfloat16], f"dynamic={dynamic} control")
    function = kernels._NormedDynamicShortConvolution if dynamic else kernels._NormedShortConvolution
    plain = kernels._DynamicShortConvolution if dynamic else kernels._ShortConvolution
    original_forward, original_backward = function.forward, function.backward
    tap_index = 2 if dynamic else 1

    def other_norm(ctx, *args):
        # The value's RMS norm on a key, the threshold taken as epsilon.
        *inputs, clip = args
        return original_forward(ctx, *inputs, not clip)

    def lost_norm_gradient(ctx, grad_out):
        """The convolution's backward fed the output gradient, as if the norm passed it through."""
        inputs = ctx.saved_tensors[:-2]
        plain_ctx = SimpleNamespace(saved_tensors=inputs, needs_input_grad=ctx.needs_input_grad[: len(inputs)])
        gradients = plain.backward(plain_ctx, grad_out.reshape(inputs[0].shape))
        return (*gradients, *(None,) * (len(ctx.needs_input_grad) - len(gradients)))

    def lost_tap_gradient(ctx, grad_out):
        gradients = list(original_backward(ctx, grad_out))
        gradients[tap_index] = torch.zeros_like(gradients[tap_index])
        return tuple(gradients)

    def dropped_dynamic_taps(ctx, x, dynamic_taps, static_weight, eps_or_threshold, clip):
        return original_forward(ctx, x, torch.zeros_like(dynamic_taps), static_weight, eps_or_threshold, clip)

    controls = [("forward", other_norm), ("backward", lost_norm_gradient), ("backward", lost_tap_gradient)]
    if dynamic:
        controls += [("forward", dropped_dynamic_taps), ("backward", backward_without_second_gradient(function))]
    for attribute, broken in controls:
        with mock.patch.object(function, attribute, broken):
            score = worst_rel_err(run("1"), reference)
        assert score > CONTROL_MARGIN * bound, (
            f"dynamic={dynamic} {attribute} {broken.__name__} scored {score:.2e} against {bound:.2e}"
        )


def test_projection_negative_controls_fail_the_comparison():
    for dynamic in (False, True):
        _projection_negative_controls(dynamic)


def test_runs_repeat_bitwise():
    """Every kernel variant, static, dynamic and both normed ones, runs bit for bit alike twice."""
    static = _convolution("Inkling2Loop", 200, 3, torch.bfloat16)
    x = _input(2, 300, 200, torch.bfloat16)
    dynamic = _dynamic_convolution("Inkling2Loop", 200, 4, 3, torch.bfloat16)
    dynamic_inputs = _dynamic_inputs(dynamic, 2, 300, torch.bfloat16)
    hidden = _hidden(2, 300, torch.bfloat16)
    runs = {
        "static": functools.partial(_vjp, static, x, "1", True),
        "dynamic": functools.partial(_dynamic_vjp, dynamic, *dynamic_inputs, "1", True),
    }
    for is_dynamic in (False, True):
        projection = _projection("Inkling2Loop", False, is_dynamic, 4, 50, torch.bfloat16, torch.bfloat16)
        runs[f"projection dynamic={is_dynamic}"] = functools.partial(_projection_vjp, projection, hidden, "1", True)
    for label, run in runs.items():
        assert_runs_repeat_bitwise(run(), run(), label)


def _normed_calls(projection, dtype: torch.dtype, weight_dtype: torch.dtype, batch: int, length: int, trained: bool):
    """The normed kernels forward and backward on ``projection``'s shapes, both norms, the output gradient in the
    transposed layout the attention hands back and contiguous."""
    sconv = projection.sconv
    taps = _taps(projection).detach().to(weight_dtype).requires_grad_(trained)
    x = torch.randn(batch, length, projection.linear.out_features, device="cuda").to(dtype).requires_grad_()
    inputs = (x, taps) if trained else (x,)
    outs = []
    for clip in (False, True):
        if hasattr(sconv, "static_weight"):
            dynamic = torch.randn(batch, length, sconv.num_heads * taps.shape[0], device="cuda").to(weight_dtype)
            outs.append(kernels.normed_dynamic_short_convolution(x, dynamic, taps, THRESHOLD, clip))
        else:
            outs.append(kernels.normed_short_convolution(x, taps, projection.head_dim, THRESHOLD, clip))
    loss = outs[0].transpose(1, 2).float().sum() + outs[1].float().sum()
    torch.autograd.grad(loss, inputs)


def test_projections_compile_nothing_after_the_warm_up_for_any_length():
    # A bf16 model with fp32 parameters elsewhere, so inputs and taps run in both dtypes.
    projections = [
        _projection(prefix, is_key, dynamic, heads, head_dim, torch.bfloat16, torch.bfloat16)
        for prefix, dynamic, is_key, heads, head_dim in _projection_cases()
        if prefix == "Inkling2Loop" and is_key
    ]
    model = torch.nn.ModuleList([*projections, torch.nn.Linear(4, 4)]).cuda()
    warm = warmed_kernel_count(_NORMED_KERNEL_FUNCTIONS, model, both_knobs)
    for projection in projections:
        for dtype in (torch.bfloat16, torch.float32):
            for weight_dtype in (torch.bfloat16, torch.float32):
                for batch, length in ROWS:
                    for trained in (False, True):
                        _normed_calls(projection, dtype, weight_dtype, batch, length, trained)
    compiled = compiled_kernel_count(_NORMED_KERNEL_FUNCTIONS)
    assert compiled == warm, f"{compiled - warm} binaries compiled after the warm-up"


def test_a_removed_warm_up_is_caught_by_the_count():
    """Negative control, per kernel variant: with no warm-up the first call compiles, so each count above would
    fail."""
    static = _convolution("Inkling2", 256, 3, torch.bfloat16)
    x = _input(1, 37, 256, torch.bfloat16)
    assert_first_call_compiles(_KERNEL_FUNCTIONS, lambda: _vjp(static, x, "1", False))
    dynamic = _dynamic_convolution("Inkling2", 200, 4, 3, torch.bfloat16)
    dynamic_inputs = _dynamic_inputs(dynamic, 1, 37, torch.bfloat16)
    assert_first_call_compiles(_DYNAMIC_KERNEL_FUNCTIONS, lambda: _dynamic_vjp(dynamic, *dynamic_inputs, "1", False))
    projection = _projection("Inkling2", True, False, 8, 128, torch.bfloat16, torch.bfloat16)
    hidden = _hidden(1, 37, torch.bfloat16)
    assert_first_call_compiles(_NORMED_KERNEL_FUNCTIONS, lambda: _projection_vjp(projection, hidden, "1", False))


@gpu_test_main(exact_world_size=1, prefix="short_convolution_kernel", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks: dict[str, bool] = {}
    for dtype in FLOORS:
        record_check(checks, f"matches_fp64[{dtype}]", lambda: test_matches_fp64_no_worse_than_upstream(dtype))
    record_check(checks, "per_element_large_rows", test_convolutions_match_fp64_per_element_at_large_rows)
    record_check(checks, "dispatch", test_the_kernels_run_and_other_calls_keep_the_old_path)
    record_check(checks, "negative_controls", test_negative_controls_fail_the_comparison)
    record_check(checks, "no_compile_after_warm_up", test_no_compile_after_the_warm_up_for_any_length)
    for dtype in FLOORS:
        record_check(
            checks, f"dynamic_matches_fp64[{dtype}]", lambda: test_dynamic_matches_fp64_no_worse_than_upstream(dtype)
        )
    record_check(checks, "dynamic_negative_controls", test_dynamic_negative_controls_fail_the_comparison)
    record_check(checks, "dynamic_no_compile_after_warm_up", test_dynamic_no_compile_after_the_warm_up_for_any_length)
    for dtype in FLOORS:
        record_check(
            checks,
            f"projection_matches_fp64[{dtype}]",
            lambda: test_projections_match_fp64_no_worse_than_upstream(dtype),
        )
    record_check(checks, "projection_per_element_large_rows", test_projections_match_fp64_per_element_at_large_rows)
    record_check(checks, "projection_matches_two_kernel_chain", test_projections_match_the_two_kernel_chain)
    record_check(
        checks, "projection_dispatch", test_the_projection_runs_one_normed_kernel_and_other_calls_keep_the_old_path
    )
    record_check(checks, "projection_negative_controls", test_projection_negative_controls_fail_the_comparison)
    record_check(
        checks,
        "projection_no_compile_after_warm_up",
        test_projections_compile_nothing_after_the_warm_up_for_any_length,
    )
    record_check(checks, "repeatable", test_runs_repeat_bitwise)
    record_check(checks, "no_warm_up_compiles_in_a_step", test_a_removed_warm_up_is_caught_by_the_count)
    return {"checks": checks}


if __name__ == "__main__":
    run()
