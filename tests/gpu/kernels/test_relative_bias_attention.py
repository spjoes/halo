#!/usr/bin/env python
"""The relative-bias attention kernels: Inkling 2's whole attention call on them against the same call on FlexAttention
and against the dense fp64 attention, in the output and the query, key, value, relative-logit and sink gradients (bf16
and fp16; a window or none; one document, or packed documents with right and left padding; grouped K/V heads; row
lengths off the tile); the normalizer and the queries that reach no key; rows independent and runs repeatable bit for
bit; dispatch; malformed inputs refused; launch hooks honoured; launches under the tensors' device, and on two GPUs a
call off the current one; bounds off the row held inside it; the logits handed as their factors bit for bit, their
plane not held; no compile after the warm-up; negative controls."""

from unittest import mock

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from triton import knobs

from halo.kernels import attention_epilogue
from halo.kernels import relative_bias_attention as relative_bias
from halo.kernels.relative_bias_attention import (
    KERNELS,
    TILE,
    _RelativeBiasAttention,
    build_attention_bounds,
    build_relative_logits,
    relative_bias_attention,
)
from halo.models.attention import inkling2_relative_flex as flex
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_TEXT
from tests.common.rank_log import log
from tests.inkling2.kernel_parity import (
    CONTROL_MARGIN,
    FLOORS,
    assert_first_call_compiles,
    assert_kernel_dispatch,
    assert_matches_fp64,
    assert_runs_repeat_bitwise,
    backward_without_second_gradient,
    compiled_kernel_count,
    inkling2_knob,
    seeded_cotangent,
    warmed_kernel_count,
    worst_rel_err,
)
from tests.inkling2.relative_bias_attention import (
    dense_relative_attention,
    first_keys,
    normalizer_findings,
    packed_layout,
)

DEV = "cuda"
DTYPES = (torch.bfloat16, torch.float16)
# What a 16-bit output loses against fp64, in Frobenius norm relative to the reference.
FP64_FLOORS = {torch.bfloat16: FLOORS[torch.bfloat16], torch.float16: 1e-3}
# (heads, kv_heads, head_dim, rel_extent): three and four query heads a K/V head, the second with an extent off the
# tile; the first is Inkling-2-Mini's attention.
MINI = (24, 8, 128, 1024)
SMALL = (8, 2, 64, 96)
# (signature, batch, length, window, packed). Lengths under one tile, one past two tiles, a ragged several, and one
# past 32 tiles; windows inside and at the extent; packed rows carry documents and right and left padding.
CASES = (
    (SMALL, 3, TILE - 27, None, False),
    (SMALL, 3, TILE - 27, 40, True),
    (SMALL, 3, 2 * TILE + 1, None, True),
    (SMALL, 3, 2 * TILE + 1, 96, False),
    (SMALL, 3, 1000, None, False),
    (SMALL, 3, 1000, 96, True),
    (SMALL, 3, 1000, 40, True),
    (MINI, 2, 1024, 1024, False),
    # A full layer on one unpacked row longer than the extent: the loops with no bias and no mask, at head_dim 128.
    (MINI, 1, 33 * TILE, None, False),
    (MINI, 2, 32 * TILE + 1, None, True),
)
NAMES = ("out", "d_query", "d_key", "d_value", "d_bias", "d_sinks")
knob = inkling2_knob((flex.RELATIVE_KERNEL_KNOB,))


def _inputs(signature, batch: int, length: int, dtype: torch.dtype, seed: int) -> dict[str, torch.Tensor]:
    """A call's tensors as the attention receives them: ``[B, H, L, D]`` query, ``[B, KV, L, D]`` key and value,
    ``[B, H, L, E]`` relative logits and ``[B, H, L, 1]`` sinks."""
    heads, kv_heads, head_dim, extent = signature
    generator = torch.Generator(device=DEV).manual_seed(seed)

    def draw(*shape):
        return torch.randn(shape, generator=generator, device=DEV).to(dtype)

    return {
        "query": draw(batch, heads, length, head_dim),
        "key": draw(batch, kv_heads, length, head_dim),
        "value": draw(batch, kv_heads, length, head_dim),
        "position_bias": draw(batch, heads, length, extent),
        "sinks": draw(batch, heads, length, 1),
    }


def _layout(batch: int, length: int, packed: bool):
    """``(padding_mask, position_ids)``: packed documents with padding, or one unpadded document per row."""
    if packed:
        return packed_layout(batch, length, DEV)
    return None, torch.arange(length, device=DEV).expand(batch, -1)


def _call(base: dict[str, torch.Tensor], mask, position_ids, window, cotangent: torch.Tensor | None) -> tuple:
    """Inkling 2's attention call on fresh leaves: its ``[B, L, H, D]`` output, then with ``cotangent`` each input's
    gradient, in the order of :data:`NAMES`."""
    leaves = {name: tensor.detach().clone().requires_grad_(cotangent is not None) for name, tensor in base.items()}
    with torch.set_grad_enabled(cotangent is not None):
        out, _ = flex.inkling2_relative_flex_attention(
            None,
            leaves["query"],
            leaves["key"],
            leaves["value"],
            mask,
            leaves["query"].shape[-1] ** -0.5,
            sliding_window=window,
            position_bias=leaves["position_bias"],
            sinks=leaves["sinks"],
            position_ids=position_ids,
        )
    if cotangent is None:
        return (out.detach(),)
    return (out.detach(), *torch.autograd.grad(out, list(leaves.values()), cotangent))


def _fp64_call(base: dict[str, torch.Tensor], mask, position_ids, window, cotangent: torch.Tensor) -> tuple:
    """The same call from the dense fp64 attention, the sink leaving the keys ``sigmoid(lse - sink)`` of the mass."""
    leaves = {name: tensor.detach().double().requires_grad_() for name, tensor in base.items()}
    query = leaves["query"]
    out, lse = dense_relative_attention(
        query,
        leaves["key"],
        leaves["value"],
        leaves["position_bias"],
        first_keys(position_ids, window),
        mask,
        query.shape[-1] ** -0.5,
    )
    out = (out * torch.sigmoid(lse.unsqueeze(-1) - leaves["sinks"])).transpose(1, 2)
    return (out.detach(), *torch.autograd.grad(out, list(leaves.values()), cotangent.double()))


def _case(case, dtype: torch.dtype, seed: int = 0):
    signature, batch, length, window, packed = case
    base = _inputs(signature, batch, length, dtype, seed=seed + length)
    mask, position_ids = _layout(batch, length, packed)
    cotangent = seeded_cotangent((batch, length, signature[0], signature[2]), dtype, seed=length, device=DEV)
    return base, (mask, position_ids, window), cotangent


def _label(case, dtype: torch.dtype) -> str:
    signature, batch, length, window, packed = case
    return f"{dtype} {signature} B={batch} L={length} window={window} {'packed, padded' if packed else 'one document'}"


def _runner(base, layout, cotangent):
    """``run(mode)``: the call with the kernels' knob at ``mode``, "1" the kernels and "0" FlexAttention."""

    def run(mode: str) -> tuple:
        with knob(mode):
            return _call(base, *layout, cotangent)

    return run


def test_the_call_matches_fp64(dtype: torch.dtype) -> None:
    """Output and gradients within the dtype's floor of fp64, or 1.5 times FlexAttention's own error at that dtype."""
    for case in CASES:
        base, layout, cotangent = _case(case, dtype)
        reference = _fp64_call(base, *layout, cotangent)
        run = _runner(base, layout, cotangent)
        bound = assert_matches_fp64(run, reference, FP64_FLOORS[dtype], _label(case, dtype))
        errors = ", ".join(
            f"{n} {worst_rel_err((g,), (r,)):.1e}" for n, g, r in zip(NAMES, run("1"), reference, strict=True)
        )
        log(f"  {_label(case, dtype)}: {errors} (bound {bound:.1e})")


def test_the_normalizer_and_the_queries_with_no_key(dtype: torch.dtype) -> None:
    """The kernels alone, with a cotangent on the output and on the normalizer: both and every gradient at the dtype's
    floor of fp64; a left-padded row's queries before its first real key read zeros and an lse of -inf, exactly."""
    signature, batch, length, window = SMALL, 3, 1000, 96
    base = _inputs(signature, batch, length, dtype, seed=7)
    mask, position_ids = packed_layout(batch, length, DEV)
    first = first_keys(position_ids, window)
    scale = signature[2] ** -0.5
    cot_out = seeded_cotangent((batch, signature[0], length, signature[2]), dtype, seed=3, device=DEV)
    cot_lse = seeded_cotangent((batch, signature[0], length), torch.float32, seed=4, device=DEV)

    def outputs_and_grads(function, leaves, bounds):
        out, lse = function(*leaves, *bounds)
        finite = lse.masked_fill(lse.isneginf(), 0.0)
        loss = (out.double() * cot_out.double()).sum() + (finite.double() * cot_lse.double()).sum()
        return out.detach(), lse.detach(), finite.detach(), *torch.autograd.grad(loss, leaves)

    names = ("query", "key", "value", "position_bias")
    leaves = [base[name].clone().requires_grad_() for name in names]
    out, lse, finite, *grads = outputs_and_grads(
        lambda *args: relative_bias_attention(*args, scale), leaves, (build_attention_bounds(first, mask),)
    )
    doubles = [base[name].double().requires_grad_() for name in names]
    ref_out, ref_lse, ref_finite, *ref_grads = outputs_and_grads(
        lambda *args: dense_relative_attention(*args, scale), doubles, (first, mask)
    )
    unreached = ref_lse.isneginf()
    assert unreached.any(), "the fixture holds no query without a key"
    findings = normalizer_findings(lse, ref_lse, str(dtype))
    assert not findings, "; ".join(findings)
    # Negative control: the same normalizer with +inf on the queries with no key is refused.
    assert normalizer_findings(lse.masked_fill(unreached, float("inf")), ref_lse, "flipped"), "+inf passed for -inf"
    assert not out[unreached].any(), "a query with no key read a nonzero output"
    error = worst_rel_err((out, finite, *grads), (ref_out, ref_finite, *ref_grads))
    log(f"  {dtype} kernels alone, cotangent on out and lse: worst error {error:.1e} against fp64")
    assert error <= FP64_FLOORS[dtype], f"{dtype}: {error:.2e} > {FP64_FLOORS[dtype]:.2e}"


def test_rows_are_independent_and_runs_repeat_bitwise() -> None:
    """A batch equals its rows run one at a time, and a second run equals the first, bit for bit: no tile of one row
    reads another's bounds or logits, and no gradient is accumulated by an atomic."""
    for case in ((SMALL, 3, 1000, 40, True), (MINI, 2, 1024, 1024, False)):
        base, (mask, position_ids, window), cotangent = _case(case, torch.bfloat16)
        with knob("1"):
            batched = _call(base, mask, position_ids, window, cotangent)
            again = _call(base, mask, position_ids, window, cotangent)
            rows = [
                _call(
                    {name: tensor[row : row + 1] for name, tensor in base.items()},
                    None if mask is None else mask[row : row + 1],
                    position_ids[row : row + 1],
                    window,
                    cotangent[row : row + 1],
                )
                for row in range(case[1])
            ]
        assert_runs_repeat_bitwise(batched, again, f"{_label(case, torch.bfloat16)}: a second run differs")
        per_row = tuple(torch.cat(parts) for parts in zip(*rows, strict=True))
        assert_runs_repeat_bitwise(
            batched, per_row, f"{_label(case, torch.bfloat16)}: the batch differs from its rows"
        )


def test_dispatch() -> None:
    """The kernels serve every 16-bit CUDA call, packed and padded and off the tile included, never an fp32 one, and
    none with the knob off."""
    for case in ((SMALL, 3, 2 * TILE + 1, None, True), (SMALL, 3, 1000, 96, False)):
        base, layout, cotangent = _case(case, torch.bfloat16)
        fp32, _, fp32_cotangent = _case(case, torch.float32)
        assert_kernel_dispatch(
            _RelativeBiasAttention,
            _runner(base, layout, cotangent),
            knob,
            {"an fp32 call": lambda fp32=fp32, layout=layout, cot=fp32_cotangent: _call(fp32, *layout, cot)},
        )


def _raises(call, match: str) -> None:
    try:
        call()
    except ValueError as error:
        assert match in str(error), f"refused for another reason: {error}"
        return
    raise AssertionError(f"no ValueError naming {match!r}")


def test_malformed_inputs_are_refused() -> None:
    """A tensor shorter than the rows the kernels index, of another rank, storage or dtype, raises before any launch: a
    mask of one row for three, a value one token short, relative logits in fp32 or of three dimensions, bounds of
    another batch, expanded or transposed bounds, and a tensor scale."""
    case = (SMALL, 3, 2 * TILE + 1, 96, True)
    base, (mask, position_ids, window), _ = _case(case, torch.bfloat16)
    with knob("1"), mock.patch.object(_RelativeBiasAttention, "apply", wraps=_RelativeBiasAttention.apply) as apply:
        _raises(lambda: _call(base, mask[:1], position_ids, window, None), "one padding flag per key of each row")
        _raises(lambda: _call(base, mask[:, :-1], position_ids, window, None), "one padding flag per key of each row")
        short = dict(base, value=base["value"][:, :, :-1])
        _raises(lambda: _call(short, mask, position_ids, window, None), "indexes key and value alike")
        mixed = dict(base, position_bias=base["position_bias"].float())
        _raises(lambda: _call(mixed, mask, position_ids, window, None), "at the query's dtype")
        bounds = build_attention_bounds(first_keys(position_ids, window), mask)
        tensors = [base[name] for name in ("query", "key", "value", "position_bias")]
        for field in bounds._fields:
            wrong = bounds._replace(**{field: getattr(bounds, field)[:1]})
            _raises(lambda wrong=wrong: relative_bias_attention(*tensors, wrong, 0.125), "bounds")
        long_valid = bounds._replace(valid=bounds.valid.long())
        _raises(lambda: relative_bias_attention(*tensors, long_valid, 0.125), "int32 bounds")
        flat = [*tensors[:3], tensors[3][..., 0]]
        _raises(lambda: relative_bias_attention(*flat, bounds, 0.125), "all four dimensions")
        for field in ("first", "last", "valid"):
            expanded = bounds._replace(**{field: getattr(bounds, field)[:1].expand(case[1], -1)})
            _raises(lambda expanded=expanded: relative_bias_attention(*tensors, expanded, 0.125), "contiguous storage")
        square = [t[:, :, :3] for t in tensors]
        small = build_attention_bounds(first_keys(position_ids[:, :3], window), None)
        assert small.first.shape == (3, 3), "premise: a square bounds tensor, so a transpose keeps its shape"
        transposed = small._replace(first=small.first.t())
        _raises(lambda: relative_bias_attention(*square, transposed, 0.125), "contiguous storage")
        scale = torch.tensor(0.125, device=DEV)
        _raises(lambda: relative_bias_attention(*tensors, bounds, scale), "takes a Python float")
        assert apply.call_count == 0, "a malformed call reached the kernels"


def test_the_launches_run_under_the_tensors_device() -> None:
    """Forward and backward each launch under a guard on the query's device, as the sink epilogue's two do."""
    case = (SMALL, 3, 2 * TILE + 1, None, False)
    base, layout, cotangent = _case(case, torch.bfloat16)
    device = base["query"].device
    with (
        mock.patch.object(relative_bias, "launching_on", wraps=relative_bias.launching_on) as attention_guard,
        mock.patch.object(attention_epilogue, "launching_on", wraps=attention_epilogue.launching_on) as sink_guard,
    ):
        _runner(base, layout, cotangent)("1")
    for name, guard in (("attention", attention_guard), ("sink epilogue", sink_guard)):
        devices = [call.args[0] for call in guard.call_args_list]
        assert devices == [device, device], f"the {name} guarded {devices}"


def test_a_call_off_the_current_device_matches() -> None:
    """Every tensor on the second GPU while the first is current: the whole call, sink epilogue included, gives what
    it gives with its own device current, bit for bit, and leaves the current device as it was."""
    case = (SMALL, 3, 2 * TILE + 1, 96, True)
    base, (mask, position_ids, window), cotangent = _case(case, torch.bfloat16)
    other = torch.device("cuda", 1)
    moved = {name: tensor.to(other) for name, tensor in base.items()}
    with knob("1"):
        with torch.cuda.device(other):
            at_home = _call(moved, mask.to(other), position_ids.to(other), window, cotangent.to(other))
        current = torch.cuda.current_device()
        away = _call(moved, mask.to(other), position_ids.to(other), window, cotangent.to(other))
    assert torch.cuda.current_device() == current, "the call left another device current"
    assert all(tensor.device == other for tensor in away), "an output left the tensors' device"
    assert_runs_repeat_bitwise(at_home, away, "a call off the current device differs from the call on it")


def test_bounds_off_the_row_stay_inside_it() -> None:
    """First keys below zero and last queries past the end, which only a caller building bounds by hand can pass,
    address what the row's own bounds address: the tile loops are held inside the row. One unwindowed document, where
    such bounds select the same keys, gives the same output, normalizer and gradients bit for bit."""
    signature, batch, length = SMALL, 2, 2 * TILE + 1
    base = _inputs(signature, batch, length, torch.bfloat16, seed=11)
    position_ids = torch.arange(length, device=DEV).expand(batch, -1)
    bounds = build_attention_bounds(first_keys(position_ids, None), None)
    wild = bounds._replace(first=torch.full_like(bounds.first, -7), last=torch.full_like(bounds.last, 10**6))
    names = ("query", "key", "value", "position_bias")
    results = []
    for these in (bounds, wild):
        leaves = [base[name].clone().requires_grad_() for name in names]
        out, lse = relative_bias_attention(*leaves, these, signature[2] ** -0.5)
        results.append((out.detach(), lse.detach(), *torch.autograd.grad(out.float().sum() + lse.sum(), leaves)))
    assert_runs_repeat_bitwise(*results, "bounds off the row moved the results")


def test_factored_logits_match_their_product() -> None:
    """At Inkling-2-Mini's signature, the call handed the relative logits' factors gives the output and every gradient
    the call handed their product gives, bit for bit, with ``proj`` frozen, trained, and fp32 under bf16 autocast; and
    its graph holds the factor in place of the ``[batch, heads, seq, rel_extent]`` plane."""
    heads, _, head_dim, extent = MINI
    batch, length, d_rel = 1, 1000, 16
    base = _inputs(MINI, batch, length, torch.bfloat16, seed=5)
    del base["position_bias"]
    generator = torch.Generator(device=DEV).manual_seed(6)
    states = torch.randn(batch, length, heads, d_rel, generator=generator, device=DEV).to(torch.bfloat16)
    proj = torch.randn(d_rel, extent, generator=generator, device=DEV)
    mask, position_ids = _layout(batch, length, packed=False)
    cotangent = seeded_cotangent((batch, length, heads, head_dim), torch.bfloat16, seed=7, device=DEV)

    def run(factored: bool, proj_dtype: torch.dtype, trains_proj: bool, autocast: bool) -> tuple[int, tuple]:
        start = torch.cuda.memory_allocated()
        leaves = {name: tensor.detach().clone().requires_grad_() for name, tensor in base.items()}
        factor = states.detach().clone().requires_grad_()
        weight = proj.to(proj_dtype).detach().clone().requires_grad_(trains_proj)
        with torch.autocast(DEV, torch.bfloat16, enabled=autocast):
            transposed = factor.transpose(1, 2)
            bias = build_relative_logits(transposed, weight) if factored else transposed @ weight
            out, _ = flex.inkling2_relative_flex_attention(
                None, leaves["query"], leaves["key"], leaves["value"], mask, head_dim**-0.5,
                position_bias=bias, sinks=leaves["sinks"], position_ids=position_ids,
            )  # fmt: skip
        del bias, transposed
        held = torch.cuda.memory_allocated() - start
        trained = [*leaves.values(), factor, *([weight] if trains_proj else [])]
        return held, (out.detach(), *torch.autograd.grad(out, trained, cotangent))

    plane_bytes = batch * heads * length * extent * 2
    states_bytes = batch * length * heads * d_rel * 2
    with knob("1"):
        for proj_dtype, trains_proj, autocast in (
            (torch.bfloat16, False, False),
            (torch.bfloat16, True, False),
            (torch.float32, True, True),
        ):
            label = (
                f"proj {proj_dtype} {'trained' if trains_proj else 'frozen'}{' under autocast' if autocast else ''}"
            )
            # One unmeasured call of each path first: a first call's one-time allocations, whose size depends on the
            # GPU, would count against whichever measured call made them, though neither graph holds them.
            run(False, proj_dtype, trains_proj, autocast)
            run(True, proj_dtype, trains_proj, autocast)
            product_held, product = run(False, proj_dtype, trains_proj, autocast)
            factored_held, factored = run(True, proj_dtype, trains_proj, autocast)
            assert_runs_repeat_bitwise(product, factored, f"{label}: the factored logits moved the results")
            freed = product_held - factored_held
            log(f"  {label}: the graph holds {freed} fewer bytes; the plane is {plane_bytes}")
            assert freed >= plane_bytes - states_bytes, f"{label}: {freed} bytes freed, plane {plane_bytes}"


def test_a_launch_hook_is_honoured_after_the_warm_up() -> None:
    """A launch hook set after the kernels are warm sees every launch of a call, forward and both backward: the
    cached launch stands aside for it."""
    case = (SMALL, 3, 2 * TILE + 1, None, False)
    base, layout, cotangent = _case(case, torch.bfloat16)
    run = _runner(base, layout, cotangent)
    run("1")
    seen = []
    knobs.runtime.launch_enter_hook.add(seen.append)
    try:
        hooked = run("1")
    finally:
        knobs.runtime.launch_enter_hook.remove(seen.append)
    names = [str(metadata.get()["name"]) for metadata in seen]
    for kernel in KERNELS:
        assert any(kernel.__name__ in name for name in names), f"the hook never saw {kernel.__name__}: {names}"
    assert_runs_repeat_bitwise(run("1"), hooked, "a hooked launch moved the results")


def test_negative_controls_miss_the_bound() -> None:
    """A backward that drops the key gradient, bounds that forget the documents, and bounds that forget the padding
    each miss the fp64 bound many times over."""
    case = (SMALL, 3, 1000, 96, True)
    base, layout, cotangent = _case(case, torch.bfloat16)
    reference = _fp64_call(base, *layout, cotangent)
    run = _runner(base, layout, cotangent)
    bound = assert_matches_fp64(run, reference, FP64_FLOORS[torch.bfloat16], "control fixture")
    with mock.patch.object(
        _RelativeBiasAttention, "backward", staticmethod(backward_without_second_gradient(_RelativeBiasAttention))
    ):
        dropped = worst_rel_err(run("1"), reference)
    assert dropped > CONTROL_MARGIN * bound, f"a zeroed key gradient stayed near the bound: {dropped:.2e}"
    first = flex._first_keys

    def one_document(position_ids, window, batch, length):
        return first(torch.arange(length, device=position_ids.device).unsqueeze(0), window, batch, length)

    with mock.patch.object(flex, "_first_keys", one_document), mock.patch.object(flex, "_BOUNDS_ATTR", "_control_a"):
        merged = worst_rel_err(run("1"), reference)
    assert merged > CONTROL_MARGIN * bound, f"documents read as one stayed near the bound: {merged:.2e}"
    build = flex.build_attention_bounds
    with (
        mock.patch.object(flex, "build_attention_bounds", lambda first, padding_mask: build(first, None)),
        mock.patch.object(flex, "_BOUNDS_ATTR", "_control_b"),
    ):
        unpadded = worst_rel_err(run("1"), reference)
    assert unpadded > CONTROL_MARGIN * bound, f"padding read as real keys stayed near the bound: {unpadded:.2e}"


def _attention_model(dtype: torch.dtype) -> torch.nn.ModuleList:
    """A sliding and a full attention layer of Inkling-2-Small and of the tiny config, on the meta device: the warm-up
    reads their signatures and their dtype only."""
    layers = []
    for config in (Inkling2TextConfig(), Inkling2TextConfig(**TINY_INKLING2_TEXT)):
        config._attn_implementation = flex.INKLING2_RELATIVE_FLEX
        sliding = config.layer_types.index("hybrid_sliding")
        full = next(i for i, kind in enumerate(config.layer_types) if kind != "hybrid_sliding")
        with torch.device("meta"):
            layers += [
                inkling2_modeling.Inkling2SlidingAttention(config, sliding),
                inkling2_modeling.Inkling2FullAttention(config, full),
            ]
    return torch.nn.ModuleList(layers).to(dtype)


def _run_every_shape(model: torch.nn.Module, dtype: torch.dtype) -> None:
    """Each attention signature of ``model`` at lengths on and off the tile, one row and several, packed and not, with
    a window and without, training and forward-only."""
    for call in sorted(flex._warmup_calls(model), key=str):
        signature = (call.heads, call.kv_heads, call.head_dim, call.extent)
        for batch, length in ((1, TILE), (3, 2 * TILE + 1), (2, 1000)):
            for packed in (True, False):
                mask, position_ids = _layout(batch, length, packed)
                base = _inputs(signature, batch, length, dtype, seed=length)
                for window in (None, call.extent):
                    for cotangent in (
                        torch.ones(batch, length, call.heads, call.head_dim, device=DEV, dtype=dtype),
                        None,
                    ):
                        _call(base, mask, position_ids, window, cotangent)


def test_no_compile_after_the_warm_up(dtype: torch.dtype) -> None:
    """The attention's warm-up compiles one forward and two backward binaries per signature, and no call of any row
    length, batch, window, document layout or padding compiles another; unwarmed, the first call compiles."""
    model = _attention_model(dtype)
    for function in KERNELS:
        function.device_caches.clear()
    with knob("1"):
        flex.warm_inkling2_relative_bias_kernels(model, torch.device(DEV), (dtype,))
        warm = compiled_kernel_count(KERNELS)
        assert warm == len(KERNELS) * len(flex._warmup_calls(model)), f"the warm-up compiled {warm} binaries"
        _run_every_shape(model, dtype)
    assert compiled_kernel_count(KERNELS) == warm, "a call compiled a binary the warm-up had not"
    with knob("1"):
        assert_first_call_compiles(KERNELS, lambda: _run_every_shape(model, dtype))


def test_the_family_warm_up_compiles_the_kernels() -> None:
    """The warm-up the post-load finalization runs on every world size, one GPU included, leaves the binaries the
    attention's own warm-up does."""
    model = _attention_model(torch.bfloat16)
    warm = warmed_kernel_count(KERNELS, model, knob)
    assert warm == len(KERNELS) * len(flex._warmup_calls(model)), f"the family warm-up compiled {warm} binaries"
    with knob("1"):
        _run_every_shape(model, torch.bfloat16)
    assert compiled_kernel_count(KERNELS) == warm, "a call compiled a binary the family warm-up had not"


@gpu_test_main(exact_world_size=1, prefix="relative_bias_attention", partial_state=False)
def run(ctx) -> dict:
    # A compile past the limit would run the eager FlexAttention and compare the kernels against it.
    torch._dynamo.config.fail_on_recompile_limit_hit = True
    checks: dict[str, bool] = {}
    for dtype in DTYPES:
        name = str(dtype).removeprefix("torch.")
        record_check(checks, f"fp64[{name}]", lambda dtype=dtype: test_the_call_matches_fp64(dtype))
        record_check(
            checks, f"normalizer[{name}]", lambda dtype=dtype: test_the_normalizer_and_the_queries_with_no_key(dtype)
        )
        record_check(checks, f"no_compile[{name}]", lambda dtype=dtype: test_no_compile_after_the_warm_up(dtype))
    record_check(checks, "rows_and_repeats_bitwise", test_rows_are_independent_and_runs_repeat_bitwise)
    record_check(checks, "dispatch", test_dispatch)
    record_check(checks, "malformed_inputs", test_malformed_inputs_are_refused)
    record_check(checks, "launch_hook", test_a_launch_hook_is_honoured_after_the_warm_up)
    record_check(checks, "device_guard", test_the_launches_run_under_the_tensors_device)
    if torch.cuda.device_count() >= 2:
        record_check(checks, "off_current_device", test_a_call_off_the_current_device_matches)
    else:
        log(f"SKIP: off_current_device needs two GPUs, this host has {torch.cuda.device_count()}")
    record_check(checks, "bounds_off_the_row", test_bounds_off_the_row_stay_inside_it)
    record_check(checks, "factored_logits_bitwise", test_factored_logits_match_their_product)
    record_check(checks, "negative_controls", test_negative_controls_miss_the_bound)
    record_check(checks, "family_warm_up", test_the_family_warm_up_compiles_the_kernels)
    return {"checks": checks}


if __name__ == "__main__":
    run()
