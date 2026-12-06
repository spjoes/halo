#!/usr/bin/env python
"""``CachedLaunchKernel`` on every kernel it launches: a direct launch matches Triton's path bitwise, forward and
backward; a launch whose specialization differs (dtype, a pointer off 16 bytes, an int of 1) takes Triton's path and
matches; a planted kernel for another dtype is never launched, and a dtype-blind key would launch it; a kernel with
fixed launch options, a float constexpr and a module-level constexpr launches direct, and a rebound one raises; a zero
float constexpr and a constexpr slot changing numeric type are refused; a hooked launch reaches Triton before any
binding; a warm launch hands the launcher the tensors themselves; then the host time per launch of each path,
printed. The relative-bias attention kernels, which copy an input off 16 bytes before the launch, are held to Triton's
path in their own suite."""

import contextlib
import sys
import time
from unittest import mock

import torch
import triton
import triton.language as tl
from triton import knobs

from halo.kernels import attention_epilogue, block_residual, row_rescale, softcapped_glu
from halo.kernels.triton_launch import CachedLaunchKernel
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

TIMED_LAUNCHES = 2000


# dst[i] = 2 * src[i * stride]; ``stride`` is specialized, so a stride of 1 compiles as a constant.
@CachedLaunchKernel
@triton.jit
def _strided_double_kernel(src_ptr, dst_ptr, numel, stride, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < numel
    tl.store(dst_ptr + index, tl.load(src_ptr + index * stride, mask=valid) * 2.0, mask=valid)


_GAIN = tl.constexpr(3.0)


# dst[i] = src[i] * SCALE * _GAIN: a float constexpr, a module-level constexpr and fixed launch options.
@triton.jit
def _scaled_kernel(src_ptr, dst_ptr, numel, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < numel
    tl.store(dst_ptr + index, tl.load(src_ptr + index, mask=valid) * SCALE * _GAIN, mask=valid)


_scaled = CachedLaunchKernel(_scaled_kernel, num_warps=2, num_stages=2)


_KERNELS = tuple(
    value
    for module in (row_rescale, softcapped_glu, block_residual, attention_epilogue)
    for value in vars(module).values()
    if isinstance(value, CachedLaunchKernel)
)


class _PlantedLaunch(Exception):
    pass


class _PlantedKernel:
    """Stands in for a compiled kernel in both caches; launching it raises."""

    function, packed_metadata = 0, ()

    def run(self, *args):
        raise _PlantedLaunch


@contextlib.contextmanager
def triton_runs():
    """Yields a reader of each kernel's launch count through ``JITFunction.run``, Triton's path."""
    with contextlib.ExitStack() as stack:
        runs = {
            kernel: stack.enter_context(mock.patch.object(kernel.fn, "run", wraps=kernel.fn.run))
            for kernel in _KERNELS
        }
        yield lambda: {kernel: patched.call_count for kernel, patched in runs.items()}


def _forget_launches() -> None:
    for kernel in (*_KERNELS, _strided_double_kernel):
        kernel.compiled.clear()


def _leaf(*shape: int, dtype: torch.dtype, seed: int, offset: int = 0) -> torch.Tensor:
    """A trainable tensor of seeded values, ``offset`` elements into its storage: the same values at any offset."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randn(shape, generator=generator, device="cuda").to(dtype)
    storage = torch.empty(offset + values.numel(), device="cuda", dtype=dtype)
    storage[offset:] = values.flatten()
    return storage[offset:].view(shape).requires_grad_()


def _every_kernel(dtype: torch.dtype, offset: int = 0) -> list[torch.Tensor]:
    """Each module's forward and backward, as outputs then input gradients; ``offset`` moves an input of each off 16
    bytes."""
    x = _leaf(2, 5, 4, 128, dtype=dtype, seed=1, offset=offset)
    scale = _leaf(4, 128, dtype=dtype, seed=2)
    position_ids = torch.arange(5, device="cuda").expand(2, 5)
    gate_up = _leaf(37, 2 * 17, dtype=dtype, seed=3, offset=offset)
    block_states = _leaf(3, 4, 64, dtype=dtype, seed=4, offset=offset)
    partial = _leaf(3, 64, dtype=dtype, seed=5)
    queries = torch.randn(3, 64, generator=torch.Generator(device="cuda").manual_seed(6), device="cuda")
    out = _leaf(2, 5, 9, 160, dtype=dtype, seed=7, offset=offset)
    lse = _leaf(2, 5, 9, dtype=torch.float32, seed=8)
    sinks = _leaf(2, 5, 7, 1, dtype=dtype, seed=9)
    attn = _leaf(7, 1100, dtype=dtype, seed=10, offset=offset)
    gate_logits = _leaf(7, 1100, dtype=dtype, seed=11)
    leaves = (x, scale, gate_up, block_states, partial, out, lse, sinks, attn, gate_logits)
    outputs = [
        row_rescale.unweighted_rms_norm(x, 1e-6),
        row_rescale.l2_clip(x, 8.0, scale, position_ids, (0.1, 2.0)),
        softcapped_glu.softcapped_swiglu(*gate_up.chunk(2, dim=-1), 4.0, 25.0),
        block_residual.block_residual(block_states, partial, queries, 1e-6),
        attention_epilogue.sink_rescale(out, lse, sinks, 7),
        attention_epilogue.output_gate(attn, gate_logits),
    ]
    grads = torch.autograd.grad(sum(output.float().square().sum() for output in outputs), leaves)
    return [output.detach() for output in outputs] + list(grads)


def _assert_bitwise(first: list[torch.Tensor], second: list[torch.Tensor], what: str) -> None:
    for index, (a, b) in enumerate(zip(first, second, strict=True)):
        assert torch.equal(a, b), f"{what}: tensor {index} differs"


def _not_through_triton(counts: dict) -> list:
    return [kernel.fn for kernel, count in counts.items() if not count]


def test_direct_launches_match_tritons_path_bitwise():
    _forget_launches()
    with triton_runs() as counts:
        through_triton = _every_kernel(torch.bfloat16)
        first = counts()
        assert not _not_through_triton(first), f"never launched: {_not_through_triton(first)}"
        direct = _every_kernel(torch.bfloat16)
        assert counts() == first, "a repeated launch went through Triton's path"
    _assert_bitwise(through_triton, direct, "direct launch")


def test_a_new_dtype_or_alignment_takes_tritons_path():
    _forget_launches()
    aligned = _every_kernel(torch.bfloat16)
    with triton_runs() as counts:
        misaligned = _every_kernel(torch.bfloat16, offset=1)
        moved = counts()
        assert not _not_through_triton(moved), f"reused an aligned launch: {_not_through_triton(moved)}"
        _assert_bitwise(_every_kernel(torch.bfloat16, offset=1), misaligned, "misaligned direct launch")
        assert counts() == moved, "a repeated misaligned launch went through Triton's path"
        _every_kernel(torch.float32)
        reused = [kernel.fn for kernel, count in counts().items() if count == moved[kernel]]
        assert not reused, f"fp32 reused a bf16 launch: {reused}"
    _assert_bitwise(aligned, misaligned, "an input off 16 bytes")


def test_an_int_of_one_takes_tritons_path():
    _forget_launches()
    numel = 100
    src = torch.randn(numel * 16, device="cuda")
    with mock.patch.object(_strided_double_kernel.fn, "run", wraps=_strided_double_kernel.fn.run) as run:
        for stride, through_triton in ((3, 1), (3, 1), (1, 2), (16, 3), (1, 3), (16, 3)):
            dst = torch.empty(numel, device="cuda")
            _strided_double_kernel[(1,)](src, dst, numel, stride, BLOCK=128)
            assert torch.equal(dst, 2 * src[::stride][:numel]), f"stride {stride}"
            assert run.call_count == through_triton, f"stride {stride}: {run.call_count} launches through Triton"


def _output_gate(dtype: torch.dtype) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(12)
    attn, gate = (torch.randn(3, 1100, generator=generator, device="cuda").to(dtype) for _ in range(2))
    with torch.no_grad():
        return attention_epilogue.output_gate(attn, gate)


def _plant_the_only_launch(kernel: CachedLaunchKernel, kernel_cache: dict) -> None:
    """Puts a planted kernel in both caches in place of the one launch ``kernel`` has recorded."""
    ((key, (triton_key, _)),) = kernel.compiled.items()
    planted = _PlantedKernel()
    kernel_cache[triton_key], kernel.compiled[key] = planted, (triton_key, planted)


def _raises_planted(launch) -> bool:
    try:
        launch()
    except _PlantedLaunch:
        return True
    return False


def test_a_planted_kernel_for_another_dtype_is_never_launched():
    kernel = attention_epilogue._output_gate_fwd_kernel
    _forget_launches()
    reference = _output_gate(torch.float32)
    kernel.compiled.clear()
    _output_gate(torch.bfloat16)
    kernel_cache = kernel.fn.device_caches[torch.cuda.current_device()][0]
    saved = dict(kernel_cache)
    try:
        _plant_the_only_launch(kernel, kernel_cache)
        assert torch.equal(_output_gate(torch.float32), reference)
        assert _raises_planted(lambda: _output_gate(torch.bfloat16)), "bf16 skipped its own planted kernel"

        # Negative control: a key blind to tensors' dtype and alignment sends fp32 to the bf16 kernel.
        kernel_cache.update(saved)
        kernel.compiled.clear()
        bind = kernel._bind

        def dtype_blind(*args, **kwargs):
            """The kernel's binding with every tensor keyed alike; the kernels take their arguments in parameter
            order."""
            keys, values = bind(*args, **kwargs)
            given = (*args, *kwargs.values())
            keys = tuple("tensor" if isinstance(a, torch.Tensor) else k for a, k in zip(given, keys, strict=True))
            return keys, values

        with mock.patch.object(kernel, "_bind", dtype_blind):
            _output_gate(torch.bfloat16)
            _plant_the_only_launch(kernel, kernel_cache)
            assert _raises_planted(lambda: _output_gate(torch.float32)), "a dtype-blind key missed the planted kernel"
    finally:
        kernel_cache.update(saved)
        kernel.compiled.clear()


def test_launch_options_and_constexpr_floats_and_globals_launch_direct():
    """After its first launch a kernel with fixed launch options, a float constexpr and a module-level constexpr skips
    ``JITFunction.run``; the binary carries the options, which are read-only; each float constexpr has its own launch
    entry; and rebinding the module-level constexpr raises as Triton's own path does."""
    src = torch.arange(1, 65, device="cuda", dtype=torch.float32)

    def launch(scale: float) -> torch.Tensor:
        dst = torch.empty_like(src)
        _scaled[(1,)](src, dst, 64, scale, 64)
        return dst

    assert torch.equal(launch(0.5), src * 1.5)
    with mock.patch.object(_scaled_kernel, "run", wraps=_scaled_kernel.run) as triton_path:
        assert torch.equal(launch(0.5), src * 1.5)
        assert triton_path.call_count == 0, "a warm launch went through JITFunction.run"
        assert torch.equal(launch(0.25), src * 0.75)
        assert triton_path.call_count == 1, "a new float constexpr reused another's launch key"
        assert torch.equal(launch(0.25), src * 0.75) and torch.equal(launch(0.5), src * 1.5)
        assert triton_path.call_count == 1, "a warm float constexpr went through JITFunction.run"
    assert all(kernel.metadata.num_warps == 2 for _key, kernel in _scaled.compiled.values()), "launch options lost"
    try:
        _scaled.launch_options["num_warps"] = 4
    except TypeError:
        pass
    else:
        raise AssertionError("the launch options, which the launch key leaves out, could be changed")
    with mock.patch.object(sys.modules[__name__], "_GAIN", tl.constexpr(4.0)):
        try:
            launch(0.5)
        except RuntimeError as error:
            assert "_GAIN" in str(error), error
        else:
            raise AssertionError("a rebound module-level constexpr launched the stale binary")
    assert torch.equal(launch(0.5), src * 1.5)


def test_a_zero_float_constexpr_is_refused():
    """0.0 and -0.0 as a float constexpr raise before any compile, on a first launch and under a launch hook alike:
    Triton's memo would hand both zeros one binary. A float runtime argument of zero is no constexpr and launches."""
    src = torch.arange(1, 65, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    hook_calls = []
    for zero in (0.0, -0.0):
        for hooked in (False, True):
            if hooked:
                knobs.runtime.launch_enter_hook.add(hook_calls.append)
            try:
                with mock.patch.object(_scaled_kernel, "run", wraps=_scaled_kernel.run) as triton_path:
                    _scaled[(1,)](src, dst, 64, zero, 64)
            except ValueError as error:
                assert "0.0 == -0.0" in str(error) and "runtime argument" in str(error), error
                assert triton_path.call_count == 0, "a refused zero reached Triton"
            else:
                raise AssertionError(f"a float constexpr of {zero!r} launched (hooked: {hooked})")
            finally:
                if hooked:
                    knobs.runtime.launch_enter_hook.remove(hook_calls.append)
    assert not any(float.fromhex(key[-2][1]) == 0.0 for key in _scaled.compiled), "a zero entered the launch table"


def test_a_hooked_launch_goes_to_triton_before_binding():
    """Under a launch hook the launch reaches Triton with its arguments as given: the binder never reads them."""
    src = torch.arange(1, 65, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    kernel, hook_calls = _scaled, []
    knobs.runtime.launch_enter_hook.add(hook_calls.append)
    try:
        with mock.patch.object(kernel, "_bind", side_effect=AssertionError("the binder ran under a hook")):
            kernel[(1,)](src, dst, 64, 0.5, 64)
    finally:
        knobs.runtime.launch_enter_hook.remove(hook_calls.append)
    assert hook_calls, "the launch hook did not fire"
    assert torch.equal(dst, src * 1.5)


def test_a_warm_launch_hands_the_launcher_the_tensors():
    """A warm direct launch passes each tensor itself in its pointer slot, so the compiled launcher checks and
    translates the pointer as Triton's own launch does."""
    src = torch.arange(1, 65, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    earlier = {kernel for _, kernel in _scaled.compiled.values()}
    _scaled[(1,)](src, dst, 64, 0.375, 64)
    (compiled,) = {kernel for _, kernel in _scaled.compiled.values()} - earlier
    with mock.patch.object(compiled, "_run", mock.Mock(wraps=compiled.run)) as launcher:
        _scaled[(1,)](src, dst, 64, 0.375, 64)
    # The launcher takes the grid, stream, function, metadata and three hook slots, then the kernel's arguments.
    assert launcher.call_count == 1, "the warm launch did not reach the compiled launcher"
    pointers = launcher.call_args.args[9:11]
    assert pointers[0] is src and pointers[1] is dst, f"the launcher got {[type(p).__name__ for p in pointers]}"


def test_a_constexpr_changing_numeric_type_is_refused():
    """A constexpr slot first launched as a float raises on an int or a bool of the same value before Triton sees it:
    Triton's memo compares constexprs by value, True == 1 == 1.0, and would hand back the float's binary."""
    src = torch.arange(1, 65, device="cuda", dtype=torch.float32)
    dst = torch.empty_like(src)
    _scaled[(1,)](src, dst, 64, 1.0, 64)
    for other in (1, True):
        try:
            with mock.patch.object(_scaled_kernel, "run", wraps=_scaled_kernel.run) as triton_path:
                _scaled[(1,)](src, dst, 64, other, 64)
        except ValueError as error:
            assert "one type per constexpr" in str(error), error
            assert triton_path.call_count == 0, "a refused type change reached Triton"
        else:
            raise AssertionError(f"a float constexpr slot launched with {other!r}")
    _scaled[(1,)](src, dst, 64, 1.0, 64)
    assert torch.equal(dst, src * 3.0)


def _microseconds_per_launch(launch) -> float:
    for _ in range(10):
        launch()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(TIMED_LAUNCHES):
        launch()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / TIMED_LAUNCHES * 1e6


def measure_host_time() -> dict[str, float]:
    """The output gate's forward on one 1,024-element block, so the host bounds each launch."""
    kernel = attention_epilogue._output_gate_fwd_kernel
    attn, gate = torch.zeros(2, 1024, device="cuda", dtype=torch.bfloat16).unbind(0)
    y = torch.empty_like(attn)
    times = {
        "direct_us": _microseconds_per_launch(lambda: kernel[(1,)](attn, gate, y, 1024, BLOCK=1024)),
        "triton_us": _microseconds_per_launch(lambda: kernel.fn[(1,)](attn, gate, y, 1024, BLOCK=1024)),
    }
    log(f"  host time per launch: direct {times['direct_us']:.1f} us, Triton's path {times['triton_us']:.1f} us")
    return times


@gpu_test_main(exact_world_size=1, prefix="triton_launch", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "direct_matches_triton", test_direct_launches_match_tritons_path_bitwise)
    record_check(checks, "dtype_and_alignment", test_a_new_dtype_or_alignment_takes_tritons_path)
    record_check(checks, "int_of_one", test_an_int_of_one_takes_tritons_path)
    record_check(checks, "planted_kernel", test_a_planted_kernel_for_another_dtype_is_never_launched)
    record_check(checks, "options_floats_globals", test_launch_options_and_constexpr_floats_and_globals_launch_direct)
    record_check(checks, "zero_float_constexpr", test_a_zero_float_constexpr_is_refused)
    record_check(checks, "hook_before_bind", test_a_hooked_launch_goes_to_triton_before_binding)
    record_check(checks, "tensors_to_launcher", test_a_warm_launch_hands_the_launcher_the_tensors)
    record_check(checks, "constexpr_type_stable", test_a_constexpr_changing_numeric_type_is_refused)
    return {"checks": checks, "metrics": measure_host_time()}


if __name__ == "__main__":
    run()
