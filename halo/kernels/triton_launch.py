"""Triton kernel launches with less host work than ``JITFunction.run``, and the inputs the kernels take. A first launch
per specialization takes Triton's path, which compiles or loads, and records the compiled kernel; a later one calls its
launcher directly, skipping Triton's argument binding, cache key and launch metadata. Written against Triton 3.6's
``JITFunction.run``; any other release, a profiler's launch hook or an argument the key cannot read takes Triton's
path."""

from __future__ import annotations

import contextlib
import functools
import logging
from types import MappingProxyType

import torch
import triton
from triton import knobs
from triton.compiler import CompiledKernel
from triton.knobs import HookChain
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction, KernelParam, compute_cache_key

logger = logging.getLogger(__name__)

_ON_TRITON_3_6 = triton.__version__.split(".")[:2] == ["3", "6"]
# Constexpr values keyed by type and value; a float by its hex form. Triton's kernel memo compares constexprs by value
# (0.0 == -0.0, True == 1 == 1.0), so ``CachedLaunchKernel`` refuses a zero float constexpr and a slot whose numeric
# type changes.
_CONSTEXPR_TYPES = (bool, int, str, type(None))
_NUMERIC_TYPES = (bool, int, float)
# Parameter roles, each reading its own part of an argument the way Triton 3.6's ``specialize_impl`` does.
_CONSTEXPR, _ALIGNED, _UNALIGNED, _UNSPECIALIZED = range(4)
_UNKEYED = object()
_TENSOR = torch.Tensor
# Each argument's statements in a kernel's generated binder: ``k{i}`` is ``_arg_key`` of the argument, inlined for a
# constexpr of a keyed type, a plain CUDA tensor and a 32-bit int. The launcher takes the arguments themselves, so it
# checks and translates each tensor's device pointer as Triton's own launch does.
_CONSTEXPR_SOURCE = """
    if type({a}) in _CONSTEXPR_TYPES:
        k{i} = type({a}), {a}
    elif (k{i} := _arg_key({a}, {r})) is _UNKEYED:
        return None"""
_VALUE_SOURCE = """
    if type({a}) is _TENSOR and {a}.is_cuda:
        k{i} = {tensor_key}
    elif type({a}) is int and -2147483648 <= {a} < 2147483648:
        k{i} = {int_key}
    elif (k{i} := _arg_key({a}, {r})) is _UNKEYED:
        return None"""
_BINDER_GLOBALS = ("_TENSOR", "_CONSTEXPR_TYPES", "_arg_key", "_UNKEYED")
# The float dtypes the kernels compile for.
KERNEL_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


# Entered where no device exchange is needed; a ``nullcontext`` holds no state, so one serves every launch.
_NO_GUARD = contextlib.nullcontext()


def launching_on(device: torch.device) -> contextlib.AbstractContextManager:
    """A guard under which ``device`` is the current CUDA device, for a launch: Triton launches on the current
    device's stream, which need not be the tensors'. No exchange where ``device`` is already current, or off CUDA,
    where Triton's interpreter runs a kernel."""
    if device.type != "cuda" or device.index == torch.cuda.current_device():
        return _NO_GUARD
    return torch.cuda.device(device.index)


def supports_direct_launch() -> bool:
    """Whether this Triton is the release the direct launch reads (3.6); any other takes Triton's path every time."""
    return _ON_TRITON_3_6


def is_kernel_input(*tensors: torch.Tensor) -> bool:
    """Whether every one of ``tensors`` is a CUDA tensor of a float dtype the kernels compile for."""
    return all(t.is_cuda and t.dtype in KERNEL_DTYPES for t in tensors)


def aligned_contiguous(x: torch.Tensor) -> torch.Tensor:
    """``x`` contiguous at a 16-byte aligned pointer, the one alignment a kernel's warm-up compiles; copies only a
    tensor off either."""
    x = x.contiguous()
    return x if x.data_ptr() % 16 == 0 else x.clone()


def _int_width(value: int) -> str | None:
    if -(2**31) <= value < 2**31:
        return "i32"
    if -(2**63) <= value < 2**63:
        return "i64"
    return "u64" if 0 <= value < 2**64 else None


def _arg_key(value, role: int):
    """What Triton specializes ``value`` on in this role, or finer; ``_UNKEYED`` for a value it does not model."""
    kind = type(value)
    if role == _CONSTEXPR:
        if kind is float:
            return kind, value.hex()
        return (kind, value) if kind in _CONSTEXPR_TYPES else _UNKEYED
    if kind is int:
        width = _int_width(value)
        if width is None:
            return _UNKEYED
        if role == _UNSPECIALIZED:
            return width
        if value == 1:
            return 1
        return width, role == _ALIGNED and (value & 15) == 0
    if kind is float or kind is bool or value is None:
        return kind
    if isinstance(value, torch.Tensor):
        # Triton specializes a pointer's 16-byte alignment only where it specializes both value and alignment.
        return value.dtype, role == _ALIGNED and (value.data_ptr() & 15) == 0
    return _UNKEYED


def _role(param: KernelParam) -> int:
    if param.is_constexpr:
        return _CONSTEXPR
    if param.do_not_specialize:
        return _UNSPECIALIZED
    return _UNALIGNED if param.do_not_specialize_on_alignment else _ALIGNED


def _build_binder(params: list[KernelParam]):
    """A function of the kernel's parameters, by position or keyword, that returns each argument's ``_arg_key`` and the
    arguments in parameter order, ``None`` when a key is ``_UNKEYED``, and raises ``TypeError`` unless the arguments
    name every parameter and nothing else; ``None`` for a parameter whose name the generated code would shadow.
    Generated per kernel, as Triton's binder is, so a launch makes no Python call per argument."""
    names = [param.name for param in params]
    shadowed = {"type", "int", *_BINDER_GLOBALS, *(f"k{i}" for i in range(len(names)))}
    if not shadowed.isdisjoint(names):
        return None
    lines = []
    for i, (name, param) in enumerate(zip(names, params, strict=True)):
        role = _role(param)
        if role == _CONSTEXPR:
            lines.append(_CONSTEXPR_SOURCE.format(a=name, i=i, r=role))
            continue
        # Alignment is keyed only where Triton specializes on it.
        aligned = role == _ALIGNED
        tensor_key = f"{name}.dtype, not {name}.data_ptr() & 15" if aligned else f"{name}.dtype, False"
        int_aligned = f"not {name} & 15" if aligned else "False"
        int_key = "'i32'" if role == _UNSPECIALIZED else f"1 if {name} == 1 else ('i32', {int_aligned})"
        lines.append(_VALUE_SOURCE.format(a=name, i=i, r=role, tensor_key=tensor_key, int_key=int_key))
    keys = "".join(f"k{i}, " for i in range(len(names)))
    source = (
        f"def bind({', '.join(names)}):{''.join(lines)}\n    return ({keys}), ({''.join(n + ', ' for n in names)})\n"
    )
    namespace = {}
    exec(compile(source, f"<{len(names)}-parameter launch binder>", "exec"), globals(), namespace)  # noqa: S102
    return namespace["bind"]


def _launch_hooks_idle() -> bool:
    enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
    return (enter is None or (type(enter) is HookChain and not enter.calls)) and (
        leave is None or (type(leave) is HookChain and not leave.calls)
    )


def _verify_unchanged_globals(fn: JITFunction) -> None:
    """Raises, as ``JITFunction.run`` does on every launch, when a module-level constexpr a compiled kernel read has
    been rebound since: the binary holds the old value."""
    for (name, _), (value, namespace) in fn.used_global_vals.items():
        if (current := namespace.get(name, _UNKEYED)) != value:
            raise RuntimeError(
                f"Global variable {name} has changed since {fn.__name__} was compiled, from {value} to {current}: "
                "the binary holds the old value. Restore it, or clear the kernel's device_caches to recompile."
            )


class CachedLaunchKernel:
    """A ``@triton.jit`` kernel launched as ``kernel[grid](*args, **kwargs)`` with a tuple grid and every parameter
    given, constexprs as keywords or positions. ``launch_options`` (``num_warps``, ``num_stages``) are fixed for the
    kernel, read-only, and passed to every compile. An eager launch whose arguments bind to the kernel's parameters
    (omitted defaults filled in) is refused, before it reaches Triton's path, a zero float constexpr or a constexpr
    whose numeric type differs from its slot's first launch, as Triton's memo would hand it another value's binary; a
    launch traced by torch.compile, or one whose arguments do not bind, goes to Triton unchecked. ``compiled`` maps a
    launch key (device, debug options, then each argument's specialization) to Triton's cache key and the compiled
    kernel; a hit launches only while Triton's own cache still holds that kernel, so clearing ``fn.device_caches``
    sends the next launch back through Triton."""

    def __init__(self, fn: JITFunction, **launch_options: int) -> None:
        self.fn = fn
        self.launch_options = MappingProxyType(launch_options)
        self.compiled: dict[tuple, tuple[str, CompiledKernel]] = {}
        self._direct = _ON_TRITON_3_6 and isinstance(fn, JITFunction)
        params = fn.params if isinstance(fn, JITFunction) else ()
        self._names = tuple(param.name for param in params)
        self._roles = tuple(_role(param) for param in params)
        self._bind = _build_binder(params) if self._direct else None
        # Each constexpr slot's numeric type, from its first launch through Triton.
        self._constexpr_types: dict[int, type] = {}
        self._warned = False

    def __getitem__(self, grid):
        if torch.compiler.is_compiling():
            launch = self.fn[grid]
            return lambda *args, **kwargs: launch(*args, **kwargs, **self.launch_options)
        if not self._direct or callable(grid):
            return functools.partial(self._delegate, grid)
        return functools.partial(self._launch, grid)

    def _launch(self, grid, *args, **kwargs):
        fn = self.fn
        if fn.pre_run_hooks or not _launch_hooks_idle():
            self._warn_once("a launch hook or pre-run hook is set")
            return self._delegate(grid, *args, **kwargs)
        try:
            bound = None if self._bind is None else self._bind(*args, **kwargs)
        except TypeError:  # the arguments do not bind to the parameters
            bound = None
        if bound is None:
            self._warn_once(
                "its arguments do not name every parameter, or one's type is not one the launch key models"
            )
            return self._delegate(grid, *args, **kwargs)
        arg_keys, values = bound
        active = driver.active
        device = active.get_current_device()
        key = (device, fn.debug or knobs.runtime.debug, knobs.compilation.instrumentation_mode, *arg_keys)
        entry = self.compiled.get(key)
        caches = fn.device_caches.get(device)
        if entry is not None and caches is not None and caches[0].get(entry[0]) is entry[1]:
            kernel = entry[1]
            _verify_unchanged_globals(fn)
            size = len(grid)
            # No launch metadata or hooks: Triton builds the metadata only for the hooks, idle here.
            kernel.run(
                grid[0], grid[1] if size > 1 else 1, grid[2] if size > 2 else 1, active.get_current_stream(device),
                kernel.function, kernel.packed_metadata, None, None, None, *values,
            )  # fmt: skip
            return kernel
        self._reject_constexprs(values)
        kernel = fn.run(*args, grid=grid, warmup=False, **kwargs, **self.launch_options)
        self._record_constexpr_types(values)
        if isinstance(kernel, CompiledKernel):
            self.compiled[key] = (self._triton_key(device, args, kwargs, kernel), kernel)
        return kernel

    def _delegate(self, grid, *args, **kwargs):
        """Triton's own launch, after the constexpr checks where the arguments bind."""
        values = self._values(args, kwargs)
        if values is not None:
            self._reject_constexprs(values)
        kernel = self.fn.run(*args, grid=grid, warmup=False, **kwargs, **self.launch_options)
        if values is not None:
            self._record_constexpr_types(values)
        return kernel

    def _reject_constexprs(self, values: tuple) -> None:
        """Raises ``ValueError`` on a float constexpr of 0.0 or -0.0, or on a constexpr whose numeric type (bool, int,
        float) differs from the one its slot first launched with. Triton 3.6's kernel memo compares constexprs by
        value, 0.0 == -0.0 and True == 1 == 1.0, so either would get whichever binary compiled first. A warm direct
        launch never asks: its key holds each constexpr's type."""
        for slot, (name, value, role) in enumerate(zip(self._names, values, self._roles, strict=True)):
            if role != _CONSTEXPR:
                continue
            kind = type(value)
            if kind is float and value == 0.0:
                raise ValueError(
                    f"{self.fn.__name__}: the float constexpr {name} is {value!r}. Triton 3.6's kernel memo compares "
                    "floats by value, 0.0 == -0.0, so the two zeros would share whichever binary compiled first. "
                    "Pass a value that may be zero as a runtime argument instead of a constexpr."
                )
            first = self._constexpr_types.get(slot)
            if first is not None and kind is not first and kind in _NUMERIC_TYPES:
                raise ValueError(
                    f"{self.fn.__name__}: the constexpr {name} first launched as {first.__name__} and is now "
                    f"{kind.__name__} ({value!r}). Triton 3.6's kernel memo compares constexprs by value, True == 1 == "
                    "1.0, so this launch would get the other type's binary. Pass one type per constexpr."
                )

    def _record_constexpr_types(self, values: tuple) -> None:
        for slot, (value, role) in enumerate(zip(values, self._roles, strict=True)):
            if role == _CONSTEXPR and type(value) in _NUMERIC_TYPES:
                self._constexpr_types.setdefault(slot, type(value))

    def _warn_once(self, reason: str) -> None:
        # A lost direct launch costs host time and nothing else, so it is said once per kernel, not raised.
        if not self._warned:
            self._warned = True
            logger.warning("%s launches through Triton's path: %s.", self.fn.__name__, reason)

    def _values(self, args: tuple, kwargs: dict) -> tuple | None:
        """The arguments in parameter order, omitted defaults filled in and launch options left out, or ``None`` where
        they do not bind to the parameters."""
        try:
            bound = self.fn.signature.bind(*args, **{k: v for k, v in kwargs.items() if k in self._names})
        except (AttributeError, TypeError):
            return None
        bound.apply_defaults()
        return tuple(bound.arguments[name] for name in self._names)

    def _triton_key(self, device: int, args: tuple, kwargs: dict, kernel: CompiledKernel) -> str:
        """The key ``JITFunction.run`` stored ``kernel`` under, derived as it derives it; raises when Triton's cache
        holds another kernel there, as a Triton whose ``run`` differs from 3.6's would."""
        kernel_cache, key_cache, _, _, binder = self.fn.device_caches[device]
        options = {
            "debug": self.fn.debug or knobs.runtime.debug,
            "instrumentation_mode": knobs.compilation.instrumentation_mode,
        }
        _, specialization, options = binder(*args, **kwargs, **self.launch_options, **options)
        triton_key = compute_cache_key(key_cache, specialization, options)
        if kernel_cache.get(triton_key) is not kernel:
            raise RuntimeError(
                f"CachedLaunchKernel: Triton {triton.__version__} did not cache {self.fn} under the key its 3.6 "
                "JITFunction.run derives; the direct launch reads that release's internals."
            )
        return triton_key
