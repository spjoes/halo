"""Triton kernel for Inkling 2's softcapped SwiGLU, ``cap(gate, g) * sigmoid(gate) * cap(up, u)`` with ``cap(x, c) =
c * tanh(x / c)``, as an autograd function: one pass forward and one backward, in fp32, stored in the input's dtype.
The backward recomputes from the saved inputs, so the graph holds ``gate`` and ``up`` in their own dtype only.
Elementwise on row-aligned tiles over rows of any stride, with the row count and width as runtime values: one compile
per dtype, pointer alignment and tile alignment."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import tanh

from halo.kernels.correctly_rounded import sigmoid_rn
from halo.kernels.function_forward import run_function
from halo.kernels.row_tiles import ROW_TILE_CHUNK, resolve_row_tiles, row_tile, row_tile_offsets
from halo.kernels.triton_launch import CachedLaunchKernel


@triton.jit
def _scaled_tanh(x, cap):
    """``tanh(x / cap)`` with a round-to-nearest divide, as torch divides."""
    return tanh(tl.math.div_rn(x, cap))


@triton.jit
def _offsets(
    n_rows, width, gate_stride, up_stride, out_stride, ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr
):  # fmt: skip
    """The program's tile: its offsets in ``gate``, ``up`` and the contiguous outputs, and its element mask."""
    rows, cols, valid = row_tile(n_rows, width, ROWS, CHUNK, ALIGNED)
    gate_at = row_tile_offsets(rows, cols, gate_stride, ALIGNED)
    up_at = row_tile_offsets(rows, cols, up_stride, ALIGNED)
    return gate_at, up_at, row_tile_offsets(rows, cols, out_stride, ALIGNED), valid


@CachedLaunchKernel
@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "out_stride"])
def _fwd_kernel(
    gate_ptr, up_ptr, out_ptr, n_rows, width, gate_stride, up_stride, out_stride, gate_cap, up_cap,
    ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr,
):  # fmt: skip
    gate_at, up_at, out_at, valid = _offsets(n_rows, width, gate_stride, up_stride, out_stride, ROWS, CHUNK, ALIGNED)
    gate = tl.load(gate_ptr + gate_at, mask=valid, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + up_at, mask=valid, other=0.0).to(tl.float32)
    out = gate_cap * _scaled_tanh(gate, gate_cap) * sigmoid_rn(gate) * (up_cap * _scaled_tanh(up, up_cap))
    tl.store(out_ptr + out_at, out.to(out_ptr.dtype.element_ty), mask=valid)


@CachedLaunchKernel
@triton.jit(do_not_specialize=["n_rows", "width", "gate_stride", "up_stride", "out_stride"])
def _bwd_kernel(
    grad_ptr, gate_ptr, up_ptr, dgate_ptr, dup_ptr, n_rows, width, gate_stride, up_stride, out_stride, gate_cap,
    up_cap, ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr,
):  # fmt: skip
    # y = G * s * U for G = g tanh(a / g), s = sigmoid(a), U = u tanh(b / u):
    #   dy/da = U * ((1 - tanh(a / g)^2) * s + G * s * (1 - s)),   dy/db = G * s * (1 - tanh(b / u)^2)
    # The gradients land contiguous, rows of ``width``: ``out_stride`` indexes ``grad`` and both outputs.
    gate_at, up_at, out_at, valid = _offsets(n_rows, width, gate_stride, up_stride, out_stride, ROWS, CHUNK, ALIGNED)
    grad = tl.load(grad_ptr + out_at, mask=valid, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + gate_at, mask=valid, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + up_at, mask=valid, other=0.0).to(tl.float32)
    gate_tanh, up_tanh, sig = _scaled_tanh(gate, gate_cap), _scaled_tanh(up, up_cap), sigmoid_rn(gate)
    capped_gate, capped_up = gate_cap * gate_tanh, up_cap * up_tanh
    dgate = grad * capped_up * ((1.0 - gate_tanh * gate_tanh) * sig + capped_gate * sig * (1.0 - sig))
    dup = grad * capped_gate * sig * (1.0 - up_tanh * up_tanh)
    tl.store(dgate_ptr + out_at, dgate.to(dgate_ptr.dtype.element_ty), mask=valid)
    tl.store(dup_ptr + out_at, dup.to(dup_ptr.dtype.element_ty), mask=valid)


def _rows(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``x`` as a 2D view whose last dimension is dense, with its row stride; copies only a tensor whose last
    dimension is strided."""
    flat = x.reshape(-1, x.shape[-1]) if x.dim() != 2 else x
    if flat.stride(-1) != 1:
        flat = flat.contiguous()
    return flat, flat.stride(0)


class _SoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up, gate_cap, up_cap):
        if gate.shape != up.shape or gate.dtype != up.dtype:
            raise ValueError(
                f"softcapped_swiglu: gate {tuple(gate.shape)} {gate.dtype} and up {tuple(up.shape)} {up.dtype}"
            )
        gate_cap, up_cap = float(gate_cap), float(up_cap)
        gate2, gate_stride = _rows(gate)
        up2, up_stride = _rows(up)
        width, numel = gate.shape[-1], gate.numel()
        out = torch.empty(gate.shape, device=gate.device, dtype=gate.dtype)
        if numel:
            n_rows = numel // width
            grid, tile = resolve_row_tiles(n_rows, width, gate_stride, up_stride, width)
            _fwd_kernel[grid](gate2, up2, out, n_rows, width, gate_stride, up_stride, width, gate_cap, up_cap, **tile)
        ctx.save_for_backward(gate2, up2)
        ctx.caps, ctx.shape = (gate_cap, up_cap), gate.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        gate2, up2 = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        width, numel = ctx.shape[-1], grad_out.numel()
        grad_out = grad_out.contiguous()
        dgate = torch.empty(ctx.shape, device=grad_out.device, dtype=gate2.dtype)
        dup = torch.empty_like(dgate)
        if numel:
            n_rows = numel // width
            grid, tile = resolve_row_tiles(n_rows, width, gate2.stride(0), up2.stride(0), width)
            _bwd_kernel[grid](
                grad_out, gate2, up2, dgate, dup, n_rows, width, gate2.stride(0), up2.stride(0), width,
                gate_cap, up_cap, **tile,
            )  # fmt: skip
        return dgate, dup, None, None


def softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """``gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`` in fp32, stored in the
    inputs' dtype; ``gate`` and ``up`` share a shape and a dtype, and either may be a strided view of a fused
    output."""
    return run_function(_SoftcappedSwiGLU, gate, up, gate_cap, up_cap)


def warm_softcapped_swiglu_kernels(device: torch.device, dtypes: tuple[torch.dtype, ...]) -> None:
    """Compile the forward and backward for each of ``dtypes``: on the masked tile with ``up`` both on and off a
    16-byte boundary, as the second half of a fused output of an even and an odd width puts it (Triton compiles per
    pointer alignment), and on the aligned tile a width of whole column chunks takes. Rank-local, no collective."""
    for dtype in dtypes:
        for width in (16, 17, ROW_TILE_CHUNK):
            gate_up = torch.zeros(2, 2 * width, dtype=dtype, device=device, requires_grad=True)
            gate, up = gate_up.chunk(2, dim=-1)
            torch.autograd.grad(softcapped_swiglu(gate, up, 4.0, 25.0).float().sum(), gate_up)
