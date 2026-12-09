"""A bias-free projection whose forward GEMM writes rows padded to a multiple of 8, the stride cuBLAS's fast 16-bit
kernels store; each output column reads only its own weight row, so the kept columns keep the unpadded GEMM's bits."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def find_padded_rows(weight: torch.Tensor) -> torch.Tensor | None:
    """``weight`` with the zeroed rows :func:`apply_padded_rows` put after it, or None where its storage holds none."""
    rows, cols = weight.shape
    padded = -(-rows // 8) * 8
    end = (weight.storage_offset() + padded * cols) * weight.element_size()
    if rows == padded or not weight.is_contiguous() or weight.untyped_storage().nbytes() < end:
        return None
    return weight.as_strided((padded, cols), (cols, 1))


def apply_padded_rows(weight: nn.Parameter) -> None:
    """Moves ``weight`` into storage with zeroed rows after it up to a multiple of 8, as a view of its leading rows."""
    if find_padded_rows(weight) is None:
        rows, cols = weight.shape
        padded = torch.zeros(-(-rows // 8) * 8, cols, dtype=weight.dtype, device=weight.device)
        padded[:rows].copy_(weight.detach())
        weight.data = padded[:rows]


class _PaddedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, padded):
        ctx.save_for_backward(weight)
        return F.linear(hidden, padded)[..., : weight.shape[0]]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        # Autograd's input gradient of ``F.linear`` on a contiguous input: the folded gradient times the unpadded weight.
        return grad.reshape(-1, weight.shape[0]).mm(weight).view(*grad.shape[:-1], -1), None, None


class PaddedRowsLinear(nn.Linear):
    """``nn.Linear`` on the padded GEMM where ``admitted()`` holds, the weight is bias-free, frozen and padded, and the
    input is a contiguous CUDA tensor of its dtype and device outside autocast, which ``F.linear`` folds into one GEMM."""

    admitted = None  # the family's admission check

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight, padded = self.weight, find_padded_rows(self.weight)
        if (
            padded is not None
            and self.admitted is not None
            and (self.bias is None and not weight.requires_grad)
            and (input.is_cuda and input.dim() >= 2 and input.is_contiguous())
            and (input.dtype, input.device) == (weight.dtype, weight.device)
            and not torch.is_autocast_enabled(input.device.type)
            and self.admitted()
        ):
            return _PaddedProjection.apply(input, weight, padded)
        return super().forward(input)
