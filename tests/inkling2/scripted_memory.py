"""Scripted allocator readings for CPU runs of an Inkling 2 text model under a recompute-skip plan."""

from __future__ import annotations

import functools
import math

from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION
from halo.models.recompute_skip import DeviceMemory

BASE_BYTES = 1 << 30
GROWTH_BYTES = 1 << 24


class ScriptedMemory:
    """``parts`` maps the attention, the MoE block and the rest of a layer call to their bytes. In a backward, each
    call's recompute grows the allocation by a part's bytes as it runs: the attention at its output projection, the MoE
    block at its experts, the rest at the post-MLP convolution. The measured step
    peaks ``GROWTH_BYTES`` above its start; the device leaves ``room`` bytes above that peak, less ``held`` bytes another
    allocation holds and ``other_process`` bytes outside the allocator."""

    def __init__(self, parts: dict[str, int]):
        self.parts = parts
        self.room = 0
        self.held = 0
        self.other_process = 0
        self.peak_bytes = BASE_BYTES + GROWTH_BYTES
        self._grown = 0
        self.reader = DeviceMemory(
            self._allocated, self._peak, lambda device: 0, self._peak, self._free_and_total, device_type="cpu"
        )

    def attach(self, text_model) -> None:
        for layer in text_model.layers:
            parts = {"attention": layer.self_attn.o_proj, "moe": layer.mlp.experts, "rest": layer.post_mlp_convolution}
            for part, module in parts.items():
                module.register_forward_hook(functools.partial(self._grow, part))

    def _grow(self, part: str, *_) -> None:
        if in_backward_pass():
            self._grown += self.parts[part]

    def _allocated(self, device) -> int:
        return BASE_BYTES + self.held + (self._grown if in_backward_pass() else 0)

    def _peak(self, device) -> int:
        return self.peak_bytes + self.held

    def _free_and_total(self, device) -> tuple[int, int]:
        total = math.ceil((BASE_BYTES + GROWTH_BYTES + self.room) / DENSE_BUDGET_FRACTION)
        return total - self.other_process, total
