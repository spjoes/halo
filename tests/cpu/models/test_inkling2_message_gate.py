"""Inkling-2-Mini's message gate casts the down projection's output once to the gate weights' dtype instead of
through fp32: a no-op at the run dtype, the same single cast for fp32-pinned gates. The patched forward matches the
fp32 round trip bit for bit, output and every gradient, with the gate weights at the run dtype and pinned to fp32."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.models.families.inkling2 import _gate_projection, _message_gate_forward

CONFIG = SimpleNamespace(hidden_size=64, loop_gate_rank=16, rms_norm_eps=1e-6)


def _round_trip_forward(self, hidden_states, message):
    """The form before the change: the down projection's output upcast to fp32 before the gate projections."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states).float())
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states).float())
    return (1 - forget_gate) * hidden_states + message_gate * message


def _scored(forward, gate, hidden_states, message):
    gate.zero_grad()
    hidden_states = hidden_states.detach().clone().requires_grad_()
    message = message.detach().clone().requires_grad_()
    out = forward(gate, hidden_states, message)
    (out * torch.linspace(-1.0, 1.0, out.shape[-1])).sum().backward()
    return [out.detach(), hidden_states.grad, message.grad, *(p.grad for p in gate.parameters())]


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float32])
def test_the_patched_gate_is_the_round_trip_bit_for_bit(gate_dtype):
    torch.manual_seed(0)
    gate = Inkling2LoopMessageGate(CONFIG).to(torch.bfloat16)
    gate.forget_gate_proj.to(gate_dtype)
    gate.message_gate_proj.to(gate_dtype)
    hidden_states = torch.randn(2, 5, CONFIG.hidden_size, dtype=torch.bfloat16)
    message = torch.randn(2, 5, CONFIG.hidden_size)
    expected = _scored(_round_trip_forward, gate, hidden_states, message)
    actual = _scored(_message_gate_forward, gate, hidden_states, message)
    assert all(torch.equal(a, e) for a, e in zip(actual, expected, strict=True))


def test_a_dropped_cast_the_gate_needs_is_caught():
    """Negative control: feeding the gate projections the down projection's output without casting it to an fp32
    weight's dtype raises, so the equality above is not vacuous for fp32-pinned gates."""
    gate = Inkling2LoopMessageGate(CONFIG).to(torch.bfloat16)
    gate.forget_gate_proj.float()
    down = torch.randn(3, CONFIG.loop_gate_rank, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        gate.forget_gate_proj(down)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
