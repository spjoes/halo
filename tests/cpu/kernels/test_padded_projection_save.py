#!/usr/bin/env python
"""The padded head projection saves as its unpadded weight. On the tiny Inkling 2 at a 500-row head, padded as the
backbone's pre-hook pads a frozen head, ``torch.save``, ``load_state_dict`` into a plain ``nn.Linear``, safetensors'
``save_file`` and ``save_pretrained`` write the vocabulary's rows alone with their values, and a ``load_state_dict``
into the padded head keeps its zeroed rows; safetensors' ``save_model`` refuses the padded storage."""

import io

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file, save_model

from halo.kernels.padded_projection import PaddedRowsLinear, apply_padded_rows, find_padded_rows
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# The tiny model's vocabulary, off a multiple of 8, and the rows the padding adds up to 504.
VOCAB = 500
PAD_ROWS = 4
HEAD_KEY = "lm_head.weight"
# The release's name for the head, which ``save_pretrained`` writes.
SAVED_HEAD_KEY = "model.llm.unembed.weight"


@pytest.fixture
def unpadded(tmp_path):
    """The tiny Inkling 2 in bf16 with an untied, frozen head, saved by ``save_pretrained`` before any padding."""
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["inkling2_text"], overrides={"vocab_size": VOCAB, "tie_word_embeddings": False}
    )
    model = model.to(torch.bfloat16).requires_grad_(False)
    model.save_pretrained(tmp_path / "unpadded")
    return model


@pytest.fixture
def padded(unpadded):
    """``unpadded`` with its head padded and made a ``PaddedRowsLinear``, and a copy of the head's weight."""
    head = unpadded.lm_head
    reference = head.weight.detach().clone()
    apply_padded_rows(head.weight)
    head.__class__ = PaddedRowsLinear
    rows = find_padded_rows(head.weight)
    assert rows is not None and rows.shape[0] == VOCAB + PAD_ROWS, "the head was not padded"
    assert head.weight.shape == reference.shape and torch.equal(head.weight, reference)
    assert not rows[VOCAB:].any(), "the padding rows are not zero"
    return unpadded, reference


def _assert_the_head(saved: torch.Tensor, reference: torch.Tensor, path: str) -> None:
    assert saved.shape == reference.shape, f"{path} saved the head at {tuple(saved.shape)}"
    assert torch.equal(saved, reference), f"{path} changed the head's values"


def test_torch_save_writes_the_vocabulary_rows(padded):
    model, reference = padded
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    _assert_the_head(torch.load(buffer, weights_only=True)[HEAD_KEY], reference, "torch.save")


def test_the_state_dict_loads_into_a_plain_linear(padded):
    model, reference = padded
    plain = nn.Linear(reference.shape[1], VOCAB, bias=False, dtype=torch.bfloat16)
    plain.load_state_dict(model.lm_head.state_dict())
    _assert_the_head(plain.weight.detach(), reference, "load_state_dict into nn.Linear")


def test_a_load_into_the_padded_head_keeps_its_padding(padded):
    model, reference = padded
    head = model.lm_head
    incoming = torch.randn(reference.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    head.load_state_dict({"weight": incoming})
    _assert_the_head(head.weight.detach(), incoming, "load_state_dict into the padded head")
    rows = find_padded_rows(head.weight)
    assert rows is not None and not rows[VOCAB:].any(), "the load dropped or wrote the padding"


def test_safetensors_save_file_writes_the_vocabulary_rows(padded, tmp_path):
    model, reference = padded
    path = tmp_path / "state.safetensors"
    save_file(model.state_dict(), path)
    _assert_the_head(load_file(path)[HEAD_KEY], reference, "save_file")


def test_save_pretrained_writes_the_unpadded_file(padded, tmp_path):
    model, reference = padded
    model.save_pretrained(tmp_path / "padded")
    written, control = tmp_path / "padded" / "model.safetensors", tmp_path / "unpadded" / "model.safetensors"
    with safe_open(written, "pt") as stored:
        _assert_the_head(stored.get_tensor(SAVED_HEAD_KEY), reference, "save_pretrained")
    assert written.read_bytes() == control.read_bytes(), "save_pretrained wrote another file than the unpadded model's"
    loaded = type(model).from_pretrained(tmp_path / "padded", dtype=torch.bfloat16)
    _assert_the_head(loaded.lm_head.weight.detach(), reference, "from_pretrained")


def test_safetensors_save_model_refuses_the_padded_storage(padded, tmp_path):
    model, _ = padded
    with pytest.raises(RuntimeError, match="None is covering the entire storage"):
        save_model(model, tmp_path / "model.safetensors")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
