#!/usr/bin/env python
"""The padded head projection saves as its unpadded weight. On the tiny Inkling 2 at a 500-row head, padded into zeroed
storage or left on a release's padded storage as ``TakeRows`` leaves it, every save writes the vocabulary's rows alone
with their values: ``torch.save``, ``save_file``, ``save_pretrained``, a LoRA trained through the head merged, and the
adapter files of PEFT and Halo's writer. A load into the padded head leaves its extra rows; ``save_model`` refuses it."""

import io

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from safetensors.torch import load_file, save_file, save_model

from halo.checkpoint.adapters import read_adapter_file, read_adapter_keys, write_adapter_file
from halo.checkpoint.format import ADAPTER_SAFETENSORS_FILE
from halo.checkpoint.parallel.adapters import gather_adapter_state
from halo.kernels.padded_projection import PaddedRowsLinear, apply_padded_rows, find_padded_rows
from halo.model_loading.lazy_safetensors.conversion import TakeRows
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# The tiny model's vocabulary, off a multiple of 8, and the rows the padding adds up to 504.
VOCAB = 500
PAD_ROWS = 4
# ``zeroed``: the head moved into new storage with zeroed rows after it. ``release``: the head a view of the rows a
# release stores past its vocabulary, as ``TakeRows`` leaves it.
LAYOUTS = ("zeroed", "release")
# The release-style storage's rows, and the least magnitude of the values after the head: no weight of the tiny model
# reaches it, so a saved or merged value at it came from those rows.
RELEASE_ROWS = 640
LEAK_MAGNITUDE = 1000.0
HEAD_KEY = "lm_head.weight"
# The release's name for the head, which ``save_pretrained`` writes.
SAVED_HEAD_KEY = "model.llm.unembed.weight"
# Attention projections that are plain ``nn.Linear`` layers, which PEFT wraps.
ATTENTION_TARGETS = ["gate_proj", "sink_proj"]
# PEFT's keys for the head: a whole layer saved as an embedding, and the base of a LoRA-wrapped head.
ADAPTER_HEAD_KEY = "base_model.model.lm_head.weight"
ADAPTER_HEAD_BASE_KEY = "base_model.model.lm_head.base_layer.weight"


def _tiny_inkling2(seed: int):
    """The patched tiny Inkling 2 in bf16 with an untied, frozen head."""
    apply_inkling2_patches()
    torch.manual_seed(seed)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["inkling2_text"], overrides={"vocab_size": VOCAB, "tie_word_embeddings": False}
    )
    return model.to(torch.bfloat16).requires_grad_(False)


def _pad_head(model, layout: str) -> None:
    """Pads ``model``'s head as the backbone's pre-hook pads a frozen one, from the ``layout`` it is loaded in."""
    head = model.lm_head
    rows, cols = head.weight.shape
    if layout == "release":
        generator = torch.Generator().manual_seed(2)
        sign = torch.randint(0, 2, (RELEASE_ROWS, cols), generator=generator) * 2 - 1
        stored = sign * LEAK_MAGNITUDE * (1 + torch.rand(RELEASE_ROWS, cols, generator=generator))
        stored[:rows] = head.weight.float()
        head.weight.data = TakeRows(rows)(stored.to(head.weight.dtype))
    apply_padded_rows(head.weight)
    head.__class__ = PaddedRowsLinear
    # Storage past the vocabulary's rows, or a comparison with the unpadded model would be vacuous.
    assert head.weight.untyped_storage().nbytes() > VOCAB * cols * head.weight.element_size(), "no padded storage"


@pytest.fixture
def unpadded(tmp_path):
    """The tiny Inkling 2, saved by ``save_pretrained`` before any padding."""
    model = _tiny_inkling2(0)
    model.save_pretrained(tmp_path / "unpadded")
    return model


@pytest.fixture(params=LAYOUTS)
def padded(unpadded, request):
    """``unpadded`` with its head padded in each layout and made a ``PaddedRowsLinear``, and a copy of the head."""
    head = unpadded.lm_head
    reference = head.weight.detach().clone()
    _pad_head(unpadded, request.param)
    rows = find_padded_rows(head.weight)
    assert rows is not None and rows.shape[0] == VOCAB + PAD_ROWS, "the head was not padded"
    assert head.weight.shape == reference.shape and torch.equal(head.weight, reference)
    if request.param == "zeroed":
        assert not rows[VOCAB:].any(), "the padding rows are not zero"
    else:
        assert (rows[VOCAB:].float().abs() >= LEAK_MAGNITUDE).all(), "the release's rows were not kept"
    return unpadded, reference


def _assert_the_head(saved: torch.Tensor, reference: torch.Tensor, path: str) -> None:
    assert saved.shape == reference.shape, f"{path} saved the head at {tuple(saved.shape)}"
    assert torch.equal(saved, reference), f"{path} changed the head's values"


def _assert_no_leak(tensors: dict, path: str) -> None:
    leaked = [key for key, tensor in tensors.items() if (tensor.float().abs() >= LEAK_MAGNITUDE).any()]
    assert not leaked, f"{path} holds values from the rows after the head in {leaked}"


def _assert_same_tensors(saved: dict, control: dict, path: str) -> None:
    _assert_no_leak(saved, path)
    assert saved.keys() == control.keys(), f"{path} wrote other keys: {sorted(saved.keys() ^ control.keys())}"
    for key, tensor in control.items():
        assert saved[key].shape == tensor.shape, f"{path} wrote {key} at {tuple(saved[key].shape)}"
        assert torch.equal(saved[key], tensor), f"{path} wrote other values for {key}"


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
    extra = find_padded_rows(head.weight)[VOCAB:].clone()
    incoming = torch.randn(reference.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    head.load_state_dict({"weight": incoming})
    _assert_the_head(head.weight.detach(), incoming, "load_state_dict into the padded head")
    rows = find_padded_rows(head.weight)
    assert rows is not None and torch.equal(rows[VOCAB:], extra), "the load dropped or wrote the padding"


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


def _batch() -> torch.Tensor:
    return torch.randint(0, VOCAB, (2, 12), generator=torch.Generator().manual_seed(1))


def _trained(model, targets: list[str]):
    """``model`` after a forward, wrapped in a LoRA on ``targets`` that one SGD step trained through its head."""
    with torch.no_grad():
        model(input_ids=_batch())
    peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets))
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    peft_model(input_ids=_batch(), labels=_batch()).loss.backward()
    torch.optim.SGD(trainable, lr=1.0).step()
    return peft_model


def _trained_pair(layout: str, targets: list[str]):
    """The model padded in ``layout`` and its unpadded control, each trained as :func:`_trained` trains it."""
    padded = _tiny_inkling2(0)
    _pad_head(padded, layout)
    return _trained(padded, targets), _trained(_tiny_inkling2(0), targets)


def _padded_base(layout: str):
    """Another seed's tiny Inkling 2 padded in ``layout``, for an adapter to load onto."""
    model = _tiny_inkling2(3)
    _pad_head(model, layout)
    return model


def _assert_loaded_in_place(peft_model, head: torch.Tensor, extra: torch.Tensor) -> None:
    """The padded base's head holds ``head`` and still the ``extra`` rows after it, which the load left."""
    layer = peft_model.get_base_model().lm_head
    weight = (layer.get_base_layer() if hasattr(layer, "get_base_layer") else layer).weight
    _assert_the_head(weight.detach(), head, "the adapter load")
    rows = find_padded_rows(weight)
    assert rows is not None and torch.equal(rows[VOCAB:], extra), "the adapter load replaced or wrote the padding"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_merge_and_unload_matches_the_unpadded_merge(layout):
    padded, control = _trained_pair(layout, [*ATTENTION_TARGETS, "lm_head"])
    unmerged_head = padded.get_base_model().lm_head.get_base_layer().weight.detach().clone()
    merged, merged_control = padded.merge_and_unload(), control.merge_and_unload()
    head = merged.lm_head.weight
    assert head.shape == (VOCAB, merged.config.hidden_size), f"the merged head has {head.shape[0]} rows"
    assert not torch.equal(head, unmerged_head), "the merge left the head unchanged"
    _assert_same_tensors(merged.state_dict(), merged_control.state_dict(), "merge_and_unload")
    with torch.no_grad():
        logits, control_logits = merged(input_ids=_batch()).logits, merged_control(input_ids=_batch()).logits
    assert logits.shape[-1] == VOCAB and torch.equal(logits, control_logits), "the merged logits differ"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_halo_adapter_file_matches_the_unpadded_one(layout, tmp_path):
    # A LoRA on the head makes PEFT keep the head's base layer, which Halo's gathered save writes itself.
    padded, control = _trained_pair(layout, [*ATTENTION_TARGETS, "lm_head"])
    for name, model in (("padded", padded), ("control", control)):
        (tmp_path / name).mkdir()
        state = gather_adapter_state(model)
        assert ADAPTER_HEAD_BASE_KEY in state, "the adapter state holds no head"
        write_adapter_file(state, str(tmp_path / name))
    written, control_file = (tmp_path / name / ADAPTER_SAFETENSORS_FILE for name in ("padded", "control"))
    saved = read_adapter_file(str(written))
    _assert_same_tensors(saved, load_file(control_file), "write_adapter_file")
    assert written.read_bytes() == control_file.read_bytes(), "write_adapter_file wrote another file"
    padded.peft_config["default"].save_pretrained(str(tmp_path / "padded"))
    base = _padded_base(layout)
    extra = find_padded_rows(base.lm_head.weight)[VOCAB:].clone()
    reloaded = PeftModel.from_pretrained(base, str(tmp_path / "padded"))
    _assert_loaded_in_place(reloaded, saved[ADAPTER_HEAD_BASE_KEY], extra)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_peft_adapter_save_writes_no_head_by_default(layout, tmp_path):
    padded, control = _trained_pair(layout, ATTENTION_TARGETS)
    padded.save_pretrained(str(tmp_path / "padded"))
    control.save_pretrained(str(tmp_path / "control"))
    head_keys = [key for key in read_adapter_keys(str(tmp_path / "padded")) if "lm_head" in key]
    assert not head_keys, f"save_pretrained wrote the head: {head_keys}"
    written, control_file = (tmp_path / name / ADAPTER_SAFETENSORS_FILE for name in ("padded", "control"))
    _assert_same_tensors(load_file(written), load_file(control_file), "save_pretrained")
    assert written.read_bytes() == control_file.read_bytes(), "save_pretrained wrote another adapter"


@pytest.mark.parametrize("layout", LAYOUTS)
def test_peft_embedding_layers_save_the_unpadded_head(layout, tmp_path):
    padded, control = _trained_pair(layout, ATTENTION_TARGETS)
    padded.save_pretrained(str(tmp_path / "padded"), save_embedding_layers=True)
    control.save_pretrained(str(tmp_path / "control"), save_embedding_layers=True)
    written, control_file = (tmp_path / name / ADAPTER_SAFETENSORS_FILE for name in ("padded", "control"))
    saved = load_file(written)
    assert saved[ADAPTER_HEAD_KEY].shape[0] == VOCAB, f"save_pretrained wrote {saved[ADAPTER_HEAD_KEY].shape[0]} rows"
    _assert_same_tensors(saved, load_file(control_file), "save_pretrained(save_embedding_layers=True)")
    assert written.read_bytes() == control_file.read_bytes(), "save_pretrained wrote another adapter"
    base = _padded_base(layout)
    extra = find_padded_rows(base.lm_head.weight)[VOCAB:].clone()
    reloaded = PeftModel.from_pretrained(base, str(tmp_path / "padded"))
    _assert_loaded_in_place(reloaded, saved[ADAPTER_HEAD_KEY], extra)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
