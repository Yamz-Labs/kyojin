"""add/source.weight_files: the files of the weight source open_weights selects and its sidecars, never a stray file of another format."""
import json
import os
import struct

import pytest

from kyojin_core.add import source


def _st(path, *names, pad=0):
    hdr = json.dumps({n: {"dtype": "U8", "shape": [1], "data_offsets": [i, i + 1]} for i, n in enumerate(names)}).encode()
    path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(len(names) + pad))


def _names(d):
    return sorted(os.path.relpath(f, d) for f in source.weight_files(str(d)))


@pytest.fixture(autouse=True)
def no_mtp_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_MTP_DIR", raising=False)


def test_a_stray_gguf_link_and_stale_copies_are_not_counted(tmp_path):
    pack, other = tmp_path / "pack", tmp_path / "elsewhere"
    pack.mkdir(), other.mkdir(), (pack / "mtp").mkdir()
    (other / "big.gguf").write_bytes(bytes(100_000))
    os.symlink(other / "big.gguf", pack / "big.gguf")
    _st(pack / "model-00001.safetensors", "a", "b")
    _st(pack / "stale.safetensors", "a", pad=5000)                 # only copies of indexed tensors
    _st(pack / "model-vision.safetensors", "model.visual.w")
    _st(pack / "engram.safetensors", "engram.table")               # unindexed, adds a tensor
    _st(pack / "mtp" / "head.safetensors", "mtp.w")
    (pack / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model-00001.safetensors", "b": "model-00001.safetensors"}}))
    want = ["engram.safetensors", "model-00001.safetensors", "model-vision.safetensors", "mtp/head.safetensors"]
    assert _names(pack) == want
    assert source.weight_bytes(str(pack)) == sum((pack / f).stat().st_size for f in want) < 5000


def test_a_gguf_pack_counts_its_shard_set_and_vision_file(tmp_path):
    for f in ("m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "mmproj-f16.gguf", "mmproj-bf16.gguf", "notes.bin"):
        (tmp_path / f).write_bytes(bytes(10))
    assert _names(tmp_path) == ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf", "mmproj-bf16.gguf"]      # the one find_mmproj serves
    assert source.weight_bytes(str(tmp_path / "m-00001-of-00002.gguf")) == 30
