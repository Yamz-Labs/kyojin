"""A GGUF in a safetensors / EXL3 pack directory supplies the row tables the pack does not ship (an n-gram table published only with another
quantisation of the same model): open_weights overlays the missing table modules (source.rows_side / overlay_rows), and a packed pack's provider
reads such a table by rows (gguf_common.dense_or_raw -> RowTable)."""
import os

import numpy as np
import pytest

pytest.importorskip("torch")
from kyojin_core.backends import torch_weights_backend as GT
from kyojin_core.weights import gguf_common as _gt_cfg, source as S
from kyojin_core.weights.source import open_weights

from .synth import write_gguf, write_st

F32 = 0
TABLE = np.arange(16, dtype=np.float32).reshape(8, 2)


@pytest.fixture(autouse=True)
def _small_tables(monkeypatch):
    monkeypatch.setattr(_gt_cfg, "BIG_TABLE_ROWS", 4)                  # 8 rows make a table here (real tables: > 2**24 rows)
    monkeypatch.delenv("KYOJIN_MTP_DIR", raising=False)


def _f16(*shape):
    return ("F16", shape, np.ones(int(np.prod(shape)), np.float16).tobytes())


def _pack(tmp_path, base_name="base.gguf"):
    base = tmp_path / "base"
    base.mkdir()
    g = str(base / base_name)
    write_gguf(g, {}, [
        ("layers.1.engram.ngram.table", [2, 8], F32, TABLE.tobytes()),
        ("layers.1.engram.ngram.head_offsets", [4], F32, np.arange(4, dtype=np.float32).tobytes()),
        ("layers.2.mlp.weight", [2, 8], F32, np.zeros(16, np.float32).tobytes()),     # table-sized, but the pack has this module
        ("layers.3.attn.weight", [2, 2], F32, np.zeros(4, np.float32).tobytes()),     # a missing module without a table: not taken
    ])
    pack = tmp_path / "pack"
    pack.mkdir()
    write_st(str(pack / "model.safetensors"), {"layers.1.ple.key.weight": _f16(4, 4), "layers.2.mlp.bias": _f16(4)})
    os.symlink(g, str(pack / "rows.gguf"))
    return str(pack), g


def test_missing_table_module_comes_from_the_gguf(tmp_path):
    pack, g = _pack(tmp_path)
    ws = open_weights(pack)
    assert "layers.1.engram.ngram.table" in ws and "layers.1.engram.ngram.head_offsets" in ws
    assert np.array_equal(np.frombuffer(ws.get("layers.1.engram.ngram.table").view(), np.float32).reshape(8, 2), TABLE)
    assert "layers.2.mlp.weight" not in ws                                 # the pack's own module is never completed from the GGUF
    assert "layers.3.attn.weight" not in ws                                # only table modules come over
    assert ws.get("layers.1.ple.key.weight").shape == (4, 4)
    assert ws.rows_side == os.path.realpath(g)
    ws.close()


def test_no_gguf_or_a_later_shard_adds_nothing(tmp_path):
    pack, g = _pack(tmp_path)
    os.remove(os.path.join(pack, "rows.gguf"))
    assert "layers.1.engram.ngram.table" not in open_weights(pack)
    os.symlink(g, os.path.join(pack, "m-00002-of-00002.gguf"))
    assert S.rows_side(pack) is None
    assert S.rows_side(os.path.join(pack, "model.safetensors")) is None    # a file path has no side


def test_packed_provider_reads_the_table_by_rows(tmp_path):
    pytest.importorskip("torch")
    pack, _ = _pack(tmp_path)
    ws = open_weights(pack)
    get = GT.dense_or_raw(ws, "cpu")
    tab = get("layers.1.engram.ngram.table")
    assert isinstance(tab, GT.RowTable)
    assert np.array_equal(tab.rows(np.array([5, 0, 7])).float().numpy(), TABLE[[5, 0, 7]])
    ws.close()


def test_packed_provider_binds_ints_from_the_gguf_header():
    """a GGUF module's arrays read from its header (head offsets, vocab sizes: meta from_kv, no file offset) come out as torch tensors"""
    torch = pytest.importorskip("torch")
    from kyojin_core.weights.source import WeightSource
    from kyojin_core.weights.tensor import Tensor
    a = np.array([0, 7, 19], np.int64)
    ws = WeightSource("exl3", None, {})
    ws._add("layers.1.engram.ngram.head_offsets", Tensor("layers.1.engram.ngram.head_offsets", "k", "i64", (3,), a.nbytes,
                                                         lambda: a.view(np.uint8), meta={"from_kv": "k"}))
    got = GT.dense_or_raw(ws, "cpu")("layers.1.engram.ngram.head_offsets")
    assert torch.is_tensor(got) and got.tolist() == [0, 7, 19]
