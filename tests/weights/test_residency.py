import numpy as np
import pytest

from kyojin_core.weights import residency as R
from kyojin_core.weights.tensor import Tensor


def _file(tmp_path, n=3 << 20):
    p = tmp_path / "w.bin"
    data = np.random.default_rng(1).integers(0, 256, n, dtype=np.uint8)
    p.write_bytes(data.tobytes())
    return str(p), data


def test_read_nocache_returns_the_exact_bytes(tmp_path):
    p, data = _file(tmp_path)
    out = R.read_nocache(p, 4096, np.empty(1 << 20, np.uint8))
    assert np.array_equal(out, data[4096:4096 + (1 << 20)])
    with pytest.raises(OSError):
        R.read_nocache(p, len(data) - 10, np.empty(100, np.uint8))


def test_tensor_view_is_an_owned_copy_when_nocache_is_on(tmp_path, monkeypatch):
    p, data = _file(tmp_path, 1 << 16)
    mm = np.memmap(p, dtype=np.uint8, mode="r")
    t = Tensor("x", "x", "bf16", (16, 2048), 1 << 16, lambda: mm.reshape(32, 2048), loc=(p, 0))
    monkeypatch.setenv("KYOJIN_LOAD_NOCACHE", "1")
    v = t.view()
    assert not isinstance(v, np.memmap) and v.base is None and v.shape == (32, 2048) and np.array_equal(v.reshape(-1), data)
    monkeypatch.setenv("KYOJIN_LOAD_NOCACHE", "0")
    assert t.view().base is not None                                        # the zero-copy mapped view


def test_nocache_default_follows_caps_off_macos(monkeypatch):
    import sys
    import types
    from kyojin_core.backends import caps
    monkeypatch.delenv("KYOJIN_LOAD_NOCACHE", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    for flag in (True, False):
        monkeypatch.setattr(caps, "current", lambda torch_mod=None, f=flag: types.SimpleNamespace(load_nocache=f))
        assert R.nocache_default() is flag
    monkeypatch.setenv("KYOJIN_LOAD_NOCACHE", "0")
    assert R.nocache_default() is False                                     # an explicit switch always wins
    monkeypatch.delenv("KYOJIN_LOAD_NOCACHE")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert R.nocache_default() is True
    assert caps._TORCH_GPU_AMD.load_nocache and not caps._TORCH_GPU_NV.load_nocache and not caps._TORCH_CPU.load_nocache


def test_check_load_counts_rss_plus_cache_against_the_pack(tmp_path, monkeypatch):
    p, _ = _file(tmp_path)
    open(p, "rb").read()                                                    # warm the page cache
    assert R.file_resident_bytes([p]) > 0
    monkeypatch.setattr(R, "rss_bytes", lambda: 0)
    msgs = []
    r = R.check_load([p], log=msgs.append)
    assert r["ratio"] <= 1.0 and r["ok"] and "load residency" in msgs[0]
    monkeypatch.setattr(R, "rss_bytes", lambda: 2 * (3 << 20))              # weights copied to anonymous memory on top of the cache
    r = R.check_load([p], log=msgs.append)
    assert not r["ok"] and "OVER" in msgs[-1]


def test_set_pack_runs_in_check_load(tmp_path, monkeypatch):
    from kyojin_core.weights import residency
    f = tmp_path / "w.bin"
    f.write_bytes(b"x" * 1000)
    monkeypatch.setattr(residency, "PACK_DEVICE_BYTES", 0)
    residency.check_load([str(f)])
    assert residency.PACK_DEVICE_BYTES == 1000


def test_set_pack_counts_every_shard(tmp_path):
    from kyojin_core.weights import residency
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    a.write_bytes(b"x" * 100)
    b.write_bytes(b"x" * 50)
    assert residency.set_pack([str(a)]) == 150


def test_set_pack_no_double_count_when_all_shards_passed(tmp_path):
    from kyojin_core.weights import residency
    a, b = tmp_path / "m-00001-of-00002.gguf", tmp_path / "m-00002-of-00002.gguf"
    a.write_bytes(b"x" * 100)
    b.write_bytes(b"x" * 50)
    assert residency.set_pack([str(a), str(b)]) == 150


def test_set_pack_subtracts_row_table_of_a_split_gguf(tmp_path):
    """a split GGUF whose row table sits in a later shard: the device-bound pack excludes it (every shard path is passed, as shard_paths does)"""
    from kyojin_core.weights import residency
    from tests.weights.synth import rnd, write_gguf
    split = {"split.count": 2, "split.tensors.count": 2}
    a, b = str(tmp_path / "m-00001-of-00002.gguf"), str(tmp_path / "m-00002-of-00002.gguf")
    write_gguf(a, {"general.architecture": "llama", "split.no": 0, **split}, [("token_embd.weight", [64], 0, rnd(256, 1))])
    write_gguf(b, {"general.architecture": "llama", "split.no": 1, **split}, [("per_layer_token_embd.weight", [4096], 0, rnd(16384, 2))])
    size = residency.set_pack([a])
    assert residency.PACK_DEVICE_BYTES == size - 16384


def test_device_bytes_counts_a_range_once_and_leaves_disk_tables_out():
    from types import SimpleNamespace as N
    from kyojin_core.weights import residency
    ws = {"a": N(loc=("f", 0), nbytes=10), "a.alias": N(loc=("f", 0), nbytes=10), "mem": N(loc=None, nbytes=5),
          "x": N(loc=None, native="t", nbytes=7), "x.alias": N(loc=None, native="t", nbytes=7),
          "table": N(loc=("f", 10), nbytes=1000), "table.alias": N(loc=("f", 10), nbytes=1000)}
    assert residency.device_bytes(ws, set(ws), {"table"}) == 22
    assert residency.device_bytes(ws, set(ws) | {"a+x"}, {"table"}) == 22                 # a fused name is in no file
    assert residency.device_bytes(ws, set(ws)) == 1022
