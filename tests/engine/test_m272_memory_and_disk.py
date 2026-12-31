# SPDX-License-Identifier: MIT
"""macOS memory reading without a subprocess, the MLX codec's chunked restore / one-read checkpoint (a numpy stand-in for mlx.core: no
device), and the prefetch queue of the disk tier."""
import subprocess
import sys
import threading
import types

import numpy as np
import pytest

from kyojin_core.backends import mlx_codec
from kyojin_core.engine import kv_budget, kv_disk


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS host statistics")
def test_host_statistics_match_vm_stat():
    import re
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    page = int(re.search(r"page size of (\d+) bytes", out).group(1))
    got = kv_budget.mach_vm_stat()
    for key, name in (("free", "Pages free"), ("file_cache", "File-backed pages"), ("purgeable", "Pages purgeable")):
        want = int(re.search(rf"{name}:\s+(\d+)", out).group(1)) * page
        assert abs(got[key] - want) <= 2 << 30, (key, got[key], want)        # a live machine moves between the two reads


def test_no_subprocess_to_read_memory(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("a process was started"))
    assert kv_budget.reclaimable_parts() is not None


class _Arr(np.ndarray):
    def view(self, dtype=None, *a):
        return np.ndarray.view(self, dtype) if dtype is not None else np.ndarray.view(self)


def _fake_mlx(monkeypatch):
    evals = []
    core = types.ModuleType("mlx.core")
    core.uint8, core.int32, core.bool_, core.float32 = np.uint8, np.int32, np.bool_, np.float32
    core.zeros = lambda shape, dtype=np.float32: np.zeros(shape, dtype)
    core.array = lambda x, dtype=None: np.array(x, dtype=dtype)
    core.eval = lambda *a: evals.append(len(a))

    def slice_update(a, upd, start, axes):
        a[int(start[0]):int(start[0]) + upd.shape[0]] = upd
        return a
    core.slice_update = slice_update
    pkg = types.ModuleType("mlx")
    pkg.core = core
    monkeypatch.setitem(sys.modules, "mlx", pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", core)
    return evals


@pytest.mark.parametrize("chunk,page", [(1024, 256), (1000, 256), (64, 256)])
def test_open_leaf_syncs_per_chunk(monkeypatch, chunk, page):
    evals = _fake_mlx(monkeypatch)
    monkeypatch.setattr(mlx_codec, "OPEN_LEAF_CHUNK", chunk)
    data = np.random.default_rng(0).integers(1, 255, 4096, np.uint8)
    data[1024:2048] = 0
    write, close = mlx_codec.open_leaf("uint8", [4096], 4096)
    for a in range(0, 4096, page):
        write(a, data[a:a + page].tobytes())
    np.testing.assert_array_equal(close(), data)
    assert len(evals) <= 1 + -(-4096 // chunk)


def test_settle_is_one_sync(monkeypatch):
    evals = _fake_mlx(monkeypatch)
    xs = [np.arange(n, dtype=np.float32) for n in (4, 9, 16)]
    views = mlx_codec.settle([*xs, np.zeros(0, np.float32)])
    assert evals == [3] and [v.nbytes for v in views] == [16, 36, 64, 0]


def _disk(tmp_path):
    return kv_disk.KvDisk(str(tmp_path), {"backend": "t"}, writer=False, block=1, min_tokens=1)


def test_checkpoint_of_a_codec_that_reads_together(tmp_path, monkeypatch):
    """every array of tree and extras goes through one settle() call, and reads back"""
    calls = []

    class Box:
        def __init__(self, a): self.a, self.shape, self.dtype = a, a.shape, a.dtype
    codec = types.SimpleNamespace(settle=lambda xs: calls.append(len(xs)) or [x.a.reshape(-1).view(np.uint8) for x in xs])
    monkeypatch.setattr(kv_disk, "_array_kind", lambda x: "box" if isinstance(x, Box) else "np" if isinstance(x, np.ndarray) else None)
    monkeypatch.setattr(kv_disk, "_codec", lambda k: codec if k == "box" else None)
    shared = Box(np.arange(5, dtype=np.float32))
    e = kv_disk._Enc()
    skel = e.enc({"a": shared, "b": [Box(np.ones(3, np.int32)), shared]})
    blobs = e.resolve()
    assert calls == [2] and [int(r.size) for _, r in blobs] == [20, 12] and skel["d"]


def test_prefetch_refuses_the_newest_when_full(tmp_path, monkeypatch):
    d = _disk(tmp_path)
    d.prefetch_room(4)
    assert d.pre_max == kv_disk.PRE_MIN
    d.prefetch_room(12)
    assert d.pre_max == 24
    d.prefetch_room(0)
    for i in range(kv_disk.PRE_MIN + 3):
        key = (i, "x")
        with d.lock:
            if d._pre_admit(key):
                d._pre[key] = types.SimpleNamespace(cancel=lambda: None, done=lambda: False, stop=threading.Event())
    assert [k[0] for k in d._pre] == list(range(kv_disk.PRE_MIN))
    monkeypatch.setattr(kv_disk, "PRE_STALE_S", -1.0)                     # stale: only as many as needed go, the oldest first
    with d.lock:
        assert d._pre_admit((99, "x")) and [k[0] for k in d._pre] == list(range(1, kv_disk.PRE_MIN))
