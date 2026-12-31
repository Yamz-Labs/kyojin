import json, struct, importlib
import numpy as np


def _shard(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = a.tobytes(); hdr[k] = {"dtype": {"uint8": "U8", "int16": "I16", "float32": "F32"}[a.dtype.name], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b); blobs.append(b)
    h = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)
    open(path, "wb").write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def test_nocache_read_equals_memmap(tmp_path, monkeypatch):
    t = {"a.trellis": np.arange(5000, dtype=np.int16).reshape(50, 100), "a.suh": np.random.rand(7).astype(np.float32), "b.x": np.arange(33, dtype=np.uint8)}
    _shard(str(tmp_path / "s0.safetensors"), t)
    import kyojin_core.weights.hc_hybrid_exl3 as m
    outs = {}
    for flag in (True, False):
        monkeypatch.setattr(m, "_NOCACHE", flag)
        src = m.NpPackSource(str(tmp_path), None)                   # the numpy reader: no array framework
        outs[flag] = {k: np.array(src._arr(k)[0]) for k in t}
    for k in t:
        assert np.array_equal(outs[True][k], t[k]) and np.array_equal(outs[False][k], t[k])


def test_threaded_expert_reads_are_byte_identical(tmp_path, monkeypatch):
    """the expert parts read on N threads are the same arrays, in the same order, as the serial reads"""
    import kyojin_core.weights.hc_hybrid_exl3 as m
    rng = np.random.RandomState(0)
    t = {}
    for e in range(6):
        for w in ("w1", "w3", "w2"):
            P = f"model.layers.0.block_sparse_moe.experts.{e}.{w}"
            t[P + ".trellis"] = rng.randint(-2 ** 15, 2 ** 15, size=(4, 4, 32)).astype(np.int16)
            t[P + ".suh"] = rng.rand(64).astype(np.float32)
            t[P + ".mcg"] = rng.randint(0, 255, size=(3,)).astype(np.uint8)
    ks = sorted(t)
    _shard(str(tmp_path / "s0.safetensors"), {k: t[k] for k in ks[:40]})
    _shard(str(tmp_path / "s1.safetensors"), {k: t[k] for k in ks[40:]})
    for flag in (True, False):
        monkeypatch.setattr(m, "_NOCACHE", flag)
        src = m.NpPackSource(str(tmp_path), None)                   # the numpy reader: no array framework
        order = ks[::-1]
        ser = [np.array(src._arr(k)[0]) for k in order]
        par = list(src._read_many(order, 4))
        assert len(par) == len(ser) and all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes() for a, b in zip(par, ser))
        assert all(a.tobytes() == t[k].tobytes() for a, k in zip(par, order))
    assert m.fastload.MLX_READ_THREADS == 8                            # default on (Mac gate A/B/A)


def test_mlx_expert_resolve_uses_threaded_reads(monkeypatch):
    """_resolve (backend mlx, EXL3 experts): src.parts_many(stems, 8) with the old read order (w1, w3, w2 outer, expert inner)"""
    import sys
    import types
    import kyojin_core.weights.hc_hybrid_exl3 as m
    seen = []

    class Experts:
        def __init__(self, per, beta, lbeta, mm):
            self.per = per
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.mlx_exl3", types.SimpleNamespace(Exl3MlxExperts=Experts))

    class Src:
        def is_quant(self, stem):
            return True

        def parts(self, s):
            seen.append(("parts", s))
            return {"trellis": s}

        def parts_many(self, stems, n):
            seen.append(("many", tuple(stems), n))
            return [{"trellis": s} for s in stems]

    def make():
        W = object.__new__(m.HcHybridExl3Weights)
        from kyojin_core.backends.mlx_weights import MlxWeightBinding
        W.backend, W.src, W.cache, W.bound, W.ratios, W.mlx_experts_mm = "mlx", Src(), {}, {}, [1, 1], None
        W.fw = MlxWeightBinding()
        W.cfg = {"n_routed_experts": 3, "activation_situ_beta": 8.0, "activation_situ_linear_beta": 6.0, "moe_intermediate_size": 16}
        return W
    P = m._lp(1) + "block_sparse_moe.experts."
    stems = [f"{P}{e}.{w}" for w in ("w1", "w3", "w2") for e in range(3)]
    res = m.HcHybridExl3Weights._resolve(make(), "layers.1.moe.w1").per
    assert seen == [("many", tuple(stems), 8)]
    assert res == {w: {e: {"trellis": f"{P}{e}.{w}"} for e in range(3)} for w in ("w1", "w3", "w2")}


def test_parts_many_equals_parts_on_mlx(tmp_path):
    import pytest
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx_weights import MlxWeightBinding
    rng = np.random.RandomState(1)
    t = {}
    for e in range(4):
        t[f"x.{e}.trellis"] = rng.randint(-2 ** 15, 2 ** 15, size=(2, 2, 32)).astype(np.int16)
        t[f"x.{e}.suh"] = rng.rand(16).astype(np.float32)
    _shard(str(tmp_path / "s0.safetensors"), t)
    src = MlxWeightBinding().exl3_source(str(tmp_path))
    stems = [f"x.{e}" for e in (3, 0, 2, 1)]
    a, b = src.parts_many(stems, 4), [src.parts(s) for s in stems]
    assert [list(d) for d in a] == [list(d) for d in b]
    assert all(np.array(x[k]).tobytes() == np.array(y[k]).tobytes() and x[k].dtype == y[k].dtype for x, y in zip(a, b) for k in x)


def test_map_ordered_bounds_the_reads_in_flight():
    """at most `window` items are read but not yet consumed: the host transient of a threaded layer read stays bounded"""
    import threading
    import time
    from kyojin_core.weights import fastload as F
    lock, st = threading.Lock(), {"started": 0, "consumed": 0, "max_ahead": 0}

    def fn(x):
        with lock:
            st["started"] += 1
            st["max_ahead"] = max(st["max_ahead"], st["started"] - st["consumed"])
        time.sleep(0.001)
        return x * x
    out = []
    for y in F.map_ordered(fn, range(200), 4, window=8):
        time.sleep(0.002)                                                # a slow consumer (the mx.array copies)
        with lock:
            st["consumed"] += 1
        out.append(y)
    assert out == [x * x for x in range(200)]
    assert st["max_ahead"] <= 8 + 1                                      # the window, +1 for the item being handed over
    assert list(F.map_ordered(fn, [], 4)) == [] and list(F.map_ordered(fn, [3], 4)) == [9]


def test_nocache_read_drops_consumed_pages(tmp_path, monkeypatch):
    """the F_NOCACHE pread path hands the exact file range of every tensor it read to loadcache.drop (unaligned reads and a warm cache
    otherwise leave the pack in the page cache next to its device copy: 75 GB of a 155 GB pack, then a jetsam low-swap kill on a 256 GB Mac)"""
    import sys
    import pytest
    pytest.importorskip("mlx.core")                                        # the MLX binding reads the tensors
    import kyojin_core.weights.hc_hybrid_exl3 as m
    from kyojin_core.backends.mlx_weights import MlxWeightBinding
    from kyojin_core.weights import loadcache
    if not loadcache.enabled():
        pytest.skip("page-cache drop is macOS only")
    t = {"a.trellis": np.arange(3 << 20, dtype=np.int16), "b.x": np.arange(33, dtype=np.uint8), "c.suh": np.random.rand(1 << 20).astype(np.float32)}
    _shard(str(tmp_path / "s0.safetensors"), t)
    seen = []
    real = loadcache.drop
    monkeypatch.setattr(loadcache, "drop", lambda b, off, n: (seen.append((off, n)), real(b, off, n)))
    monkeypatch.setattr(m, "_NOCACHE", True)
    src = MlxWeightBinding().exl3_source(str(tmp_path))
    for k in t:
        assert np.array_equal(src._arr(k)[0], t[k])
    want = sorted((src.hdr[k][0] + src.hdr[k][1]["data_offsets"][0], t[k].nbytes) for k in t)
    assert sorted(seen) == want
    if sys.platform == "darwin":                                     # the real effect: a warm shard is (almost) gone from the cache after the reads
        import mmap
        from kyojin_core.weights.residency import file_resident_bytes
        p = str(tmp_path / "s0.safetensors")
        with open(p, "rb") as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            _ = sum(mm[i] for i in range(0, len(mm), mmap.PAGESIZE))   # fault every page in
            mm.close()
        assert file_resident_bytes([p]) > 8 << 20
        src2 = MlxWeightBinding().exl3_source(str(tmp_path))
        for k in t:
            src2._arr(k)
        assert file_resident_bytes([p]) <= 8 * mmap.PAGESIZE           # edge pages only (header + tensor boundaries)
