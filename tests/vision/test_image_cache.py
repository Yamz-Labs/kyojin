"""F12 image cache (vision/image_cache.py), V1 parity: a re-sent image skips the tower; bounded by items and MiB; head (LRU) or tail policy;
fp32 / fp16 / q8 rows; a disk tier for evicted images that survives a restart of the same pack and never serves another pack; fail-soft."""
import argparse
import json
import os
import stat

import numpy as np
import pytest

from kyojin_core import vision as V
from kyojin_core.vision import image_cache as C
from kyojin_core.vision.base import VisionOut

TID = 63


def out(n=4, h=6, seed=0, ds=0):
    r = np.random.default_rng(seed)
    return VisionOut(r.standard_normal((n, h)).astype(np.float32), [r.standard_normal((n, h)).astype(np.float32) for _ in range(ds)] or None,
                     tuple(range(ds)))


def k(i):
    return bytes([i]) * 32


@pytest.mark.parametrize("fmt", C.FORMATS)
def test_formats_round_trip(fmt):
    o = out(ds=2)
    o.rows[1] = 0.0                                                            # an all-zero row (q8 scale must not divide by 0)
    c = C.ImageCache(fmt=fmt, policy="head")
    c.put(k(1), o)
    g = c.get(k(1))
    assert g.deepstack_layers == (0, 1) and len(g.deepstack) == 2
    for a, b in [(g.rows, o.rows), *zip(g.deepstack, o.deepstack)]:
        if fmt == "fp32":
            np.testing.assert_array_equal(a, b)
        elif fmt == "fp16":
            np.testing.assert_array_equal(a, b.astype(np.float16))
        else:
            peak = np.abs(b).max(-1, keepdims=True)
            assert np.all(np.abs(a - b) <= peak / 254 + 1e-7) and not np.array_equal(a, b)
    assert c.nbytes == {"fp32": 3 * 4 * 6 * 4, "fp16": 3 * 4 * 6 * 2, "q8": 3 * (4 * 6 + 4 * 4)}[fmt]


def test_torch_rows_are_held_on_the_host():
    torch = pytest.importorskip("torch")
    c = C.ImageCache(fmt="fp32", policy="head")
    c.put(k(1), VisionOut(torch.ones(2, 3, dtype=torch.bfloat16)))
    g = c.get(k(1)).rows
    assert isinstance(g, np.ndarray) and g.dtype == np.float32 and g.sum() == 6


def test_bounds_and_head_policy():
    c = C.ImageCache(max_items=2, max_bytes=0, policy="head")
    for i in (1, 2):
        c.put(k(i), out(seed=i))
    c.get(k(1))                                                                # 1 recently used: 2 goes first
    c.put(k(3), out(seed=3))
    assert c.get(k(2)) is None and c.get(k(1)) is not None and len(c) == 2 and c.stats["evicted"] == 1
    b = C.ImageCache(max_items=0, max_bytes=2 * 4 * 6 * 4, policy="head")      # room for 2 fp32 entries
    for i in (1, 2, 3):
        b.put(k(i), out(seed=i))
    assert len(b) == 2 and b.get(k(1)) is None and b.nbytes == 2 * 96
    big = C.ImageCache(max_items=1, max_bytes=10, policy="head")              # an entry over the budget alone: served from put(), not held (V1)
    assert big.put(k(9), out()).rows.shape == (4, 6) and big.get(k(9)) is None and big.nbytes == 0


def test_tail_policy_gives_up_the_end_of_the_prompt():
    c = C.ImageCache(max_items=3, max_bytes=0, policy="tail")
    for i in (9, 1, 2, 3):
        c.put(k(i), out(seed=i))                                               # 9 is no remembered prompt's: it goes first
    assert c.get(k(9)) is None
    c.note_order([k(1), k(2), k(3)])
    c.get(k(1)), c.get(k(2)), c.get(k(3))                                     # LRU would now evict 1, the head of the prompt
    c.put(k(4), out(seed=4))
    assert c.get(k(1)) is not None and c.get(k(2)) is not None and c.get(k(3)) is None
    h = C.ImageCache(max_items=3, max_bytes=0, policy="head")
    for i in (1, 2, 3):
        h.put(k(i), out(seed=i))
    h.note_order([k(1), k(2), k(3)])
    h.put(k(4), out(seed=4))
    assert h.get(k(1)) is None                                                 # the default: plain LRU, the head goes


def test_policy_and_format_validation():
    assert C.ImageCache().policy == "head"
    with pytest.raises(ValueError, match="q4"):
        C.ImageCache(fmt="q4", policy="head")


def pack(tmp_path, name="p", shard=b"w" * 10):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"image_token_id": TID, "vision_config": {
        "model_type": "kyojin_toy", "out_hidden_size": 8, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2}}))
    (d / "model.safetensors").write_bytes(shard)
    return str(d)


def test_disk_tier_survives_a_restart_and_never_crosses_packs(tmp_path):
    p = pack(tmp_path)
    fp = C.fingerprint(p)
    dd = tmp_path / "cache"
    disk = C.DiskTier(str(dd), 1 << 20, fp, log=lambda *a: None)
    c = C.ImageCache(max_items=1, max_bytes=0, fmt="q8", policy="head", disk=disk)
    o1, o2 = out(seed=1, ds=1), out(seed=2)
    c.put(k(1), o1)
    c.put(k(2), o2)                                                            # evicts 1 -> written
    assert c.stats["disk_writes"] == 1
    f = disk.path(k(1))
    assert f.exists() and stat.S_IMODE(f.stat().st_mode) == 0o600 and stat.S_IMODE(dd.stat().st_mode) == 0o700
    want = c.get(k(1))                                                         # back from disk (and into memory)
    assert c.stats["disk_hits"] == 1
    again = C.ImageCache(max_items=4, max_bytes=0, fmt="q8", policy="head", disk=C.DiskTier(str(dd), 1 << 20, C.fingerprint(p), log=print))
    g = again.get(k(1))                                                        # a new process, same pack
    np.testing.assert_array_equal(g.rows, want.rows)
    np.testing.assert_array_equal(g.deepstack[0], want.deepstack[0])
    assert g.deepstack_layers == (0,)
    other = pack(tmp_path, "p2")
    assert C.fingerprint(other) != fp
    os.utime(os.path.join(p, "model.safetensors"), (1, 1))
    assert C.fingerprint(p) != fp                                              # weights changed date: other rows
    x = C.ImageCache(policy="head", disk=C.DiskTier(str(dd), 1 << 20, C.fingerprint(other), log=print))
    assert x.get(k(1)) is None and x.stats["misses"] == 1


def test_disk_cap_trims_oldest_first_and_failures_are_soft(tmp_path):
    fp = "f" * 16
    disk = C.DiskTier(str(tmp_path / "d"), 1 << 20, fp, log=lambda *a: None)
    assert disk.put(k(9), C.to_entry(out(seed=9), "fp32"))
    one = disk.path(k(9)).stat().st_size                                       # one fp32 entry on disk, npz overhead included
    disk.path(k(9)).unlink()
    disk.max_bytes = 2 * one + one // 2
    for i in (1, 2, 3):
        assert disk.put(k(i), C.to_entry(out(seed=i), "fp32"))
        os.utime(disk.path(k(i)), (100 + i, 100 + i))
    assert not disk.path(k(1)).exists() and disk.path(k(3)).exists()
    assert sum(s for _, s, _ in disk.files()) <= disk.max_bytes and len(disk.files()) == 2
    disk.path(k(3)).write_bytes(b"not a zip")
    seen = []
    disk.log = seen.append
    assert disk.get(k(3)) is None and not disk.path(k(3)).exists() and "unreadable" in seen[0]
    (tmp_path / "ro").write_text("a file, not a dir")
    bad = C.DiskTier(str(tmp_path / "ro" / "x"), 1 << 20, fp, log=seen.append)
    c = C.ImageCache(max_items=1, max_bytes=0, policy="head", disk=bad)
    c.put(k(1), out())
    c.put(k(2), out())                                                         # the eviction write fails: no exception, tier off
    assert bad.ok is False and "disk tier off" in seen[-1] and c.get(k(2)) is not None

    full = C.DiskTier(str(tmp_path / "full"), 1 << 20, fp, log=seen.append)


    def enospc(*a, **kw):
        raise OSError(28, "No space left on device")
    import unittest.mock as um
    with um.patch.object(C.np, "savez", enospc):
        c = C.ImageCache(max_items=1, max_bytes=0, policy="head", disk=full)
        c.put(k(1), out())
        c.put(k(2), out())                                                     # a full disk: no exception, tier off, no .tmp left behind
    assert full.ok is False and "write" in seen[-1] and not list((tmp_path / "full").glob("*.tmp"))


def test_vision_uses_the_cache_and_the_server_flags(tmp_path):
    p = pack(tmp_path)
    ap = argparse.ArgumentParser()
    C.add_args(ap)
    a = ap.parse_args(["--image-cache-items", "1", "--image-cache-format", "fp16"])
    cache = C.from_args(a, p, log=lambda *x: None)
    assert cache.disk is None and cache.fmt == "fp16" and cache.max_items == 1 and cache.max_bytes == 1024 << 20
    b = C.from_args(ap.parse_args(["--image-cache-dir", str(tmp_path / "dd"), "--image-cache-dir-max-gb", "0.5"]), p)
    assert b.disk.max_bytes == 1 << 29 and b.disk.fp == C.fingerprint(p)

    class F:
        vision = None

    class E:
        vision_ok, vision_off = False, None
    f, e = F(), E()
    logs = []
    assert V.wire(f, e, p, "cpu", log=logs.append, cache=cache) is None and f.vision.cache is cache and "image cache" in logs[-1]
    v = f.vision
    r = np.random.default_rng(3)
    img1, img2 = r.integers(0, 256, (8, 8, 3), dtype=np.uint8), r.integers(0, 256, (8, 12, 3), dtype=np.uint8)
    p1 = v.plan(img1)
    first = v.rows(p1)
    v.rows(v.plan(img2))                                                       # evicts img1 (items 1)
    p1b = v.plan(img1.copy())
    assert p1b.key == p1.key and v.stats["encodes"] == 2
    np.testing.assert_array_equal(v.rows(p1b), first)                          # encoded again (no disk): same rows
    assert v.stats["encodes"] == 3
    v.rows(p1b)
    assert v.stats["encodes"] == 3 and v.stats["row_hits"] == 1 and first.dtype == np.float16
    ids, spans = v.expand([1, TID, 2, TID], [p1, v.plan(img2)])
    assert list(cache._orders.values())[-1] == [p1.key, v.plan(img2).key]     # the prompt order, for the tail policy


def test_main_wires_the_cache_on_both_paths():
    src = open(os.path.join(os.path.dirname(V.__file__), "..", "server", "__main__.py")).read()
    assert src.count("cache=image_cache.from_args(a, a.model)") == 2 and "image_cache.add_args(ap)" in src
    from kyojin_core.server import v1_flags
    assert [f for f in v1_flags.ROWS if f.startswith("--image-cache")] == []


def test_served_resend_hits_the_cache_with_the_same_tokens(tmp_path, monkeypatch):
    """BatchGraphEngine at one slot (CPU, rope-sensitive graph): an image re-sent in a second request is not encoded again and, with q8 rows, gives the same
    tokens as the first request (the first request already read the stored q8 rows)"""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.engine.fakes import collect
    from tests.vision.test_serve_wiring import VPool, W, toy_pack
    from tests.vision.test_mrope import TID as T
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    cache = C.ImageCache(fmt="q8", policy="head")
    v = V.load(toy_pack(tmp_path), "cpu", log=lambda *a: None, cache=cache)
    img = np.random.default_rng(7).integers(0, 256, (8, 12, 3), dtype=np.uint8)
    eng = BatchGraphEngine(VPool(W()), slots=1, ctx=256, log=lambda *a: None)
    eng.vision_ok = True
    eng.start()
    try:
        got = []
        for _ in range(2):
            ids, spans = v.expand([5, T, 7], [v.plan(img)])
            got.append(collect(eng.submit(ids, max_new=3, vl=spans, real_ids=v.real_ids(ids)))[0])
    finally:
        eng.stop()
    assert v.stats["encodes"] == 1 and cache.stats["hits"] >= 1 and got[0] == got[1]


def test_disk_tenure_protects_files_until_it_expires(tmp_path):
    disk = C.DiskTier(str(tmp_path / "t"), 1 << 20, "f" * 16, log=lambda *a: None, lock_s=3600)
    assert disk.put(k(9), C.to_entry(out(seed=9), "fp32"))
    one = disk.path(k(9)).stat().st_size
    disk.path(k(9)).unlink()
    disk._locked.clear()
    disk.max_bytes = 2 * one + one // 2
    assert disk.put(k(1), C.to_entry(out(seed=1), "fp32")) and disk.put(k(2), C.to_entry(out(seed=2), "fp32"))
    assert disk.put(k(3), C.to_entry(out(seed=3), "fp32")) is False             # both files tenured: the new picture waits
    assert disk.path(k(1)).exists() and disk.path(k(2)).exists() and not disk.path(k(3)).exists()
    disk._locked[disk.path(k(1)).name] = 0.0                                    # tenure of k1 ran out
    assert disk.put(k(3), C.to_entry(out(seed=3), "fp32"))
    assert not disk.path(k(1)).exists() and disk.path(k(2)).exists() and disk.path(k(3)).exists()
    disk.max_bytes = one + one // 2                                             # cap lowered under tenured files: tenure breaks, soonest expiry first
    disk.trim()
    assert len(disk.files()) == 1


def test_lock_s_flag_reaches_the_tier(tmp_path):
    ap = argparse.ArgumentParser()
    C.add_args(ap)
    a = ap.parse_args(["--image-cache-dir", str(tmp_path / "dd"), "--image-cache-dir-max-gb", "0.5", "--image-cache-dir-lock-s", "90"])
    assert C.from_args(a, pack(tmp_path), log=lambda *x: None).disk.lock_s == 90.0
