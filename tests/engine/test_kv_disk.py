"""Disk KV tier (engine/kv_disk.py) on CPU: codec round trip (bf16, bool, empty, shared identity, state objects over a template), the store
(restart = a new KvDisk on the same root, namespace isolation, root-wide LRU cap, atomic writes, corrupt / torn files skipped with a notice,
RO / OFF), and the torch gate: a SessionPool checkpoint written by ANOTHER PROCESS, restored into a fresh pool, gives next-token logits
bit-equal to a cold run on the same chunk path (qwen3_5 toy: GDN recurrent + full-attention KV; ERNIE-5.5 toy: SWA ring + pool + MLA)."""
import gc
import json
import os
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from kyojin_core.engine import kv_disk as K

HERE = os.path.dirname(__file__)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def _ids(n, seed=0):
    return np.random.default_rng(seed).integers(1, 60, n).tolist()


def _store(tmp_path, **kw):
    kw.setdefault("writer", False)
    kw.setdefault("block", 1)
    ns = kw.pop("ns", {"backend": "np", "model": "m"})
    return K.KvDisk(str(tmp_path), ns, **kw)


def test_engine_package_still_imports_no_framework():
    code = ("import sys\nimport kyojin_core.engine.kv_disk\n"
            "bad = [m for m in sys.modules if m.split('.')[0] in ('mlx', 'torch', 'mlx_lm')]\nassert not bad, bad\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-400:]


def test_digest_is_the_prefix_cache_key():
    from kyojin_core.engine.prefix_cache import prefix_digests
    ids = _ids(50)
    assert K.digest(ids, 37) == prefix_digests(ids, [10, 37])[1][1]


# ------------------------------------------------------------------------------------------------ codec
class Obj:
    def __init__(self):
        self.a = np.arange(6, dtype=np.float32).reshape(2, 3)
        self.n = 3
        self.w = "weights"                                   # SKIP_ATTRS: comes from the template


def test_codec_round_trip_numpy_objects_and_identity():
    shared = np.ones(4, np.int16)
    o = Obj()
    tree = {"x": shared, "y": (shared, [1, 2.5, "s", None, True]), "o": o, "e": np.zeros((0, 3), np.float16), 3: {"k": frozenset({1, 2})}}
    skel, blobs = K.encode(tree)
    tpl = Obj()
    tpl.w = "live weights"
    back = K.decode(json.loads(json.dumps(skel)), {n: r for n, r in blobs}, template={"o": tpl})
    assert back["x"] is back["y"][0] and np.array_equal(back["x"], shared)
    assert back["y"][1] == [1, 2.5, "s", None, True] and back[3]["k"] == frozenset({1, 2})
    assert np.array_equal(back["o"].a, o.a) and back["o"].n == 3 and back["o"].w == "live weights" and back["e"].shape == (0, 3)


def test_codec_refuses_unknown_leaves():
    class Slotted:
        __slots__ = ("a",)
    with pytest.raises(K.Unsupported):
        K.encode({"s": Slotted()})


def test_codec_torch_bf16_bool_scalar_exact():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    t = {"bf": torch.randn(3, 5, generator=g).to(torch.bfloat16), "b": torch.tensor([True, False]), "z": torch.tensor(2.5),
         "i": torch.arange(7, dtype=torch.int64), "e": torch.zeros(0, 4)}
    skel, blobs = K.encode(t)
    back = K.decode(skel, dict(blobs))
    for k, v in t.items():
        assert back[k].dtype == v.dtype and back[k].shape == v.shape and torch.equal(back[k], v), k


# ------------------------------------------------------------------------------------------------ store
def test_restart_reads_the_checkpoint_and_namespace_isolates(tmp_path):
    ids = _ids(40)
    d = _store(tmp_path)
    assert d.save(ids, 30, {"a": np.arange(30, dtype=np.float32)})
    d2 = _store(tmp_path)                                    # "restart": a new store on the same root
    assert d2.peek(ids) == 30 and d2.peek(ids[:30]) == 0     # a proper prefix only: one token is left to prefill
    n, tree, _ = d2.lookup(ids)
    assert n == 30 and np.array_equal(tree["a"], np.arange(30, dtype=np.float32))
    assert d2.peek(ids[:29] + [99] + ids[30:]) == 0          # another prefix: other digest
    for other in ({"backend": "np", "model": "m", "env": {"KYOJIN_KV_BITS": "4,4"}}, {"backend": "np", "model": "m", "ced": "ced1-m2-t8"},
                  {"backend": "np", "model": "m2"}):
        assert _store(tmp_path, ns=other).peek(ids) == 0


def test_namespace_follows_kv_bits_and_ced_env(monkeypatch):
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    monkeypatch.delenv("KYOJIN_CED", raising=False)
    a = K.namespace("np", None, 64)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    b = K.namespace("np", None, 64)
    monkeypatch.delenv("KYOJIN_KV_BITS")
    monkeypatch.setenv("KYOJIN_CED", "1")
    c = K.namespace("np", None, 64)
    assert len({json.dumps(x, sort_keys=True) for x in (a, b, c, K.namespace("np", None, 32))}) == 4


def test_namespace_follows_the_mla_latent_format(monkeypatch):
    """a q8 MLA latent checkpoint (kv/mla_q8: int8 codes + scales) and an fp16 one never share a namespace"""
    monkeypatch.delenv("KYOJIN_MLA_KV", raising=False)
    a = K.namespace("np", None, 64)
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    assert K.namespace("np", None, 64) != a


def test_namespace_follows_the_engine_identity(tmp_path, monkeypatch):
    """KV computed by another engine build (e.g. before a numerics fix) is never replayed: same pack + another engine -> another namespace
    (the old checkpoint simply misses), same engine -> the same one"""
    monkeypatch.setattr("kyojin_core.identity.build_sha", lambda: "aaaa1111")
    a, a2 = K.namespace("np", None, 64), K.namespace("np", None, 64)
    monkeypatch.setattr("kyojin_core.identity.build_sha", lambda: "bbbb2222")
    b = K.namespace("np", None, 64)
    assert a == a2 and a["engine"] == "aaaa1111" and b["engine"] == "bbbb2222" and a != b
    from kyojin_core.identity import build_sha
    assert K.engine_identity() == build_sha()                         # the value /health reports
    ids = _ids(40)
    assert _store(tmp_path, ns=a).save(ids, 30, {"a": np.arange(30, dtype=np.float32)})
    assert _store(tmp_path, ns=a2).peek(ids) == 30
    assert _store(tmp_path, ns=b).peek(ids) == 0


def test_engine_identity_hashes_the_sources_when_the_sha_names_no_exact_code(tmp_path, monkeypatch):
    for sha in ("unknown", "aaaa1111+dirty"):
        monkeypatch.setattr("kyojin_core.identity.build_sha", lambda sha=sha: sha)
        assert K.engine_identity() == f"{sha}+src-{K._sources_hash()}"
    src = tmp_path / "pkg"
    (src / "sub" / "__pycache__").mkdir(parents=True)
    (src / "sub" / "m.py").write_text("x = 1\n")
    (src / "sub" / "__pycache__" / "m.pyc").write_bytes(b"junk")
    (src / "notes.txt").write_text("ignored")
    h1 = K._sources_hash(str(src))
    (src / "sub" / "__pycache__" / "m.pyc").write_bytes(b"other")
    (src / "notes.txt").write_text("still ignored")
    assert K._sources_hash.__wrapped__(str(src)) == h1                # bytecode / non-source files do not count
    (src / "sub" / "m.py").write_text("x = 2\n")
    assert K._sources_hash.__wrapped__(str(src)) != h1                # an edit of a source does


def test_cap_is_enforced_lru_over_the_whole_root(tmp_path):
    rng = np.random.default_rng(0)
    big = lambda: rng.integers(0, 255, 100_000, dtype=np.uint8)   # ~100 KB per file, nothing shared
    d = _store(tmp_path, cap_bytes=350_000)
    other = _store(tmp_path, cap_bytes=350_000, ns={"backend": "np", "model": "other"})
    other.save(_ids(20, 9), 10, {"a": big()})
    keep = _ids(20, 0)
    d.save(keep, 10, {"a": big()})
    for s in range(1, 6):
        assert d.load(keep, 10) is not None                                     # a hit is a use: the first file stays young
        d.save(_ids(20, s), 10, {"a": big()})
    tot = sum(sz for _, _, sz in d._all_files())
    assert tot <= 350_000 and d.stats["evicted"] >= 3
    assert d.peek(keep) == 10                                # the used one survived
    assert not [f for f in os.listdir(other.dir) if f.endswith(K.SUFFIX)]   # the oldest file of the root (other namespace) went first


def test_a_file_over_the_cap_is_not_written(tmp_path):
    d = _store(tmp_path, cap_bytes=1000)
    assert not d.save(_ids(9), 5, {"a": np.zeros(5000, np.uint8)}) and d.stats["skipped_cap"] == 1 and not d.index


@pytest.mark.parametrize("damage", ["truncate", "flip", "garbage"])
def test_corrupt_file_is_skipped_with_a_notice(tmp_path, damage):
    ids = _ids(60)
    logs = []
    d = _store(tmp_path, log=logs.append)
    d.save(ids, 20, {"a": np.full(20, 1.0, np.float32)})
    d.save(ids, 40, {"a": np.full(40, 2.0, np.float32)})
    p = d.index[(40, K.digest(ids, 40).hex())]["path"]
    raw = bytearray(open(p, "rb").read())
    if damage == "truncate":
        raw = raw[:-7]
    elif False:
        raw = raw[:-7]
    elif damage == "flip":
        raw[-3] ^= 0xFF
    else:
        raw = bytearray(b"\x00garbage")
    open(p, "wb").write(raw)
    d2 = _store(tmp_path, log=logs.append)                   # restart: a garbage header is dropped by the scan, the others on load
    n, tree, _ = d2.lookup(ids)
    assert n == 20 and tree["a"][0] == 1.0                   # fell back to the shorter checkpoint
    assert not os.path.exists(p) and d2.stats["bad"] == 1 and any("dropping" in m for m in logs)


def test_partial_files_are_removed_at_start_and_writes_are_atomic(tmp_path, monkeypatch):
    d = _store(tmp_path)
    open(os.path.join(d.dir, ".dead" + K.TMP), "wb").write(b"x")
    _store(tmp_path)
    assert not [f for f in os.listdir(d.dir) if f.endswith(K.TMP)]
    calls = []
    real = os.replace
    monkeypatch.setattr(K.os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(K.os, "replace", lambda a, b: (calls.append("replace"), real(a, b)))
    d.save(_ids(9), 5, {"a": np.zeros(3)})
    assert calls == ["fsync", "replace", "fsync"]           # data synced before the name exists, then the directory (the rename is durable)


def test_ro_and_off(tmp_path, monkeypatch):
    ids = _ids(30)
    d = _store(tmp_path)
    d.save(ids, 10, {"a": np.zeros(2)})
    monkeypatch.setenv("KYOJIN_KV_DISK_RO", "1")
    assert not d.save(ids, 20, {"a": np.zeros(2)}) and d.peek(ids) == 10
    monkeypatch.delenv("KYOJIN_KV_DISK_RO")
    monkeypatch.setenv("KYOJIN_KV_DISK_OFF", "1")
    assert d.peek(ids) == 0 and not d.save(ids, 20, {"a": np.zeros(2)})
    assert K.from_env("mlx", None) is None


def test_background_writer_and_busy_skip(tmp_path):
    d = _store(tmp_path, writer=True)
    for s in range(4):
        d.save(_ids(20, s), 10, {"a": np.zeros(10)})
    d.flush()
    assert len(d.index) + d.stats["skipped_busy"] == 4 and len(d.index) >= 1
    d.close()


def test_busy_writer_refuses_before_the_host_copy(tmp_path, monkeypatch):
    d = _store(tmp_path, writer=True)
    monkeypatch.setattr(d, "_full", lambda size: size >= 80)          # the size is read from the arrays: 10 float64
    monkeypatch.setattr(K, "encode", lambda tree: pytest.fail("encoded a checkpoint the writer refuses"))
    assert not d.save(_ids(20), 10, {"a": [np.zeros(10)]})
    assert d.stats["skipped_busy"] == 1
    d.close()


def test_from_env_defaults_follow_v1(tmp_path, monkeypatch):
    for k in ("KYOJIN_KV_DISK", "KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_GIB", "KYOJIN_KV_DISK_BLOCK", "KYOJIN_KV_DISK_FLOOR_GIB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(K, "default_root", lambda: str(tmp_path / "def"))
    assert K.from_env("torch", None, log=lambda *a: None) is None                        # torch: only with a directory (V1 CUDA)
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path / "t0"))
    t0 = K.from_env("torch", None, log=lambda *a: None)
    assert t0.cap == 30 * K.GIB
    t0.close()
    monkeypatch.delenv("KYOJIN_KV_DISK")
    m = K.from_env("mlx", None, chunk=96, log=lambda *a: None)                            # MLX: on by default (V1 Mac)
    assert m.root == str(tmp_path / "def") and m.cap == 100 * K.GIB and m.block == 8256 and m.floor == 10 * K.GIB
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path / "t"))
    monkeypatch.setenv("KYOJIN_KV_DISK_GIB", "2")
    t = K.from_env("torch", None, log=lambda *a: None)
    assert t.cap == 2 * K.GIB and t.floor == 60 * K.GIB and t.min_tokens == 256
    for x in (m, t):
        x.close()


# ------------------------------------------------------------------------------------------------ torch gate (another process writes, this one restores)
CHILD = r"""
import sys, json
sys.path[:0] = [{root!r}, {tests!r}]
import torch
from tests.engine.test_kv_disk import _pool, _ids
from kyojin_core.engine import kv_disk as K
from kyojin_core.spec import state_iface as SI
kind, root, n, total, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
p = _pool(kind)
s = p.open()
ids = _ids(total, seed)
p.prefill(s, ids[:n])
SI.mark_prefix(p.sess[s], ids[:n])
p.prefill(s, ids[n:])                                       # the request goes on past the mark (state moves on), then decodes
t = int(p.sess[s]["logits"].argmax())
for _ in range(5):
    t = int(p.decode_round({{s: t}})[s].argmax())
p.sess[s]["ex"].rope_delta = -7                             # M-RoPE delta of an image prompt: written as a diagnostic, never restored
d = K.KvDisk(root, {{"backend": "torch", "model": kind}}, writer=True)
assert K.save_checkpoint(d, ids, n, lambda: (K.torch_dump(p.sess[s], n), None))
d.flush()
print(json.dumps(d.stats))
"""


def _pool(kind):
    import torch  # noqa: F401
    sys.path.insert(0, os.path.join(ROOT, "tests", "ernie55"))
    from kyojin_core.backends.torch_ref import TorchRef, new_state
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.sessions import SessionPool
    if kind == "qwen":
        from tests.graph.test_prefix_snapshot import QCFG, _qweights
        return SessionPool(build(QCFG, None), TorchRef(), _qweights(), new_state, max_ctx=512, max_sessions=1, chunk=16)
    import synth
    from kyojin_core.graph.builders import hc_hybrid as B55
    keep = B55.map_config
    B55.map_config = lambda c: None
    try:
        c = synth.config()
        g = build(c)
    finally:
        B55.map_config = keep

    def run(ex, ids, p0):
        import torch
        out = ex.run(tokens=torch.tensor(ids), pos=torch.arange(p0, p0 + len(ids)))["logits"]
        return out.reshape(-1, out.shape[-1])[-1]
    return SessionPool(g, TorchRef(), synth.weights(c), new_state, max_ctx=1024, max_sessions=1, run=run, chunk=96)


def _logits_after(p, s, ids, n_decode=6):
    lg = [p.sess[s]["logits"].clone() if p.sess[s].get("logits") is not None else None]
    t = int(p.sess[s]["logits"].argmax())
    toks = [t]
    for _ in range(n_decode):
        out = p.decode_round({s: t})[s]
        lg.append(out.clone())
        t = int(out.argmax())
        toks.append(t)
    return lg, toks


@pytest.mark.parametrize("kind,n,total", [("qwen", 40, 57), ("ernie", 300, 330)])
def test_torch_restart_restore_is_bitwise_the_cold_run(tmp_path, kind, n, total):
    torch = pytest.importorskip("torch")
    r = subprocess.run([sys.executable, "-c", CHILD.format(root=ROOT, tests=os.path.join(ROOT, "tests")), kind, str(tmp_path), str(n), str(total), "3"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-1500:]
    assert json.loads(r.stdout.strip().splitlines()[-1])["saved"] == 1
    ids = _ids(total, 3)
    d = K.KvDisk(str(tmp_path), {"backend": "torch", "model": kind}, writer=False)
    p = _pool(kind)
    s = p.open()
    assert K.pool_restore(d, p, s, ids, 0) == n and p.sess[s]["pos"] == n and p.sess[s]["psnap"][0] == ids[:n]
    assert getattr(p.sess[s]["ex"], "rope_delta", 0) == 0 and "rope_delta" not in p.sess[s]   # the next request sets the delta, not the file
    p.prefill(s, ids[n:])
    got = _logits_after(p, s, ids)
    cold = _pool(kind)
    cs = cold.open()
    cold.prefill(cs, ids[:n])                                # the cold run on the same chunk path (the engine splits its prefill at the mark)
    cold.prefill(cs, ids[n:])
    ref = _logits_after(cold, cs, ids)
    assert got[1] == ref[1]
    for a, b in zip(got[0], ref[0]):
        assert torch.equal(a, b)
    assert d.stats["hits"] == 1
    assert d.load(ids, n)[0]["__diag__"] == {"rope_delta": -7}           # kept in the file as a diagnostic
    logs = []
    p2 = _pool(kind)
    s2 = p2.open()
    assert K.pool_restore(d, p2, s2, ids, 0, log=logs.append, rope_delta=-7) == n and len(logs) == 1 and "restored" in logs.pop()   # same delta as the request: silent
    p3 = _pool(kind)
    s3 = p3.open()
    assert K.pool_restore(d, p3, s3, ids, 0, log=logs.append, rope_delta=0) == n                 # differs: logged, restore still served
    assert d.stats["rope_mismatch"] == 1 and "rope delta mismatch" in logs[0] and getattr(p3.sess[s3]["ex"], "rope_delta", 0) == 0


def test_torch_restore_refuses_a_foreign_tree_and_resets():
    pytest.importorskip("torch")
    p = _pool("qwen")
    s = p.open()
    ids = _ids(30, 1)
    p.prefill(s, ids)
    assert not K.torch_restore(p.sess[s], {"nope": None}, ids, 20)
    SI = pytest.importorskip("kyojin_core.spec.state_iface")
    assert K.torch_dump(p.sess[s], 20) is None               # no mark at 20: nothing to dump
    SI.mark_prefix(p.sess[s], ids)
    assert K.torch_dump(p.sess[s], 30) is not None


def test_row_counter_slots_static_and_append_kv_round_trip(tmp_path):
    """StaticKV {kk, vv, n} and AppendKV {k, n} (tag n): rows < n come from the live state after the request moved on; the restored slot holds
    exactly those rows, n, and room past n (clone_prefix sizes it)"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.spec import state_iface as SI
    g = torch.Generator().manual_seed(0)
    kk, vv, k = torch.randn(2, 16, 4, generator=g), torch.randn(2, 16, 4, generator=g), torch.randn(16, 3, generator=g)
    sess = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "kk": kk.clone(), "vv": vv.clone(), "n": 5},
                                         "b": {"spec": {"kind": "kv"}, "k": k.clone(), "n": 5}}), "pos": 5}
    ids = _ids(20, 4)
    SI.mark_prefix(sess, ids[:5])
    assert {v[0] for v in sess["psnap"][1].values()} == {"n"}
    st = sess["ex"].state
    st["a"]["kk"][:, 5:9] = 7.0
    st["a"]["n"] = st["b"]["n"] = 9                         # decoded past the mark
    d = _store(tmp_path, ns={"backend": "torch", "model": "rows"})
    assert d.save(ids, 5, K.torch_dump(sess, 5))
    n, tree, _ = _store(tmp_path, ns={"backend": "torch", "model": "rows"}).lookup(ids)
    fresh = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "max_ctx": 16}, "b": {"spec": {"kind": "kv"}, "max_ctx": 16}}), "pos": 0}
    assert n == 5 and K.torch_restore(fresh, tree, ids, 5)
    a, b = fresh["ex"].state["a"], fresh["ex"].state["b"]
    assert a["n"] == 5 and b["n"] == 5 and fresh["pos"] == 5 and fresh["psnap"][0] == ids[:5]
    assert torch.equal(a["kk"][:, :5], kk[:, :5]) and torch.equal(a["vv"][:, :5], vv[:, :5]) and a["kk"].shape[1] > 5
    assert torch.equal(b["k"][:5], k[:5])


@pytest.mark.parametrize("n", [5, 40])
def test_window_ring_round_trip(tmp_path, n):
    """a sliding-window ring (row = position % cap) is checkpointed as the window rows before the mark: same keys at the same positions after a
    restore, in the session's own buffers when they fit; no checkpoint once the request wrote over the window"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.engine import kv_ring as R
    from kyojin_core.spec import state_iface as SI
    win, g = 8, torch.Generator().manual_seed(0)
    k, v = torch.randn(n + 1200, 2, 4, generator=g), torch.randn(n + 1200, 2, 4, generator=g)
    st = {"spec": {"kind": "kv"}}
    R.alloc_static_kv(st, torch, 2, 4, n, win, True, "cpu", k.dtype)
    R.write_window_kv(st, torch, k[:n], v[:n], 0, win, True)
    sess, ids = {"ex": SimpleNamespace(rope_delta=0, state={"a": st}), "pos": n}, _ids(60, 4)
    SI.mark_prefix(sess, ids[:n])
    R.write_window_kv(st, torch, k[n:n + 3], v[n:n + 3], n, win, True)
    sess["pos"] = n + 3                                     # decoded past the mark
    ns = {"backend": "torch", "model": f"ring{n}"}
    assert _store(tmp_path, ns=ns).save(ids, n, K.torch_dump(sess, n))
    got, tree, _ = _store(tmp_path, ns=ns).lookup(ids)
    fresh = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "max_ctx": 16}}), "pos": 0}
    for _ in range(2):                                      # a new session, then a second restore over its own buffers
        assert got == n and K.torch_restore(fresh, tree, ids, n)
        a = fresh["ex"].state["a"]
        buf = a["kk"]
        kk, vv, pos = R.ring_step_rows(a, torch, k[n:n + 2], v[n:n + 2], torch.arange(n, n + 2), win)
        ok = pos >= 0
        assert torch.equal(kk[:, ok].transpose(0, 1), k[pos[ok]]) and torch.equal(vv[:, ok].transpose(0, 1), v[pos[ok]]) and int(ok.sum()) == min(n, win - 1) + 2
    assert K.torch_restore(fresh, tree, ids, n) and fresh["ex"].state["a"]["kk"] is buf
    R.write_window_kv(st, torch, k[n + 3:n + 1100], v[n + 3:n + 1100], n + 3, win, True)
    sess["pos"] = n + 1100
    assert K.torch_dump(sess, n) is None


def test_restore_into_a_fresh_session_lands_on_the_pool_device(tmp_path):
    """a session opened for a disk hit holds no tensor yet (no device to read): the tree must go to the pool's device, not stay on the CPU
    (q27 32 users: every restore into a new session died in a Triton kernel on a CPU pointer)"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.spec import state_iface as SI
    g = torch.Generator().manual_seed(0)
    kk, vv = torch.randn(2, 16, 4, generator=g), torch.randn(2, 16, 4, generator=g)
    sess = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "kk": kk.clone(), "vv": vv.clone(), "n": 5}}), "pos": 5}
    ids = _ids(20, 4)
    SI.mark_prefix(sess, ids[:5])
    d = _store(tmp_path, ns={"backend": "torch", "model": "fresh_dev"})
    assert d.save(ids, 5, K.torch_dump(sess, 5))
    n, tree, _ = _store(tmp_path, ns={"backend": "torch", "model": "fresh_dev"}).lookup(ids)
    fresh = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "max_ctx": 16}}), "pos": 0}
    assert n == 5 and K.torch_restore(fresh, tree, ids, 5, device="meta")
    assert fresh["ex"].state["a"]["kk"].device.type == "meta"


# ------------------------------------------------------------------------------------------------ page store: deltas, deps, pins
def _chain_tree(n, rng_kv, rec):
    """a 128K-like state at n tokens: row-first KV (only grows) + a fixed-size recurrent state that changes every block"""
    return {"kv": rng_kv[:n], "pos": np.arange(n, dtype=np.int64), "rec": rec}


def test_bytes_written_over_a_16_block_chain_are_about_the_final_state(tmp_path):
    """Chef gate: an N-block prompt checkpointed every block writes <= 1.2 x the final state (each file = its new rows + the O(1) states)"""
    N, B, row = 16, 64, 512                                  # 16 blocks of 64 tokens, 512-byte rows: KV 512 KiB at the end
    rng = np.random.default_rng(0)
    kv = rng.integers(0, 255, (N * B, row), dtype=np.uint8)
    ids = _ids(N * B + 1, 5)
    d = _store(tmp_path / "chain", block=B, page=4096)
    for k in range(1, N + 1):
        assert d.save(ids, k * B, _chain_tree(k * B, kv, rng.standard_normal(256).astype(np.float32)))   # 1 KiB recurrent state
    fresh = _store(tmp_path / "fresh", block=B, page=4096)
    final = _chain_tree(N * B, kv, rng.standard_normal(256).astype(np.float32))
    fresh.save(ids, N * B, final)
    ratio = d.stats["bytes_saved"] / fresh.stats["bytes_saved"]
    assert ratio <= 1.2, ratio
    for k in (1, 7, 16):                                     # every checkpoint of the chain still loads exactly
        tree, _ = _store(tmp_path / "chain", block=B, page=4096).load(ids, k * B)
        assert np.array_equal(tree["kv"], kv[:k * B]) and tree["pos"][-1] == k * B - 1


def test_block_hysteresis(tmp_path):
    ids = _ids(400, 6)
    d = _store(tmp_path, block=100)
    assert d.save(ids, 120, {"a": np.zeros(3)})
    assert not d.save(ids, 180, {"a": np.ones(3)}) and d.stats["skipped_block"] == 1     # grew by 60 < 100: the chain is not rewritten
    assert d.save(ids, 220, {"a": np.ones(3)})
    assert d.save(_ids(400, 7), 150, {"a": np.ones(3)})                                    # another chain is not held back


@pytest.mark.parametrize("kind,step,turns", [("qwen", 96, 4), ("ernie", 160, 4)])
def test_toy_chain_writes_only_deltas(tmp_path, kind, step, turns):
    """a session that grows turn after turn (a chat): the files after the first hold only the new rows, the O(1) states (recurrent / ring /
    pool heads) and at most one partial page per growing array; every checkpoint restores exactly what a fresh dump holds"""
    pytest.importorskip("torch")
    from kyojin_core.spec import state_iface as SI
    P = 512
    p = _pool(kind)
    s = p.open()
    ids = _ids(step * turns + 1, 8)
    d = _store(tmp_path / "chain", block=step, page=P)
    prev, delta = None, 0
    for k in range(1, turns + 1):
        p.prefill(s, ids[(k - 1) * step:k * step])
        SI.mark_prefix(p.sess[s], ids[:k * step])
        assert K.save_checkpoint(d, ids, k * step, lambda: (K.torch_dump(p.sess[s], k * step), None))
        tree = K.torch_dump(p.sess[s], k * step)
        cur = {n: r.tobytes() for n, r in K.encode(tree)[1]}
        if prev is not None:                                 # the delta of this turn: appended bytes (+ the partial page) or the whole changed array
            for n, b in cur.items():
                a = prev.get(n, b"")
                delta += (len(b) - len(a) + P) if (b[:len(a)] == a and len(b) >= len(a)) else (0 if a == b else len(b) + P)
            delta += 8192                                    # header (skeleton + page lists)
        prev = cur
    fresh = _store(tmp_path / "fresh", page=P)
    fresh.save(ids, turns * step, tree)
    bound = fresh.stats["bytes_saved"] + delta
    assert d.stats["bytes_saved"] <= bound, (d.stats["bytes_saved"], bound)
    assert d.stats["pages_shared"] > 0
    n, back, _ = _store(tmp_path / "chain", block=step, page=P).lookup(ids)
    assert n == turns * step
    _, b2 = K.encode(back)
    _, b1 = K.encode(tree)
    assert [r.tobytes() for _, r in b1] == [r.tobytes() for _, r in b2]


def test_eviction_keeps_files_that_others_read_and_pins_short_roots(tmp_path):
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, 40_000, dtype=np.uint8)
    ids = _ids(100, 2)
    d = _store(tmp_path, block=30, page=4096, cap_bytes=10**9)
    d.save(ids, 60, {"a": base})                             # parent
    d.save(ids, 99, {"a": np.concatenate([base, rng.integers(0, 255, 4096, dtype=np.uint8)])})   # child: reads the parent's pages
    parent, child = d.index[(60, K.digest(ids, 60).hex())]["path"], d.index[(99, K.digest(ids, 99).hex())]["path"]
    assert d.index[(99, K.digest(ids, 99).hex())]["deps"] == [parent]
    os.utime(parent, (1, 1))                                 # the parent looks oldest
    short = _ids(30, 3)
    d.save(short, 10, {"a": rng.integers(0, 255, 30_000, dtype=np.uint8)})   # a short root (n < block): pinned
    sp = d.index[(10, K.digest(short, 10).hex())]["path"]
    os.utime(sp, (0, 0))
    d.cap = os.path.getsize(sp) + os.path.getsize(parent) + os.path.getsize(child) - 1
    d._evict()
    assert os.path.exists(sp) and os.path.exists(parent) and not os.path.exists(child)    # the child (a leaf) went, not the files it read
    n, tree, _ = d.lookup(ids)
    assert n == 60 and np.array_equal(tree["a"], base)


def test_a_bad_shared_page_drops_its_readers_and_falls_back(tmp_path):
    ids = _ids(100, 4)
    logs = []
    rng = np.random.default_rng(2)
    base = rng.integers(0, 255, 8192, dtype=np.uint8)
    d = _store(tmp_path, block=10, page=4096, log=logs.append)
    d.save(ids, 20, {"a": np.zeros(4, np.float32)})
    d.save(ids, 50, {"a": base})
    d.save(ids, 80, {"a": np.concatenate([base, base[:100]])})
    other = _ids(100, 40)
    d.save(other, 60, {"b": base})                           # another chain whose pages all live in the 50 file
    p50 = d.index[(50, K.digest(ids, 50).hex())]["path"]
    raw = bytearray(open(p50, "rb").read())
    raw[-10] ^= 0xFF                                          # a page the 80 checkpoint reads too
    open(p50, "wb").write(raw)
    d2 = _store(tmp_path, block=10, page=4096, log=logs.append)
    assert d2.peek(other) == 60
    n, tree, _ = d2.lookup(ids)
    assert n == 20 and any("dropping" in m for m in logs)
    assert d2.peek(other) == 0                                # its reader in another chain is gone with it (not offered, then failed)
    assert not [f for f in os.listdir(d.dir) if f.startswith(("000000050", "000000080"))]


def test_static_kv_dump_only_appends_bytes_when_the_prefix_grows():
    """StaticKV [H, cap, D] is dumped row-first: the bytes of a longer prefix start with those of a shorter one (page dedupe across turns)"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.spec import state_iface as SI
    g = torch.Generator().manual_seed(1)
    kk, vv = torch.randn(3, 32, 4, generator=g), torch.randn(3, 32, 4, generator=g)
    sess = {"ex": SimpleNamespace(rope_delta=0, state={"a": {"spec": {"kind": "kv"}, "kk": kk, "vv": vv, "n": 5}}), "pos": 5}
    ids = _ids(32, 4)
    out = []
    for n in (5, 13):
        sess["ex"].state["a"]["n"] = n
        SI.mark_prefix(sess, ids[:n])
        out.append({name: r.tobytes() for name, r in K.encode(K.torch_dump(sess, n))[1]})
    grow = [name for name in out[1] if len(out[1][name]) > len(out[0][name])]
    assert len(grow) == 2 and all(out[1][name].startswith(out[0][name]) for name in grow)


class _Vfs:
    def __init__(self, free):
        self.f_bavail, self.f_frsize = free, 1


def test_floor_skip_is_said_once_and_at_start(tmp_path, monkeypatch):
    """the RTX gate (rocm-apu, 43 GiB free < the 60 GiB torch floor) wrote nothing and said nothing: now the skip and the startup state are logged"""
    logs = []
    monkeypatch.setattr(K.os, "statvfs", lambda p: _Vfs(43 * K.GIB))
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path))
    monkeypatch.delenv("KYOJIN_KV_DISK_FLOOR_GIB", raising=False)
    monkeypatch.delenv("KYOJIN_KV_DISK_OFF", raising=False)
    d = K.from_env("torch", None, log=logs.append)
    d.close()
    assert any("WARNING 43 GiB free" in m and "60 GiB floor" in m for m in logs), logs
    d = _store(tmp_path, floor_bytes=60 * K.GIB, log=logs.append)
    for s in range(3):
        d.save(_ids(20, s), 10, {"a": np.zeros(8)})
    said = [m for m in logs if "not written: 43 GiB free" in m]
    assert d.stats["skipped_floor"] >= 3 and len(said) == 1 and "KYOJIN_KV_DISK_FLOOR_GIB" in said[0]
    assert not list(tmp_path.rglob("*" + K.SUFFIX))
    monkeypatch.setattr(K.os, "statvfs", lambda p: _Vfs(500 * K.GIB))
    assert d.save(_ids(20, 7), 10, {"a": np.zeros(8)}) and K.from_env("torch", None, log=logs.append) is not None
    assert sum("WARNING" in m for m in logs) == 1                       # enough space: no startup warning


def test_cap_skip_is_said(tmp_path):
    logs = []
    d = _store(tmp_path, cap_bytes=1000, log=logs.append)
    d.save(_ids(9), 5, {"a": np.zeros(5000, np.uint8)})
    assert any("over the cap" in m and "skipped_cap=1" in m for m in logs), logs


# ------------------------------------------------------------------------------------------------ DS4.1 MLX state objects (Mac gate, 32K restart)
class SharedCache:                                          # MlaDsaCache-like: shared by every attention layer
    def __init__(self):
        self.k = np.zeros((0, 4), np.float16)


class AttnState:                                            # MlaDsaState-like: spec (config) + attn (lazy kernel, None until the first run)
    def __init__(self, spec, cache):
        self.spec, self.layer, self.n, self.attn, self.cache = spec, spec["layer"], 0, None, cache


class EngramState:                                          # QkEngramState-like: the RowMap holds the token history
    def __init__(self, spec):
        self.spec, self.rowmap, self._prepared = spec, None, None


def _ds_state(rowmap_cls=None, fed=()):
    cache = SharedCache()
    st = {"kv0": AttnState({"layer": 0, "fn": len}, cache), "kv1": AttnState({"layer": 1, "fn": len}, cache), "ng0": EngramState({"engram": 1})}
    if fed:
        for a in ("kv0", "kv1"):
            st[a].attn, st[a].n = (lambda x: x), len(fed)       # the kernel object of a run (never written)
        cache.k = np.arange(len(fed) * 4, dtype=np.float16).reshape(-1, 4)
        st["ng0"].rowmap = rowmap_cls()
        st["ng0"].rowmap(list(fed))
    return st


def _rowmap_cls():
    ER = pytest.importorskip("kyojin_core.ext.mlx.engram_rows")
    spec = ER.EngramSpec((2,), (11, 13), 3, 64, 2, 4, 0, 32)

    def make():
        return ER.RowMap(spec, np.arange(64) % 32)
    return make, ER


def test_ds_objects_restore_over_an_empty_template_with_the_engram_history():
    """the owner DS4.1 restart: every kvN / ngramN member 'kept' while the EMPTY snapshot (the template) holds attn = None and rowmap = None.
    The lazy kernel comes back as None (rebuilt on the next run), the token history of the RowMap is state and comes back exactly."""
    make, ER = _rowmap_cls()
    fed = _ids(37, 2)
    live, empty = _ds_state(make, fed), _ds_state()
    skel, blobs = K.encode(live)
    back = K.decode(json.loads(json.dumps(skel)), dict(blobs), template=empty)
    assert back["kv0"].attn is None and back["kv0"].spec is empty["kv0"].spec and back["kv0"].n == 37
    assert back["kv0"].cache is back["kv1"].cache and np.array_equal(back["kv1"].cache.k, live["kv1"].cache.k)
    rm = back["ng0"].rowmap
    assert isinstance(rm, ER.RowMap) and np.array_equal(rm.history, live["ng0"].rowmap.history) and rm.spec == live["ng0"].rowmap.spec
    nxt = _ids(5, 9)
    assert np.array_equal(rm(nxt, start_pos=37), live["ng0"].rowmap(nxt, start_pos=37))    # the next engram rows equal the live state's


def test_a_kept_member_without_any_template_is_still_refused():
    st = _ds_state()
    skel, blobs = K.encode(st)
    with pytest.raises(ValueError, match=r"AttnState\.spec: a kept .*no template"):
        K.decode(skel, dict(blobs))


def test_ds_objects_through_the_store_after_a_restart(tmp_path):
    make, _ = _rowmap_cls()
    ids = _ids(60, 4)
    d = _store(tmp_path)
    assert d.save(ids, 40, _ds_state(make, ids[:40]))
    n, tree, _ = _store(tmp_path).lookup(ids, template=_ds_state())
    assert n == 40 and len(tree["ng0"].rowmap.history) == 40 and tree["kv0"].attn is None


# ------------------------------------------------------------------------------------------------ restore in place (RTX Q27 P0: captured CUDA graphs)
class _Ex:
    rope_delta = 0                                        # Executor default

    def __init__(self, state):
        self.state = state


def _served_states(seed, cap=64, n=None):
    """the slot layouts of the served Qwen3.5 on CUDA: static fp16 GQA KV {kk, vv, n} (backend static_kv_ok), the packed k4v4 store
    {kk, vv, sk, sv, _kvx, _kvpage, _kvfmt, n} (kv/qc_static.alloc) and a recurrent GDN slot; n = rows written"""
    import torch
    import kyojin_core.kv.qc_static  # noqa: F401  (registers the packed_kv state kind, as the CUDA backend import does)
    g = torch.Generator().manual_seed(seed)
    r = lambda *s, dt=torch.float16: torch.randn(*s, generator=g).to(dt)
    st = {"kv": {"spec": {"kind": "kv"}, "kk": r(2, cap, 8), "vv": r(2, cap, 8), "n": n or 0},
          "pk": {"spec": {"kind": "kv"}, "kk": torch.randint(-2 ** 31, 2 ** 31 - 1, (1, cap, 4), generator=g, dtype=torch.int32),
                 "vv": torch.randint(-2 ** 31, 2 ** 31 - 1, (1, cap, 4), generator=g, dtype=torch.int32), "sk": r(1, cap, 1), "sv": r(1, cap, 1),
                 "_kvx": ("sk", "sv"), "_kvpage": 256, "_kvfmt": (4, 4), "n": n or 0},
          "rec": {"spec": {"kind": "recurrent"}, "S": r(4, 8, 8, dt=torch.float32), "hist": r(3, 64, dt=torch.float32)}}
    return st


def test_disk_restore_writes_into_the_live_buffers_like_the_ram_path():
    """RTX Q27 16K: disk-restored text != cold from the 2nd token. GraphDecode replays a CUDA graph captured on the session's KV buffers and
    recaptures only when a capacity changes (graph_decode._caps); a restore that swaps kk / vv / sk / sv for new tensors of the same capacity
    leaves the graph reading the old ones. The RAM path restores in place (tag n = set n). Here a 'graph' holds the buffers of a warmed-up
    session; after torch_restore those very tensors must hold the checkpoint rows, and nothing else may be replaced."""
    torch = pytest.importorskip("torch")
    from kyojin_core.spec import state_iface as SI
    ids = _ids(40, 7)
    n = 29                                                                   # not a chunk / page multiple
    src = _served_states(1, n=n)
    sess = {"ex": _Ex(src), "pos": 40}
    snaps = SI.snapshot_prefix(src)
    assert snaps is not None and snaps["kv"] == ("n", n) and snaps["pk"] == ("n", n) and snaps["rec"][0] == "inplace"
    sess["psnap"] = (list(ids[:n]), snaps)
    for k in ("kv", "pk"):                                                  # the request decoded past the mark: rows >= n move, the KV counter too
        src[k]["kk"][:, n:] = 0
        src[k]["n"] = 40
    tree = torch_tree = K.torch_dump(sess, n)
    skel, blobs = K.encode(torch_tree)
    tree = K.decode(json.loads(json.dumps(skel)), dict(blobs))               # through the file codec
    live = _served_states(2, n=33)                                           # the new server's session after warm-up: its own buffers, other content
    graph = {k: {a: v for a, v in st.items() if hasattr(v, "shape")} for k, st in live.items()}   # what a captured graph points at
    dst = {"ex": _Ex(live), "pos": 0}
    assert K.torch_restore(dst, tree, ids, n)
    for name, bufs in graph.items():
        for a, t in bufs.items():
            assert live[name][a] is t, f"{name}.{a} replaced: a captured graph would read the old buffer"
    for k in ("kv", "pk"):
        assert live[k]["n"] == n
        for a in ("kk", "vv", "sk", "sv"):
            if a in live[k]:
                assert torch.equal(graph[k][a][:, :n], _served_states(1, n=n)[k][a][:, :n]), (k, a)
    ref = _served_states(1, n=n)["rec"]
    assert torch.equal(graph["rec"]["S"], ref["S"]) and torch.equal(graph["rec"]["hist"], ref["hist"])
    assert live["pk"]["_kvfmt"] == (4, 4) and dst["pos"] == n and dst["psnap"][0] == ids[:n]


def test_disk_restore_still_allocates_when_the_buffers_cannot_take_the_rows():
    """a fresh session without KV buffers (or a smaller capacity: the graph key changes, it recaptures): the restore allocates as before"""
    torch = pytest.importorskip("torch")
    from kyojin_core.spec import state_iface as SI
    ids = _ids(40, 8)
    n = 29
    src = _served_states(3, n=n)
    sess = {"ex": _Ex(src), "psnap": (list(ids[:n]), SI.snapshot_prefix(src))}
    tree = K.torch_dump(sess, n)
    live = _served_states(4, cap=16)                                         # capacity 16 < 29 rows
    for k in ("kv", "pk"):
        live[k]["n"] = 0
    dst = {"ex": _Ex(live)}
    assert K.torch_restore(dst, tree, ids, n)
    assert live["kv"]["kk"].shape[1] >= n and live["kv"]["n"] == n
    assert torch.equal(live["kv"]["kk"][:, :n], _served_states(3, n=n)["kv"]["kk"][:, :n])


# ------------------------------------------------------------------------------------------------ draft head across a restore (RTX Q27: plain decode after a disk hit)
def _heads():
    pytest.importorskip("torch")
    from kyojin_core.spec.heads import mtp_gqa as QM
    from tests.spec.test_m18_edges import CFG, CatRef, D, run_request, weights
    W = weights()
    mk = lambda: QM.PackMTPDrafter(QM.PackMTPHead(CatRef("cpu"), W, CFG), depth=3, graph=False)
    return mk, D, run_request


def _served_request(mk, D, run_request, n=6, total=12, seed=2):
    """a drafter after one served request whose prompt mark is at n (its KV holds every committed row, h_{n-1} saved at the mark)"""
    import torch
    g = torch.Generator().manual_seed(seed)
    ids, h = torch.randint(0, 40, (total,), generator=g).tolist(), torch.randn(total, D, generator=g)
    src = mk()
    run_request(src, ids, h, mark=n)
    return src, ids


def _same_drafter(a, b, ids, n):
    import torch
    ka, kb = a.m.state["kv"], b.m.state["kv"]
    assert set(ka) == set(kb)
    for k in ka:
        if hasattr(ka[k], "shape"):
            assert torch.equal(ka[k], kb[k]), k
        else:
            assert ka[k] == kb[k], k
    assert (a.mv, a.ids) == (b.mv, b.ids) and torch.equal(a.pend[0], b.pend[0])
    assert a.can_reuse_prefix(ids, n) and b.can_reuse_prefix(ids, n)
    assert a.propose(3) == b.propose(3)


def test_drafter_from_disk_equals_the_ram_clone():
    """the head rebuilt from a checkpoint (dump -> file codec -> restore) is bitwise the RAM hit's clone_from of the live drafter: same head
    KV rows, mn, saved hidden state, same drafts"""
    import types
    mk, D, run_request = _heads()
    src, ids1 = _served_request(mk, D, run_request)
    n = 6
    ids2 = ids1[:n] + [1, 2, 3]
    ram = mk()
    assert ram.clone_from(src, ids2, n)
    payload = K.drafter_dump({"dr": src}, ids1[:n])
    assert payload is not None and payload["n"] == n and payload["state"]["kv"]["kk"].shape[1] == n - 1
    skel, blobs = K.encode(payload)
    payload = K.decode(json.loads(json.dumps(skel)), dict(blobs))
    sess = {}
    assert K.drafter_restore(sess, types.SimpleNamespace(spec_head=(mk, None)), payload, ids2, n)
    _same_drafter(sess["dr"], ram, ids2, n)


def test_drafter_restores_into_the_decoder_head_of_a_graph_engine_session():
    import types
    mk, D, run_request = _heads()
    src, ids1 = _served_request(mk, D, run_request, seed=4)
    n = 6
    ids2 = ids1[:n] + [7, 7]
    head = mk()
    sess = {"gspec": types.SimpleNamespace(dr=head, disk_drafter=lambda: head)}
    assert K.drafter_restore(sess, types.SimpleNamespace(spec_head=None), K.drafter_dump({"dr": src}, ids1[:n]), ids2, n)
    assert "dr" not in sess and sess["gspec"].dr is head and head.can_reuse_prefix(ids2, n)
    ram = mk()
    ram.clone_from(src, ids2, n)
    _same_drafter(head, ram, ids2, n)


def test_no_mark_the_head_payload_is_the_verified_tap_and_the_checkpoint_saves(tmp_path):
    """no mark at n: the drafter holds the verified tap of
    row n - 1, so the payload is the one its RAM clone would take"""
    import types
    mk, D, run_request = _heads()
    import torch
    src = mk()
    g = torch.Generator().manual_seed(5)
    ids = torch.randint(0, 40, (12,), generator=g).tolist()
    run_request(src, ids, torch.randn(12, D, generator=g))
    payload = K.drafter_dump({"dr": src}, ids[:6])
    ids2 = ids[:6] + [1, 2, 3]
    ram = mk()
    assert ram.clone_from(src, ids2, 6)
    sess = {}
    assert K.drafter_restore(sess, types.SimpleNamespace(spec_head=(mk, None)), payload, ids2, 6)
    _same_drafter(sess["dr"], ram, ids2, 6)


def test_pool_restore_after_a_restart_gives_the_slot_its_drafter(tmp_path):
    """the served flow: pool_end_of_request of a session with a drafter (BatchGraphEngine keeps it in sess['dr']), a NEW store and pool (restart),
    pool_restore -> sess['dr'] is the RAM-equivalent drafter, so _init_slot_dr reuses it (no 'a slot has no drafter' plain decode)"""
    import types
    from kyojin_core.spec import state_iface as SI
    mk, D, run_request = _heads()
    src, ids = _served_request(mk, D, run_request, seed=6)
    n = 6
    trunk = _served_states(1, n=n)
    sess = {"ex": _Ex(trunk), "psnap": (list(ids[:n]), SI.snapshot_prefix(trunk)), "dr": src, "pos": len(ids)}
    d = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "mtp"}, writer=False)
    assert K.pool_end_of_request(d, types.SimpleNamespace(sess={0: sess}), 0)
    d2 = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "mtp"}, writer=False)
    pool = types.SimpleNamespace(sess={0: {"ex": _Ex(_served_states(2, n=0))}}, dev=None, decoder=lambda sid: None, spec_head=(mk, None))
    nxt = ids[:n] + [9, 9, 9]
    assert K.pool_restore(d2, pool, 0, nxt, 0) == n
    dr = pool.sess[0].get("dr")
    assert dr is not None and d2.stats.get("drafter_restored") == 1
    assert dr.reuse_prefix(nxt, n)                                          # what _init_slot_dr does with a kept drafter
    ram = mk()
    ram.clone_from(src, nxt, n)
    ram.reuse_prefix(nxt, n)
    _same_drafter(dr, ram, nxt, n)


def test_a_head_that_refuses_only_costs_speculation(tmp_path):
    import types
    from kyojin_core.spec import state_iface as SI
    mk, D, run_request = _heads()
    src, ids = _served_request(mk, D, run_request, seed=7)
    n = 6
    trunk = _served_states(1, n=n)
    sess = {"ex": _Ex(trunk), "psnap": (list(ids[:n]), SI.snapshot_prefix(trunk)), "dr": src}
    d = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "mtp"}, writer=False)
    K.pool_end_of_request(d, types.SimpleNamespace(sess={0: sess}), 0)
    logs = []

    def bad():
        h = mk()
        h.clone_from = lambda *a: False
        return h
    pool = types.SimpleNamespace(sess={0: {"ex": _Ex(_served_states(2, n=0))}}, dev=None, decoder=lambda sid: None, spec_head=(bad, None))
    assert K.pool_restore(d, pool, 0, ids[:n] + [1], 0, log=logs.append) == n       # the trunk is restored
    assert "dr" not in pool.sess[0] and d.stats["drafter_lost"] == 1
    # the line names the tier it read and does not claim the request runs plain: the engine may still start a fresh head
    assert [m.split(":")[0] for m in logs if "draft head not restored" in m] == ["kv-disk"]
    d.label, d.stats["drafter_lost"], logs[:] = "kv-park", 0, []                   # the host-RAM tier restores through the same hook
    pool.sess[0] = {"ex": _Ex(_served_states(2, n=0))}
    assert K.pool_restore(d, pool, 0, ids[:n] + [1], 0, log=logs.append) == n
    line = next(m for m in logs if "draft head not restored" in m)
    assert line.startswith("kv-park: ") and "decodes without speculation" not in line


def test_static_head_store_round_trip():
    """the CUDA head store {kk, vv, n} preallocated (PackMTPHead.ensure / static attention): rows [0, n - 1) through the payload, n kept"""
    import types
    torch = pytest.importorskip("torch")
    mk, D, _ = _heads()
    src = mk()
    g = torch.Generator().manual_seed(8)
    nkv, hd = src.m.nkv, src.m.hd
    ids = torch.randint(0, 40, (12,), generator=g).tolist()
    src.m.state["kv"].update({"kk": torch.randn(nkv, 64, hd, generator=g), "vv": torch.randn(nkv, 64, hd, generator=g), "n": 11})
    src.ids, src.mv, src.pend = list(ids), 10, []
    src._marks = {6: (ids[:6], torch.randn(1, D, generator=g))}
    nxt = ids[:6] + [3, 3]
    ram = mk()
    assert ram.clone_from(src, nxt, 6)
    p = K.drafter_dump({"dr": src}, ids[:6])
    assert p["state"]["kv"]["n"] == 5 and p["state"]["kv"]["kk"].shape[1] == 5
    sess = {}
    assert K.drafter_restore(sess, types.SimpleNamespace(spec_head=(mk, None)), p, nxt, 6)
    a, b = sess["dr"].m.state["kv"], ram.m.state["kv"]
    assert a["n"] == b["n"] == 5 and torch.equal(a["kk"][:, :5], b["kk"][:, :5]) and torch.equal(a["vv"][:, :5], src.m.state["kv"]["vv"][:, :5])
    assert torch.equal(sess["dr"].pend[0], ram.pend[0]) and sess["dr"].mv == ram.mv == 5


def test_restore_deeper_is_the_one_walk():
    """restore_deeper (pool_restore + MlxEngine): longest first, unaligned / unloadable checkpoints skipped, refusal -> 0, a raise -> on_error, 0"""
    class Disk:
        def __init__(self, have, bad=()):
            self.have, self.bad, self.loads, self.tpl = sorted(have), set(bad), [], []

        def peek(self, ids, above=0, below=None):
            c = [n for n in self.have if n > above and (below is None or n < below)]
            return c[-1] if c else 0

        def load(self, ids, n, template=None):
            self.loads.append(n); self.tpl.append(template)
            return None if n in self.bad else ({"n": n}, ("x", n))

    got = []
    d = Disk([8, 12, 16, 20], bad={16})
    built = []
    assert K.restore_deeper(d, [0] * 30, 4, lambda t, e, n: got.append(t) or True, align=8,
                            template=lambda: built.append(1) or "T") == (8, ("x", 8))
    assert d.loads == [16, 8] and got == [{"n": 8}] and d.tpl == ["T", "T"] and built == [1]   # 20, 12 unaligned; 16 does not load; template built once
    d = Disk([8, 10, 12])
    assert K.restore_deeper(d, [0] * 30, 0, lambda t, e, n: True, align=4)[0] == 12
    d = Disk([6, 10])
    assert K.restore_deeper(d, [0] * 30, 0, lambda t, e, n: True, align=4) == (0, None) and d.loads == []
    assert K.restore_deeper(Disk([6, 10]), [0] * 30, 3, lambda t, e, n: True, align=4) == (3, None)
    assert K.restore_deeper(Disk([8]), [0] * 30, 0, lambda t, e, n: False) == (0, None)
    errs = []

    def boom(t, e, n):
        raise RuntimeError("x")
    assert K.restore_deeper(Disk([8]), [0] * 30, 2, boom, on_error=errs.append) == (0, None) and len(errs) == 1
    assert K.restore_deeper(Disk([]), [0] * 30, 5, boom) == (5, None)
    st = {}                                                        # the engine counters, one place for torch and MLX
    K.restore_deeper(Disk([8, 12]), [0] * 30, 4, lambda t, e, n: True, stats=st)
    K.restore_deeper(Disk([8]), [0] * 30, 0, lambda t, e, n: False, stats=st)
    K.restore_deeper(Disk([8]), [0] * 30, 2, boom, stats=st)
    K.restore_deeper(Disk([]), [0] * 30, 5, boom, stats=st)
    assert st == {"kv_disk_hit": 1, "kv_disk_hit_tokens": 8, "kv_disk_failed": 2}


def test_save_checkpoint_is_the_one_save():
    """save_checkpoint (pool_end_of_request + MlxEngine._disk_flush): no dump when the tier holds it, None dump -> nothing, a raise -> counted, logged, False"""
    class Disk:
        def __init__(self, held=()):
            self.held, self.saved, self.stats, self.logs = set(held), [], {"errors": 0}, []
            self.log = self.logs.append

        def has(self, ids, n):
            return n in self.held

        def save(self, ids, n, tree, extras=None, end=False):
            self.saved.append((n, tree, extras))
            return True

    dumps = []
    d = Disk(held={8})
    assert not K.save_checkpoint(d, [0] * 9, 8, lambda: dumps.append(8) or ({"t": 8}, None)) and not dumps
    assert K.save_checkpoint(d, [0] * 9, 9, lambda: ({"t": 9}, "x")) and d.saved == [(9, {"t": 9}, "x")]
    assert not K.save_checkpoint(d, [0] * 9, 7, lambda: (None, None)) and len(d.saved) == 1
    errs = []

    def boom():
        raise RuntimeError("no")
    assert not K.save_checkpoint(d, [0] * 9, 6, boom, on_error=errs.append)
    assert d.stats["errors"] == 1 and len(errs) == 1 and "checkpoint at 6 failed" in d.logs[0]


def test_end_of_request_is_the_one_request_end_hook():
    """end_of_request (MlxEngine._disk_flush; torch: pool_end_of_request): the request's one prompt mark, engine counters saved / failed"""
    class Disk:
        def __init__(self):
            self.saved, self.stats, self.logs = [], {"errors": 0}, []
            self.log = self.logs.append

        def has(self, ids, n):
            return False

        def save(self, ids, n, tree, extras=None, end=False):
            self.saved.append((n, tree, extras))
            return True

    st, d = {}, Disk()
    assert not K.end_of_request(None, [1, 2], lambda: ({"t": 2}, None), st) and st == {}
    assert not K.end_of_request(d, [], lambda: ({"t": 0}, None), st) and st == {} and not d.saved
    assert K.end_of_request(d, [1, 2, 3], lambda: ({"t": 3}, "x"), st) and d.saved == [(3, {"t": 3}, "x")] and st == {"kv_disk_saved": 1}

    def boom():
        raise RuntimeError("no")
    assert not K.end_of_request(d, [1, 2], boom, st) and st == {"kv_disk_saved": 1, "kv_disk_failed": 1} and d.stats["errors"] == 1

    class Pool:
        sess = {7: {}, 8: {"psnap": ([4, 5], "snap")}}
    seen = []
    real, K.torch_dump = K.torch_dump, lambda sess, n: seen.append(n) or {"pool": n}
    try:
        assert not K.pool_end_of_request(d, Pool, 7, st) and not K.pool_end_of_request(d, Pool, 9, st)
        assert not K.pool_end_of_request(None, Pool, 8, st)
        assert K.pool_end_of_request(d, Pool, 8, st) and seen == [2] and d.saved[-1] == (2, {"pool": 2}, None) and st["kv_disk_saved"] == 2
    finally:
        K.torch_dump = real


def test_mlx_engine_namespace_follows_the_state_capacity(tmp_path, monkeypatch):
    """a disk snapshot is restored into the live state as it is (fixed KV / DSA idx-key rows of ITS capacity): one written at another ctx must
    miss, never be replayed (Nano 1M: a snapshot of a smaller ctx read out of bounds -> Metal page fault)"""
    pytest.importorskip("mlx.core")
    import types
    from kyojin_core.server import mlx_engine as ME
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path / "kv"))
    monkeypatch.delenv("KYOJIN_KV_DISK_OFF", raising=False)

    def ns_of(cap):
        eng = types.SimpleNamespace(disk=None, disk_args=None, disk_ns=None, ns_args=None, pc_on=True, chunk_override=256, _state_cap=cap,
                                    runtime_key="mlx", _prefix_ns=lambda: "ced", log=lambda *a, **k: None)
        try:
            ME.MlxEngine.open_disk(eng, "pack", "mistral_large5")
        except Exception:                                              # noqa: BLE001  (the tail of open_disk touches engine members this stub lacks)
            pass
        return K.namespace(*eng.ns_args[0], **eng.ns_args[1])

    assert ns_of(540000) == ns_of(540000)
    assert ns_of(540000) != ns_of(1048576)


def _pack(tmp_path):
    d = tmp_path / "pack"
    d.mkdir()
    (d / "config.json").write_text('{"model_type": "x"}')
    (d / "model.safetensors").write_bytes(b"w" * 16)
    return d


def test_namespace_ignores_sampling_and_tokenizer_files(tmp_path):
    d = _pack(tmp_path)
    base = K.namespace("torch", str(d), 64, model_type="x")
    (d / "generation_config.json").write_text('{"temperature": 0.6}')
    (d / "tokenizer_config.json").write_text("{}")
    (d / "tokenizer.json").write_text("{}")
    (d / "special_tokens_map.json").write_text("{}")
    (d / "generation_config.json").write_text('{"temperature": 0.7, "top_p": 0.9}')
    assert K.namespace("torch", str(d), 64, model_type="x") == base      # server sampling defaults never reach the namespace


def test_namespace_follows_weights_config_and_loader_jsons(tmp_path):
    d = _pack(tmp_path)
    ns = lambda: json.dumps(K.namespace("torch", str(d), 64), sort_keys=True)  # noqa: E731
    seen = {ns()}
    (d / "model.safetensors").write_bytes(b"w" * 17)
    seen.add(ns())
    (d / "config.json").write_text('{"model_type": "y"}')
    seen.add(ns())
    (d / "model.safetensors.index.json").write_text("{}")
    seen.add(ns())
    (d / "engram_token_map.json").write_text("[]")
    seen.add(ns())
    assert len(seen) == 5


def test_prompt_end_checkpoint_is_off_grid_restorable_and_regrows_by_tail(tmp_path):
    """end=True marks an off-grid prompt-end file (restorable at its own length). Hot turns (force_tail=False) use `block` stride to coalesce
    active agent loops; eviction / idle / shutdown leaf flushes pass force_tail=True to allow short `tail` growth."""
    d = K.KvDisk(str(tmp_path), {"t": 1}, block=64, writer=False)
    d.tail = 8
    ids = _ids(250)
    tree = {"a": np.arange(10, dtype=np.float32)}
    assert d.save(ids, 150, tree, end=True) and d.is_end(ids, 150) and not d.is_end(ids, 64)
    assert d.peek(ids) == 150 and d.peek(ids[:151]) == 150
    assert K.restore_deeper(d, ids, 0, lambda t, e, n: True, align=64)[0] == 150     # off-grid end mark restores
    assert not d.save(ids, 155, tree, end=True) and not d.save(ids, 160, tree, end=True)          # hot turns < block: coalesced
    assert not d.save(ids, 155, tree, end=True, force_tail=True)                                   # forced flush < tail: skipped
    assert d.save(ids, 160, tree, end=True, force_tail=True) and d.is_end(ids, 160)                # forced flush >= tail: written
    assert d.peek(ids) == 160
    assert d.save(ids, 224, tree, end=True) and d.peek(ids) == 224                                 # hot turn >= block: written


def test_prefetch_reads_pages_in_the_background_and_load_is_identical(tmp_path):
    d = K.KvDisk(str(tmp_path), {"t": 2}, block=64, writer=False)
    ids = _ids(100)
    tree = {"a": np.arange(5000, dtype=np.float32)}
    assert d.save(ids, 80, tree, end=True)
    assert d.prefetch(ids) == 80 and d.prefetch(ids[:50]) == 0
    key = (80, K.digest(ids, 80).hex())
    warm = d._pre[key].result(timeout=10)
    assert warm and all(isinstance(v, bytes) for v in warm.values())
    got = d.load(ids, 80)
    assert not d._pre and np.array_equal(got[0]["a"], tree["a"])
    d.close()


def test_torch_batch_engine_prefetches_a_queued_requests_checkpoint():
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.server.batch_engine import BatchGraphEngine
    seen = []
    e = BatchGraphEngine.__new__(BatchGraphEngine)
    e.disk = SimpleNamespace(prefetch=lambda ids, template=None: seen.append((list(ids), template)))
    e._prefetch_disk(SimpleNamespace(ids=[1, 2, 3], vl=None))
    assert seen == [([1, 2, 3], ())]


def test_a_restore_slower_than_the_read_it_saves_is_refused(tmp_path):
    """both sides are what this process measured: its loads (bytes, seconds) and its prompt reads (rows, seconds)"""
    d = K.KvDisk(str(tmp_path), {"backend": "np"}, min_tokens=1, block=1, writer=False)
    ids = _ids(3000)
    assert d.save(ids, 200, {"a": np.arange(100_000)})
    size = d.index[(200, K.digest(ids, 200).hex())]["size"]
    assert d.worth(ids, 200)                                  # nothing measured: restored, as before
    d.note_read(8, 1.0)                                       # too short a forward to time
    d.stats.update(bytes_loaded=size, load_s=0.1)
    assert d.worth(ids, 200)
    d.note_read(1000, 0.25)                                   # 4000 rows/s: 200 rows in 0.05 s, the load takes 0.1
    assert not d.worth(ids, 200) and d.stats["skipped_slow"] == 1
    d.stats.update(load_s=0.01)                               # a fast disk
    assert d.worth(ids, 200)
    assert not d.worth(ids, 200, above=180)                   # 20 rows saved over what memory holds
    d.close()


def test_a_refused_checkpoint_is_not_read_ahead_nor_kept(tmp_path):
    """the pages read for a queued request stay in RAM until somebody claims them: a refused restore never does"""
    d = K.KvDisk(str(tmp_path), {"backend": "np"}, min_tokens=1, block=1, writer=False)
    ids = _ids(3000)
    assert d.save(ids, 200, {"a": np.arange(100_000)})
    assert d.prefetch(ids) == 200 and len(d._pre) == 1        # nothing measured yet: read ahead, as before
    d.stats.update(bytes_loaded=1000, load_s=1.0)
    d.note_read(1000, 0.25)
    assert not d.worth(ids, 200) and not d._pre
    assert d.prefetch(ids) == 0 and not d._pre and d.stats["skipped_slow"] == 1
    d.close()


@pytest.mark.parametrize("mixed", [False, True])
def test_a_store_that_returns_at_the_launch_is_timed_when_its_device_is_done(mixed, monkeypatch):
    """torch: a prompt forward returns with its row still being computed. Timed there, a read costs next to nothing and no checkpoint is ever worth its load"""
    from types import SimpleNamespace

    from kyojin_core.engine import lane_ops
    now, waits, seen = [0.0], [], []

    class Store:
        def _launch(self):
            now[0] += 0.01

        def prefill(self, ln, part, on_chunk):
            self._launch()
            return "row"

        def mixed(self, lanes, parts, head, n_dec):
            self._launch()
            return ["row"] * len(head)

        def fed(self, ln, part):
            ln.off += len(part)

        def wait_read(self):
            now[0] += 1.0
            waits.append(1)
    monkeypatch.setattr(lane_ops, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    ln, st = SimpleNamespace(off=0, s=SimpleNamespace(ids=list(range(200)))), Store()
    host = SimpleNamespace(disk=SimpleNamespace(note_read=lambda rows, s: seen.append((rows, round(s, 3)))), lane_store_for=lambda ln: st)
    for part in (range(100), range(100, 200)):
        if mixed:
            lane_ops.mixed_rows(host, [], [(ln, list(part), part[-1] == 199)])
        else:
            lane_ops.prefill_part(host, ln, list(part), None)
    assert seen == [(100, 1.01)] and len(waits) == 1          # the forward that ends the prompt alone: its row is read next in any case
    host.disk = None
    ln.off = 0
    lane_ops.prefill_part(host, ln, list(range(200)), None)
    assert len(waits) == 1                                    # no disk tier: nobody waits


def test_the_idle_writer_keeps_no_host_copy_of_the_last_checkpoint(tmp_path):
    """the writer's loop variable held the last job, the whole state's host copy (512 K tokens: GiB), until the next checkpoint"""
    d = _store(tmp_path, writer=True)
    held, write = [], d._write

    def spy(job):
        held.append(weakref.ref(job[2][0][1]))                      # the first blob of the checkpoint
        return write(job)
    d._write = spy
    assert d.save(_ids(8), 8, {"kv": np.arange(4096, dtype=np.float32) + 1.0})
    d.flush()
    for _ in range(200):
        if held[0]() is None:
            break
        time.sleep(0.01)
        gc.collect()
    assert held[0]() is None
    d.close()


def test_a_prefetch_no_restore_took_goes_with_its_request(tmp_path):
    """the session still held the rows: the pages read ahead (a whole checkpoint) stayed in host RAM"""
    d = _store(tmp_path)
    assert d.save(_ids(8), 8, {"kv": np.ones(8, np.float32)})
    d._faster = lambda ids, n: True
    other = _ids(8, 1)
    assert d.save(other, 8, {"kv": np.zeros(8, np.float32)})
    assert d.prefetch(_ids(8) + [3]) == 8 and d.prefetch(other + [3]) == 8
    d.forget(_ids(8) + [3, 4])                                      # that request is over: its prompt, longer than the checkpoint
    assert len(d._pre) == 1 and len(d._pre_cost) == 1              # the other request's read stays
    d.forget(other + [3])
    assert not d._pre and not d._pre_cost
    d.close()


def test_a_restore_and_a_write_give_the_host_memory_back(tmp_path, monkeypatch):
    """the pages and host arrays of a checkpoint are freed, and glibc kept them: one trim after a restore, one after the writer's last file"""
    trims = []
    monkeypatch.setattr(K, "_trim_host", lambda: trims.append(1))
    d = _store(tmp_path, writer=True)
    assert d.save(_ids(8), 8, {"kv": np.ones(8, np.float32)})
    d.flush()
    for _ in range(200):
        if trims:
            break
        time.sleep(0.01)
    assert len(trims) == 1
    assert d.load(_ids(8), 8) is not None and len(trims) == 2
    d.close()


def test_a_read_still_running_when_its_request_ends_stops_and_gives_the_memory_back(tmp_path, monkeypatch):
    """a short reply ends before its checkpoint's read ahead does: dropped then, the pages stayed in glibc's arenas once the thread was done"""
    d = _store(tmp_path)
    assert d.save(_ids(8), 8, {"kv": np.ones(8, np.float32)})
    d._faster = lambda ids, n: True
    trims, inside, go, real = [], threading.Event(), threading.Event(), K.read_header

    def held(path):
        inside.set()
        assert go.wait(10)
        return real(path)

    monkeypatch.setattr(K, "read_header", held)
    monkeypatch.setattr(K, "_trim_host", lambda: trims.append(1))
    assert d.prefetch(_ids(8) + [3]) == 8 and inside.wait(10)
    fut = next(iter(d._pre.values()))
    d.forget(_ids(8) + [3, 4])
    assert not d._pre and not trims                                 # nothing to give back yet: the thread does it
    go.set()
    assert fut.result(timeout=10) == {} and trims == [1]
    d.close()


def test_a_host_copy_reaching_little_past_a_held_session_is_not_restored():
    """a session holds 8192 rows of the prompt and a parked copy 8256: loading 400 MiB takes 0.1 s, reading 64 rows 0.04 s -> read them"""
    from types import SimpleNamespace

    from kyojin_core.engine import lane_ops
    from kyojin_core.engine.host_park import HostPark

    park = HostPark(log=lambda *a: None)
    ids = list(range(9000))
    park.held = [(ids[:8256], [], True, 400 << 20, {})]
    assert park.worth(ids, 8256, 8192)                                  # nothing measured yet: the copy is taken
    park.note_read(1600, 1.0)
    park.stats.update(bytes_loaded=400 << 20, load_s=0.1)
    assert not park.worth(ids, 8256, 8192) and park.worth(ids, 8256, 2048) and park.worth(ids, 8256, 0)
    deeper, held = [], (1, 8192)
    eng = SimpleNamespace(park=park, disk=None, prefix_disk_ok=lambda: True, prefix_starts=lambda ln, ids: [("take", lambda: held)],
                          prefix_deeper=lambda *a, **k: deeper.append(1) or (2, 8256), prefix_checked=lambda ln, hit: hit)
    assert lane_ops.reuse_prefix(eng, None, ids) == held and not deeper


def test_a_half_read_stepper_state_is_not_written():
    """a CED half read cannot be restored as a whole state, and a file keeps no half-read mark: mlx_dump declines it, save_checkpoint skips it"""
    from kyojin_core.engine import kv_disk_adapters as A
    state = {"0": ("dict", {})}
    assert A.mlx_dump((state, 9, (), None, 4), "tail") == (None, None)
    assert A.mlx_dump((state, 9, (), None), "tail") == ({"state": {"0": ["dict", {}]}, "n": 9}, "tail")

    class Disk:
        stats = {"errors": 0}
        has = staticmethod(lambda ids, n: False)
        save = staticmethod(lambda *a, **k: pytest.fail("a half read state was written"))

    assert A.save_checkpoint(Disk(), [1, 2], 2, lambda: A.mlx_dump((state, 2, (), None, 1))) is False and Disk.stats["errors"] == 0
