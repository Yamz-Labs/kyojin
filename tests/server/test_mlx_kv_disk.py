"""MlxEngine disk KV tier on mx.cpu (tiny ERNIE-5.5 graph: SWA ring + compressed pool + MLA, fixed-capacity states): engine A prefills a prompt and
checkpoints it every --kv-disk-block tokens; engine B (new engine, new Stepper, new KvDisk on the same directory = a restart) restores the longest
chunk-aligned checkpoint and gives prompt-end logits and greedy tokens BIT-EQUAL to a fresh prefill. Namespace isolation (KV format / CED env), the
OFF knob, a corrupt file (skipped with a notice, the request still served exactly), and the @thebigen01 rule (an unreachable RAM prefix never hides
a deeper disk checkpoint)."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from tests.server.test_mlx_engine_smoke import CAP, CHUNK, _fresh, _stepper  # noqa: E402
from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

BLOCK = 16


@pytest.fixture
def disk_env(tmp_path, monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_KV_BITS", "KYOJIN_CED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path))
    monkeypatch.setenv("KYOJIN_KV_DISK_FLOOR_GIB", "0")      # a few KiB of toy checkpoints: a nearly full volume must not refuse them
    monkeypatch.setenv("KYOJIN_KV_DISK_BLOCK", str(BLOCK))
    monkeypatch.setattr(K, "PAGE", 256)              # toy arrays are a few KiB: small pages so a chain shares them
    return tmp_path


def _serve(ids, logs=None, n=6):
    rows = []

    def pick(lg):
        rows.append(np.array(lg[-1].astype(mx.float32)))
        return int(mx.argmax(lg[-1]).item())
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=(logs.append if logs is not None else lambda *a: None), pick=pick, chunk=CHUNK)
    eng.open_disk(None, "toy")
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        h = eng.submit(ids, max_new=n)
        toks = []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] == "tok":
                toks.append(ev[1])
            else:
                break
        assert ev[1] == "length", ev
    finally:
        eng.stop()                                                     # the checkpoint is written after the reply; stop closes the tier (files flushed)
    return toks, rows[0], ev[2]["cached_tokens"], eng.status()


def _ids(n, seed=3):
    return [int(t) for t in np.random.default_rng(seed).integers(0, 96, size=n)]


def test_restart_restores_from_disk_bit_exact(disk_env):
    ids = _ids(45)
    want, first = _fresh(ids, 6)
    t1, r1, c1, s1 = _serve(ids)
    assert c1 == 0 and s1["kv_disk_written"] == 1                    # ONE checkpoint per request: the prompt end minus one row (44)
    t2, r2, c2, s2 = _serve(ids)                                       # a new engine on the same directory: the restart
    assert c2 == 44 and s2["kv_disk_hit"] == 1 and s2["kv_disk_written"] == 0
    assert t1 == t2 == want
    assert np.array_equal(r1, first) and np.array_equal(r2, first), f"max {np.abs(r2 - first).max()}"
    longer = ids + _ids(20, 4)                                         # a follow-up resumes from 44 and checkpoints 64 (grew by >= the tail)
    t3, r3, c3, s3 = _serve(longer)
    w3, f3 = _fresh(longer, 6)
    assert c3 == 44 and t3 == w3 and np.array_equal(r3, f3) and s3["kv_disk_written"] == 1
    t4, r4, c4, _ = _serve(longer)
    assert c4 == 64 and t4 == w3 and np.array_equal(r4, f3)


def test_namespace_isolation_and_off(disk_env, monkeypatch):
    ids = _ids(45)
    _serve(ids)
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")                        # another KV format: another namespace, nothing read
    assert _serve(ids)[2] == 0
    monkeypatch.delenv("KYOJIN_KV_BITS")
    monkeypatch.setenv("KYOJIN_CED", "1")                              # CED caches never mix with exact ones
    assert _serve(ids)[2] == 0
    monkeypatch.delenv("KYOJIN_CED")
    assert _serve(ids)[2] == 44
    monkeypatch.setenv("KYOJIN_KV_DISK_OFF", "1")
    assert _serve(ids)[2] == 0


def test_corrupt_checkpoint_is_skipped_and_the_request_is_exact(disk_env):
    ids = _ids(45)
    longer = ids + _ids(20, 4)
    _serve(ids)
    _serve(longer)                                                     # files at 44 and 64 (64 reads the pages it shares with 44)
    deep = [p for p in disk_env.rglob("*" + K.SUFFIX) if p.name.startswith("000000064")][0]
    raw = bytearray(deep.read_bytes())
    raw[-5] ^= 0xFF                                                    # a page only the 64 file holds
    deep.write_bytes(raw)
    logs = []
    toks, row, cached, st = _serve(longer, logs)
    want, first = _fresh(longer, 6)
    assert cached == 44 and toks == want and np.array_equal(row, first)  # fell back to the checkpoint at 44
    assert st["kv_disk_bad"] == 1 and any("kv-disk: dropping" in m for m in logs)


def test_unreachable_ram_prefix_does_not_hide_the_disk(disk_env):
    """thebigen01: the engine compares the disk depth with what RAM REALLY reached, not with the shared token count"""
    ids = _ids(45)
    _serve(ids)
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK)
    eng.open_disk(None, "toy")
    eng.st = _stepper()
    eng.empty = eng.st.snapshot()
    eng.fed = list(ids[:44]) + [1]                                    # the live state shares 44 tokens but cannot be cut back (no snapshot there)
    from kyojin_core.engine.lane_ops import reuse_prefix
    from kyojin_core.server.mlx_engine import _Solo
    assert reuse_prefix(eng, _Solo(eng, None), ids)[1] == 44 and eng.fed == ids[:44]   # RAM reached 0 (pc_miss), the disk 44
    assert eng.stats["pc_miss"] == 1
    eng.disk.close()


def test_a_chat_chain_writes_deltas_not_full_states(disk_env, tmp_path, monkeypatch):
    """four growing turns: the files after the first hold the new rows + the changed ring / pool pages, far below a full state each;
    the capacity tail of the fixed buffers is shared zero pages"""
    base = _ids(140, 11)
    written = []
    for n in (40, 72, 104, 136):
        written.append(_serve(base[:n + 3], n=2)[3]["kv_disk_bytes_written"])
    full = [p.stat().st_size for p in disk_env.rglob("*" + K.SUFFIX)]
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path / "fresh"))
    fresh = _serve(base[:139], n=2)[3]["kv_disk_bytes_written"]       # the final checkpoint (136) written alone
    print("mlx chain bytes per turn", written, "fresh final", fresh, "files", sorted(full))
    assert len(full) == 4 and sum(written) <= 2.0 * fresh, (written, fresh)


def test_admin_flag_change_reopens_the_tier_under_its_namespace(disk_env, monkeypatch):
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK)
    eng.open_disk(None, "toy")
    before = eng.disk.ns
    monkeypatch.setenv("KYOJIN_CED", "1")                              # what /admin/flags does to the env
    eng.on_flags_changed()
    assert eng.disk.ns != before
    eng.disk.close()


def test_slot_save_restart_restore_bit_exact(tmp_path, monkeypatch):
    """F8 on MLX: /slots save of the live state, a NEW engine restores it, the continuation is a prefix hit with logits bit-equal to the engine
    that never restarted (the state holds prompt + generated tokens: not chunk-aligned, so the reference is the RAM continuation, not a fresh prefill)"""
    from kyojin_core.server import slot_files
    monkeypatch.setenv("KYOJIN_KV_DISK_OFF", "1")                      # the slot alone carries the state
    monkeypatch.setenv("KYOJIN_SLOT_SAVE_PATH", str(tmp_path / "slots"))
    ids = _ids(45)

    def engine(rows):
        def pick(lg):
            rows.append(np.array(lg[-1].astype(mx.float32)))
            return int(mx.argmax(lg[-1]).item())
        e = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, pick=pick, chunk=CHUNK)
        e.start()
        assert e.ready.wait(120) and e.load_error is None
        return e

    def run(e, p, n=6):
        h = e.submit(p, max_new=n)
        toks = []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] != "tok":
                return toks, ev[2]["cached_tokens"]
            toks.append(ev[1])

    ra = []
    a = engine(ra)
    run(a, ids)
    out = slot_files.action(a, "save", {"filename": "m"})
    a.stop()
    held = out["n_saved"]
    assert held > len(ids)                                             # the live state: prompt + the generated tokens it read
    rb = []
    b = engine(rb)
    try:
        assert slot_files.action(b, "restore", {"filename": "m"})["n_restored"] == held
        head, _ = __import__("kyojin_core.engine.kv_disk", fromlist=["read_file"]).read_file(str(tmp_path / "slots" / "m"))
        follow = list(head["ids"]) + _ids(12, 9)
        toks, cached = run(b, follow)
    finally:
        b.stop()
    rc = []                                                            # the reference: the same engine that never restarted continues in RAM
    c = engine(rc)
    try:
        run(c, ids)
        k = len(rc)
        ctoks, ccached = run(c, follow)
        assert cached == ccached == held and toks == ctoks and np.array_equal(rb[0], rc[k])
    finally:
        c.stop()
    b = engine([])
    try:
        slot_files.action(b, "restore", {"filename": "m"})
        assert slot_files.action(b, "erase", {})["n_erased"] > 0 and b.slot_tokens() == 0
    finally:
        b.stop()


def test_reset_prefix_cache_mlx(disk_env):
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK)
    eng.open_disk(None, "toy")
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None

    def ask(ids):
        h = eng.submit(ids, max_new=3)
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] != "tok":
                return ev[2]["cached_tokens"]
    try:
        ids = _ids(70, 5)
        assert ask(ids) == 0 and ask(ids) > 0
        eng.disk.flush()
        assert eng.reset_prefix_cache()["ram_tokens"] > 0
        assert ask(ids) > 0 and eng.stats["kv_disk_hit"] >= 1             # RAM dropped, the disk tier stays
        out = eng.reset_prefix_cache(disk=True)
        assert out["disk_files"] >= 1 and not list(disk_env.rglob("*" + K.SUFFIX))
        assert ask(ids) == 0                                              # nothing left anywhere
    finally:
        eng.stop()


# ------------------------------------------------------------------------------------------------ DS4.1 state classes (the owner Mac gate)
def _ds41_states(fed=None):
    """the served DS4.1 slots: MlaDsaState x3 sharing ONE MlaDsaCache (built through new_state, as the executor does) + QkEngramState"""
    import kyojin_core.backends.mlx  # noqa: F401  (the backend first, as the server loads it: mlx_engram <-> mlx import order)
    from kyojin_core.backends import mlx_mla_dsa as D
    from kyojin_core.backends.mlx_mla import new_state
    D._SHARED.update(last=-1, cache=None)
    cfg = {"compress_ratios": [0, 4, 4], "sliding_window": 4}
    eng = {"layer_ids": [1], "num_embeddings": [11, 13], "max_ngram_size": 3, "vocab_size": 64, "n_heads": 2, "head_dim": 4,
           "pad_token_id": 0, "compressed_vocab_size": 32}
    st = {f"kv{i}": new_state(f"kv{i}", {"kind": "kv", "layer": i, "mla_dsa": cfg}) for i in range(3)}
    st["ngram1"] = new_state("ngram1", {"kind": "ngram", "engram": eng})
    assert type(st["kv0"]).__name__ == "MlaDsaState" and type(st["ngram1"]).__name__ == "QkEngramState"
    assert st["kv0"].cache is st["kv2"].cache
    if fed:
        rng = np.random.default_rng(7)
        c = st["kv0"].cache
        c.offset = len(fed)
        for i in range(3):
            st[f"kv{i}"].n = len(fed)
            st[f"kv{i}"].attn = object()                                # the kernel object of a run: never written, rebuilt from the weights
            c.window[i] = mx.array(rng.standard_normal((1, 4, 8)).astype(np.float16))
            if i:
                c.compress[i] = mx.array(rng.standard_normal((1, len(fed) // 4, 8))).astype(mx.bfloat16)
                c.keys[i] = mx.array(rng.standard_normal((1, len(fed) // 4, 4)).astype(np.float32))
                c.kv_state[i] = mx.array(rng.standard_normal((1, 4, 16)).astype(np.float32))
        c.topk_idxs = mx.array(rng.integers(0, 9, (1, 5, 3)).astype(np.int32))
        st["ngram1"]._ensure(np.arange(64) % 32)
        st["ngram1"].rowmap([t % 64 for t in fed])
    return st


def _arrays(x, path="", out=None, seen=None):
    out = {} if out is None else out
    seen = set() if seen is None else seen
    if isinstance(x, mx.array):
        out[path] = np.array(x.view(mx.uint8)) if x.size else np.zeros(0)
        out[path + ":dt"] = str(x.dtype)
    elif isinstance(x, np.ndarray):
        out[path] = x
    elif isinstance(x, dict):
        for k, v in x.items():
            _arrays(v, f"{path}/{k}", out, seen)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _arrays(v, f"{path}[{i}]", out, seen)
    elif hasattr(x, "__dict__") and id(x) not in seen:
        seen.add(id(x))
        for k, v in vars(x).items():
            if k not in ("attn", "spec", "w"):
                _arrays(v, f"{path}.{k}", out, seen)
    return out


def test_ds41_checkpoint_restarts_over_the_empty_template(tmp_path):
    """the DS4.1 drop: a checkpoint of the real DS4.1 state classes, written, read by a NEW store (restart) over the engine's EMPTY snapshot
    (attn None, rowmap None) through the server path (mlx_dump / mlx_template / mlx_restore): every array bit-equal, the cache still shared by
    the 3 layers, the lazy kernel back to None, the engram token history kept (the next engram rows equal the live state's)"""
    import copy
    ids = _ids(40)
    live = _ds41_states(ids[:32])
    memo = {}
    snap = ({k: ("obj", copy.deepcopy(v, memo)) for k, v in live.items()}, 32)          # Stepper.snapshot
    d = K.KvDisk(str(tmp_path), {"backend": "mlx", "model": "ds41-toy"}, writer=False)
    assert d.save(ids, 32, K.mlx_dump(snap)[0])
    empty = ({k: ("obj", copy.deepcopy(v, {})) for k, v in _ds41_states().items()}, 0)
    d2 = K.KvDisk(str(tmp_path), {"backend": "mlx", "model": "ds41-toy"}, writer=False)   # restart
    n, tree, _ = d2.lookup(ids, template=(K.mlx_template(empty), None))
    assert n == 32 and d2.stats["bad"] == 0
    back = {k: v for k, (_, v) in K.mlx_restore(tree)[0].items()}
    assert {k: type(v).__name__ for k, v in back.items()} == {k: type(v).__name__ for k, v in live.items()}
    assert back["kv0"].cache is back["kv1"].cache is back["kv2"].cache
    assert all(back[f"kv{i}"].attn is None and back[f"kv{i}"].n == 32 for i in range(3))
    assert back["kv1"].spec is empty[0]["kv1"][1].spec                                  # config from the live engine's template, not the file
    hand = ("topk_idxs", "index_k", ".candidates", "compress_kv")                        # the cross-layer handoff is republished by every pass: a snapshot / checkpoint never carries it
    a, b = ({k: v for k, v in _arrays(x).items() if not any(h in k for h in hand)} for x in (live, back))
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) if isinstance(a[k], np.ndarray) else a[k] == b[k] for k in a)
    nxt = [t % 64 for t in ids[32:]]
    assert np.array_equal(back["ngram1"].rowmap(nxt, start_pos=32), live["ngram1"].rowmap(nxt, start_pos=32))


def _live_engine(ids):
    eng = MlxEngine(_stepper, ctx=CAP - CHUNK, log=lambda *a: None, chunk=CHUNK)
    eng.st = _stepper()
    eng.empty = eng.st.snapshot()
    eng.fed = list(ids)
    from kyojin_core.server.mlx_engine import _pc_ns
    eng.fed_ns = _pc_ns()
    return eng


def test_continuation_keeps_the_live_prefix_as_a_snapshot_for_a_sibling_prompt(monkeypatch):
    """Mac q27 bench reps: rep 1 continues the live state (prompt + reply); reps 2/3 share only that base, so the continued-from state must stay restorable
    (cached 0 -> full re-prefill before, RTX cached 1144/8255)"""
    from kyojin_core.engine.lane_ops import reuse_prefix
    from kyojin_core.server.mlx_engine import _Solo
    base = _ids(30)
    eng = _live_engine(base)
    assert reuse_prefix(eng, _Solo(eng, None), base + [7, 8, 9])[1] == 30              # continuation
    assert eng.stats["pc_hit_cont"] == 1 and len(eng.prefix.entries) == 1
    eng.fed = base + [7, 8, 9, 10]                                                   # rep 1 went on; rep 2 only shares the base
    assert reuse_prefix(eng, _Solo(eng, None), base + [5, 5, 5])[1] == 30 and eng.stats["pc_hit_snap"] == 1
