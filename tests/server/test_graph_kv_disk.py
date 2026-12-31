"""Torch engines + disk KV tier on CPU: BatchGraphEngine (--slots 1 and N) checkpoints the prompt mark of a finished request; a NEW engine
with a NEW tier on the same directory (the restart) serves the same prompt from disk (cached_tokens = the mark) with the same greedy tokens as the
cold run; a corrupt file is skipped (cold prefill, same tokens), KYOJIN_KV_DISK_OFF / RO, and the @thebigen01 rule on the kept session."""
import os

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.test_graph_engine import ToyPool  # noqa: E402


class ToyPool3(ToyPool):
    def __init__(self):
        super().__init__()
        self.max_sessions = 3


def _qwen():
    from tests.engine.test_kv_disk import _pool
    return _pool("qwen")


def _ids(n, seed=0, hi=60):
    return torch.randint(1, hi, (n,), generator=torch.Generator().manual_seed(seed)).tolist()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


def _run(mk, root, ids, n=8, logs=None):
    eng = mk()
    eng.log = logs.append if logs is not None else (lambda *a: None)
    eng.disk = K.KvDisk(str(root), {"backend": "torch", "model": "toy"}, min_tokens=1, log=eng.log)
    eng.start()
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
        st = eng.status()
    finally:
        eng.stop()
    return toks, ev[2]["cached_tokens"], st


MAKERS = {"graph-toy": lambda: BatchGraphEngine(ToyPool(), slots=1, ctx=512), "batch-toy": lambda: BatchGraphEngine(ToyPool3(), ctx=512, slots=2),
          "graph-qwen": lambda: BatchGraphEngine(_qwen(), slots=1, ctx=512)}


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_restart_serves_the_prompt_from_disk(tmp_path, name):
    mk = MAKERS[name]
    ids = _ids(300, 1, 250 if "toy" in name else 60)
    cold, c0, s0 = _run(mk, tmp_path, ids)
    (f,) = list(tmp_path.glob("*/*" + K.SUFFIX))                           # one checkpoint, at the mark: 1 token before the prompt end (pc_tail)
    assert c0 == 0 and f.name.startswith("000000299-")
    warm, c1, s1 = _run(mk, tmp_path, ids)
    assert c1 == 299 and s1["kv_disk_hit"] == 1 and warm == cold
    follow = ids + _ids(40, 2, 250 if "toy" in name else 60)          # a follow-up that extends the prompt resumes from the same checkpoint
    w2, c2, _ = _run(mk, tmp_path, follow)
    ref, _, _ = _run(mk, tmp_path / "cold", follow)
    assert c2 == 299 and w2 == ref


def test_corrupt_file_cold_prefill_same_tokens(tmp_path):
    ids = _ids(300, 3, 250)
    mk = MAKERS["graph-toy"]
    cold, _, _ = _run(mk, tmp_path, ids)
    (f,) = list(tmp_path.rglob("*" + K.SUFFIX))
    f.write_bytes(f.read_bytes()[:-11])
    logs = []
    toks, cached, st = _run(mk, tmp_path, ids, logs=logs)
    assert cached == 0 and toks == cold and any("kv-disk: dropping" in m for m in logs)
    assert len(list(tmp_path.rglob("*" + K.SUFFIX))) == 1               # and the good checkpoint is written again


def test_off_and_read_only(tmp_path, monkeypatch):
    ids = _ids(300, 4, 250)
    mk = MAKERS["graph-toy"]
    monkeypatch.setenv("KYOJIN_KV_DISK_RO", "1")
    _run(mk, tmp_path, ids)
    assert not list(tmp_path.rglob("*" + K.SUFFIX))
    monkeypatch.delenv("KYOJIN_KV_DISK_RO")
    _run(mk, tmp_path, ids)
    monkeypatch.setenv("KYOJIN_KV_DISK_OFF", "1")
    assert _run(mk, tmp_path, ids)[1] == 0


def test_unreachable_ram_prefix_does_not_hide_the_disk(tmp_path):
    """thebigen01: the kept session shares 299 tokens with the prompt but a recurrent state cannot be cut back there (its mark is at another prompt's
    end): RAM reaches 0, the disk checkpoint at 299 must be used"""
    ids = _ids(300, 5)
    _run(MAKERS["graph-qwen"], tmp_path, ids)
    eng = BatchGraphEngine(_qwen(), slots=1, ctx=512, log=lambda *a: None)
    eng.disk = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "toy"}, min_tokens=1, writer=False)
    sid = eng.sid
    other = ids[:299] + [7, 7, 7]
    eng.pool.prefill(sid, other)
    fed = list(other)
    reached = eng.pool.reuse_prefix(sid, ids, fed)
    assert reached == 0                                                 # the GDN slots cannot rewind to 299 without a mark there
    assert eng._disk_restore(sid, ids, reached) == 299 and eng.pool.sess[sid]["pos"] == 299


class _Rope:
    """the request's M-RoPE plan as the engines read it (s.rope): delta_at(len) = the prompt's final delta"""

    def __init__(self, n, delta):
        self.n, self.delta = n, delta

    def __len__(self):
        return self.n

    def delta_at(self, i):
        return self.delta


@pytest.mark.parametrize("name", ["graph-toy", "batch-toy"])
def test_restore_logs_a_rope_delta_mismatch_with_the_request(tmp_path, monkeypatch, name):
    """BatchGraphEngine (one slot and several) hands the delta the request computes to the restore: a text checkpoint (delta 0) restored by a request
    whose plan says another delta is logged once, and still served (the request sets the executor's delta itself)"""
    from kyojin_core.engine.request import Session
    mk = MAKERS[name]
    ids = _ids(300, 5, 250)
    cold, _, _ = _run(mk, tmp_path, ids)
    logs = []
    init = Session.__init__

    def with_rope(delta):                                              # Session.rope is a dataclass field (None per instance): set it on each new session
        def __init__(self, *a, **k):
            init(self, *a, **k)
            self.rope = _Rope(len(ids), delta)
        monkeypatch.setattr(Session, "__init__", __init__)

    with_rope(0)
    same, c1, _ = _run(mk, tmp_path, ids, logs=logs)
    assert c1 == 299 and same == cold and not [m for m in logs if "rope delta mismatch" in m]
    with_rope(7)
    warm, c2, _ = _run(mk, tmp_path, ids, logs=logs)
    assert c2 == 299 and warm == cold
    assert [m for m in logs if "rope delta mismatch at 299: file 0, request 7" in m]


@pytest.mark.parametrize("pool", ["toy", "qwen"])
def test_one_request_on_batch_slots4_reaches_note_kept_with_psnap_and_queues_the_save(tmp_path, monkeypatch, pool):
    """RTX gate suspect (a), ruled out on CPU: ONE request on BatchGraphEngine --slots 4 (the served Q27 shape: qwen toy = GDN recurrent + full
    attention) ends in _note_kept with sess['psnap'] at the prompt mark, the save is queued on the tier, and the file lands (stop flushes it)"""
    seen, queued = [], []
    real_note, real_save = BatchGraphEngine._note_kept, K.KvDisk.save

    def note(self, sid, s):
        ps = self.pool.sess[sid].get("psnap") if sid in self.pool.sess else None
        seen.append((sid, None if not ps else len(ps[0])))
        return real_note(self, sid, s)

    def save(self, ids, n, tree, extras=None, meta=None, end=False):
        ok = real_save(self, ids, n, tree, extras, meta, end)
        queued.append((n, ok))
        return ok
    monkeypatch.setattr(BatchGraphEngine, "_note_kept", note)
    monkeypatch.setattr(K.KvDisk, "save", save)
    mk = (lambda: BatchGraphEngine(ToyPool3(), ctx=512, slots=4)) if pool == "toy" else (lambda: BatchGraphEngine(_qwen(), ctx=512, slots=4))
    ids = _ids(300, 6, 250 if pool == "toy" else 60)
    toks, cached, st = _run(mk, tmp_path, ids)
    assert cached == 0 and seen == [(seen[0][0], 299)], seen            # the mark: prompt end - 1 token
    assert queued == [(299, True)] and st["kv_disk_saved"] == 1
    (f,) = list(tmp_path.rglob("*" + K.SUFFIX))
    assert f.name.startswith("000000299-")
    warm, c1, _ = _run(mk, tmp_path, ids)
    assert c1 == 299 and warm == toks


def _ask(eng, ids, n=4):
    h = eng.submit(ids, max_new=n)
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] != "tok":
            break
        toks.append(ev[1])
    assert ev[1] == "length", ev
    return toks, ev[2]["cached_tokens"]


@pytest.mark.parametrize("name", sorted(MAKERS))
def test_reset_prefix_cache_drops_ram_and_disk_only_on_request(tmp_path, monkeypatch, name):
    """reset_prefix_cache (engine thread, no request in flight): a cached prompt is served cold right after; the disk tier stays unless disk=True"""
    monkeypatch.delenv("KYOJIN_KV_DISK_OFF", raising=False)
    eng = MAKERS[name]()
    eng.log = lambda *a: None
    eng.start()
    try:
        ids = _ids(300, 8)                                              # < 64: the qwen toy's vocabulary
        cold, c0 = _ask(eng, ids)
        warm, c1 = _ask(eng, ids)
        assert c0 == 0 and c1 > 0 and warm == cold
        out = eng.reset_prefix_cache()
        assert out["ram_tokens"] > 0 and out["disk_files"] == 0
        again, c2 = _ask(eng, ids)
        assert c2 == 0 and again == cold                                # RAM dropped, nothing else to hit
        eng.disk = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "toy"}, min_tokens=1, writer=False, log=eng.log)
        eng.reset_prefix_cache()
        _ask(eng, ids)                                                  # cold, checkpointed to disk
        nxt = ids + _ids(6, 9)                                          # the next turn (a pure-KV pool marks the whole prompt: a longer prompt reads it)
        eng.reset_prefix_cache()                                        # RAM only: the disk serves it
        _, c3 = _ask(eng, nxt)
        assert c3 >= 299 and eng.stats["kv_disk_hit"] >= 1
        out = eng.reset_prefix_cache(disk=True)
        assert out["disk_files"] >= 1 and not list(tmp_path.rglob("*" + K.SUFFIX)) and len(eng.disk) == 0 and eng.disk.status()["kv_disk_files"] == 0
        _, c4 = _ask(eng, nxt + _ids(5, 10))
        assert c4 == 0
        assert eng.stats["prefix_cache_resets"] == 4
    finally:
        eng.stop()
