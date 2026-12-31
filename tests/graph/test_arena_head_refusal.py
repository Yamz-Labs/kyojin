"""the head-KV arena refused for VRAM (free - need < KYOJIN_ARENA_MARGIN_GIB): speculative rounds AND plain steps both fall back to the per-set path (no half-arena: plain arena
graphs with speculation off were 24 % slower than per-set at 16 mixed-length users)."""
import types

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from kyojin_core.graph.sessions import SessionPool
from kyojin_core.server.batch_engine import BatchGraphEngine as BatchEngine
from kyojin_core.spec.batch_spec import LoopBatchDraft
from kyojin_core.spec.heads.mtp_gqa import HeadArena


def _fake(monkeypatch, free_gib):
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    monkeypatch.setenv("KYOJIN_ARENA_MARGIN_GIB", "0.3")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (int(free_gib * 2 ** 30), 24 * 2 ** 30))
    pool = SessionPool.__new__(SessionPool)
    ar = types.SimpleNamespace(S=4, slot={1: 0, 2: 1}, off_why=None, ready=lambda s, ex: True)
    pool.__dict__.update(max_sessions=4, max_ctx=1024, dev="cpu", arena_rows=4, sess={1: {"ex": object()}, 2: {"ex": object()}}, _arena=ar)
    pool.arena_get = lambda sids: ar
    m = types.SimpleNamespace(nkv=2, hd=64, mrope=False, kv_packed=lambda dev: False)
    dec = [types.SimpleNamespace(sid=s, dr=types.SimpleNamespace(m=m)) for s in (1, 2)]
    eng = BatchEngine.__new__(BatchEngine)
    eng.pool, eng.stats = pool, {}
    return eng, pool, dec


def test_head_arena_needs_more_than_free_minus_margin(monkeypatch):
    _fake(monkeypatch, 0.05)
    ha = HeadArena(4, 2, 64, "cpu")
    assert ha.t is None and "margin" in ha.why


def test_refusal_puts_spec_rounds_and_plain_steps_per_set(monkeypatch):
    eng, pool, dec = _fake(monkeypatch, 0.05)
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None
    assert "head KV arena needs" in eng._abad and eng.stats["arena_spec_off"] == eng._abad
    assert pool.arena_plain_off is True
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None                   # and stays refused


def test_a_drafter_with_its_own_batch_draft_stays_per_set(monkeypatch):
    eng, pool, dec = _fake(monkeypatch, 8.0)
    for sl in dec:
        sl.dr = type("Own", (), {"batch_draft": object})()           # a batched draft of unknown state: it may be bound to the session set
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None
    assert eng._abad == "drafter without an arena draft graph" and pool.arena_plain_off is True


def test_a_context_drafter_takes_the_arena_without_a_head_arena(monkeypatch):
    eng, pool, dec = _fake(monkeypatch, 0.05)                         # no room for a head KV arena: none is asked for
    for sl in dec:
        sl.dr = type("Ctx", (), {"batch_draft": LoopBatchDraft, "depth": 3, "ext": 0, "dev": "cpu", "propose": lambda self, d: [int(self.first)] * d})()
        sl.dr.first = sl.sid
    for s in pool.sess.values():
        s["ex"] = types.SimpleNamespace(rope_delta=0)
    pool.spec_head, pool.g = None, None
    eng.__dict__["_abk"] = {2: {"vg": {}, "bd": None, "bp": None, "lh": {2: ([[0], [0]], [[0], [0]])}}}
    pool.arena_plain_off = True                                       # left by a per-set runner of an earlier refusal
    bs = eng._arena_bs(dec, [1, 2], 4, 3)
    assert pool.arena_plain_off is False
    assert bs["arena"] and eng.__dict__.get("_abad") is None and eng.__dict__.get("_ha") is None
    assert bs["bd"].run([True], [1]).tolist() == [[2, 2, 2]]            # the second session alone, from its own drafter


def test_dropping_arena_graphs_keeps_the_bucket_asked_for():
    eng = BatchEngine.__new__(BatchEngine)
    eng.pool = types.SimpleNamespace(_ag={4: "plain4", 8: "plain8"})
    eng._empty_cache = lambda: None
    eng._abk = {b: {"vg": {(16, None): b}, "bd": b} for b in (2, 4)}
    eng._drop_arena_graphs(keep=4)
    assert eng.pool._ag == {4: "plain4"} and eng._abk[4]["vg"] and not eng._abk[2]["vg"] and eng._abk[2]["bd"] is None
    eng._drop_arena_graphs()
    assert not eng.pool._ag and not eng._abk[4]["vg"]
