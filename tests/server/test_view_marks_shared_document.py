# SPDX-License-Identifier: MIT
"""A document read by one client in chunks, then N users on it at once, on a recurrent state beside a static token index. A mark only VIEWS the
index rows: counted as owned bytes they put every session over the lead marks' byte cap (lead_snaps_mb), each new prompt end was dropped from the
leads, and the user admitted after the source session had been given up for memory resumed from an old grid mark."""
import time

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import tokidx_static as TS  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.server.test_batch_engine import BPool  # noqa: E402
from tests.server.test_prefix_lead_marks import V, _Be  # noqa: E402

D = 128
DOC = [(i * 7) % 50 + 2 for i in range(600)]


class IndexEx:
    """next token = 65 + (a running hash in the recurrent state + the sum of every index key) % 7: a wrong restore changes the text"""

    def __init__(self):
        self.be = _Be()
        self.state = {"rec": {"rec": torch.zeros(1, 1)}, "idx": {}}

    def run(self, tokens, pos, head_rows="last"):
        rec, idx, out = self.state["rec"], self.state["idx"], []
        for t, p in zip(tokens.tolist(), pos.tolist()):
            TS.ensure(idx, p + 1, D, "cpu")
            assert idx["n"] == p, (idx["n"], p)
            TS.append(idx, torch.full((1, D), float(t)), torch.tensor([p]))
            idx["n"] = p + 1
            rec["rec"] = (rec.get("rec", torch.zeros(1, 1)) * 3 + t) % 101
            out.append(65 + (int(rec["rec"]) + int(idx["ikbuf"][:p + 1, 0].sum())) % 7)
        return {"logits": torch.nn.functional.one_hot(torch.tensor(out), V).float() * 60}


class IndexPool(BPool):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.max_ctx = 2048

    def open(self):
        sid = super().open()
        ex, slow = IndexEx(), self.sess[sid]["ex"].run
        run, d = ex.run, self.delay
        if d:
            ex.run = lambda *a, **k: (time.sleep(d), run(*a, **k))[1]
        self.sess[sid]["ex"] = ex
        return sid


def ref(ids, n):
    ex, out = IndexEx(), []
    lg = ex.run(torch.tensor(ids), torch.arange(len(ids)))["logits"][-1]
    while len(out) < n:
        out.append(int(lg.argmax()))
        lg = ex.run(torch.tensor(out[-1:]), torch.tensor([len(ids) + len(out) - 1]))["logits"][-1]
    return out


def result(h):
    toks = []
    while True:
        e = h.events.get(timeout=20)
        if e[0] == "tok":
            toks.append(e[1])
        elif e[0] == "done":
            return toks, e[2]["cached_tokens"]


def test_the_last_user_of_a_shared_document_resumes_at_its_end(monkeypatch, users=8):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr("kyojin_core.engine.sched.pc_grid_for", lambda batch_spec: 32)
    monkeypatch.setattr("kyojin_core.engine.sched.PF_TAIL_ROWS", 4)
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    monkeypatch.setattr(SI, "lead_snaps_mb", lambda free=None: 0.25)     # 0.5 KB of keys per row: two marks of ~250 rows, as 1 GB is at 262K
    eng = BatchGraphEngine(IndexPool(users, delay=0.002), ctx=2048, slots=users, log=lambda *a: None)
    gave_up = []

    def admits(s):                                                     # the end of kv_budget.admit_ladder on a card where the last clone does not fit
        if len(eng.act) == users - 1 and not gave_up:
            eng._drop_kept()
            if eng.sid not in eng.act:
                eng._reset_session()
            gave_up.append(s)
        return True
    eng.start()
    try:
        for n in range(100, len(DOC) + 1, 100):
            result(eng.submit(DOC[:n], max_new=1, stop_ids=()))
        doc = len(DOC) - 1
        print("leads after the read:", [[len(e[0]) for e in s.get("lead_snaps") or []] for s in eng.pool.sess.values()])
        eng._vram_admits = admits
        prompts = [DOC[:doc] + [60 + k, 5, 9, 11, 12] for k in range(users)]
        hs = [eng.submit(p, max_new=60, stop_ids=()) for p in prompts]
        got = [result(h) for h in hs]
        print("cached:", [c for _, c in got], "source given up:", len(gave_up))
        assert gave_up
        assert [t for t, _ in got] == [ref(p, 60) for p in prompts]
        assert [c for _, c in got] == [doc] * users
    finally:
        eng.stop()


def test_a_view_of_live_rows_costs_no_mark_bytes():
    st = {}
    TS.ensure(st, 256, D, "cpu")
    st["n"] = 200
    snap = {"idx": ("hook", "token_index_static", SI.TokenIndexStatic().prefix_snapshot(st)), "rec": ("inplace", {"rec": torch.zeros(10)})}
    assert SI.prefix_bytes(snap) == 40


def _fed(sess, ids):
    sess["ex"].run(torch.tensor(ids), torch.arange(sess["pos"], sess["pos"] + len(ids)))
    sess["pos"] += len(ids)


def _index_buffers(sess, ids):
    """index buffers a session and its marks keep alive; every mark still holds the keys of its own tokens"""
    views = [(len(e[0]), e[1]["idx"][-1]["ikbuf"]) for e in sess["lead_snaps"]]
    assert all(torch.equal(v[:, 0], torch.tensor(ids[:n], dtype=v.dtype)) for n, v in views)
    return len({v.untyped_storage().data_ptr() for v in [v for _, v in views] + [sess["ex"].state["idx"]["ikbuf"]]})


def test_edits_and_forks_do_not_pile_up_index_buffers():
    """the marks cost no bytes of the cap, so they must not keep old buffers alive: a rewind takes the shorter ones along, a clone's view its own rows"""
    class Pool(SessionPool):
        def __init__(self):
            self.sess = {}
    new = lambda: {"ex": IndexEx(), "pos": 0, "logits": None}
    pool, ids = Pool(), []
    edited, pool.sess[0] = new(), new()
    for t in range(8):
        ids = ids + [t * 10 + i % 7 for i in range(30)]
        _fed(edited, ids[-30:])
        SI.mark_prefix(edited, ids)
        _fed(edited, [99] * 10)
        SI.mark_prefix(edited, ids + [99] * 10)                       # a turn that is edited away
        edited["pos"] = SessionPool._restore_mark(edited, ids + [99] * 10, len(ids))
        assert edited["pos"] == len(ids) and _index_buffers(edited, ids + [99] * 10) <= 2, t
        src = pool.sess[t]                                            # the same conversation, each turn on a clone of the last one
        _fed(src, ids[-30:])
        SI.mark_prefix(src, ids)
        _fed(src, [99] * 5)
        pool.sess[t + 1] = new()
        assert pool._clone_prefix(t, t + 1, ids + [1, 2], ids + [99] * 5) == len(ids)
        del pool.sess[t], src
        assert _index_buffers(pool.sess[t + 1], ids) == 1, t
