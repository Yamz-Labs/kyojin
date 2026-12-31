"""SessionPool._decode_batch_graph: the logits a session keeps must not alias the BatchGraphDecode's static (graph private pool) output. A recapture / eviction
(`del bgs[k]`, KV grow) releases that pool while sess[sid]["logits"] still holds a row of it; freeing that row later corrupted the CUDA caching allocator
(SEGV at N >= 4 on ROCm). The fake graph below reuses ONE static tensor per run like a replayed graph does."""
import pytest
pytest.importorskip("torch")
import torch

import kyojin_core.backends.cuda.graph_decode as gd
import kyojin_core.graph.sessions as sessions
from kyojin_core.graph.sessions import SessionPool


class FakeBG:
    def __init__(self, execs):
        self.execs = list(execs)
        self.static = torch.zeros(len(execs), 8)
        self.n = 0

    def run(self, toks, poss):
        self.n += 1
        self.static.copy_(torch.arange(len(self.execs), dtype=torch.float32)[:, None] + 100.0 * self.n)   # same storage every run, new values
        return self.static

    def outputs(self):
        return {"logits": self.static}


def make_pool(n):
    p = object.__new__(SessionPool)
    p.sess = {i: {"pos": 0, "ex": object(), "logits": None} for i in range(n)}
    p._last_taps = {}
    p.be = object()
    p._graph_ok = lambda rows=0: True
    p._row_groups = lambda sids: [tuple(sids)]
    p._taps_from = lambda o: None
    return p


def test_session_logits_do_not_alias_graph_static(monkeypatch):
    monkeypatch.setattr(gd, "BatchGraphDecode", FakeBG)
    monkeypatch.setattr(sessions, "BG_STABLE_TICKS", 0)
    p = make_pool(4)
    first = p._decode_batch_graph([0, 1, 2, 3], {i: 1 for i in range(4)})
    snap = {s: v.clone() for s, v in first.items()}
    p._decode_batch_graph([0, 1, 2, 3], {i: 1 for i in range(4)})           # the next replay overwrites the static output
    for s in range(4):
        assert torch.equal(first[s], snap[s]), "round-1 logits changed after the next replay: they alias the graph's static output"
    bg = p._bg[(0, 1, 2, 3)]
    for s in range(4):
        assert first[s].untyped_storage().data_ptr() != bg.static.untyped_storage().data_ptr()





def test_a_changed_set_decodes_eager_until_it_holds_then_captures(monkeypatch):
    monkeypatch.setattr(gd, "BatchGraphDecode", FakeBG)
    monkeypatch.setattr(sessions, "BG_STABLE_TICKS", 2)
    p = make_pool(4)
    eager = []
    monkeypatch.setattr(SessionPool, "_decode_batch_eager", lambda self, sids, nxt: eager.append(list(sids)) or {s: torch.zeros(3) for s in sids})
    nxt = {i: 1 for i in range(4)}
    p._decode_batch_graph([0, 1, 2, 3], nxt)
    p._decode_batch_graph([0, 1, 2, 3], nxt)
    assert len(eager) == 2 and not getattr(p, "_bg", None)                  # the set held 2 rounds: still eager, nothing captured
    p._decode_batch_graph([0, 1, 2, 3], nxt)
    assert len(eager) == 2 and (0, 1, 2, 3) in p._bg                         # third round: captured and replayed
    p._decode_batch_graph([0, 1, 2], {i: 1 for i in range(3)})              # < 4 rows: never held
    assert len(eager) == 2


def _burst(p, sids):
    p._decode_batch_graph(list(sids), {i: 1 for i in sids})


def test_a_wide_graph_outlives_the_lanes_that_leave_first(monkeypatch):
    """a burst of 6 ends lane by lane, the next one runs on the same 6 sessions: a replay from its first round"""
    monkeypatch.setattr(gd, "BatchGraphDecode", FakeBG)
    monkeypatch.setattr(sessions, "BG_STABLE_TICKS", 0)
    monkeypatch.setattr(sessions, "free_vram_bytes", lambda dev=None: 1600)
    p = make_pool(6)
    _burst(p, range(6))
    wide = p._bg[tuple(range(6))]
    for n in (5, 4, 3, 2):
        _burst(p, range(n))
        assert set(p._bg) == {tuple(range(6)), tuple(range(n))}              # the widest and the one that runs, no other
    p._bg = p.group_graphs([(0,)])                                           # the last lane goes on alone
    _burst(p, range(6))
    assert set(p._bg) == {tuple(range(6))} and p._bg[tuple(range(6))] is wide and wide.n == 2
    wide.room = 101                                                          # more than 1/16 of the free memory
    _burst(p, range(5))
    assert set(p._bg) == {tuple(range(5))}


def test_a_wide_graph_goes_with_a_session_of_its_own(monkeypatch):
    monkeypatch.setattr(gd, "BatchGraphDecode", FakeBG)
    monkeypatch.setattr(sessions, "BG_STABLE_TICKS", 0)
    p = make_pool(6)
    _burst(p, range(6))
    p.sess[5]["ex"] = object()                                               # another conversation's stores
    _burst(p, range(4))
    assert set(p._bg) == {tuple(range(4))}


def test_the_order_of_arrival_makes_no_other_set():
    from types import SimpleNamespace as NS

    from kyojin_core.server.batch_engine import BatchGraphEngine
    lanes = [NS(sid=s) for s in (26, 27, 25, 24)]
    assert [ln.sid for ln in BatchGraphEngine._compose(None, lanes)] == [24, 25, 26, 27]
    bare = [NS(k=2), NS(k=1)]
    assert BatchGraphEngine._compose(None, bare) == bare                     # lanes of no session keep their order
