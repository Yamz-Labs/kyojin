"""StepPlan caching, monkeypatch compatibility, and single-pass Tick._tick regression tests."""
from __future__ import annotations

from kyojin_core.engine.lanes import LaneSet
from kyojin_core.engine.scheduler import UnifiedRoundMixin
from kyojin_core.graph.batch import run_batch
from kyojin_core.graph.exec import Executor
from kyojin_core.graph.spec import Graph, Node


def _tiny_graph():
    nodes = [
        Node("e", "embed", ("tokens",), ("h0",), params={"norm_eps": 1e-6}, weights={"table": "e.w"}),
        Node("l", "linear", ("h0",), ("h1",), weights={"weight": "l.w"}),
        Node("a", "attn_gqa", ("h1", "h1", "h1", "pos"), ("h2",),
             params={"n_head": 1, "n_kv": 1, "head_dim": 4, "window": 0}, state="kv0"),
        Node("hd", "lm_head", ("h2",), ("logits",), params={"vocab": 8, "softcap": 0.0}, weights={"weight": "hd.w"}),
    ]
    return Graph("tiny", {}, ("tokens", "pos"), ("logits",), nodes, {"kv0": {"kind": "kv"}})


class _Be:
    def embed(self, x, *, norm_eps, table, norm=None):
        return [v + table for v in x]

    def linear(self, x, *, weight, bias=None):
        return [v * weight for v in x]

    def attn_gqa(self, q, k, v, pos, *, n_head, n_kv, head_dim, window, state=None):
        return q

    def lm_head(self, x, *, vocab, softcap, weight):
        return [v + weight for v in x]


def test_step_plan_caches_weights_and_respects_monkeypatch():
    g = _tiny_graph()
    be = _Be()
    calls = []
    w1 = {"e.w": 1, "l.w": 2, "hd.w": 3}

    def wfn1(name):
        calls.append(name)
        return w1[name]

    execs = [Executor(g, be, wfn1, new_state=lambda s, sp: {}) for _ in range(2)]
    out1 = run_batch(execs, tokens=[10, 20], pos=[0, 0])["logits"]
    assert out1 == [(10 + 1) * 2 + 3, (20 + 1) * 2 + 3]
    n_after_first = len(calls)
    assert n_after_first == 3

    # Second call reuses compiled StepPlan with zero weight lookups.
    out2 = run_batch(execs, tokens=[10, 20], pos=[1, 1])["logits"]
    assert out2 == out1
    assert len(calls) == n_after_first

    # Monkeypatching be.linear between calls takes effect immediately.
    be.linear = lambda x, *, weight, bias=None: [v * (weight + 10) for v in x]
    out3 = run_batch(execs, tokens=[10, 20], pos=[2, 2])["logits"]
    assert out3 == [(10 + 1) * 12 + 3, (20 + 1) * 12 + 3]

    # Replacing executor weights callable recompiles StepPlan.
    w2 = {"e.w": 1, "l.w": 5, "hd.w": 3}
    for ex in execs:
        ex.w = w2.get
    out4 = run_batch(execs, tokens=[10, 20], pos=[3, 3])["logits"]
    assert out4 == [(10 + 1) * 15 + 3, (20 + 1) * 15 + 3]


def test_tick_single_lanes_snapshot_and_partition():
    class _Flag:
        def __init__(self, v=False):
            self.v = v

        def is_set(self):
            return self.v

    class _Sess:
        def __init__(self, sid, cancelled=False):
            self.sid, self.ids, self.gap = sid, [1, 2], 0.0
            self.handle = type("H", (), {"cancelled": _Flag(cancelled)})()

        def push(self, t):
            return None

    class _Lane:
        def __init__(self, sid, nxt=7, cancelled=False):
            self.sid, self.s, self.nxt, self.off, self.dr, self.pick = sid, _Sess(sid, cancelled), nxt, 2, None, None

    class _Eng(UnifiedRoundMixin):
        def __init__(self):
            self._lanes_set = LaneSet(cap=8)
            self.lane_calls = 0
            self.left = []
            self.decoded = []
            self.max_step_gap = 0.0

        def _lanes(self):
            self.lane_calls += 1
            return super()._lanes()

        def _spec_round(self, dec, prefilling=False):
            return None

        def _forward_decode(self, dec):
            self.decoded.append([ln.sid for ln in dec])
            return [(ln, (9,)) for ln in dec]

        def _leave(self, ln, reason, extra=None):
            self.left.append((ln.sid, reason))
            self._lanes_set.remove(ln)

        def _prefill_lanes(self, pres, dec):
            return []

        def _next_cut(self, ln):
            return 0

        def _lone_rows(self, budget):
            return 8

        def _mix_rows(self, dec, budget):
            return 0

        def _forward_prefill(self, ln, part, on_chunk):
            return None

    eng = _Eng()
    eng._lanes_set.admit(_Lane(0, nxt=7, cancelled=True), key=0)
    eng._lanes_set.admit(_Lane(1, nxt=7), key=1)
    eng._lanes_set.admit(_Lane(2, nxt=None), key=2)  # prefiller gated off by _prefill_lanes -> []
    eng._tick()
    assert eng.lane_calls == 1
    assert eng.left == [(0, "cancelled")]
    assert eng.decoded == [[1]]
