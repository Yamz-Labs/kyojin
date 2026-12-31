# SPDX-License-Identifier: MIT
"""Executor segment compile (graph/exec.py _seg_plan / _run_seg): runs of >= 2 stateless nodes whose block the backend lists run as ONE
backend-compiled function, only when the engine opts in and the pass has few rows; stateful nodes cut the runs; a segment whose trace fails
falls back to eager for good; outputs equal the plain node-by-node pass."""
import numpy as np

from kyojin_core.graph.exec import Executor, _Seg
from kyojin_core.graph.spec import Graph, Node


def graph():
    nodes = [Node("n0", "rmsnorm", ("x",), ("h0",), {"eps": 1e-6}),
             Node("a0", "add", ("h0", "x"), ("r0",)),
             Node("att", "attn_gqa", ("r0", "r0", "r0", "pos"), ("y0",), {"n_head": 1, "n_kv": 1, "head_dim": 4, "window": 0}, state="kv0"),
             Node("a1", "add", ("y0", "x"), ("r1",)),                             # r0 is read by the very next node only
             Node("n1", "rmsnorm", ("r1",), ("h1",), {"eps": 1e-6}),
             Node("a2", "add", ("h1", "r1"), ("out",))]
    return Graph("seg", {}, ("x", "pos"), ("out",), nodes, {"kv0": {"kind": "kv"}})


class Be:
    name = "fake"
    seg_compile_blocks = frozenset(("add", "rmsnorm"))

    def __init__(self, fail_in_trace=False):
        self.traces, self.calls, self.tracing, self.fail = 0, 0, False, fail_in_trace
        self.attn_rows = []

    def seg_compile(self, fn):
        def run(*a):
            self.calls += 1
            self.tracing = True
            self.traces += 1
            try:
                return fn(*a)
            finally:
                self.tracing = False
        return run

    @staticmethod
    def seg_is_array(x):
        return isinstance(x, np.ndarray)

    def rmsnorm(self, x, *, eps, weight=None, **kw):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)

    def add(self, a, b, *, scale=None):
        if self.fail and self.tracing:
            raise ValueError("host read while traced")
        return a + b

    def attn_gqa(self, q, k, v, pos, *, state, **kw):
        self.attn_rows.append(q.shape[0])
        return q * 0.5


def run(be, seg, rows=1, n=2):
    ex = Executor(graph(), be, lambda name: None, new_state=lambda s, spec: {})
    ex.seg_compile = seg
    rng = np.random.default_rng(0)
    outs = []
    for _ in range(n):
        x = rng.standard_normal((rows, 4)).astype(np.float32)
        outs.append(ex.run(x=x, pos=np.arange(rows))["out"])
    return ex, outs


def test_segments_cut_at_state_and_match_eager():
    ex, ref = run(Be(), False)
    be = Be()
    ex2, got = run(be, True)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)
    plan = ex2.__dict__["_segplan_nodes"][1]
    segs = [p for p in plan if isinstance(p, _Seg)]
    assert [(s.i0, s.i1) for s in segs] == [(0, 1), (3, 5)]               # the stateful attention (2) cuts the runs
    assert segs[0].ins == ("x",) and segs[0].outs == ("r0",)               # h0 lives inside the segment only
    assert segs[1].ins == ("y0", "x") and segs[1].outs == ("out",)
    assert be.calls == 4 and len(be.attn_rows) == 2                         # 2 segments x 2 passes, attention eager


def test_off_by_default_and_for_many_rows():
    be = Be()
    run(be, False)
    assert be.calls == 0
    be = Be()
    run(be, True, rows=64)                                                   # a prefill chunk: no segment (one trace per new length)
    assert be.calls == 0


def test_trace_failure_falls_back_to_eager_for_good():
    ex, ref = run(Be(), False)
    be = Be(fail_in_trace=True)
    ex2, got = run(be, True)
    for a, b in zip(ref, got):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)
    segs = [p for p in ex2.__dict__["_segplan_nodes"][1] if isinstance(p, _Seg)]
    assert all(s.bad and "host read" in s.bad for s in segs)
    assert be.calls == 2                                                      # each segment tried once, then eager
