# SPDX-License-Identifier: MIT
"""Late host rows of a step (engine/late_rows.LateRows, engine/graph_decode_ops.Round._arrive): the n-gram rows are asked for node after node, waited for
where the step reads them, and a captured step is cut there (backends/torch_graph_decode_ops.CutGraph)."""
import functools
import inspect
import types
import weakref

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_graph_decode_ops import CutGraph, TorchDecodeOps  # noqa: E402
from kyojin_core.engine.graph_decode_inputs import RowStage  # noqa: E402
from kyojin_core.engine.graph_decode_ops import Round  # noqa: E402

PARAMS = {"ngram": 3, "heads": 2, "mult": [3, 5, 7], "primes": [11, 13, 17, 19], "offs": [0, 16, 32, 48], "token_map": list(range(64)),
          "pad_id": 0, "head_dim": 4}


class Table:
    """the read-ahead contract of a row table: prefetch starts a read, rows waits for it"""

    def __init__(self, log, lane, node):
        self.log, self.who = log, (node, lane)
        self.data = torch.randn(64, 4, generator=torch.Generator().manual_seed(node))

    def prefetch(self, ids):
        self.log.append(("ask", *self.who))

    def rows(self, ids):
        self.log.append(("wait", *self.who))
        return self.data[torch.as_tensor(ids)]


def lanes(log, n, nodes=2):
    out = []
    for lane in range(n):
        g = [types.SimpleNamespace(id=f"n{i}", block="engram", state=f"s{i}", params=PARAMS, weights={"table": f"t{i}"}) for i in range(nodes)]
        ex = types.SimpleNamespace(g=types.SimpleNamespace(nodes=g), state={f"s{i}": {} for i in range(nodes)})
        tables = {f"t{i}": Table(log, lane, i) for i in range(nodes)}
        ex.w = lambda name, tables=tables: tables[name]
        out.append(ex)
    return out


def round_of(exs, graphs=True):
    class O:
        in_capture = staticmethod(lambda: False)
    r = Round("batch", "test")
    r.o, r.graphs, r.execs, r.rows, r._ple_bufs = O, graphs, exs, 2, {}
    r._stage = [RowStage(TorchDecodeOps, ex, 2, "cpu") for ex in exs]
    r._estage = None
    return r


def staged(ex, i):
    return ex.state[f"s{i}"]["_rows_T"][2]


def test_asked_node_after_node_and_waited_where_read():
    toks = torch.arange(1, 9)
    ref_log = []
    ref = lanes(ref_log, 4)
    round_of(ref, graphs=False)._stage_rows(toks)                      # no graph to cut: every row is in before the step

    log = []
    exs = lanes(log, 4)
    r = round_of(exs)
    r._stage_rows(toks)
    assert log == []                                                   # nothing asked yet: the step is launched first
    exs[0].state["s0"]["_arrive"]()                                    # the first reader of node 0
    asks = [("ask", node, lane) for node in range(2) for lane in range(4)]
    assert log == asks + [("wait", 0, lane) for lane in range(4)]
    exs[1].state["s0"]["_arrive"]()                                    # the same node, another session: nothing left to do
    assert len(log) == 12
    r._late.drain()
    assert log[12:] == [("wait", 1, lane) for lane in range(4)]
    for a, b in zip(ref, exs):
        for i in range(2):
            assert all(torch.equal(x, y) for x, y in zip(staged(a, i), staged(b, i)))


def test_captured_step_is_cut_at_the_reader():
    calls = []

    class Graph:
        def cut(self, action):
            calls.append("cut")
            action()

    r = round_of(lanes([], 2))
    r._stage_rows(torch.arange(1, 5))
    state = {"capturing": True}
    r.o = type("O", (), {"in_capture": staticmethod(lambda: state.pop("capturing", False))})
    r.g = Graph()
    r.execs[0].state["s0"]["_arrive"]()
    assert calls == ["cut"] and r.execs[0].state["s0"]["_rows_ready"]
    functools.partial(r._arrive, "n0")()                               # a replay runs the recorded action: the rows are already in
    r._late.drain()
    assert calls == ["cut"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_cut_graph_replays_the_action_between_its_parts():
    x = torch.ones(1024, device="cuda")
    late, out = torch.zeros(1024, device="cuda"), []
    value = [0.0]

    def action():
        late.copy_(torch.full((1024,), value[0]).pin_memory(), non_blocking=True)

    def body(g):
        a = x * 2                                                      # alive across the cut: the second part's memory is its own
        b = x * 3
        del b
        g.cut(action)
        return a + late

    g = CutGraph()
    with torch.cuda.graph(g):
        out.append(body(g))
    assert len(g.rest) == 1
    for v in (1.0, 5.0, -2.0):
        value[0] = v
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out[0], torch.full((1024,), 2.0 + v, device="cuda"))


def test_the_round_graph_is_a_cuda_graph():
    """torch.cuda.graph passes capture_begin what its version has (check_input_liveness in 2.15) and stamps the graph: nothing of it may be lost"""
    assert issubclass(CutGraph, torch.cuda.CUDAGraph) and TorchDecodeOps.new_graph is CutGraph
    kinds = [p.kind for p in inspect.signature(CutGraph.capture_begin).parameters.values()]
    assert inspect.Parameter.VAR_POSITIONAL in kinds and inspect.Parameter.VAR_KEYWORD in kinds


def test_a_dropped_round_goes_with_its_cut_graph():
    kept = []

    class Graph:
        def cut(self, action):
            self.action = action
            action()

    r = round_of(lanes([], 2))
    r._stage_rows(torch.arange(1, 5))
    state = {"capturing": True}
    r.o = type("O", (), {"in_capture": staticmethod(lambda: state.pop("capturing", False))})
    r.g = Graph()
    r.execs[0].state["s0"]["_arrive"]()
    r._late.drain()
    for st in r._stage:
        st._clear_staged_flags()
    kept.append(weakref.ref(r.g))
    del r
    assert kept[0]() is None                                           # without a gc pass: its pool is asked back right away


def test_a_failed_read_leaves_no_row_ready():
    exs = lanes([], 2)
    r = round_of(exs)
    real = r._stage_rows

    def stage(toks, ks=None):
        real(toks, ks)
        exs[0].state["s0"]["_arrive"]()                                # node 0 is in, then the drive fails
        exs[1].w("t1").rows = None
    r._stage_rows = stage
    r.o.feed = staticmethod(lambda *a, **k: [0, 0])
    r._step_graph = lambda *a, **k: 1 / 0
    r._stage_rest = lambda rest: None
    with pytest.raises(TypeError):
        r.run(torch.arange(1, 5), [0, 0])
    assert not any(st.get("_rows_ready") or "_arrive" in st for ex in exs for st in ex.state.values())


def test_a_step_captured_twice_is_cut_in_the_graph_it_keeps(monkeypatch):
    """a capture that leaves something in the shared graph pool is taken again in a pool of its own (Round._capture): the kept graph must wait for the
    rows of its own step too, or every replay reads those of the step before"""
    from kyojin_core.engine import graph_decode_ops as G
    on = []

    class Graph:                                                       # records what the body launches, a replay runs it
        def __init__(self):
            self.ops = []

        def cut(self, action):
            on.clear()
            action()
            on.append(1)
            self.ops.append(action)

    class Shared:
        def capture(self, g, fn, into):
            return into(fn, None), False

    def into(o, g, fn, *a, **k):
        on.append(1)
        try:
            return fn()
        finally:
            on.clear()
    monkeypatch.setattr(G, "capture_into", into)
    exs = lanes([], 2)
    for ex in exs:
        for i in range(2):
            ex.w(f"t{i}").data = torch.randn(256, 4, generator=torch.Generator().manual_seed(i))
    r, out = round_of(exs), torch.zeros(2, 2, 8)
    r.o = types.SimpleNamespace(in_capture=lambda: bool(on), scratch_pool=Shared, new_graph=Graph, tensor_type=torch.Tensor, rng_state=lambda: 0,
                                set_rng_state=lambda s: None, drop_memos=lambda: None)

    def body():
        for i in range(2):
            for lane, ex in enumerate(exs):
                ex.state[f"s{i}"]["_arrive"]()
                rows = staged(ex, i)[0]
                launch = functools.partial(lambda i, lane, rows: out[i, lane].copy_(rows.reshape(-1)[:8]), i, lane, rows)
                r.g.ops.append(launch) if on else launch()
    r._eager = body
    for step in range(4):
        r._stage_rows(torch.arange(1, 5) + 7 * step)
        if step == 0:                                                  # a new key runs eagerly once
            body()
        if step == 1:
            r._start_late()
            r._capture(None)
        for op in r.g.ops if step else ():
            op()
        got = out.clone()
        r._late.drain()
        assert torch.equal(got, torch.stack([torch.stack([staged(ex, i)[0].reshape(-1)[:8] for ex in exs]) for i in range(2)])), step
        for st in r._stage:
            st._clear_staged_flags()
