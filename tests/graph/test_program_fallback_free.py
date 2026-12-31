"""Program._fallback (a span refused by its kernel runs node by node): a value made inside the span is dropped after its last reader there, exported
values and the caller's values stay (peak memory of a refused whole-block span at prefill rows)."""
from types import SimpleNamespace

from kyojin_core.graph.program import ProgramExecutor, Span
from kyojin_core.graph.spec import Node


def _runner(seen):
    r = ProgramExecutor.__new__(ProgramExecutor)

    def run(n, loc):
        seen.append((n.id, sorted(loc)))
        for o in n.outs:
            loc[o] = n.id
    r._run_node = run
    return r


def test_intermediates_dropped_after_last_reader():
    nodes = [Node("a", "x", ("x",), ("h1",)), Node("b", "x", ("h1",), ("h2",)), Node("c", "x", ("h2", "x"), ("h3",)),
             Node("d", "x", ("h3", "h1"), ("y",))]
    s = Span("p", nodes, ("y",), ("x",))
    seen = []
    out = _runner(seen)._fallback(s, {"x": 1, "z": 2})
    assert out == {"y": "d"}
    live = dict(seen)
    assert live["c"] == ["h1", "h2", "x", "z"]                  # h1 still read by d
    assert live["d"] == ["h1", "h3", "x", "z"]                  # h2 dropped after c; caller values never dropped


def test_exported_values_kept():
    nodes = [Node("a", "x", ("x",), ("h1",)), Node("b", "x", ("h1",), ("y",)), Node("c", "x", ("y",), ("w",))]
    s = Span("p", nodes, ("y", "w"), ("x",))
    assert _runner([])._fallback(s, {"x": 1}) == {"y": "b", "w": "c"}


def test_executor_fallback_drops_into_vals():
    """graph/exec.py runs a refused span straight into the step dict: the same drops, captured values kept"""
    from kyojin_core.graph.program import run_fallback
    nodes = [Node("a", "x", ("x",), ("h1",)), Node("b", "x", ("h1",), ("h2",)), Node("c", "x", ("h2",), ("y",))]
    s = Span("p", nodes, ("y",), ("x",))
    vals = {"x": 1}
    run_fallback(s, vals, lambda n, v: v.update({o: n.id for o in n.outs}))
    assert vals == {"x": 1, "y": "c"}
    vals = {"x": 1}
    run_fallback(s, vals, lambda n, v: v.update({o: n.id for o in n.outs}), keep={"h1"})
    assert vals == {"x": 1, "h1": "a", "y": "c"}
