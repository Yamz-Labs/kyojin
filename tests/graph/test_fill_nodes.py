from types import SimpleNamespace

from kyojin_core.graph.exec import Executor


def _n(i, state=""):
    return SimpleNamespace(id=i, state=state)


def test_fill_nodes_stop_at_last_stateful_node():
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[_n("a"), _n("kv", "kv"), _n("b"), _n("moe"), _n("out")]))
    assert [n.id for n in Executor._fill_nodes(ex)] == ["a", "kv"]


def test_fill_nodes_stateless_graph_runs_everything():
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[_n("a"), _n("b")]))
    assert [n.id for n in Executor._fill_nodes(ex)] == ["a", "b"]
