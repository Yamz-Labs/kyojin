"""A pool's later sessions share the first one's graph passes; states, patches and captures stay their own."""
import types

from kyojin_core.graph import exec as X
from kyojin_core.graph.sessions import SessionPool


def _pool(monkeypatch):
    built, init = [], X.Executor.__init__

    def counted(self, *a, **k):
        built.append(1)
        init(self, *a, **k)
    monkeypatch.setattr(X.Executor, "__init__", counted)
    from kyojin_core.graph.spec import Graph
    g = Graph("toy", {}, nodes=[], states={"a": {}, "b": {}}, inputs=(), outputs=[])
    return SessionPool(g, types.SimpleNamespace(name="toy"), lambda n: None, lambda slot, spec: {"slot": slot}, max_ctx=64, max_sessions=3), built


def test_one_plan_for_every_open_session(monkeypatch):
    pool, built = _pool(monkeypatch)
    a, b = (pool.sess[pool.open()]["ex"] for _ in range(2))
    assert len(built) == 1 and a.g is b.g and vars(a).keys() - {"plan_error"} <= vars(b).keys()
    assert a.state.keys() == b.state.keys() and all(a.state[k] is not b.state[k] for k in a.state)
    assert b.state["a"]["max_ctx"] == 64
    pool.set_patches({"n": len})
    b.patch["m"], b.captured["x"] = len, 1
    assert "m" not in a.patch and not a.captured


def test_a_reopen_plans_again(monkeypatch):
    pool, built = _pool(monkeypatch)
    first, other = pool.open(), pool.open()
    keep = pool.sess[first]["ex"]
    pool.close(other)
    pool.open()
    assert len(built) == 1
    pool.close(first)
    pool.open()
    assert len(built) == 2 and keep is not None
