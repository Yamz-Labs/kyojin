# SPDX-License-Identifier: MIT
"""The shared graph pool when a capture begins (torch_graph_decode_ops.ScratchPool, graph_decode_ops.capture_into), over a stand-in for torch's
allocator that keeps its rule: a pool that was used is refused once no graph is left in it. No GPU."""
import gc

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_graph_decode_ops as T  # noqa: E402
from kyojin_core.engine import graph_decode_ops as R  # noqa: E402


@pytest.fixture
def graphs(monkeypatch):
    use, made = {}, []

    class Graph:
        pool = None

        def begin(self, pool):
            if use.get(pool, 1) <= 0:
                raise RuntimeError("use_count > 0 INTERNAL ASSERT FAILED")
            use[pool], self.pool = use.get(pool, 0) + 1, pool

        def __del__(self):
            if self.pool is not None:
                use[self.pool] -= 1

        def cut(self, action):
            action()

    def handle():
        made.append(1)
        return 0, len(made)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", handle)
    monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [])
    Graph.use = use
    return Graph


def _capture(sp, g):
    def into(body, pool):
        g.begin(pool)
        return body()
    return sp.capture(g, dict, into)


def test_a_gc_pass_before_the_capture_begins_does_not_empty_the_pool(graphs, monkeypatch):
    sp, g = T.ScratchPool(), graphs()
    assert _capture(sp, g) == ({}, True)
    g.me = g                                                       # a dropped round: only a reference cycle holds its graph
    look = sp.live
    monkeypatch.setattr(sp, "live", lambda pool: (gc.collect(), look(pool))[1])
    del g
    new = graphs()
    assert _capture(sp, new) == ({}, True)
    monkeypatch.undo()


def test_a_pool_no_capture_can_begin_in_is_left(graphs):
    sp, g = T.ScratchPool(), graphs()
    _capture(sp, g)
    graphs.use[g.pool] = 0
    assert _capture(sp, graphs()) == (None, False)                 # the caller captures in a pool of its own
    new = graphs()
    assert _capture(sp, new) == ({}, True) and new.pool != g.pool


def test_a_capture_that_does_not_begin_gives_the_stream_back():
    log = []

    class Stream:
        def __enter__(self):
            log.append("on")

        def __exit__(self, *a):
            log.append("off")

    class Scope:
        stream_ctx = Stream()

        def __enter__(self):
            self.stream_ctx.__enter__()
            raise RuntimeError("begin")

    class Ops:
        tensor_type = torch.Tensor
        rng_state = staticmethod(lambda: None)
        graph_scope = staticmethod(lambda g, pool: Scope())
        clear_blas_workspaces = staticmethod(lambda: log.append("clear"))
    with pytest.raises(RuntimeError, match="begin"):
        R.capture_into(Ops, None, dict)
    assert log == ["clear", "on", "off", "clear"] and gc.isenabled()


def test_drop_memos_clears_parked_stack_group_outputs():
    from kyojin_core.graph.linear_merge_run import StackGroup

    class _Group(StackGroup):
        stats = {"launches": 0, "saved": 0, "miss": 0}

        def sig_of(self, x):
            return id(x)

    g = _Group(["a", "b"], [2, 2], entry=None)
    x = torch.zeros(1, 4)
    y_a = g.take("a", x, lambda _, v: torch.ones(1, 4))
    assert y_a.shape == (1, 2) and "b" in g._park and g._x is x and g._sig == id(x)
    T.TorchDecodeOps.drop_memos()
    assert g._park == {} and g._x is None and g._sig is None


def test_capture_into_clears_blas_workspaces_before_and_after_capture():
    log = []

    class Stream:
        def __enter__(self):
            log.append("on")

        def __exit__(self, *a):
            log.append("off")

    class Scope:
        stream_ctx = Stream()

        def __enter__(self):
            self.stream_ctx.__enter__()
            log.append("enter")

    class Graph:
        def capture_end(self):
            log.append("end")

    class Ops:
        tensor_type = torch.Tensor
        rng_state = staticmethod(lambda: None)
        graph_scope = staticmethod(lambda g, pool: Scope())
        clear_blas_workspaces = staticmethod(lambda: log.append("clear"))
        unwind_queues = staticmethod(lambda: log.append("unwind"))
        end_pool_routing = staticmethod(lambda g: None)
        synchronize = staticmethod(lambda: None)
        reset_generator_capture = staticmethod(lambda: None)
        set_rng_state = staticmethod(lambda s: None)

    assert R.capture_into(Ops, Graph(), lambda: (log.append("body"), "ok")[1]) == "ok"
    assert log == ["clear", "on", "enter", "body", "end", "off", "clear"]
    log.clear()
    assert R.capture_into(Ops, Graph(), lambda: (_ for _ in ()).throw(RuntimeError("boom"))) is None
    assert log == ["clear", "on", "enter", "unwind", "end", "off", "clear"]
