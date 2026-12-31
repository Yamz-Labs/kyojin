"""One walk over the arrays of a state (arrays.leaves) and one release of what an engine retains after an OOM (scheduler._free_retained), for every backend."""
import types

import numpy as np

from kyojin_core import arrays
from kyojin_core.engine import warmup
from kyojin_core.engine.scheduler import EngineLifecycleMixin


def _is_np(a):
    return isinstance(a, np.ndarray)


def test_leaves_names_each_array_once_and_skips_attributes():
    a, b, w = np.zeros(4, np.float32), np.zeros(2, np.float16), np.zeros(100)
    st = types.SimpleNamespace(k=[a, None, a], w=w, n=3)
    st.me = st                                                         # a cycle ends
    tree = {"s0": st, "s1": {"deep": {"x": b}}}
    got = [(n, x.nbytes) for n, x in arrays.leaves(tree, _is_np, skip=("w",))]
    assert got == [("s0.k", 16), ("s1.deep", 4)]
    assert ("s0.w", 800) in [(n, x.nbytes) for n, x in arrays.leaves(tree, _is_np)]
    assert [n for n, _ in arrays.leaves(tree, _is_np, skip=("w",), max_depth=2)] == []
    seen: set = set()
    rt = types.SimpleNamespace(owns_array=_is_np)
    assert warmup.state_bytes_by_key(rt, {"x": [a]}, seen=seen) == {"x": 16} and warmup.state_bytes_by_key(rt, {"y": [a]}, seen=seen) == {}


def test_free_retained_runs_every_step_when_one_raises():
    did = []

    class E(EngineLifecycleMixin):
        def _drop_work(self):
            did.append("work")
            raise RuntimeError("released twice")

        def _drop_held(self):
            did.append("held")

        def _empty_cache(self):
            did.append("cache")

    E.__new__(E)._free_retained()
    assert did == ["work", "held", "cache"]
