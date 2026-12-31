"""Node outputs die after their last reader: live objects stay flat over N requests, hook or not, Executor and ProgramExecutor."""
import gc
import json
import os
import weakref

import pytest

from kyojin_core.graph import Executor, build, from_gguf_meta
from kyojin_core.graph.program import ProgramExecutor, compile_program

HERE = os.path.dirname(__file__)
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))


class Val:
    """one node output; weakref-able, counted while alive"""
    alive = weakref.WeakSet()
    peak = 0

    def __init__(self):
        Val.alive.add(self)


def fake_backend(g):
    class Fake:
        name = "fake"
    for b in g.required_blocks():
        def mk(b):
            def f(*ins, **kw):
                Val.peak = max(Val.peak, len(Val.alive))               # CPython frees at refcount 0: the live set is exact without gc
                n_out = {"moe_route": 2}.get(b, 1)
                if b == "depth_mix":
                    n_out = kw["n_query"]
                v = tuple(Val() for _ in range(n_out))
                return v if n_out > 1 else v[0]
            return f
        setattr(Fake, b, staticmethod(mk(b)))
    return Fake()


def _alive():
    gc.collect()
    return len(Val.alive)


@pytest.mark.parametrize("kind", ["plain", "hook", "program"])
def test_live_values_flat_over_requests(kind):
    g = build(from_gguf_meta(META), TENSORS)
    be = fake_backend(g)
    new_state = lambda s, spec: {}
    if kind == "program":
        ex = ProgramExecutor(compile_program(g, []), be, lambda n: object(), new_state=new_state)
    else:
        ex = Executor(g, be, lambda n: object(), new_state=new_state, hook=(lambda n, v: None) if kind == "hook" else None)
    counts, peaks = [], []
    for _ in range(6):
        Val.peak = 0
        out = ex.run(tokens=[1, 2], pos=[0, 1])
        assert set(out) == {"logits"}
        peaks.append(Val.peak)
        del out
        counts.append(_alive())
    assert counts[0] <= 2, counts                         # only the graph outputs may survive a request, never the ~thousands of node outputs
    assert max(counts) <= counts[0], counts                                   # flat: no growth with the request count
    assert max(peaks) <= 40 and peaks[-1] <= peaks[0], (peaks, len(g.nodes))   # peak INSIDE a request: a few live values, not one per node


def test_hook_still_sees_the_node_outputs():
    g = build(from_gguf_meta(META), TENSORS)
    seen = []
    ex = Executor(g, fake_backend(g), lambda n: object(), new_state=lambda s, spec: {}, hook=lambda n, v: seen.append(all(o in v for o in n.outs)))
    ex.run(tokens=[1, 2], pos=[0, 1])
    assert seen and all(seen)
