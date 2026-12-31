"""Pipelined plain decode (MlxEngine loop + Stepper.launch_argmax): the host builds step n+1 on the LAZY token of step n while the device runs step n. The tokens,
the stop / length ends and the state left behind (prefix reuse of the next request) equal the non-pipelined loop. Toy qwen3_5_moe graph, MLX CPU, compiled
fixed-state Stepper (pipeline_ok forced off: the old loop)."""
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph"))

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

CAP, CHUNK = 96, 8


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


@pytest.fixture(scope="module")
def tw():
    import test_router_fp32 as R
    from test_mlx_rowtable_compile import _weights
    mx.set_default_device(mx.cpu)
    return _weights(R)


def _factory(tw):
    W, TC = tw

    def make():
        mx.set_default_device(mx.cpu)
        g = build(dict(TC), set(W))
        return Stepper(Executor(g, MLXBackend(), lambda n: W.get(n), new_state_fixed(CAP)), chunk=CHUNK, compile=True)
    return make


def _serve(tw, reqs):
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5])
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    out = []
    try:
        for ids, kw in reqs:
            h = eng.submit(list(ids), **kw)
            toks = []
            while True:
                ev = h.events.get(timeout=120)
                if ev[0] != "tok":
                    break
                toks.append(ev[1])
            out.append((toks, ev[1], list(eng.fed), eng.st.n))
    finally:
        eng.stop()
    return out


def _reqs(stop):
    rs = np.random.RandomState(4)
    a = [int(t) for t in rs.randint(0, 97, 14)]
    return [(a, dict(max_new=12)), (a, dict(max_new=1)), (a, dict(max_new=2)), (a + [3, 5, 7], dict(max_new=9)),
            (a, dict(max_new=30, stop_ids=(stop,)))]


def test_pipelined_loop_equals_the_plain_loop_tokens_ends_and_state(tw, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(Stepper, "pipeline_ok", lambda self: False)
        base = _serve(tw, _reqs(-1))
        stop = base[0][0][4]                                              # a token the model really emits: the last request stops on it mid-stream
        base = _serve(tw, _reqs(stop))
    calls = []
    orig = Stepper.launch_argmax
    monkeypatch.setattr(Stepper, "launch_argmax", lambda self, tok: (calls.append(1), orig(self, tok))[1])
    got = _serve(tw, _reqs(stop))
    assert calls, "the pipelined path never ran"
    for (bt, br, _, _), (gt, gr, gf, gn) in zip(base, got):
        assert gt == bt and gr == br
        assert gn == len(gf)                                              # the state the next request reuses is exactly what was fed
    assert got[-1][1] == "stop" and len(got[-1][0]) < 30
    assert base[1][0] == got[1][0] and len(got[1][0]) == 1                # max_new=1: no step ahead needed


def test_pipeline_ok_rules(tw, monkeypatch):
    st = _factory(tw)()
    assert st.pipeline_ok() is True
    st.compile = False
    assert st.pipeline_ok() is False
    st.compile, st._rt = True, ["a host row table"]
    assert st.pipeline_ok() is False
