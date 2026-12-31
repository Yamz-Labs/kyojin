"""Mistral 5 (gated DeltaProduct) K-lane decode: the compiled batched step == each lane stepped alone (tiny graph, CPU fp32).
On the GPU the fused batched DeltaProduct reads and writes the pooled S / hist (gdp_sessions_fused); off that path (CPU, or gdp_batched off) the
per-session gdp() runs on the lane's own dict and pooling those states would freeze their recurrence at the trace-time value."""
import pytest

mx = pytest.importorskip("mlx.core")

import test_mistral5_mlx as T  # noqa: E402  (tests/mlx on sys.path: rootdir conftest / same dir)

import kyojin_core.backends.mlx_batch_decode as BD  # noqa: E402
from kyojin_core.engine.decode_plan import pool_unread
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402

CAP, CHUNK = 64, 8


@pytest.fixture
def lanes_and_ref(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")
    W, toks, _ = T._weights(mx.float32)
    toks = [int(t) for t in toks]
    wget = W.get                                       # one weight getter for every lane: the compiled K-lane step requires shared weights

    def mk(compile_):
        be = MLXBackend()
        be.__dict__["_stream"] = mx.float32
        return Stepper(Executor(build(dict(T.CFG)), be, wget, new_state_fixed(CAP)), chunk=CHUNK, compile=compile_)
    P = [toks[:7], toks[3:12], toks[1:5]]
    ref, lanes, nxt = [mk(False) for _ in P], [mk(True) for _ in P], []
    for r, p in enumerate(P):
        lg = ref[r].prefill(p)
        lanes[r].prefill(p)
        nxt.append(int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item()))
    return lanes, ref, nxt


def test_gdp_states_are_not_pooled_without_the_batched_kernel(monkeypatch):
    from types import SimpleNamespace as NS

    import kyojin_core.ext.mlx.gdn_fuse as M5
    g = build(dict(T.CFG))
    rec = {n.state for n in g.nodes if n.block == "gdn"}
    assert rec and pool_unread(g, gdp_ok_fn=BD.XP.gdp_ok) == rec          # CPU: the fused batched kernel is GPU-only
    node = NS(state="rec0", block="gdn", params={"n_hh": 3, "gate_first": True, "dk": 128, "dv": 64, "n_k": 24, "n_v": 24})
    g2 = NS(nodes=[node])
    monkeypatch.setattr(M5, "gdp_batched", lambda: True)
    monkeypatch.setattr(M5, "_gdp_fused_ok", lambda *a: True)
    assert pool_unread(g2, gdp_ok_fn=BD.XP.gdp_ok) == set()                # gdp_sessions_fused reads/writes the pool
    monkeypatch.setattr(M5, "gdp_batched", lambda: False)
    assert pool_unread(g2, gdp_ok_fn=BD.XP.gdp_ok) == {"rec0"}             # per-session gdp() keeps its own dict


def test_compiled_batch_step_equals_solo(lanes_and_ref, monkeypatch):
    lanes, ref, toks = lanes_and_ref
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._PROGS.clear(); BD.ROUNDS._SEEN.clear(); BD.ROUNDS._NO_COMPILE.clear()
    try:
        for step in range(10):
            solo = []
            for r, st in enumerate(ref):
                o = st.step([toks[r]])
                solo.append(int(mx.argmax((o[0] if isinstance(o, tuple) else o).reshape(-1)).item()))
            am, _ = BD.batch_step(lanes, toks)
            assert [int(x) for x in am.tolist()] == solo, (step, am.tolist(), solo)
            toks = solo
        assert BD.ROUNDS._PROGS, "the K-lane step never compiled"
    finally:
        BD.flush_pool()
        BD.ROUNDS._PROGS.clear(); BD.ROUNDS._SEEN.clear()
