"""Stepper.launch_argmax must find the 1-row argmax program step() traced (same progs key), else every served greedy decode step falls back to the
synchronous step_argmax and the one-step-ahead pipeline never runs."""
import pytest
from types import SimpleNamespace

mx = pytest.importorskip("mlx.core")


def test_launch_argmax_uses_step_program(monkeypatch):
    from kyojin_core.backends import mlx_stepper as MS
    from kyojin_core.engine.graph_decode_ops import _Traced
    st = MS.Stepper.__new__(MS.Stepper)
    st.n, st._rope, st._ple_nodes, st._rt, st.ex = 7, False, [], [], SimpleNamespace(state={})
    monkeypatch.setattr(st, "_set_live", lambda n: 16, raising=False)
    calls = []

    def prog(toks, pos):
        calls.append((toks.tolist(), pos.tolist()))
        return mx.array(42, dtype=mx.int32), ()

    st.progs = {(1, "last", True, 16, False): (_Traced(prog, None), [st], [], None)}               # the key step(ids=[t], rows="last", return_argmax=True) stores (T, rows, argmax, live, capture)
    monkeypatch.setattr(st, "step_argmax", lambda ids: pytest.fail("fell back to the synchronous step_argmax"), raising=False)
    out = st.launch_argmax(5)
    assert int(out.item()) == 42 and calls == [([5], [7])] and st.n == 8
