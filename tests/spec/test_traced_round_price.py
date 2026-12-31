"""A round that traced a program is no price of its width."""
import types

import pytest

from kyojin_core.engine.lone import LoneRun


def _run(on_verify):
    """one spec_round of a LoneRun whose verify calls on_verify(stepper) -> the `captured` flag the policy got"""
    st, seen = types.SimpleNamespace(stats={"traced": 3}), {}
    run = LoneRun.__new__(LoneRun)
    run.eng, run.clock, run.pend = types.SimpleNamespace(st=st), lambda: 0.0, types.SimpleNamespace(caught=0)
    run.dp = types.SimpleNamespace(observe=lambda *a, captured=False, built=False, **k: seen.update(captured=captured, built=built))
    run.tally = lambda *a: None
    ver = types.SimpleNamespace(t_verify=0.0, t_commit=0.0)

    def turn(dp, dr, sst, verify, tok, left, **kw):
        verify([1, 2])
        on_verify(st)
        return [1, 2], types.SimpleNamespace(emitted=[1], accepted=0)
    return run, ver, turn, seen


@pytest.mark.parametrize("traces", [0, 1])
def test_traced_round_is_not_a_price(monkeypatch, traces):
    def on_verify(st):
        st.stats["traced"] += traces
    run, ver, turn, seen = _run(on_verify)
    monkeypatch.setattr("kyojin_core.engine.lone.turn", turn)
    run.spec_round(None, None, lambda d: ver, 0, 8)
    assert seen["captured"] is seen["built"] is bool(traces)
