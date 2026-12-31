# SPDX-License-Identifier: MIT
"""The warm-up reads what drafters that follow a plain round cost it: lanes decode followed, the gate lets the drafters go, they decode free."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.policy import AdaptGate  # noqa: E402
from tests.server.test_launch_ahead import GREEDY, Host  # noqa: E402


@pytest.fixture(autouse=True)
def _gate_default(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)


def test_the_stores_own_rounds_give_the_gap():
    h, gate = Host(4, [24] * 4, GREEDY), AdaptGate(clock=lambda: 0.0)
    h._bs_gates, h._drafter_lost, h._bs_wait = {"adapt": gate}, None, (None, 0)
    h.pool.ahead_capable = lambda sids: True
    for sl in h.live:
        sl.dr = SimpleNamespace(slot_head=True)
    st, gate.calibrating = TorchLaneStore(h), True
    for _ in range(20):
        dec = list(h.live)
        assert gate.skip(4)
        st.decode(dec)
        h.pool.sess = {sl.sid: {"pos": 100} for sl in dec}
        st.plain_ran(dec, 36.0 if dec[0].dr is not None else 24.5)
        del h.pool.sess                                        # the fake pool's decode keeps no sessions
    assert all(sl.dr is None for sl in h.live) and gate.gaps == {4: pytest.approx(0.0115)}
    assert gate.ad[4]["at"] == (tuple(sl.sid for sl in h.live), 100)          # the store says which lanes ran and how long their contexts are


def test_the_warm_up_measures_every_width_and_leaves_the_gate_as_before():
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    gate = AdaptGate(clock=lambda: 0.0)
    eng._bs_gates, eng.warm_ids, eng.ctx, eng.q, eng.thread_name = {"adapt": gate}, list(range(40)), 4096, [], "t"
    eng._batch_spec_ready, eng.log = lambda: True, lambda *a: None
    waves, live = [], []

    def submit(ids, max_new):
        live.append(max_new)
        return SimpleNamespace()

    def step():
        assert gate.calibrating
        waves.append(len(live))
        live.clear()
    eng.submit, eng._guarded_step, eng._busy = submit, step, lambda: bool(live)
    eng._warm_gap(4)
    assert waves == [4, 3, 2] and not gate.calibrating


@pytest.mark.parametrize("rounds, says", [([], "no plain round ran"), ([False], "never launched ahead"), ([True], "measure failed")])
def test_an_empty_warm_up_line_says_why(rounds, says):
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    gate, out = AdaptGate(clock=lambda: 0.0), []
    eng._bs_gates, eng.warm_ids, eng.ctx, eng.q, eng.thread_name = {"adapt": gate}, list(range(40)), 4096, [], "t"
    eng._batch_spec_ready, eng.log, eng._busy = lambda: True, out.append, lambda: False

    def submit(ids, max_new):
        while rounds:
            gate.ran(2, 0.02, followed=True, ahead=rounds.pop())
    eng.submit = submit
    eng._warm_gap(2)
    assert says in out[0]
