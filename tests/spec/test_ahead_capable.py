# SPDX-License-Identifier: MIT
"""AdaptGate's `ahead`: whether a pool can structurally launch plain rounds ahead (SessionPool.ahead_capable), and the probe's price in /v1/stats."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.lane_store_torch import TorchLaneStore  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import batch_spec_cost  # noqa: E402
from kyojin_core.spec.policy import AdaptGate  # noqa: E402


def make_pool(graph=True, stays=True, state=None):
    pool = SessionPool.__new__(SessionPool)
    state = {"k": torch.zeros(1, 64), "n": 4} if state is None else state
    pool.sess = {s: {"ex": NS(state={"a": dict(state)}), "pos": 4} for s in range(8)}
    pool._graph_ok = lambda rows=0: graph
    pool._inputs_stay, pool._plain_replayed, pool.max_ctx = stays, graph, 64
    return pool


def plain_rounds(pool, gate, ms, n=5, drafters=None, picks=None):
    """rounds of 8 lanes through the store's own plain_ran"""
    drafters = drafters or [None] * 8
    dec = [NS(sid=i, dr=drafters[i], pick=picks) for i in range(8)]
    host = NS(pool=pool, _bs_gates={"adapt": gate}, _bs_wait=(None, 0))
    for _ in range(n):
        TorchLaneStore.plain_ran(NS(host=host), dec, ms)


def head():
    return NS(slot_head=True)


def probe(gate, ms, got):
    for _ in range(gate.TRIES):
        if not gate.skip(8):
            gate.decide(8, 8)
            gate.observe(8, True, got, 56, ms / 1e3, True)


def test_the_predicate_does_not_read_the_last_round():
    pool = make_pool()
    assert pool.ahead_capable(list(range(8)))
    assert pool._plain is None and not pool.launch_ok(list(range(8)))      # no replayed step to launch from, still capable
    pool.max_ctx = 4                                                       # no room is the round's state too
    assert pool.ahead_capable(list(range(8)))


@pytest.mark.parametrize("pool", [make_pool(graph=False), make_pool(stays=False), make_pool(state={"hist": torch.zeros(2), "S": 1})],
                         ids=["eager", "host_rows", "no_rewind"])
def test_a_pool_that_cannot_launch_ahead_prices_its_real_plain_round(pool):
    assert not pool.ahead_capable(list(range(8)))
    gate = AdaptGate(clock=lambda: 0.0)
    plain_rounds(pool, gate, 36.0, drafters=[head() for _ in range(8)])    # followed rounds are as fast as they get
    ad = gate.ad[8]
    assert ad["t_ahead"] == ad["t_plain"] == 0.036 and gate.price(ad) == 0.036
    probe(gate, 60.0, 16)                                                  # 2 tokens a lane in 60 ms: beats 36 ms plain, not 36 / 1.5
    assert gate.won(8)


def test_a_pool_that_launches_ahead_keeps_the_followed_protection():
    gate = AdaptGate(clock=lambda: 0.0, gaps={8: 0.012})                  # the warm-up read 12 ms
    plain_rounds(make_pool(), gate, 36.0, drafters=[head() for _ in range(8)])
    ad = gate.ad[8]
    assert "t_ahead" not in ad and gate.price(ad) == pytest.approx(ad["t_plain"] - 0.012)
    probe(gate, 60.0, 16)
    assert gate.ad[8]["win"] is False


@pytest.mark.parametrize("kw", [{"drafters": [NS(slot_head=False)] * 8}, {"picks": lambda row: 0}], ids=["drafter_stays", "host_pick"])
def test_lanes_that_can_never_be_launched_past_price_their_plain_round(kw):
    gate = AdaptGate(clock=lambda: 0.0)
    plain_rounds(make_pool(), gate, 36.0, **kw)
    assert gate.ad[8]["t_ahead"] == 0.036


@pytest.mark.parametrize("got,win", [(16, False), (40, True)])
def test_stats_show_the_price_and_rounds_of_the_probe(got, win):
    gate = AdaptGate(clock=lambda: 0.0, gaps={8: 0.012})
    plain_rounds(make_pool(), gate, 36.0, drafters=[head() for _ in range(8)])
    cost = batch_spec_cost(gate.ad)["8"]
    assert (cost["t_ahead_ms"], cost["probe_price_ms"], cost["probe_rounds"]) == (None, None, 0)
    probe(gate, 60.0, got)
    assert gate.ad[8]["win"] is win
    cost = batch_spec_cost(gate.ad)["8"]
    assert (cost["t_plain_ms"], cost["probe_price_ms"]) == (36.0, 24.0) and cost["probe_rounds"] >= AdaptGate.STEADY
    assert {"t_spec_ms", "t_plain_ms", "tok_per_slot", "cool", "probes", "expired"} <= set(cost)
    rounds = cost["probe_rounds"]
    if win:                                                                # later drafted rounds are not the probe's
        gate.observe(8, True, got, 56, 0.060, True)
        assert batch_spec_cost(gate.ad)["8"]["probe_rounds"] == rounds
    plain_rounds(make_pool(graph=False), gate, 36.0)
    assert batch_spec_cost(gate.ad)["8"]["t_ahead_ms"] == 36.0
