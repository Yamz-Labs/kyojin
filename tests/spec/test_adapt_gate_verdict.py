# SPDX-License-Identifier: MIT
"""AdaptGate verdicts: a probe is judged on its net time against plain rounds, and the retry after a loss depends on how clear it was."""
import random

import pytest

from kyojin_core.spec.policy import AdaptGate

N, K, PLAIN = 4, 3, 0.030


@pytest.fixture(autouse=True)
def _gate_default(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)


def _gate():
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(N, PLAIN)
    assert not g.skip(N)
    return g


def _round(g, tokens, plain_rounds):
    """a drafted round of `tokens` tokens a lane that takes `plain_rounds` plain rounds"""
    return g.observe(N, True, int(round(tokens * N)), K * N, plain_rounds * PLAIN, True)


def _judge(g, tokens, plain_rounds):
    """rounds until the probe's verdict"""
    for i in range(1, g.TRIES + 1):
        _round(g, tokens, plain_rounds)
        if g.trial is None:
            return i
    raise AssertionError("no verdict")


def _plain_until_probe(g):
    plain = 0.0
    while g.skip(N):
        g.ran(N, PLAIN)
        plain += PLAIN
        assert plain < 3600
    return plain


@pytest.mark.parametrize("start", [1, 2, 4])
def test_a_noisy_start_of_a_paying_width_stays_on(start):
    g = _gate()
    for _ in range(start):
        _round(g, 1.25, 1.8)                               # few drafts taken: well over the price
    for i in range(200):
        _round(g, 3.0 if i % 3 else 2.0, 1.8)
    assert g.won(N)


def test_one_bad_round_is_no_verdict():
    g = _gate()
    _round(g, 1.0, 1.9)
    _round(g, 2.0, 1.9)
    assert g.trial == N and not g.refused(N)


def test_a_losing_width_goes_off_within_the_budget():
    g, rng, net = _gate(), random.Random(3), 0.0
    while g.trial == N:
        tokens = rng.choice((1.0, 2.0, 3.0))
        net += 2.4 - tokens
        _round(g, tokens, 2.4)
    assert g.refused(N) and net < g.SLACK + 1.4 and g.ad[N]["probe_rounds"] <= g.TRIES


def test_a_terrible_width_goes_off_in_a_few_rounds():
    g = _gate()
    assert _judge(g, 1.0, 4.0) <= 4 and g.refused(N)


def test_a_narrow_loss_is_retried_sooner_than_a_clear_one():
    waits = []
    for plain_rounds in (2.05, 4.0):                       # 2 tokens a lane: 2.5 % and 50 % of the time lost
        g = _gate()
        _judge(g, 2.0, plain_rounds)
        assert g.refused(N)
        waits.append(_plain_until_probe(g))
    assert waits[0] < 0.5 * waits[1] and waits[1] <= AdaptGate.RETRY_S + 1.0


@pytest.mark.parametrize("plain_rounds", [2.0, 2.01, 2.3, 8.0])
def test_total_probe_time_stays_bounded_over_a_long_run(plain_rounds):
    g, plain, probes = _gate(), 0.0, 0.0
    while plain < 1800.0:
        if g.skip(N):
            g.ran(N, PLAIN)
            plain += PLAIN
        else:
            _round(g, 2.0, plain_rounds)
            probes += plain_rounds * PLAIN
            if g.won(N):
                return                                     # break-even may go either way: a win is no probe
    last = g.TRIES * plain_rounds * PLAIN                  # the probe under way when the budget was checked
    assert probes <= g.GROSS * plain + last
    assert g.ad[N].get("lost_s", 0.0) <= g.LOSS_SHARE * plain + g.SLACK * PLAIN + plain_rounds * PLAIN


def test_a_probe_cut_off_by_another_width_keeps_its_sum():
    g = _gate()
    for _ in range(3):
        g.ran(2, PLAIN)
    for _ in range(40):                                    # the lane count never holds for more than one round
        if g.trial is None and g.ad[N].get("probed"):
            break
        g.skip(N)
        _round(g, 2.0, 2.6)
        g.skip(2)
    assert g.refused(N)


def test_a_winning_width_that_loses_its_price_keeps_its_verdict():
    """the plain price of a width can go away again (another batch's is dropped): no price, no verdict, never an error that ends every request"""
    g = _gate()
    _judge(g, 3.0, 1.2)
    assert g.won(N)
    for _ in range(g.STEADY):
        _round(g, 3.0, 1.2)
    g.ad[N].pop("t_ahead", None)
    g.ad[N]["t_plain"] = None
    _round(g, 3.0, 1.2)
    assert g.won(N)


@pytest.mark.parametrize("gain, stays", [(0.02, False), (-0.02, False), (0.20, True)])
def test_a_probe_that_spends_its_rounds_undecided_keeps_plain(gain, stays):
    """a few percent either way is inside the error of the plain price: decided by the sign, a tie used to draft for good (served 8 lanes:
    +2 % read on a price 6 % high, 8 % slower than plain over a whole wave)"""
    g = _gate()
    for i in range(g.TRIES):
        if g.trial != N:
            break
        _round(g, 1.5 if i % 2 else 2.5, 2.0 / (1.0 + gain))  # rounds as unlike as the drafts they take, 2 tokens a lane in the mean
    assert g.trial is None and g.won(N) is stays


def test_lanes_reopens_after_losing_run_as_probe_with_budget():
    """a width turned off by a losing run reopens as a probe once all losing-run requests are gone; clear loss stays off; second reopen obeys budget"""
    class _Req:
        pass

    g = _gate()
    _judge(g, 3.0, 1.2)
    assert g.won(N)
    for _ in range(30):
        _round(g, 3.0, 1.2)
    bad = [_Req() for _ in range(N)]
    g.lanes(N, bad)
    for _ in range(40):
        if not g.won(N):
            break
        _round(g, 1.0, 2.5)
    assert g.refused(N) and g.ad[N].get("run_off") is True

    # while any request from the losing run is still active, the width stays off
    fresh = [_Req() for _ in range(N)]
    g.lanes(N, [bad[0], *fresh[1:]])
    assert g.refused(N)

    # once all losing-run requests are gone, the first reopen is free and starts a probe (not win=True)
    g.lanes(N, fresh)
    assert not g.won(N) and not g.refused(N) and g.ad[N]["t_plain"] == pytest.approx(PLAIN)
    assert not g.skip(N) and g.trial == N

    # if the probe loses clearly, run_off is False so even newer requests do not trigger an immediate reopen
    _judge(g, 1.0, 4.0)
    assert g.refused(N) and g.ad[N].get("run_off") is False
    g.lanes(N, [_Req() for _ in range(N)])
    assert g.refused(N)

    # if a second losing run happens without enough plain bank, budget prevents unbounded churn reopens
    g2 = _gate()
    _judge(g2, 3.0, 1.2)
    for _ in range(30):
        _round(g2, 3.0, 1.2)
    for attempt in range(2):
        rset = [_Req() for _ in range(N)]
        g2.lanes(N, rset)
        for _ in range(40):
            if not g2.won(N):
                break
            _round(g2, 1.0, 2.5)
        assert g2.refused(N) and g2.ad[N].get("run_off") is True
        if attempt == 0:
            g2.lanes(N, [_Req() for _ in range(N)])
            assert not g2.skip(N)
            _judge(g2, 3.0, 1.2)
            assert g2.won(N)
            for _ in range(30):
                _round(g2, 3.0, 1.2)
        else:
            g2.lanes(N, [_Req() for _ in range(N)])
            assert g2.refused(N)
