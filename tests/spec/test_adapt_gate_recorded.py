# SPDX-License-Identifier: MIT
"""AdaptGate on rounds recorded from served runs (tests/spec/data/gate_*.json: lanes, the plain rounds, and every drafted round as
[drafts a lane, tokens, ms, steady]), and on the case the price rule must not get wrong."""
import collections
import json
from pathlib import Path

import pytest

from kyojin_core.spec.policy import AdaptGate, BatchLength

DATA = Path(__file__).parent / "data"


@pytest.fixture(autouse=True)
def _gate_default(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)


def _load(name):
    rec = json.loads((DATA / f"gate_{name}.json").read_text())
    return rec, rec["lanes"], sorted(rec["plain_ms"])[len(rec["plain_ms"]) // 2]


def _calibrated(n, followed, free):
    """a gate after its warm-up: rounds of `n` lanes with drafters, then without, and the widths' records forgotten"""
    warm = AdaptGate(clock=lambda: 0.0)
    warm.calibrating = True
    for ms in followed:
        assert warm.skip(n) and warm.keeps(n) is (len(warm.ad[n].get("fol", ())) < warm.GAP_ROUNDS)
        warm.ran(n, ms / 1e3, followed=True)
    for ms in free:
        warm.ran(n, ms / 1e3)
    return AdaptGate(clock=lambda: 0.0, gaps=warm.gaps)


def _replay(g, rec, plain, rounds):
    """the gate plays `rounds` in their order with the real BatchLength -> the width was marked lost"""
    n, kmax, lost = rec["lanes"], rec["kmax"], False
    ln = BatchLength(kmax, warm=4 if kmax >= 8 else 2)
    for k, got, ms, steady in rounds:
        ln.pick(plain)
        ln.share([[0.5] * ln.cap(k, n)] * n, k)
        for lane in range(n):
            accepted = (got - n) // n + (lane < (got - n) % n)
            ln.took(max(k, accepted), accepted)
        if steady:
            ln.timed(k, ms)
        lost |= g.observe(n, True, got, k * n, ms / 1e3, bool(steady), shorten=lambda k=k: ln.shorten(k))
        if lost:
            break
    return lost


def test_a_short_draft_that_pays_is_kept_when_every_plain_round_was_followed():
    """served: followed rounds only, priced 25.8 ms / 1.5, and the width was given up on the last of these rounds. Followed and free rounds cost the
    same on that card (24.8 / 24.6 ms)"""
    rec, n, plain = _load("short_draft_pays_long_ones_tried")
    g = _calibrated(n, [24.8] * 5, [24.6] * 5)
    for ms in rec["plain_before_ms"]:
        g.ran(n, ms / 1e3, followed=True)
    assert "t_ahead" not in g.ad[n] and g.price(g.ad[n]) == pytest.approx(0.0256, abs=2e-4)
    assert not g.skip(n)
    assert not _replay(g, rec, plain, rec["rounds"]) and g.won(n)


@pytest.mark.parametrize("name, plain_before", [("stale_plain_price_4_lanes", "served"), ("stale_plain_price_2_lanes", "admission left out")])
def test_a_losing_width_goes_plain(name, plain_before):
    """the 2 lane price was read with a refused admission between every two rounds: the engine leaves that time out now"""
    rec, n, plain = _load(name)
    g = AdaptGate(clock=lambda: 0.0)
    for ms in rec["plain_before_ms"] if plain_before == "served" else rec["plain_ms"][:6]:
        g.ran(n, ms / 1e3)
    assert not g.skip(n)
    assert _replay(g, rec, plain, rec["rounds"]) and g.refused(n)


def test_long_good_and_bad_stretches_of_a_draft_that_pays_on_average_keep_it():
    rec, n, plain = _load("long_good_and_bad_stretches")
    g = AdaptGate(clock=lambda: 0.0)
    for ms in rec["plain_before_ms"]:
        g.ran(n, ms / 1e3)
    assert not g.skip(n)
    assert not _replay(g, rec, plain, rec["rounds"]) and not g.refused(n)


@pytest.mark.parametrize("tokens, pays", [(2, False), (3, True)])
def test_eight_lanes_followed_36_ms_free_24_5(tokens, pays):
    """drafted rounds of 56 ms: 2 tokens a lane is 28 ms a token, under the followed 36 ms and over the free 24.5 ms"""
    g = _calibrated(8, [36.0] * 5, [24.5] * 5)
    for _ in range(3):
        g.ran(8, 0.036, followed=True)
    assert g.price(g.ad[8]) == pytest.approx(0.0245) and not g.skip(8)
    for _ in range(g.TRIES):
        g.observe(8, True, 8 * tokens, 24, 0.056, True)
        if g.trial is None:
            break
    assert g.won(8) is pays


def test_a_width_not_measured_takes_the_nearest_gap_and_none_at_all_gives_no_verdict():
    g = _calibrated(8, [36.0] * 5, [24.5] * 5)
    for n in (3, 12):
        for _ in range(3):
            g.ran(n, 0.036, followed=True)
        assert g.price(g.ad[n]) == pytest.approx(0.0245)
    blind = AdaptGate(clock=lambda: 0.0)                   # no warm-up: nothing to price a followed round with
    for _ in range(3):
        blind.ran(4, 0.036, followed=True)
    assert blind.price(blind.ad[4]) is None and blind.skip(4) and not blind.open(4)
    assert blind.keeps(4)                                  # for HOLD seconds, then the drafters go ...
    for _ in range(int(blind.HOLD / 0.036) + 1):
        blind.ran(4, 0.036, followed=True)
    assert not blind.keeps(4)
    for _ in range(5):
        blind.ran(4, 0.0245)                               # ... and the free rounds give the price and the gap
    assert blind.price(blind.ad[4]) == 0.0245 and blind.gaps[4] == pytest.approx(0.0115) and not blind.skip(4)


def test_the_engine_keeps_the_gap_when_it_forgets_the_warm_up(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.rate2u, eng._plain_rt, eng._bs_adapt, eng._bs_len, eng._bs_lost = collections.Counter(), {}, {}, {}, [None, 0]
    from kyojin_core.spec.policy import batch_gates
    eng._bs_gates = batch_gates(adapt_args=(eng._bs_adapt, eng._bs_lost))
    eng._bs_gates["adapt"].gaps[4] = 0.0115
    eng._forget_costs()
    assert eng._bs_gates["adapt"].gaps == {4: 0.0115} and not eng._bs_adapt


def _rounds(g, ms, at, followed=False, n=9):
    for _ in range(n):
        g.ran(4, ms / 1e3, followed=followed, at=at)


@pytest.mark.parametrize("later", [((4, 5, 6, 7), 800), ((0, 1, 2, 3), 18000)], ids=["other lanes", "same lanes, far longer contexts"])
def test_the_gap_is_never_read_across_two_batches(later):
    """free rounds on short contexts (22 ms), then followed ones on long contexts (26.5): that is no 4.5 ms gap"""
    g = AdaptGate(clock=lambda: 0.0, gaps={4: 0.0002})
    _rounds(g, 22.0, ((0, 1, 2, 3), 800))
    _rounds(g, 26.5, later, followed=True)
    assert g.gaps == {4: 0.0002}                           # the last good one stays ...
    _rounds(g, 26.3, later, n=3)
    assert g.gaps[4] == pytest.approx(0.0002)              # ... until the new batch has rounds of both kinds


def test_close_contexts_of_the_same_lanes_give_the_gap():
    g = AdaptGate(clock=lambda: 0.0)
    for i in range(9):
        g.ran(4, 0.0265, followed=True, at=((0, 1, 2, 3), 18000 + 40 * i))
    for i in range(3):
        g.ran(4, 0.0245, at=((0, 1, 2, 3), 18360 + 40 * i))
    assert g.gaps[4] == pytest.approx(0.002)


def test_the_served_run_that_kept_drafting_still_does():
    rec, n, plain = _load("short_draft_stays_on_served")
    g = AdaptGate(clock=lambda: 0.0, gaps={n: rec["gap_ms"] / 1e3})
    for ms in rec["plain_before_ms"]:
        g.ran(n, ms / 1e3, followed=True)
    assert not g.skip(n)
    assert not _replay(g, rec, plain, rec["rounds"]) and not g.refused(n) and g.won(n)


@pytest.mark.parametrize("walls, price", [([88.6, 85.2, 97.5, 111.7, 143.6, 133.3], 97.5),        # served: 111.7 kept, the run's later rounds took 101.7
                                          ([26.0, 26.0, 27.0, 37.0, 32.0, 31.0], 27.0),           # served: 31.2 kept, later 26.2
                                          ([17.0, 16.3, 15.8], 16.3)])                            # three rounds still make a price
def test_half_of_a_few_rounds_being_slow_does_not_set_the_price(walls, price):
    g = AdaptGate(clock=lambda: 0.0)
    for ms in walls:
        g.ran(4, ms / 1e3, followed=True, ahead=False)
    assert g.price(g.ad[4]) == pytest.approx(price / 1e3)


A, B = ((0, 1, 2, 3), 800), ((4, 5, 6, 7), 18000)


@pytest.mark.parametrize("ahead", [True, False])
@pytest.mark.parametrize("first, then, followed, price", [(22.0, 26.5, True, 26.3), (26.5, 22.0, False, 22.0)], ids=["longer", "shorter"])
def test_the_price_is_the_new_batchs_and_the_old_one_serves_meanwhile(ahead, first, then, followed, price):
    g = AdaptGate(clock=lambda: 0.0, gaps={4: 0.0002})
    for _ in range(9):
        g.ran(4, first / 1e3, followed=not followed, at=A, ahead=ahead)
    old = g.price(g.ad[4])
    for i in range(3):
        assert g.price(g.ad[4]) == pytest.approx(old)
        g.ran(4, then / 1e3, followed=followed, at=B, ahead=ahead)
    want = price if ahead else then                        # not launched ahead: a followed round is the price itself
    assert g.price(g.ad[4]) == pytest.approx(want / 1e3)


def test_a_batch_that_changes_at_each_turn_never_loses_its_price():
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(4, 0.025, at=A)
    for turn in range(20):
        g.ran(4, 0.026, followed=True, at=((turn, 1, 2, 3), 18000))
        assert g.price(g.ad[4]) == 0.025 and not g.skip(4)       # it drafts at once, at the old price
        g.observe(4, True, 12, 12, 0.04, True)
