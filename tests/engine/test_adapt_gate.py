# SPDX-License-Identifier: MIT
"""Batched spec gate tests: spike/stall rejection, regime tracking, and AdaptGate + BatchLength draft-length selection."""
import random

import pytest

from kyojin_core.engine.lanes import decode_round, unspiked
from kyojin_core.spec.policy import AdaptGate, BatchLength


def _gate(*widths, s=0.030, rounds=3):
    g = AdaptGate(clock=lambda: 0.0)
    for n in widths:
        for _ in range(rounds):
            g.ran(n, s)
    return g


def test_a_lone_spike_is_dropped_and_a_second_one_is_bounded():
    assert unspiked(0.5, 0.03, False) == (None, True)
    assert unspiked(0.5, 0.03, True) == (pytest.approx(0.09), True)
    assert unspiked(0.031, 0.03, True) == (0.031, False) and unspiked(0.5, None, False) == (0.5, False)


def test_stalls_do_not_poison_a_width_that_has_a_price():
    g = _gate(3)
    for s in (0.5, 0.030, 0.5, 0.030, 0.5):
        g.ran(3, s)
    assert g.ad[3]["t_plain"] == 0.030 and g.ad[3]["t_ahead"] == 0.030


def test_a_new_width_is_not_priced_by_its_stalls():
    """the live case: 3 lanes seen for a few rounds only, most of them stalled, between widths at 30 ms"""
    g = _gate(2, 4)
    for s in (0.5, 0.030, 0.5):
        g.ran(3, s)
    assert g.ad[3]["t_plain"] is None or g.ad[3]["t_plain"] <= 0.09


@pytest.mark.parametrize("new", [0.090, 0.200])
def test_a_sustained_shift_is_followed(new):
    g = _gate(3, rounds=9)
    for _ in range(20):
        g.ran(3, new)
    assert g.ad[3]["t_plain"] == pytest.approx(new)


def test_the_one_lane_average_rejects_a_stall_and_follows_a_shift():
    g = _gate(1, rounds=9)
    for dt in (0.5, 0.030, 0.5, 0.030):
        g.ran(1, dt)
    assert g.ad[1]["t_plain"] == pytest.approx(0.030)
    for _ in range(20):
        g.ran(1, 0.090)
    assert g.ad[1]["t_plain"] == pytest.approx(0.090)


def test_one_stalled_spec_round_does_not_end_drafting():
    g = _gate(4, s=0.0225)
    for _ in range(10):
        g.observe(4, True, 20, 28, 0.056, True)
    assert g.ad[4]["win"]
    g.observe(4, True, 20, 28, 0.5, True)
    assert g.ad[4]["win"] and g.ad[4]["t_spec"] == pytest.approx(0.056) and g.ad[4]["loss"] == 0.0


def test_the_plain_round_average_rejects_a_stall(monkeypatch):
    from kyojin_core.engine import lanes
    plain_rt = {3: [5, 0.030]}                                         # a two-field record of an older caller
    monkeypatch.setattr(lanes, "emit_decode_rows", lambda *a, **k: [])
    for dt, want in ((0.5, 0.030), (0.030, 0.030)):
        monkeypatch.setattr(lanes.time, "perf_counter", lambda: 100.0 + dt)
        decode_round([1, 2, 3], lambda: [], {}, plain_rt=plain_rt, t0=100.0)
        assert plain_rt[3][1] == pytest.approx(want)


PLAIN, LANES, KMAX = 98.0, 4, 4


def _serve(extra, per_draft, accept, rounds=3000):
    """a drafted round costs PLAIN + extra + per_draft * k ms -> (draft counts of the second half, 0 = plain; tokens per ms over it)"""
    rng, now = random.Random(0), [0.0]
    gate, ln = AdaptGate(clock=lambda: now[0]), BatchLength(KMAX, warm=2)
    ks, tokens, spent = [], 0, 0.0
    for r in range(rounds):
        if gate.skip(LANES) or not gate.decide(LANES, KMAX + 1, None):
            k, ms, got = 0, PLAIN, LANES
            now[0] += ms / 1e3
            gate.ran(LANES, ms / 1e3)
        else:
            k = ln.pick(PLAIN)
            ln.share([[accept] * ln.cap(k, LANES)] * LANES, k)
            ms, got = PLAIN + extra + per_draft * k, 0
            now[0] += ms / 1e3
            for _ in range(LANES):
                n = 0
                while n < k and rng.random() < accept:
                    n += 1
                ln.took(k, n)
                got += n + 1
            ln.timed(k, ms)
            gate.observe(LANES, True, got, k * LANES, ms / 1e3, True, shorten=lambda k=k: ln.shorten(k))
        if r >= rounds // 2:
            ks.append(k)
            tokens, spent = tokens + got, spent + ms
    return ks, tokens / spent


@pytest.mark.parametrize("extra,per_draft,accept,best", [
    (30, 6, 0.8, 4),       # cheap verify rows, high acceptance: the full depth
    (10, 3, 0.9, 4),
    (60, 40, 0.3, 0),      # no length pays: plain
    (60, 18, 0.5, 0),
])
def test_the_length_follows_cost_and_acceptance(extra, per_draft, accept, best):
    ks, rate = _serve(extra, per_draft, accept)
    assert ks.count(best) >= 0.95 * len(ks)
    assert rate >= 0.99 * LANES / PLAIN


@pytest.mark.parametrize("extra,per_draft,accept,short", [(5, 30, 0.6, 1), (0, 35, 0.6, 1)])
def test_a_short_draft_wins_when_the_full_depth_costs_too_much(extra, per_draft, accept, short):
    full = LANES * sum(accept ** i for i in range(KMAX + 1)) / (PLAIN + extra + per_draft * KMAX)
    ks, rate = _serve(extra, per_draft, accept)
    assert ks.count(short) >= 0.9 * len(ks)
    assert rate > max(full, LANES / PLAIN)
