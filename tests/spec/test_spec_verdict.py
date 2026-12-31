# SPDX-License-Identifier: MIT
"""The one verdict of the batched-round gates (policy.SpecGain): clear beyond 2 standard errors and 3 %, "unclear" keeps what a gate does, the plain
price is the one of now, a narrow loss is probed again sooner than a clear one, and both AdaptGate and BreakEvenGate judge by it. CPU, virtual clocks."""
import itertools
import json
import math
import random
from pathlib import Path

import pytest

from kyojin_core.spec import policy as P
from kyojin_core.spec.policy import AdaptGate, BatchLength, BreakEven, BreakEvenGate, SpecGain, spec_clarity, spec_verdict

N, K = 4, 3


@pytest.fixture(autouse=True)
def _gate_default(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)


# --- the helper --------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gain, se, want", [(1.20, 0.05, "win"), (0.80, 0.05, "loss"), (1.01, 0.001, "unclear"), (0.98, 0.001, "unclear"),
                                            (1.20, 0.11, "unclear"), (0.80, 0.11, "unclear"), (1.04, 0.01, "win"), (None, 0.0, "unclear"),
                                            (1.20, math.inf, "unclear")])
def test_clear_means_beyond_two_errors_and_the_deadband(gain, se, want):
    assert spec_verdict(gain, se) == want


def test_the_gain_is_read_against_the_price_of_the_day_and_its_error_follows_the_spread():
    steady, noisy, rng = SpecGain(), SpecGain(), random.Random(0)
    for _ in range(40):
        steady.add(10, 100.0)
        noisy.add(rng.choice((4, 16)), 100.0)
    assert steady.read(10.0) == (pytest.approx(1.0), pytest.approx(0.0, abs=1e-6))
    assert steady.verdict(12.0)[0] == "win" and steady.verdict(8.0)[0] == "loss"      # the same rounds, another plain price
    assert noisy.read(10.0)[1] > 0.05
    one = SpecGain()
    one.add(20, 100.0)
    assert one.read(10.0) == (pytest.approx(2.0), math.inf) and one.verdict(10.0)[0] == "unclear"      # one round is no evidence
    assert one.read(10.0, spread=1.0, weight=2)[1] < math.inf                          # unless a prior spread stands in for it


def test_clarity_grows_with_the_depth_of_the_loss():
    assert spec_clarity(0.99) == P.SPEC_CLARITY < spec_clarity(0.95) < spec_clarity(0.90) < spec_clarity(0.80) == 1.0 == spec_clarity(None)


def test_both_gates_judge_by_the_one_helper(monkeypatch):
    seen = []
    monkeypatch.setattr(P, "spec_verdict", lambda gain, se, band=0.03: seen.append(gain) or "unclear")
    a = _adapt()
    a.observe(N, True, 8, 12, 0.060, True)
    a.observe(N, True, 8, 12, 0.060, True)
    assert seen and not a.won(N)
    del seen[:]
    b = _be_gate(sms=11.0, rounds=10)
    assert seen and b.be(N).state == "on"                                             # unclear keeps: a lone request starts drafting


# --- BreakEvenGate (the engine that drafts from the first round) -----------------------------------------------------------------------------
def _be_gate(sms, rounds, pms=10.0, jitter=0.0, seed=0):
    """a gate of N lanes that knows its plain price and has run `rounds` drafted rounds at `sms` ms a token"""
    gate, rng = BreakEvenGate(), random.Random(seed)
    for _ in range(4):
        gate.plain(N, N * pms, True)
    for _ in range(rounds):
        _be_round(gate, rng, sms, pms, jitter)
    return gate


def _be_round(gate, rng, sms, pms=10.0, jitter=0.0):
    if gate.plain_left(N):
        gate.plain(N, N * pms, True)
        return False
    got = rng.randint(6, 14)
    gate.observe(N, True, got, K * N, got * sms * (1 + jitter * rng.uniform(-1, 1)) / 1e3, True)
    return True


def test_one_dip_to_the_break_even_does_not_end_drafting():
    """served: drafts read 1.17-1.21 x plain, then one stretch at 1.01 turned them off for 617 rounds"""
    gate, rng = _be_gate(sms=10.0 / 1.17, rounds=60, jitter=0.05), random.Random(1)
    for gain, rounds in ((1.21, 120), (1.01, 60), (1.19, 120)):
        assert all(_be_round(gate, rng, 10.0 / gain, jitter=0.05) for _ in range(rounds) if not gate.be(N).want_plain)
    assert gate.be(N).n["be_off"] == 0 and gate.be(N).state == "on"


def test_a_clear_loss_goes_off_and_a_plain_price_that_moved_brings_the_probe_at_once():
    gate, rng = _be_gate(sms=14.0, rounds=20), random.Random(1)
    b = gate.be(N)
    assert b.state == "off" and b.left > 10
    b.left = 10_000                                                                    # a long cooldown
    for _ in range(3):
        gate.plain(N, N * 10.0, True)
    assert b.state == "off" and b.n["be_probes"] == 0                                  # the same price: the verdict stands
    for _ in range(20):
        gate.plain(N, N * 20.0, True)                                                  # plain slowed past the rounds that lost
        if b.state != "off":
            break
    assert b.state == "probe" and b.n.get("be_price_moved") == 1
    for _ in range(8):
        _be_round(gate, rng, 14.0, pms=20.0)
    assert b.state == "on"


def test_one_stalled_plain_round_is_not_a_moved_price():
    """8 lanes, Mac: one 60 ms plain round among 21 ms ones ended the cooldown; the probe's replay then held every lane for 3 s"""
    b = _be_gate(sms=14.0, rounds=20).be(N)
    b.left = 10_000
    for ms in [10.0] * 3 + [28.0] + [10.0] * 40 + [28.0] + [10.0] * 40:
        b.observe(0, 1, ms, spec=False)
    assert b.state == "off" and not b.n.get("be_price_moved")
    for _ in range(2):                                                                 # two in a row are one
        b.observe(0, 1, 28.0, spec=False)
    assert b.state == "probe" and b.n["be_price_moved"] == 1


def test_a_narrow_loss_is_probed_again_sooner_than_a_clear_one():
    waits = {}
    for sms in (10.7, 14.0):                                                           # 0.93 and 0.71 x plain
        gate = BreakEvenGate({N: BreakEven(width=N, budget=0.005)})
        gate.be(N).pcost = 200.0                                                       # a dear probe: a long cooldown to take a share of
        rng = random.Random(1)
        for _ in range(4):
            gate.plain(N, N * 10.0, True)
        while gate.be(N).state == "on":
            _be_round(gate, rng, sms)
        waits[sms] = gate.be(N).left, gate.be(N).cost_cool()
    assert waits[14.0][0] == waits[14.0][1] and waits[10.7][0] < 0.6 * waits[10.7][1]


def test_an_unclear_probe_keeps_its_rounds_for_the_next_one():
    be = BreakEven(width=N, budget=0, probe=4)
    be.pms = 10.0
    for _ in range(2):
        be._probe()
        for i in range(100):
            if be.state != "probe":
                break
            be.observe(K * N, 4 if i % 2 else 16, 100.0)                               # at the break-even, and noisy
        assert be.state == "off" and be.unclear
    assert be.g.n == 2 * 4 * be.probe                                                  # both probes' judged rounds, the longest a probe goes


# --- AdaptGate (the engine that starts plain) --------------------------------------------------------------------------------------------
def _adapt(price=0.030):
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(N, price)
    assert not g.skip(N)
    return g


def test_a_winning_width_keeps_drafting_through_a_break_even_stretch():
    g, rng = _adapt(), random.Random(3)

    def run(gain, rounds):
        for _ in range(rounds):
            got = rng.randint(7, 13)
            g.observe(N, True, got, K * N, got / N * 0.030 / gain * rng.uniform(0.95, 1.05), True)
            yield g.won(N)

    assert list(run(1.25, 100))[-1]
    assert all(run(1.0, 600))


def test_a_width_that_lost_is_probed_at_once_when_the_plain_price_passes_it():
    g = _adapt()
    for _ in range(20):
        g.observe(N, True, 8, K * N, 0.080, True)                                      # 2 tokens a lane in 80 ms: 0.75 x plain
        if g.trial is None:
            break
    assert g.refused(N) and g.skip(N)
    for _ in range(9):
        g.ran(N, 0.030)
    assert g.skip(N)                                                                   # the same price: the wait goes on
    for _ in range(9):
        g.ran(N, 0.060)
    assert not g.skip(N) and g.trial == N                                              # 2 x 60 ms in 80 ms: the lost rounds now win


@pytest.mark.parametrize("rows, grown", [(1500, False), (4000, True)])
def test_a_grown_context_drops_the_drafted_rounds_with_the_plain_price(rows, grown):
    """plain rounds slow down as the context grows: rounds drafted at a short one must not read as a win against the long one's price"""
    g, lanes = AdaptGate(clock=lambda: 0.0), ("a", "b", "c", "d")
    for _ in range(3):
        g.ran(N, 0.030, at=(lanes, 1000))
    assert not g.skip(N)
    for _ in range(20):
        g.observe(N, True, 8, K * N, 0.080, True)                                      # 0.75 x plain
        if g.trial is None:
            break
    assert g.refused(N) and g.skip(N)
    for _ in range(9):
        g.ran(N, 0.060, at=(lanes, rows))                                              # 2 x 60 ms in 80 ms: the old rounds would win
    assert g.price(g.ad[N]) == pytest.approx(0.060)
    assert (g.ad[N]["g"] is None) is grown
    assert g.skip(N) is grown                                                          # grown: the wait goes on; near: probed at once


def test_one_line_a_change_of_state(capsys):
    g = _adapt()
    for _ in range(6):
        g.observe(N, True, 16, K * N, 0.045, True)
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "spec gate:" in ln]
    assert [ln.split(" -> ")[1].split()[0] for ln in lines] == ["probe", "on"]
    assert all(f in lines[-1] for f in ("width=4", "K=3.0", "rounds=", "plain_ms=30.00", "draft_ms=45.00", "gain=", "se=", "(probe: win)"))


# --- recorded rounds of a model no draft length of which beats plain rounds ----------------------------------------------------------------
REC = json.loads((Path(__file__).parent / "data/gate_no_length_beats_plain.json").read_text())["widths"]


def _recorded(g, width, rounds, seed=0):
    """`rounds` rounds of `width` lanes under gate `g`, the draft length chosen as the engine does -> (lengths drafted, rounds drafted, tok/s vs plain)"""
    rec = REC[str(width)]
    plain, ln = rec["plain_ms"] / 1e3, BatchLength(3)
    lengths, drafted, took, tokens = set(), 0, 0.0, 0
    served = {k: itertools.cycle(v[seed * 7:] + v[:seed * 7]) for k, v in rec["rounds"].items()}      # in their served order, from another start
    for _ in range(rounds):
        if g.skip(width):
            g.ran(width, plain)
            took, tokens = took + plain, tokens + width
            continue
        k = min(ln.pick(rec["plain_ms"]), ln.top)
        k = max(int(j) for j in rec["rounds"] if int(j) <= k)
        d, got, ms = next(served[str(k)])
        g.observe(width, True, got, d, ms / 1e3, k in lengths, shorten=lambda k=k: ln.shorten(k))
        lengths.add(k)
        drafted, took, tokens = drafted + 1, took + ms / 1e3, tokens + got
    return lengths, drafted, tokens / took / (width / plain)


@pytest.mark.parametrize("seed", range(5))
def test_recorded_a_width_no_length_pays_at_ends_plain_within_a_few_rounds(seed):
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(8, REC["8"]["plain_ms"] / 1e3)
    _, drafted, rel = _recorded(g, 8, 400, seed)
    assert g.refused(8) and drafted <= 40 and rel > 0.98


def test_a_first_loss_however_deep_tries_a_shorter_draft_length():
    """Served 8 lanes (plain 196.77 ms): 4 drafts lost at ~0.82 (462.69 ms) after 5 rounds while 2 drafts won at 1.328 (382.44 ms)."""
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(8, 0.19677)
    ln = BatchLength(4)
    for i in range(10):
        g.observe(8, True, 15 + (i & 1), 32, 0.46269, True, shorten=lambda: ln.shorten(4))
        if ln.top < 4:
            break
    assert ln.top == 2 and g.trial == 8 and not g.refused(8)
    for _ in range(6):
        g.observe(8, True, 21, 16, 0.38244, True, shorten=lambda: ln.shorten(2))
        if g.won(8):
            break
    assert g.won(8) and not g.refused(8)


def test_a_width_that_paid_tries_a_shorter_draft_however_deep_its_loss():
    g, asked = _adapt(), []
    for _ in range(10):
        g.observe(N, True, 16, K * N, 0.045, True)
    for _ in range(100):
        g.observe(N, True, 4, K * N, 0.080, True, shorten=lambda: asked.append(True) or False)
        if not g.won(N):
            break
    assert asked == [True]


@pytest.mark.parametrize("seed", range(5))
def test_recorded_a_width_waits_after_a_clearly_lost_narrower_one(seed):
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(4, REC["8"]["plain_ms"] / 1e3 / 2)                                       # 4 lanes: the plain round that drafts clearly lose to
    for _ in range(100):
        if g.skip(4):
            g.ran(4, REC["8"]["plain_ms"] / 1e3 / 2)
        else:
            g.observe(4, True, 8, 12, REC["4"]["plain_ms"] / 1e3 * 2, True)
    assert g.refused(4)
    lengths, drafted, rel = _recorded(g, 8, 96, seed)
    assert not lengths and not drafted and rel == pytest.approx(1.0)                   # no probe is paid: the gain to expect is under 1


@pytest.mark.parametrize("seed", range(5))
def test_recorded_the_break_even_gate_ends_plain_too(seed):
    rec, rng, gate = REC["8"], random.Random(seed), BreakEvenGate()
    drafted = 0
    for _ in range(600):
        if gate.plain_left(8):
            gate.plain(8, rec["plain_ms"], True)
            continue
        d, got, ms = rng.choice(rec["rounds"]["3"])
        gate.observe(8, True, got, d, ms / 1e3, True)
        drafted += 1
    assert gate.be(8).state == "off" and drafted < 40


def test_unpriced_narrower_width_keeps_drafters_when_wider_width_won():
    """Width 8 won; width 5 loses against a lent price (_unlend erases its plain price), then runs UNSTEADY_MAX unsteady plain rounds.
    keeps(5) must stay True so joining lanes reach width 8 with their drafters intact."""
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(8, 0.200)
    for _ in range(3):
        g.ran(4, 0.140)
    for _ in range(4):
        if not g.skip(8):
            g.observe(8, True, 28, 32, 0.390, True)
        if g.won(8):
            break
    assert g.won(8)
    assert not g.skip(5) and g.ad[5].get("lent")
    for _ in range(20):
        g.observe(5, True, 5, 20, 0.300, True)
        if g.ad[5]["t_plain"] is None:
            break
    assert g.ad[5]["t_plain"] is None and not g.ad[5].get("probed")
    for _ in range(AdaptGate.UNSTEADY_MAX + 2):
        g.ran(5, 0.160, steady=False)
    assert g.keeps(5)
