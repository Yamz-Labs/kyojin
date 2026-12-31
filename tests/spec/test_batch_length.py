"""spec/policy.BatchLength: the draft count of a batched round follows the measured round time and the acceptance by position."""
import itertools
import random

import pytest

from kyojin_core.spec.policy import AdaptGate, BatchLength, expected


def _run(ms, take, n=200, plain=20.0, fits=lambda k: True):
    b, ks = BatchLength(15), []
    for _ in range(n):
        k = b.pick(plain, fits)
        ks.append(k)
        b.timed(k, ms(k))
        b.took(k, min(k, take))
    return ks


def test_flat_verify_cost_goes_back_to_the_full_depth():
    ks = _run(lambda k: 50.0, 8)
    assert ks[-1] == 15 and sum(k < 15 for k in ks) <= BatchLength.WARM + 2   # short first, then up and staying


def test_dear_rows_and_short_accepts_shorten_the_round():
    ks = _run(lambda k: 20.0 + 4.0 * k, 2)
    assert set(ks) == {3}                                             # short accepts never ask for a longer pass


def test_long_accepts_keep_the_full_depth_on_dear_rows():
    assert _run(lambda k: 20.0 + 1.0 * k, 15)[-1] == 15


def test_no_room_for_another_graph_keeps_the_captured_one():
    assert set(_run(lambda k: 20.0 + 4.0 * k, 15, fits=lambda k: False)) == {3}


def test_a_longer_length_that_measures_worse_is_dropped():
    ks = _run(lambda k: {3: 30.0, 7: 200.0, 15: 400.0}[k], 8)
    assert ks[-1] == 3 and 0 < sum(k == 7 for k in ks) <= 6 and 15 not in ks      # probes, further and further apart


def _priced_lengths():
    b = BatchLength(15)
    for k, ms in ((1, 34.0), (3, 40.0), (7, 50.0), (15, 75.0)):
        b.timed(k, ms)
        b.timed(k, ms)
    return b


def test_the_drafts_of_a_round_choose_its_length():
    b = _priced_lengths()
    assert b.choose([[0.05] * 7] * 4, 3) == 1                           # nothing likely past the free token: the narrowest pass
    assert b.choose([[0.9, 0.9, 0.9, 0.1]] * 4, 3) == 3


def test_likely_drafts_make_the_next_round_draft_longer():
    b = _priced_lengths()
    sure = [[0.99] * 7] * 4
    assert b.choose(sure, 3) == 3                                       # this round verifies what was made for it
    assert b.pick(20.0) == 15                                           # the next one is made longer
    assert b.choose([[0.99] * 15] * 4, 15) == 15
    assert b.choose([[0.3] * 15] * 4, 15) == 1 and b.pick(20.0) == 3    # and short again, not under the first length


def test_a_length_with_no_room_is_not_chosen():
    assert _priced_lengths().choose([[0.05] * 7] * 4, 3, fits=lambda k: k == 3) == 3


def test_two_cold_rounds_without_a_plain_price_keep_the_full_depth():
    """each row timed once is provisional: no other length has a price yet"""
    b = BatchLength(3, warm=2)
    for k, ms in ((3, 127.0), (2, 217.0)):
        b.timed(k, ms)
    assert b.pick(None) == 3


def test_mtp_depths():
    assert BatchLength(3).ks == [3, 1] and BatchLength(1).ks == [1]


def _served(accepts, rounds=200_000, N=8, plain=40.0, capture=(), ms=None):
    """a fake clock, N slots, a block head of 15 drafts: ms per round measured on a 24 GB card -> [(second, drafts of the round, 0 = plain)], the gate.
    capture: the drafted rounds that build a graph (20 times the time, not steady)"""
    from kyojin_core.spec.policy import AdaptGate
    ms, now, log, tries = ms or {15: 184.0, 7: 126.0, 3: 93.0}, [0.0], [], 0
    gate, b = AdaptGate(clock=lambda: now[0]), BatchLength(15, warm=2)
    for r in range(rounds):
        if gate.skip(N) or not gate.decide(N, 16, plain / 1e3):
            now[0] += plain / 1e3
            gate.ran(N, plain / 1e3)
            log.append((now[0], 0, plain / 1e3))
            continue
        k, tries = b.pick(plain), tries + 1
        built = tries in capture
        dt = ms[k] * (20 if built else 1) / 1e3
        now[0] += dt
        took = [min(k, a) for a in accepts(r)]
        if not built:
            b.timed(k, 1e3 * dt)
        for a in took:
            b.took(k, a)
        gate.observe(N, True, sum(took) + N, k * N, dt, not built, 2048, shorten=lambda: b.shorten(k))
        log.append((now[0], k, dt))
    return log, gate


GOOD = (3, 7, 7, 7, 3, 2, 7, 3)


@pytest.mark.parametrize("capture", [(), (1, 2, 3)])
def test_a_batch_starts_plain_and_dear_drafts_stay_out(capture):
    """drafts that are never taken: one probe as soon as the plain price is known, then every later one, captures included, about 1 % of the time"""
    log, gate = _served(lambda r: [0] * 8, capture=capture)
    early = [i for i, (_, k, _) in enumerate(log[:1000]) if k]
    assert early == list(range(3, 3 + len(early))) and 2 <= len(early) <= gate.TRIES + bool(capture) and log[-1][1] == 0 and not gate.ad[8]["win"]
    later = sum(dt for _, k, dt in log[1000:] if k)
    assert 0 < later <= 0.0101 * log[-1][0]
    assert {k for _, k, _ in log} == {0, 3}                        # nothing accepted: a wide head never pays for a longer pass


@pytest.mark.parametrize("capture", [(), (1, 2, 3)])
def test_cheap_drafts_earn_their_place_whatever_was_captured(capture):
    log, gate = _served(lambda r: GOOD, capture=capture)
    first = next(i for i, (_, k, _) in enumerate(log) if k)
    assert first == 3 and all(k for _, k, _ in log[-1000:]) and gate.ad[8]["win"] and gate.open(8) and not gate.open(4)


def test_a_short_length_that_pays_is_found_by_the_first_probe():
    """the long pass loses, a shorter one pays: the probe goes on at once through the lengths, with no plain stretch between them"""
    log, gate = _served(lambda r: [2] * 8, rounds=3000, N=4, plain=22.5, ms={15: 115.0, 7: 60.0, 3: 30.0})
    first = next(i for i, (_, k, _) in enumerate(log) if k)
    assert all(k for _, k, _ in log[first:]) and log[-1][1] == 3 and gate.ad[4]["win"]


def test_a_close_reading_waits_for_more_rounds():
    """two rounds of a few lanes say little: a width whose drafts pay must not be shut out by a poor first reading near the break-even"""
    from kyojin_core.spec.policy import AdaptGate
    for got, win, rounds in (((7, 10, 10, 10, 10, 10, 10, 10), True, None), ((2, 2), False, 2)):
        g = AdaptGate(clock=lambda: 0.0)
        for _ in range(3):
            g.ran(4, 0.010)
        n = 0
        for x in got:
            if g.skip(4):
                break
            g.observe(4, True, x, 12, 0.020, True)
            n += 1
        assert bool(g.ad[4]["win"]) == win and (rounds is None or n == rounds)


def test_only_captures_give_no_verdict_and_end_the_probe():
    log, gate = _served(lambda r: GOOD, rounds=20_000, capture=range(1, 1_000_000))       # every drafted round captures, to the last one
    runs = [k for _, k, _ in log]
    assert 0 < sum(map(bool, runs)) <= gate.CAP_TRIES * gate.ad[8]["probes"] and runs[-1] == 0 and gate.ad[8].get("win") is None
    assert gate.ad[8]["probes"] <= 6                               # captures cost no budget: the doubled RETRY_S alone spaces these probes


@pytest.mark.parametrize("got, win", [(32, True), (21, False)])
def test_captures_of_shorter_lengths_leave_the_new_length_its_priced_rounds(got, win):
    """served 8 lanes: the long pass reads near the break-even, then the length changes and the shorter ones capture: the last length is judged on
    STEADY rounds of its own"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(8, 0.083)
    assert not g.skip(8)
    for tokens, drafted, dt, steady in ((68, 120, 0.415, False), (40, 120, 0.47, False), (39, 120, 0.396, True), (43, 120, 0.39, True),
                                        (37, 56, 0.28, False), (30, 24, 0.25, False), (30, 24, 0.27, False), (got, 24, 0.213, True)):
        g.observe(8, True, tokens, drafted, dt, steady)
    assert g.trial == 8 and g.ad[8].get("win") is None            # one priced round of this length
    g.observe(8, True, got, 24, 0.213, True)
    if win:
        assert g.ad[8]["win"] is True and g.trial is None
    else:                                                          # at the break-even: the probe goes on (CLOSE), no verdict yet
        assert g.ad[8].get("win") is None and g.trial == 8


@pytest.mark.parametrize("got, win", [(32, True), (21, False)])
def test_a_probe_that_spends_its_rounds_ends_on_the_last_price_that_clearly_pays(got, win):
    """a length that changes every round spends TRIES with one priced round each: drafts stay only if the last one pays clearly (got 32), at the
    break-even (got 21) there is no verdict"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(8, 0.083)
    assert not g.skip(8)
    for i in range(g.TRIES):
        g.observe(8, True, got, 24 + 8 * (i % 2), 0.213, True)
    assert bool(g.ad[8].get("win")) == win and g.ad[8]["probed"] and g.trial is None and g.skip(8) == (not win)


def test_drafts_that_stop_paying_leave_at_once():
    log, _ = _served(lambda r: GOOD if r < 60_000 else [0] * 8, rounds=70_000)
    at = [i for i, (_, k, _) in enumerate(log) if k]
    assert log[59_999][1] and not any(log[i][1] for i in range(60_020, 60_500)) and at


def test_a_plain_round_with_a_capture_is_no_price():
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    for s in (0.004, 0.004, 0.250, 0.004, 0.004):
        g.ran(8, s)
    assert g.ad[8]["t_plain"] == 0.004


def test_drafters_are_not_kept_for_ever_for_a_probe_that_cannot_run():
    from kyojin_core.spec.policy import AdaptGate
    g, kept, n = AdaptGate(), 0, 500_000
    for _ in range(n):
        g.ran(8, 0.004)
        kept += g.open(8)
    assert 0 < kept < 0.2 * n


def test_a_shorter_length_with_a_history_is_a_price():
    """over the slot arena the graph of a shorter length enters the round late, with captures of its own from earlier rounds: only what it builds IN the round
    makes the round no price (else that length is never judged, and the gate stays on it for ever)"""
    from types import SimpleNamespace as NS

    from kyojin_core.spec.batch_spec import GraphsBuilt
    full, short, head = NS(n_capture=1, n_eager=1), NS(n_capture=1, n_eager=2), NS(n_capture=1, n_eager=1)
    b = GraphsBuilt([full, None, head])
    b.take(short)
    assert b.count() == 0
    short.n_capture += 1
    assert b.count() == 1
    b = GraphsBuilt([full])
    b.take(NS(n_capture=0, n_eager=0)).n_eager += 1
    assert b.count() == 1
    never = NS(n_capture=1, n_eager=5, _eager_keys={"k"})           # its capture failed: eager for good, and that is its price
    b = GraphsBuilt([never])
    never.n_eager += 1
    assert b.count() == 0


SERVED = [  # 4 users on a 24 GB card, plain rounds of 22.5 ms: (tokens of the round, drafts a lane, ms, steady), up to the four poor rounds that end it
    (57, 15, 88, 0), (64, 15, 140, 0), (43, 15, 84, 1), (14, 15, 79, 1), (11, 15, 78, 1), (17, 15, 78, 1), (44, 15, 78, 1), (25, 15, 79, 1),
    (16, 15, 78, 1), (16, 7, 62, 0), (15, 7, 106, 0), (10, 7, 56, 1), (23, 7, 56, 1), (19, 7, 56, 1), (16, 7, 56, 1), (13, 7, 56, 1),
    (17, 7, 56, 1), (18, 7, 57, 1), (13, 7, 57, 1), (14, 7, 57, 1), (14, 7, 57, 1), (18, 7, 57, 1), (16, 7, 57, 1), (16, 7, 58, 1),
    (9, 7, 57, 1), (9, 7, 57, 1), (13, 7, 57, 1), (17, 7, 57, 1), (8, 7, 57, 1), (7, 7, 56, 1), (6, 7, 57, 1), (8, 7, 56, 1)]


def test_a_few_poor_rounds_do_not_shut_out_drafts_that_pay():
    """the whole run beats plain rounds by half; its last rounds alone read just under the break-even"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(4, 0.0225)
    for got, k, ms, steady in SERVED:
        assert not g.skip(4)
        g.observe(4, True, got, 4 * k, ms / 1e3, bool(steady))
    assert g.ad[4]["win"]


@pytest.mark.parametrize("got", [6, 8])
def test_drafts_that_turn_bad_cost_a_bounded_time(got):
    from kyojin_core.spec.policy import AdaptGate
    g, lost = AdaptGate(clock=lambda: 0.0), 0.0
    for _ in range(3):
        g.ran(4, 0.0225)
    for x in [20] * 30 + [got] * 200:
        if g.skip(4):
            break
        g.observe(4, True, x, 28, 0.056, True)
        lost += (0.056 - x / 4 * 0.0225) * (x == got)
    assert not g.ad[4]["win"] and 0 < lost <= (g.SLACK + 3) * 0.0225      # the run counts what is lost beyond SPEC_BAND


def test_rounds_that_warm_a_graph_up_are_no_price():
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    for s in (0.044, 0.042, 0.043, 0.045):
        g.ran(4, s, steady=False)
    assert g.ad[4]["t_plain"] is None and not g.open(4)
    for s in (0.0225, 0.0224, 0.0226):
        g.ran(4, s)
    assert g.ad[4]["t_plain"] == 0.0225 and g.open(4)


def test_a_width_seen_only_as_a_burst_ends_keeps_no_other_waiting():
    """4 lanes lost their probe; 3 and 2 lanes have a price and no probe yet: 4 lanes decode plain, without drafters"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(clock=lambda: 0.0)
    for n in (4, 3, 2):
        for _ in range(3):
            g.ran(n, 0.0225)
    while not g.skip(4):
        g.observe(4, True, 4, 28, 0.056, True)
    assert not g.open(4) and g.open(3) and g.open(2)


def _priced(*widths):
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(clock=lambda: 0.0)
    for n in widths:
        for _ in range(3):
            g.ran(n, 0.0225)
    return g


def test_a_lane_that_leaves_drafting_ones_costs_no_pricing_rounds():
    g = _priced(4)
    while not g.ad[4].get("win"):
        assert not g.skip(4)
        g.observe(4, True, 20, 28, 0.056, True)
    assert not g.skip(3) and g.ad[3]["t_plain"] == 0.0225
    g.ran(3, 0.044, steady=False)                                      # its graphs wait for the set of lanes to hold: the drafters stay
    assert g.open(3) and not g.skip(3)
    assert not g.skip(2) and g.open(2)                                 # and a second one leaves before that


def test_a_cached_prompt_is_read_again_only_for_drafts_that_won():
    g = _priced(3, 4, 8)
    assert g.open(4) and not g.pays(4)                                 # a probe is due: not worth a prompt
    while not g.ad[4].get("win"):
        g.skip(4)
        g.observe(4, True, 20, 28, 0.056, True)
    assert g.pays(4) and not g.pays(3) and not g.pays(8)
    while g.ad[8].get("win") is None:
        g.skip(8)
        g.observe(8, True, 8, 56, 0.095, True)
    assert g.ad[8]["win"] is False and not g.pays(4)                   # 4 of 8 users have come so far


def test_a_probe_lost_at_every_length_leaves_the_best_priced_one_for_the_next():
    """a poor opening loses 15, 7, 3 and 1: left on one draft a lane (2 tokens at most, a round of 2.2 plain ones) no later probe could win"""
    b = BatchLength(15, warm=2)
    b.share([[0.5], [0.5]], 1)                                         # draft probabilities: one row a lane is a length too
    b.reach = 15                                                       # it had climbed to the full depth
    for k, ms in ((15, 390.0), (7, 272.0), (3, 208.0), (1, 190.0)) * 2:
        b.timed(k, ms)
    for _ in range(20):
        b.took(15, 6)
    assert [b.shorten(k) for k in (15, 7, 3, 1)] == [True, True, True, False]
    assert b.pick(86.0) == 7


@pytest.mark.parametrize("settling", [True, False])
def test_rounds_held_for_a_changed_set_to_settle_keep_a_won_verdict(settling):
    """lanes leave and join a drafting batch: the plain rounds before the new set's graph is built are not rounds no probe could use"""
    from types import SimpleNamespace as NS

    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    g = _priced(8)
    g.ad[8]["win"] = g.ad[8]["probed"] = True
    dec = [NS(sid=i, dr=object()) for i in range(8)]
    host = NS(pool=NS(_plain=1), _bs_gates={"adapt": g}, _bs_wait=(tuple(range(8)) if settling else None, 1))
    store = NS(host=host)
    for _ in range(20):                                                # 2.3 s of them, over HOLD
        TorchLaneStore.plain_ran(store, dec, 115.0)
    assert bool(g.ad[8]["win"]) == settling


def test_drafters_stay_while_they_can_still_be_used():
    """a losing width met as a wave drains must not cost the lanes their drafters for good"""
    g = _priced(4, 5)
    while g.ad[5].get("win") is None:
        g.skip(5)
        g.observe(5, True, 5, 35, 0.095, True)
    assert not g.ad[5]["win"] and not g.open(5) and not g.keeps(5)     # nothing as wide drafts: plain to their end
    g.ran(8, 0.0225)
    g.ad[8] = dict(g.ad[5], win=True)
    assert g.keeps(5) and g.keeps(8)                                   # lanes that join take these back to a width that pays


@pytest.mark.parametrize("kmax", [8, 15])
def test_a_wide_head_starts_on_its_shortest_length(kmax):
    b = BatchLength(kmax, warm=4)
    assert b.pick(20.0) == min(b.ks) and b.reach == min(b.ks)


def test_a_wide_head_climbs_one_length_at_a_time():
    ks = _run(lambda k: 50.0, 15)
    steps = [k for i, k in enumerate(ks) if i == 0 or k != ks[i - 1]]
    assert ks[:BatchLength.WARM] == [3] * BatchLength.WARM and steps == [3, 7, 15]


@pytest.mark.parametrize("accept", [0.25, 0.30, 0.35])
def test_low_acceptance_stays_on_the_shortest_length(accept):
    rng, b, ks = random.Random(0), BatchLength(15, warm=4), []
    for _ in range(2000):
        k = b.pick(20.0)
        ks.append(k)
        b.timed(k, 30.0 + 2.0 * k)
        for _ in range(4):
            n = 0
            while n < k and rng.random() < accept:
                n += 1
            b.took(k, n)
    assert set(ks) == {3}


def test_a_new_length_whose_first_round_was_a_capture_is_still_timed():
    b, seen = BatchLength(15, warm=2), 0
    for _ in range(40):
        k = b.pick(20.0)
        seen += k == 7
        if k != 7 or seen > 1:                                        # the capture round is not timed
            b.timed(k, {3: 40.0, 7: 45.0, 15: 60.0}[k])
        b.took(k, k)
    assert 8 in b.cost.v and b.reach == 15


# (depth, drafts accepted, ms a draft) -> run-length encoded lengths, recorded before wide heads started short
@pytest.mark.parametrize("depth,take,per,runs", [(5, 1, 8.0, [(5, 8), (2, 2), (1, 254), (5, 1), (1, 256), (5, 1), (1, 78)]), (5, 2, 8.0, [(5, 8), (2, 256), (5, 1), (2, 256), (5, 1), (2, 78)]), (5, 5, 1.0, [(5, 600)])])
def test_a_narrow_head_is_unchanged(depth, take, per, runs):
    b, ks = BatchLength(depth), []
    for _ in range(600):
        k = b.pick(20.0)
        ks.append(k)
        b.timed(k, 20.0 + per * k)
        b.took(k, min(k, take))
    assert [(k, len(list(g))) for k, g in itertools.groupby(ks)] == runs


def _full_takes(b, k, n=4):
    for _ in range(n):
        b.took(k, k)


@pytest.mark.parametrize("warm", [2, 4])
@pytest.mark.parametrize("share", [False, True])
def test_a_long_pass_is_reached_when_every_shorter_one_loses(warm, share):
    """4 lanes, plain 20 ms, passes of 100 / 105 / 115 ms for 3 / 7 / 15 drafts, all accepted: 3 loses to plain, 15 pays 2.8 x"""
    from kyojin_core.spec.policy import AdaptGate
    now, ms, ks, plain = [0.0], {1: 95.0, 2: 97.0, 3: 100.0, 7: 105.0, 15: 115.0}, [], 20.0
    gate, b = AdaptGate(clock=lambda: now[0]), BatchLength(15, warm=warm)
    for _ in range(3000):
        if gate.skip(4) or not gate.decide(4, 16, plain / 1e3):
            now[0] += plain / 1e3
            gate.ran(4, plain / 1e3)
            ks.append(0)
            continue
        k = b.pick(plain)
        ks.append(k)
        now[0] += ms[k] / 1e3
        drafts = b.share([[1.0] * b.cap(k, 4)] * 4, k) if share else [k] * 4
        for d in drafts:
            b.took(d, d)
        b.timed(k, ms[k])
        gate.observe(4, True, sum(drafts) + 4, sum(drafts), ms[k] / 1e3, True, 2048, shorten=lambda: b.shorten(k))
    assert set(ks[-1000:]) == {15} and gate.ad[4]["win"]


def test_ten_lanes_where_even_one_draft_a_lane_loses_decode_plain():
    """10 lanes, plain 20 ms, a model whose verify rows are dear: one draft a lane costs 90 ms and loses with every draft accepted -> plain rounds"""
    from kyojin_core.spec.policy import AdaptGate
    now, ms, ks, plain = [0.0], {1: 90.0, 2: 110.0, 3: 130.0, 7: 200.0, 15: 340.0}, [], 20.0
    gate, b = AdaptGate(clock=lambda: now[0]), BatchLength(15, warm=4)
    for _ in range(3000):
        if gate.skip(10) or not gate.decide(10, 16, plain / 1e3):
            now[0] += plain / 1e3
            gate.ran(10, plain / 1e3)
            ks.append(0)
            continue
        k = b.pick(plain)
        ks.append(k)
        now[0] += ms[k] / 1e3
        drafts = b.share([[1.0] * b.cap(k, 10)] * 10, k)
        for d in drafts:
            b.took(d, d)
        b.timed(k, ms[k])
        gate.observe(10, True, sum(drafts) + 10, sum(drafts), ms[k] / 1e3, True, 2048, shorten=lambda: b.shorten(k))
    assert not gate.ad[10]["win"] and sum(1 for k in ks if k) < 0.03 * len(ks) and set(ks[-500:]) <= {0, 1, 2, 3}


def test_lengths_that_all_lose_are_each_climbed_to_once():
    b = BatchLength(15, warm=2)
    for _ in range(2):
        b.timed(3, 100.0)
    _full_takes(b, 3, 8)
    lost, k = [], 3
    while b.shorten(k):
        lost.append(k)
        k = b.pick(20.0)
        b.timed(k, {3: 100.0, 7: 105.0, 15: 115.0}[k])
        _full_takes(b, k)
        assert len(lost) < 10                                          # no ping-pong between a short and a long length
    assert b.reach == 15


def _alone(p, seed, unlucky, rounds=4000):
    """one lane, a pass of 50 + k ms -> expected tokens per ms of the lengths it picks over the second half (the drawn tokens' own noise is over
    2 %). unlucky: the first round of 7 drafts keeps 3 only"""
    rng, b, tokens, spent, hurt = random.Random(seed), BatchLength(15, warm=4), 0, 0.0, not unlucky
    for r in range(rounds):
        k = b.pick(50.0)
        n = 0
        while n < k and rng.random() < p:
            n += 1
        if not hurt and k == 7:
            n, hurt = 3, True
        b.timed(k, 50.0 + k)
        b.took(k, n)
        if r >= rounds // 2:
            tokens, spent = tokens + expected([p] * k)[k], spent + 50.0 + k
    return tokens / spent


@pytest.mark.parametrize("unlucky", [False, True])
@pytest.mark.parametrize("p", [0.9, 0.74])
def test_an_unlucky_draw_does_not_shut_the_long_lengths_out(p, unlucky):
    best = max(expected([p] * k)[k] / (50.0 + k) for k in (3, 7, 15))
    assert min(_alone(p, seed, unlucky) for seed in range(100)) > 0.98 * best


def test_stale_rates_past_the_chosen_length_are_measured_again():
    """it climbed to 7, then one bad round left positions 4.. at a low rate that no round of 3 reads"""
    b = BatchLength(15, warm=2)
    b.reach = 7
    for k, ms in ((3, 53.0), (7, 57.0)) * 2:
        b.timed(k, ms)
    for _ in range(20):
        b.took(3, 3)
    for j in range(3, 7):
        b.pos[j].n, b.pos[j].s = 1.0, 0.0
    assert b.pick(50.0) == 3
    for _ in range(b.gap):
        b.timed(3, 53.0)
    assert b.pick(50.0) == 7 and b.pos[3].n == 0.0


def test_a_length_that_cannot_be_timed_is_not_asked_for_forever():
    """a row or memory cap runs 3 drafts whatever pick() asks for; at the price 7 would likely have, 3 is better"""
    rng, b, asked = random.Random(0), BatchLength(15, warm=2), []
    for _ in range(3000):
        asked.append(b.pick(20.0))
        b.timed(3, 40.0)
        n = 0
        while n < 3 and rng.random() < 0.75:
            n += 1
        b.took(3, n)
    assert b.reach == 7 and asked[-1000:].count(3) > 950


def _hard_opening(kmax, p_good, seed, rounds=6000, lanes=4, plain=40.0):
    """AdaptGate + BatchLength, a drafted round of k drafts costing plain * (1.6 + 0.15 k): 4 drafted rounds of hard text (acceptance 0.3), then
    p_good for good -> the share of drafted rounds over the last third"""
    rng, now = random.Random(seed), [0.0]
    gate, b, drafted, late = AdaptGate(clock=lambda: now[0]), BatchLength(kmax), 0, 0
    for i in range(rounds):
        if gate.skip(lanes):
            now[0] += plain / 1e3
            gate.ran(lanes, plain / 1e3, at=(lanes, 1000))
            continue
        gate.decide(lanes, 2 * lanes)
        k, p = b.pick(plain), 0.3 if drafted < 4 else p_good
        got = [next(n for n in range(k + 1) if n == k or rng.random() >= p) for _ in range(lanes)]
        for n in got:
            b.took(k, n)
        ms = plain * (1.6 + 0.15 * k)
        now[0] += ms / 1e3
        b.timed(k, ms)
        gate.observe(lanes, True, sum(got) + lanes, k, ms / 1e3, True, 2048, shorten=lambda: b.shorten(k))
        drafted += 1
        late += i >= rounds - rounds // 3
    return late / (rounds // 3)


@pytest.mark.parametrize("kmax", [3, 5, 7])
def test_a_few_bad_rounds_do_not_end_drafting_for_good(kmax):
    """a head with no ramp held on one draft was never tried longer again: 4 to 7 of 20 runs stayed plain although drafting pays 1.4x"""
    stuck = [seed for seed in range(20) if _hard_opening(kmax, 0.75, seed) < 0.5]
    assert not stuck, stuck
