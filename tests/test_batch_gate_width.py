"""BreakEvenGate across lane counts: verify cost per lane rises with K (wider expert/KV union), so a width that loses starts every wider
width in cooldown."""
import pytest

from kyojin_core.spec.policy import BreakEvenGate


def _drive(g, N, spec_ms, plain_ms, tok_per_lane, rounds=40, depth=3):
    sp = 0
    for _ in range(rounds):
        if g.decide(N):
            g.observe(N, True, int(N * tok_per_lane), N * g.depth(N, depth), spec_ms / 1e3, True)
            sp += 1
        else:
            g.observe(N, False, N, 0, plain_ms / 1e3, True)
    return sp


def test_k4_keeps_spec_k8_drops_to_plain():
    g = BreakEvenGate()
    # K=4: spec round 100 ms for 4 x 2.5 tokens vs plain 45 ms for 4 tokens -> spec wins (100 vs 112 ms of plain)
    sp4 = _drive(g, 4, 100, 45, 2.5)
    assert sp4 >= 30 and g.be(4).state != "off" and g.depth(4, 3) == 3
    # K=8: verify cost superlinear: 8 x 2.2 tokens in 400 ms vs plain 78 ms per 8 tokens -> spec loses
    g2 = BreakEvenGate()
    _drive(g2, 4, 150, 45, 2.5)                       # K=4 loses here (150 ms vs 112 ms)
    assert g2.be(4).state == "off"
    assert not g2.decide(8)                           # wider width never judged: starts in cooldown, no cold spec rounds
    assert g2.be(8).n["be_inherit"] == 1
    assert _drive(g2, 8, 400, 78, 2.2, rounds=12) <= 1


def test_win_does_not_inherit_off():
    g = BreakEvenGate()
    _drive(g, 4, 100, 45, 2.5)
    assert g.decide(8)                                # narrower width won: the wider one drafts from round 1


def test_the_plain_price_is_the_steady_round():
    """rounds of a plain decode that is still warming up neither set the price nor end the measure; the last round of a stretch is no price"""
    g = BreakEvenGate()
    while g.plain_left(4) == 0:
        g.observe(4, True, 10, 12, 0.047, True)
    for _ in range(9):
        g.plain(4, 36.0, None)
        assert g.plain_left(4) == 4 and g.be(4).pms is None
    for ref in (True, True, True, False):
        g.plain(4, 15.0 if ref else 1.0, ref)
    assert g.be(4).pms == 15.0 / 4 and g.plain_left(4) >= 32
    assert g.be(4).state == "off"                         # 4.7 ms a token against 3.75: the measure is the verdict, no replay to see the loss again


def test_a_probe_pays_its_replay_and_a_cooldown_covers_it():
    g = BreakEvenGate()
    b = g.be(4)
    b.pms, b.left, b.state = 3.75, 1, "off"
    g.plain(4, 15.0, True)
    assert b.state == "probe" and g.plain_left(4) == 0
    for i in range(b.probe + 1):
        g.observe(4, True, 10, 12, 0.200 if i == 0 else 0.047, True, caught=40 if i == 0 else 0)
    lost = 200 + 4 * 47 - 50 * 3.75
    assert b.state == "off" and abs(b.pcost - lost) < 1e-6
    assert g.plain_left(4) == b.cool_cap or g.plain_left(4) * 4 * 3.75 * b.budget >= lost   # rounds of 4 tokens: the plain time covers the probe within the budget


def test_narrower_width_stays_plain_after_a_wider_loss():
    g = BreakEvenGate()
    b = g.be(4)
    b.pms = 3.75
    b._off()
    assert g.plain_left(3) == 32 and g.depth(3, 3) == 3


def test_a_replay_already_paid_sets_the_first_cooldown():
    g = BreakEvenGate()
    b = g.be(4)
    b.pms = 3.75
    g.observe(4, True, 8, 12, 0.300, True, caught=40)
    assert b.pcost == 300 - 8 * 3.75
    b._off()
    assert g.plain_left(4) == b.cool_cap > 32


def _rounds(ms, kept, n=30):
    g = BreakEvenGate()
    g.be(4).pms, ks = 3.75, []
    for _ in range(n):
        ks.append(k := g.depth(4, 3))
        for _ in range(4):
            g.took(4, k, min(k, kept))
        g.observe(4, True, 4 * (min(k, kept) + 1), 4 * k, ms[k] / 1e3, True, longest=k)
    return ks


def test_the_draft_length_follows_price_and_acceptance():
    assert set(_rounds({3: 38.0, 1: 26.0}, 3)) == {3}
    assert _rounds({3: 60.0, 1: 20.0}, 1)[-1] == 1
    g = BreakEvenGate()
    g.be(4)._off()
    assert g.depth(4, 3) == 3                             # a loss alone does not shorten the drafts


def test_a_replay_is_bought_only_by_the_tokens_left():
    g = BreakEvenGate()
    assert not g.replay_pays(4, 800, 3) and g.plain_left(4) == 4      # no plain price yet: measured first, the lanes are plain already
    b = g.be(4)
    b.pms, b.want_plain = 3.75, 0
    g.replayed(300.0)
    assert g.replay_pays(4, 800, 3) and not g.replay_pays(4, 40, 3)   # at best 2.8 ms saved per token: 40 tokens never win 300 ms back
    b.n_spec = 6; b.g.add(100.0, 360.0)            # measured: 0.15 ms saved per token
    assert not g.replay_pays(4, 800, 3) and g.replay_pays(4, 4000, 3)


def test_a_probe_does_not_buy_a_replay_on_its_best_case_alone():
    g = BreakEvenGate()
    b = g.be(5)
    b.pms, b.want_plain = 3.0, 0
    g.replayed(110.0)
    assert not g.replay_pays(5, 200, 3)                                # best case 225 ms saved: under 3 replays of 110 ms
    assert g.replay_pays(5, 400, 3)
    b.n_spec = 6; b.g.add(100.0, 150.0)            # measured, 1.5 ms saved a token: 150 ms, over one replay is enough
    assert g.replay_pays(5, 200, 3)


def test_a_clear_loss_prices_the_first_probe():
    g = BreakEvenGate()
    b = g.be(4)
    b.pms = 3.0
    for _ in range(b.min_rounds):
        g.observe(4, True, 8, 4, 0.070, True, longest=1)
    assert b.state == "off" and abs(b.pcost - 70 - 5 * (70 - 8 * 3.0)) < 1e-6 and g.plain_left(4) == b.cool_cap


def test_a_cold_start_does_not_excuse_a_loss_at_best():
    def measured(best_ms):
        g = BreakEvenGate()
        for i in range(g.be(8).min_rounds):
            g.observe(8, True, 14, 8 * g.depth(8, 1), (900.0 if i == 0 else best_ms) / 1e3, True, longest=1)   # the first round builds its kernels
        for _ in range(g.plain_left(8)):
            g.plain(8, 15.0, True)
        return g.be(8).state
    assert measured(90.0) == "off"                        # 16 tokens at most in 90 ms, plain gives 48
    assert measured(28.0) == "on"                         # it can win: judged on warm rounds


def test_a_narrower_width_does_not_lend_its_plain_price():
    g = BreakEvenGate()
    g.be(1).pms = 25.9                                    # 1 lane won, or was never judged
    for _ in range(g.be(7).min_rounds):
        g.observe(7, True, 14, 21, 0.072, True, longest=3)
    assert g.plain_left(7) == 4                           # 5.1 ms a token would beat 25.9: this width measures its own price first
    for _ in range(4):
        g.plain(7, 14.0, True)
    assert g.be(7).pms == 2.0 and g.be(7).state == "off"


def test_a_measured_replay_prices_the_probes_of_every_width():
    g = BreakEvenGate()
    g.be(4).pms = g.be(8).pms = 3.75
    g.replayed(300.0)
    assert g.be(4).pcost == g.be(8).pcost == g.be(6).pcost == 300.0 and g.be(1).pcost is None
    g.be(4)._off()
    assert g.plain_left(4) == g.be(4).cool_cap


def test_a_replay_at_break_even_is_not_bought():
    g = BreakEvenGate()
    b = g.be(4)
    b.pms, b.want_plain = 4.0, 0
    b.n_spec = 6; b.g.add(100.0, 300.0)            # measured: 1 ms saved per token
    g.replayed(300.0)
    assert not g.replay_pays(4, 400, 3) and g.replay_pays(4, 700, 3)   # 400 tokens win the 300 ms back only at the very end


def test_a_replay_is_priced_by_its_rows():
    g = BreakEvenGate()
    for _ in range(g.be(4).plain_n + 1):
        g.plain(4, 12.0, True)                             # 3 ms a token
    g.replayed(220.0, 176)                                 # 1.25 ms a row
    assert not g.replay_pays(4, 400, 3, 660)               # 825 ms of replay for 400 tokens
    assert g.replay_pays(4, 400, 3, 40)
    g.replayed(27.0, 1)                                    # a one-row replay: its fixed cost, not a price of 27 ms for any length
    g.replayed(27.0, 1)
    assert not g.replay_pays(4, 400, 3, 660)
    h = BreakEvenGate()
    for _ in range(h.be(1).plain_n + 1):
        h.plain(1, 16.0, True)
    h.replayed(700.0, 660)                                 # a long replay of many lanes does not price a lone lane's 100 rows
    assert h.replay_pays(1, 100, 15, 100)


def test_a_short_replay_does_not_price_a_long_one_by_the_row():
    """replays of 10-20 rows take ~100 ms, almost all of it fixed: the wall of one that reads 1600 rows is about 1 s, not 5"""
    g = BreakEvenGate()
    g.replayed(100.0, 20)
    assert g.replay_cost(16) == pytest.approx(100.0)                     # up to the rows measured: the price per row (REPLAY_FLOOR at least)
    assert 100.0 < g.replay_cost(256) < 250.0 and g.replay_cost(1600) < 800.0
    h = BreakEvenGate()
    h.replayed(500.0, 1000)                                              # a long measure is carried on by the row
    assert h.replay_cost(2000) == pytest.approx(1000.0)


def test_a_first_round_twice_the_second_is_first_use_not_a_price():
    """10 lanes, plain 75 ms: a first round of 337 ms (its drafter's first pass at that shape), then 134 ms rounds of 22 tokens that beat plain"""
    g = BreakEvenGate()
    g.be(10).pms = 7.5
    for ms in (337.0, 134.0, 138.0, 127.0, 137.0, 128.0, 134.0, 134.0):
        g.observe(10, True, 22, 20, ms / 1e3, True, longest=2)
    assert g.be(10).state == "on" and g.be(10).n["be_first_dropped"] == 1
    g2 = BreakEvenGate()                              # the same rounds, all of them slow: a loss is still a loss
    g2.be(10).pms = 7.5
    for _ in range(8):
        g2.observe(10, True, 22, 20, 0.200, True, longest=2)
    assert g2.be(10).state == "off" and "be_first_dropped" not in g2.be(10).n
