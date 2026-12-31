import pytest

from kyojin_core.spec.policy import AdaptGate, BreakEvenGate


def test_one_lane_uses_same_adapt_gate_probe_and_reopen():
    """R3 #5 & #6a: width 1 runs through AdaptGate (no legacy 1.x batch_gate_*), starts plain until priced, probes, and reopens on new owners."""
    class _Req:
        pass
    g = AdaptGate(clock=lambda: 0.0)
    s1, s2 = _Req(), _Req()
    assert g.skip(1)                                         # starts plain until priced
    for _ in range(3):
        g.ran(1, 0.030)
    assert not g.skip(1) and g.trial == 1                    # priced -> probe opens
    for _ in range(g.TRIES):
        g.observe(1, True, 4, 4, 0.045, True)                # 4 tok / 45 ms > 1 tok / 30 ms -> wins
        if g.trial is None:
            break
    assert g.won(1)
    g.lanes(1, [s1])
    for _ in range(200):                                     # losing run on s1 -> turns off
        g.observe(1, True, 1, 4, 0.090, True)
        if not g.won(1):
            break
    assert not g.won(1) and g.skip(1)
    g.lanes(1, [s1])
    assert g.skip(1)
    g.lanes(1, [s2])                                         # new owner reopens the losing run
    assert not g.skip(1)


def test_gates_share_one_interface():
    gates = {"adapt": AdaptGate(clock=lambda: 0.0), "be": BreakEvenGate()}
    assert gates["be"].name == "be"
    g = gates["adapt"]
    assert g.name == "adapt" and g.skip(1) and g.skip(4)     # every width starts plain until priced
    for _ in range(3):
        g.ran(1, 0.010)
    assert not g.skip(1)
    for _ in range(g.TRIES):
        g.observe(1, True, 1, 3, 0.030, True)
        if g.trial is None:
            break
    assert not g.won(1) and g.skip(1)
    be = BreakEvenGate()
    assert be.decide(4, 4) in (True, False)
    be.observe(4, True, 8, 12, 0.02, True)
    be.observe(4, False, 4, 0, 0.01, True)


@pytest.mark.parametrize("spec_tokens, deferred", [(16, True), (20, False)])
def test_narrower_width_waits_the_clear_losers_probe_cost(spec_tokens, deferred):
    """6 lanes draft 50 ms rounds against 14 ms plain ones: a clear loss (16 tokens) makes 5 lanes wait as long as 6 would before a probe and
    a close one (20 tokens) leaves 5 lanes their first short cooldown"""
    g = BreakEvenGate()
    wide = g.be(6)
    wide.pms, wide.rm, wide.pcost = 14.0 / 6, 50.0, 120.0
    wide.g.add(float(spec_tokens), 50.0)
    wide._off()
    narrow = g.be(5)
    assert narrow.state == "off"
    assert narrow.left == (wide.cost_cool() if deferred else narrow.cool0)


def test_a_width_without_a_plain_price_yet_keeps_its_drafters_until_it_can_be_probed():
    """the first plain round of a new width used to drop the lanes' drafters (no price, so no probe due): a batch that started plain never drafted"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(gaps={2: 0.0077})
    assert g.skip(2)                                                        # no price: a plain round
    g.ran(2, 0.023, able=True, followed=True)
    assert g.keeps(2)
    for _ in range(3):
        g.ran(2, 0.023, able=True, followed=True)
    assert not g.skip(2) and g.keeps(2)                                      # priced: the probe starts
    h = AdaptGate()
    h.skip(2)
    for _ in range(3):
        h.ran(2, 0.6, steady=False)                                          # capture warmup never drops drafters
    assert h.keeps(2)
    for _ in range(h.UNSTEADY_MAX):
        h.ran(2, 0.6, steady=False)                                          # permanently unsteady rounds eventually end the hold
    assert not h.keeps(2)


def _probed(g, n, rate, dt):
    """a probe of `n` lanes whose rounds take dt seconds for `rate` tokens a lane"""
    assert not g.skip(n)
    for _ in range(g.TRIES):
        g.observe(n, True, int(round(rate * n)), 15 * n, dt, True)
        if g.trial is None:
            break
    return g.won(n)


@pytest.mark.parametrize("rate,dt,win", [(2.26, 0.0677, False),      # 30 ms a token: beats the followed 34.8 ms, not the 26 ms launched ahead
                                         (14.8, 0.1437, True)])      # far over either price
def test_a_plain_price_read_only_from_followed_rounds_needs_a_margin(rate, dt, win):
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(gaps={8: 0.0116})
    g.skip(8)
    for _ in range(3):
        g.ran(8, 0.0348, followed=True)
    assert g.keeps(8)
    assert _probed(g, 8, rate, dt) is win
    assert g.keeps(8) is win                                          # refused: the drafters go, the plain rounds are launched ahead


def test_a_followed_price_is_the_price_where_no_round_can_be_launched_ahead():
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate()
    g.skip(8)
    for _ in range(3):
        g.ran(8, 0.0348, followed=True, ahead=False)
    assert _probed(g, 8, 2.26, 0.0677)


def test_a_wide_steady_batch_leaves_drafts_that_only_beat_the_followed_price_and_stays_plain():
    """a width that won on repetitive text keeps drafting through some bad rounds, then goes plain; its plain rounds then give the price launched ahead"""
    from kyojin_core.spec.policy import AdaptGate
    g = AdaptGate(gaps={8: 0.0116})
    g.skip(8)
    for _ in range(3):
        g.ran(8, 0.0348, followed=True)
    assert _probed(g, 8, 14.8, 0.1437)
    for i in range(200):
        g.observe(8, True, 18, 24, 0.0677, True)
        if not g.won(8):
            break
    assert not g.won(8) and i < 60 and not g.keeps(8)
    for _ in range(5):
        g.ran(8, 0.026)
    assert g.price(g.ad[8]) == 0.026
    assert g.skip(8)                                                  # no probe is due at once: plain rounds


def test_the_first_round_of_another_draft_length_is_no_price():
    """a width that drafted one length tries another: its programs are new (served 4 lanes: 222 ms against 89). Judged, that one round turned
    drafting off for 2048 tokens"""
    g = BreakEvenGate()
    g.depth(4, 3)
    for _ in range(3):
        g.observe(4, True, 11, 12, 0.090, True, longest=3)
    b = g.be(4)
    g.observe(4, True, 8, 4, 0.900, True, longest=1)                     # builds length 1
    assert b.n_spec == 3 and b.ms < 300 and b.state == "on"
    g.observe(4, True, 8, 4, 0.070, True, longest=1)                     # its second round is its price
    assert b.n_spec == 4


def test_the_first_plain_round_after_drafting_is_no_price():
    """it takes the lane states back from the verify pass (served 8 lanes: 296 ms against 64): as a price it made a plain token look 4.6 x dearer"""
    from types import SimpleNamespace

    from kyojin_core.backends.lane_store_mlx import MlxLaneStore
    store = MlxLaneStore(SimpleNamespace(engine=SimpleNamespace()))
    refs = []
    gate = SimpleNamespace(plain=lambda N, ms, ref: refs.append(ref))
    store._drafted = True
    for _ in range(2):
        store._gate, store._ref = gate, True
        store.plain_ran([SimpleNamespace(pk=None)] * 8, 64.0)
    assert refs == [None, True]
