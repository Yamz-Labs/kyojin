# SPDX-License-Identifier: MIT
"""Measured break-even gate (spec/policy.BreakEven) on the speculative rounds no SpecController drives (drafters without confidences,
sampled requests, MLX fixed-depth): spec runs while its measured tokens / ms beat the measured plain one-row round, else plain for a
cooldown, then a probe. CPU, virtual clocks: the state machine alone, then GraphSpec (torch), mlx_batch.Wave.lone_arm / lone_round (numpy mlx stand-in)
and the MLX lone wave (real mlx toy). Costs are ERNIE-DSpark-Mac-like: plain 20 ms, a 4-row round 46 ms -> break-even tau ~2.3."""
import random
import types

import pytest

from kyojin_core.spec.policy import BreakEven, breakeven_enabled

PLAIN, SPEC = 20.0, 46.0


def chain(a, rng, d=3):
    n = 0
    while n < d and rng.random() < a:
        n += 1
    return n + 1


def sim(be, acc, n=3000, catchup=0.0, seed=0):
    """acc(tokens so far) -> per-draft acceptance; returns tokens / ms, the drafted count per round, the token index per round"""
    rng, t, tok, rounds, at, cooled = random.Random(seed), 0.0, 0, [], [], 0
    while tok < n:
        if be.go():
            e, ms, d = chain(acc(tok), rng), SPEC + (catchup if cooled >= 8 else 0.0), 3     # the head catches up on a cooldown's rows
            cooled = 0
        else:
            e, ms, d = 1, PLAIN, 0
            cooled += 1
        be.observe(d, e, ms)
        rounds.append(d); at.append(tok)
        tok += e; t += ms
    return tok / t, rounds, at


def runs(rounds):
    out, k = [], 0
    for d in rounds:
        if d == 0:
            k += 1
        elif k:
            out.append(k); k = 0
    return out


def spec_rate(a):
    return sum(a ** j for j in range(4)) / SPEC


def test_low_acceptance_falls_back_to_plain_speed():
    """ERNIE DSpark on hard prose: tau ~2.0 < 2.3 (spec alone is -12 % vs plain): the gate keeps >= 95 % of the plain rate"""
    assert spec_rate(0.55) < 0.9 / PLAIN
    be = BreakEven()
    r, rounds, _ = sim(be, lambda t: 0.55)
    assert r >= 0.95 / PLAIN, (r, 1 / PLAIN)
    assert rounds.count(0) > 8 * rounds.count(3) and be.n["be_off"] >= 3 and be.state != "on"


def test_high_acceptance_keeps_spec():
    """tau ~3.2: spec is +38 % over plain; the gate costs only its plain measures (2 + 1 per 64 spec rounds)"""
    be = BreakEven()
    r, rounds, _ = sim(be, lambda t: 0.85)
    assert r >= 0.97 * spec_rate(0.85), (r, spec_rate(0.85))
    assert be.n["be_off"] == 0 and 2 <= rounds.count(0) <= 2 + rounds.count(3) // 64 + 1


def test_cooldown_doubles_up_to_the_cap_and_resets_on_a_win():
    be = BreakEven(cool=32, cool_max=256, probe=4, budget=0)
    _, rounds, _ = sim(be, lambda t: 0.0, n=1500)
    assert runs(rounds)[:6] == [2, 32, 64, 128, 256, 256], runs(rounds)[:6]   # 2 = the first plain measure
    be = BreakEven(cool=32, cool_max=256, probe=4)                   # a probe = 5 rounds x (46 - 20) ms = 130 ms over plain:
    _, rounds, _ = sim(be, lambda t: 0.0, n=1500)                   # a cooldown >= 130 / (0.03 x 20) = 217 tokens pays it within 3 %
    assert runs(rounds)[:6] == [2, 32, 217, 217, 256, 256], runs(rounds)[:6]
    assert be.stats()["be_probe_ms"] == 130.0
    assert be.n["be_probes"] >= 5 and be.n["be_probe_won"] == 0
    be._off()
    tok, left = be.tok, be.left
    be.observe(3, 4, SPEC)                                           # a round drafted while off (not by go()) is not judged
    assert be.state == "off" and (be.tok, be.left) == (tok, left)


def test_comes_back_when_text_turns_predictable_and_probe_skips_the_catchup():
    """hard prose then code: drafting resumes; the first probe round pays a 200 ms head catch-up (cooled rows), not judged"""
    be = BreakEven()
    r, rounds, at = sim(be, lambda t: 0.0 if t < 1000 else 0.9, n=4000, catchup=200.0)
    assert be.n["be_probe_won"] >= 1 and be.state == "on" and be.cool == be.cool0
    late = [d for d, t in zip(rounds, at) if t >= 1600]
    assert late.count(3) > 20 * late.count(0), (late.count(3), late.count(0))


def test_plain_rate_is_remeasured_and_only_one_row_rounds_count():
    be = BreakEven(min_rounds=2, plain_every=5, lam=0.9)
    for _ in range(2):
        be.observe(3, 4, SPEC)
    assert not be.go() and be.want_plain == 2
    be.observe(0, 2, 5.0)                                            # a plain round cut short / 2 tokens: not a one-row reference
    assert be.pms is None and be.want_plain == 1
    be.observe(0, 1, PLAIN); be.observe(0, 1, PLAIN)
    assert be.pms == PLAIN and be.go()
    for _ in range(5):
        be.observe(3, 4, SPEC)
    assert be.want_plain == 1 and not be.go()


def test_a_round_that_built_a_graph_is_no_price():
    """the first rounds of a request capture their graphs (one-off walls): neither drafting nor the plain reference is judged on them"""
    def run(built):
        be = BreakEven(min_rounds=4)
        for _ in range(8):
            be.observe(3, 3, 5 * SPEC, built=built)            # captured drafted rounds
            be.observe(0, 1, 30 * PLAIN, built=built)          # captured plain rounds
        for i in range(40):
            d = 3 if be.go() else 0
            be.observe(d, 3 if d else 1, SPEC if d else PLAIN)     # 15.3 ms a token drafted, 20 plain
        return be

    told = run(True)
    assert told.stats()["be_off"] == 0 and told.pms == pytest.approx(PLAIN)
    assert run(False).pms > PLAIN * 1.01                       # untold, the same walls do move the plain reference


def test_rounds_that_always_build_are_judged_in_the_end():
    """a graph that is never kept (or a lane that only runs eagerly) builds every round: that is the price of drafting there, and the gate must see it"""
    be, drafted = BreakEven(min_rounds=4), 0
    for _ in range(200):
        go = be.go()
        drafted += go
        be.observe(3 if go else 0, 2 if go else 1, 10 * PLAIN if go else PLAIN, built=go)
    assert be.stats()["be_off"] >= 1 and drafted < 60


def test_the_cold_gate_reads_the_first_draft_only_when_it_built_a_graph(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")
    be = BreakEven(min_rounds=4)
    be.observe(3, 3, 5 * SPEC, built=True)
    assert not be.cold_gate([0.1]) and be.state == "on"
    assert BreakEven(min_rounds=4).cold_gate([0.1])


def test_flags(monkeypatch):
    monkeypatch.delenv("KYOJIN_SPEC_POLICY_FROZEN", raising=False)
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)
    assert breakeven_enabled()
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    assert not breakeven_enabled()
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", "1")                  # frozen mode: no wall-clock switch
    assert not breakeven_enabled()
    monkeypatch.delenv("KYOJIN_SPEC_POLICY_FROZEN")
    be = BreakEven()
    assert (be.cool, be.cool_max, be.probe, be.budget, be.cool_cap) == (32, 256, 4, 0.03, 8 * 256)
    be.pms, be.pcost = 10.0, 1e6
    assert be.cost_cool() == 8 * 256


# ---- GraphSpec (torch): the fixed path (KYOJIN_SPEC_POLICY=0 / a sampled request): no controller, the gate drives

def _gs(monkeypatch, a, be="1", pol="0"):
    torch = pytest.importorskip("torch")  # noqa: F841
    from tests.spec import test_spec_controller as SC
    monkeypatch.setenv("KYOJIN_SPEC_GATE", be)
    monkeypatch.delenv("KYOJIN_SPEC_POLICY_FROZEN", raising=False)
    gs, clock, cost = SC.build(monkeypatch, lambda j, n: a, cost=SC.Cost(v1=PLAIN, jump=50.0, slope=0.7, fill=4.0), conf=None, pol=pol)
    ids = [5, 9, 1]
    out, n, ms = SC.run(gs, clock, ids, 1500)
    assert out == SC.plain(ids, 1500)                                # exact whatever the gate does
    return gs, n / ms / 1e3                                          # tokens per ms (the clock is in s)


def test_graph_spec_fixed_path_low_acceptance(monkeypatch):
    """a 4-row round = 2.8 plain steps, tau 2.53: above the static min_rate 2.0 (the old cool-down keeps drafting, -10 %) but below
    break-even: the measured gate goes plain"""
    _, off = _gs(monkeypatch, 0.7, be="0")
    gs, on = _gs(monkeypatch, 0.7)
    assert off < 0.95 / PLAIN and on >= 0.95 / PLAIN and on > 1.04 * off, (on, off, 1 / PLAIN)
    assert gs.be_last is not None and gs.stats()["be_off"] >= 1


def test_graph_spec_fixed_path_high_acceptance(monkeypatch):
    _, off = _gs(monkeypatch, 0.9, be="0")
    gs, on = _gs(monkeypatch, 0.9)
    assert on >= 0.97 * off and gs.stats()["be_off"] == 0, (on, off)


def test_graph_spec_default_leaves_the_controller_alone(monkeypatch):
    """torch GraphSpec (its plain decode is the controller's depth-0 one-row round): by default no BreakEven over the controller
    (RTX Inkling 2 prose 8K 114.5 with it vs 127.9 without)"""
    gs, _ = _gs(monkeypatch, 0.6, pol="1")
    assert gs.pol_last is not None and gs.be_last is None and "be_state" not in gs.stats()


def test_graph_spec_kill_flag_arms_no_gate(monkeypatch):
    gs, _ = _gs(monkeypatch, 0.6, be="0")
    assert gs.be_last is None and "be_off" not in gs.stats()


# ---- mlx_batch.Wave.lone_arm / lone_round (numpy mlx stand-in): ERNIE's drafter has no confidences, so this gate is its only one

from tests.server.test_mlx_ernie_spec import RecStepper, fake_mlx, scope_rec, serve  # noqa: E402,F401
from tests.server import test_mlx_ernie_spec as TE  # noqa: E402


class VClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TimedStepper(RecStepper):
    def __init__(self, clock, *a, **k):
        super().__init__(*a, **k)
        self.clock = clock

    def step(self, ids, rows="last", return_argmax=False):
        self.clock.t += (PLAIN if len(ids) == 1 else SPEC) * 1e-3
        return super().step(ids, rows, return_argmax)


class FixedDrafter:
    """the bigram chain: right (`good`) or always wrong at the first draft"""
    needs_taps, head, name = False, None, "fixed"

    def __init__(self, good):
        self.good, self.last = good, 0

    def reset(self, ids):
        self.last = ids[-1]

    def push(self, toks):
        self.last = toks[-1]

    def feed(self, *a):
        pass

    def propose(self, k):
        out, t = [], self.last
        for _ in range(k):
            t = int(TE.BIGRAM[t].argmax()) if self.good else (int(TE.BIGRAM[t].argmax()) + 1) % TE.V
            out.append(t)
        return out


def _mlx_serve(monkeypatch, scope_rec, good, be="1"):
    import time as _time
    from kyojin_core.server import mlx_engine as ME
    monkeypatch.setenv("KYOJIN_SPEC_GATE", be)
    clock = VClock()
    ns = {k: getattr(_time, k) for k in dir(_time) if not k.startswith("_")}
    ns["perf_counter"] = clock
    monkeypatch.setattr(ME, "time", types.SimpleNamespace(**ns))
    st = TimedStepper(clock, scope_rec, FixedDrafter(good), depth=3)
    outs, stats = serve(st, n=200, prompts=((1, 2, 3),))
    plain, _ = serve(RecStepper(scope_rec), n=200, prompts=((1, 2, 3),))
    assert outs == plain
    return stats


def test_mlx_engine_wrong_drafter_goes_plain(fake_mlx, scope_rec, monkeypatch):
    s = _mlx_serve(monkeypatch, scope_rec, good=False)
    assert s["be_off"] >= 1 and s["be_off_rounds"] > 90, s
    s0 = _mlx_serve(monkeypatch, scope_rec, good=False, be="0")
    assert "be_off" not in s0 and s0["spec_drafted"] > 3 * s["spec_drafted"], (s0["spec_drafted"], s["spec_drafted"])


def test_mlx_engine_good_drafter_keeps_spec(fake_mlx, scope_rec, monkeypatch):
    s = _mlx_serve(monkeypatch, scope_rec, good=True)
    assert s.get("be_off", 0) == 0 and s["spec_accepted"] >= 2.5 * s["spec_rounds"], s


# ---- the MLX lone wave (real mlx toy, MlxEngine -> Wave lone; was the the MLX lone wave driver)

@pytest.mark.usefixtures("mlx_cpu")
def test_mlx_lone_wave_wrong_drafter_goes_plain(monkeypatch):
    pytest.importorskip("mlx.core")
    from tests.mlx import test_mlx_be_pipelined as BP
    from tests.mlx import test_mlx_spec_rewind as TR
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")
    ids = [3, 5, 7, 11, 3, 5, 7]
    ref = TR.plain(True, ids, 120)
    got, s, _ = BP._serve(monkeypatch, [(ids, dict(max_new=120))])             # the toy's Wrong drafter (a token the greedy chain never emits), virtual clock: plain 20 ms, spec round 46 ms
    assert got[0][0] == ref and got[0][1] == "length"
    assert s["be_off"] >= 1 and s["spec_drafted"] < 4 * 20, s


# ---- BreakEvenPrior: the gate's state carried across the requests of one engine

def _reqs(prior, acc, n_req=8, n=128, key=0):
    """consecutive n-token requests sharing `prior` (None = a fresh gate each); returns tokens / ms over all and the gates"""
    from kyojin_core.spec.policy import BreakEven as BE
    tok = ms = 0.0
    bes = []
    for i in range(n_req):
        be = BE(prior=prior, key=key)
        rng, t, k = random.Random(i), 0.0, 0
        while k < n:
            if be.go():
                e, dt, d = min(chain(acc, rng), n - k), SPEC, 3
            else:
                e, dt, d = 1, PLAIN, 0
            be.observe(d, e, dt)
            k += e; t += dt
        be.close()
        tok += k; ms += t; bes.append(be)
    return tok / ms, bes


def test_prior_short_losing_requests_reach_plain_speed(monkeypatch):
    """128-token requests at tau ~1.2: a fresh gate per request pays min_rounds + the plain measure + probes (< 0.9 x plain);
    the prior starts each one in the last one's state (plain, cooldown left) and stays >= 0.95 x plain"""
    from kyojin_core.spec.policy import BreakEvenPrior
    fresh, _ = _reqs(None, 0.15)
    prior = BreakEvenPrior()
    kept, bes = _reqs(prior, 0.15)
    assert fresh < 0.93 / PLAIN and kept >= 0.95 / PLAIN and kept > 1.04 * fresh, (fresh, kept, 1 / PLAIN)
    assert bes[0].n["be_prior"] == 0 and all(b.n["be_prior"] == 1 for b in bes[1:])
    assert bes[-1].cool > bes[0].cool0                                # the cooldown kept doubling across requests


def test_prior_winning_requests_keep_drafting_with_the_plain_reference_known(monkeypatch):
    from kyojin_core.spec.policy import BreakEvenPrior
    fresh, fb = _reqs(None, 0.9)
    prior = BreakEvenPrior()
    kept, bes = _reqs(prior, 0.9)
    assert kept >= fresh and all(b.state == "on" and b.n["be_off"] == 0 for b in bes), (kept, fresh)
    assert bes[1].n["be_plain_measures"] < fb[1].n["be_plain_measures"]   # no initial plain measure: the prior knows the plain round


def test_prior_comes_back_when_the_text_turns_predictable(monkeypatch):
    """losing requests leave the engine plain; a predictable request then probes once its cooldown ends and drafts again"""
    from kyojin_core.spec.policy import BreakEvenPrior
    prior = BreakEvenPrior()
    _reqs(prior, 0.15, n_req=4)
    _, bes = _reqs(prior, 0.95, n_req=3, n=512)
    assert bes[-1].state == "on" and sum(b.n["be_probe_won"] for b in bes) >= 1


def test_prior_costly_probes_are_spaced_by_their_measured_cost(monkeypatch):
    """Mac Inkling 2 1K (KRN-MLX 14:21): pipelined plain 14 ms, tau ~1.05, a probe's first round pays a ~250 ms head catch-up; 128-token
    requests probed every 2nd request at cool_max 256 (x0.89 of plain). The cooldown floor from the measured probe cost (budget 3 %)
    spaces the probes so the engine stays >= 0.96 x plain; a won probe halves the cooldown, it does not reset it."""
    from kyojin_core.spec.policy import BreakEven as BE, BreakEvenPrior

    def reqs(budget, n_req=24, n=128, p=14.0, s=19.0, catch=250.0):
        prior, tok, ms, bes = BreakEvenPrior(), 0, 0.0, []
        for i in range(n_req):
            be, rng, k, cooled = BE(prior=prior, key=0, budget=budget), random.Random(i), 0, 0
            while k < n:
                if be.go():
                    e, dt, d = min(chain(0.05, rng, d=4), n - k), s + (catch if cooled else 0.0), 4
                    cooled = 0
                else:
                    e, dt, d = 1, p, 0
                    cooled += 1
                be.observe(d, e, dt)
                k += e; ms += dt
            be.close(); tok += k; bes.append(be)
        return tok / ms * p, bes
    old, _ = reqs(0.0)
    new, bes = reqs(None)
    assert old < 0.93 and new >= 0.96 and new > old, (old, new)
    assert sum(b.n["be_probes"] for b in bes) <= 6 and bes[-1].cost_cool() > bes[-1].cool_max
    be = BE(cool=32, cool_max=256, probe=2, min_rounds=1, budget=0)
    be.pms, be.cool, be.state = 20.0, 256, "probe"
    for _ in range(3):
        be.observe(3, 4, SPEC)                                       # 4 tokens / 46 ms beat the plain 1 / 20 ms: won
    assert be.state == "on" and be.cool == 128


def test_prior_keys_and_kill_flag(monkeypatch):
    from kyojin_core.spec.policy import BreakEven as BE, BreakEvenPrior
    prior = BreakEvenPrior()
    _reqs(prior, 0.15, n_req=2, key="a")
    assert prior.get("a")["state"] in ("off", "probe") and prior.get("b") is None
    assert BE(prior=prior, key="b").state == "on" and BE(prior=prior, key="a").n["be_prior"] == 1
    short = BE(prior=prior, key="c")                                  # too short to measure anything: the prior is unchanged
    short.observe(3, 2, SPEC); short.close()
    assert prior.get("c") is None


def test_mlx_engine_prior_carries_the_verdict(fake_mlx, scope_rec, monkeypatch):
    """three short requests on one engine, wrong drafter: requests 2-3 start from request 1's verdict (fewer drafts), greedy == plain"""
    import time as _time
    from kyojin_core.server import mlx_engine as ME
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "1")
    clock = VClock()
    ns = {k: getattr(_time, k) for k in dir(_time) if not k.startswith("_")}
    ns["perf_counter"] = clock
    monkeypatch.setattr(ME, "time", types.SimpleNamespace(**ns))
    prompts = ((1, 2, 3), (1, 2, 3), (1, 2, 3))
    plain, _ = serve(RecStepper(scope_rec), n=60, prompts=prompts)
    outs, got = serve(TimedStepper(clock, scope_rec, FixedDrafter(False), depth=3), n=60, prompts=prompts)
    assert outs == plain
    # requests 2-3 resume the verdict (be_prior) or, when its cooldown covers them whole, skip the speculative path (spec_prior_plain)
    assert got["be_prior"] + got.get("spec_prior_plain", 0) == 2, got


def test_cold_gate_verdict_is_not_kept_by_the_prior(monkeypatch):
    """Mac q27 rep 1: the cold gate (first draft confidence < 0.5, no spec round run) sent a 32-token request plain; its 'off' + cooldown in the prior kept the NEXT
    128-token request plain whole (43 tok/s vs 54-102 once it drafted). The cold gate covers its own request only."""
    from kyojin_core.spec.policy import BreakEven as BE, BreakEvenPrior
    prior = BreakEvenPrior()
    be = BE(plain_n=4, prior=prior, key="k")
    assert be.cold_gate([0.1]) and be.state == "off"
    be.close()
    assert prior.plain_left("k") == 0 and prior.get("k") is None
    be2 = BE(plain_n=4, prior=prior, key="k2")                                      # one path: no opt-in keeps the cold verdict
    be2.cold_gate([0.1]); be2.pms = 20.0; be2.n_spec = 1; be2.close()
    assert prior.plain_left("k2") == 0 and prior.get("k2")["state"] == "on"


def test_cold_gate_conf_zero_never_refuses(monkeypatch):
    """--no-spec-gate sets KYOJIN_SPEC_GATE=0: a low-confidence first draft (prose, ps0 0.1) stays on; the default (0.5) sends the request plain"""
    from kyojin_core.spec.policy import BreakEven as BE
    monkeypatch.delenv("KYOJIN_SPEC_GATE", raising=False)
    assert BE(plain_n=4).cold_gate([0.1])
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    be = BE(plain_n=4)
    assert not be.cold_gate([0.1]) and be.state == "on"


def _hy4_32k_cold(be):
    """the Mac Hy4 32K first request in a new context bucket (runs/1211_0500_hy4_betrace, BreakEven trace): six speculative-path rounds
    whose 1st and 3rd paid the context's first-use costs (92 / 95 ms, the rest ~25 ms = plain), the pipelined plain measure (4 tokens, the
    fill and the last read not references), then depth-0 rounds at plain cost, then the first drafting round that pays the head's catch-up on
    49 queued rows (78 ms for 2 tokens), then drafting rounds of 2.4 tokens per 40 ms (15.5 ms/tok vs plain 26)"""
    for d, ms in ((2, 92.0), (2, 40.2), (0, 94.8), (0, 24.8), (0, 24.8), (0, 24.9)):
        be.observe(d, 1, ms, spec=True)
    for k, ms in enumerate((50.3, 26.6, 25.9, 0.9)):
        be.observe(0, 1, ms, ref=0 < k < 3, spec=False)
    for _ in range(8):
        be.observe(0, 1, 25.0, spec=True)
    be.observe(2, 2, 78.2, spec=True, caught=49)
    for _ in range(20):
        be.observe(2, 2.4, 40.0, spec=True)


def test_a_cold_request_is_not_judged_on_its_first_use_rounds_nor_on_a_catch_up_round():
    """Mac Hy4 dec32K rep 0 (0.63 of V1, the 32K request after an 8138-token snapshot hit): the gate went off on the six cold rounds judged
    against the first plain measure (48 ms/tok vs 26) and the catch-up round on resume cost more; in a cold-prefill run it went off a
    second time on that catch-up round. The rounds of a cold request before its first plain measure are dropped when they hold an outlier,
    a round that pays a catch-up is not judged: the gate stays on"""
    be = BreakEven(margin=0.02, plain_n=4)
    _hy4_32k_cold(be)
    assert be.n["be_off"] == 0 and be.state == "on", (be.n, be.state)
    assert be.n.get("be_caught_skip") == 1


def test_a_prior_resumed_request_keeps_its_rounds_and_a_losing_cold_request_still_goes_off():
    """the cold-round drop is for a request with no prior only (a resumed one starts with its plain reference), and it does not save
    drafting that really loses: after the drop, rounds slower than plain still turn the gate off within min_rounds"""
    from kyojin_core.spec.policy import BreakEvenPrior
    be = BreakEven(margin=0.02, plain_n=4)
    for _ in range(6):
        be.observe(2, 1, 40.0, spec=True)                             # tau 1 at 40 ms vs plain 26: loses
    for k, ms in enumerate((50.0, 26.0, 26.0, 0.9)):
        be.observe(0, 1, ms, ref=0 < k < 3, spec=False)
    for _ in range(6):
        be.observe(2, 1, 40.0, spec=True)
    assert be.state == "off" and be.n["be_off"] == 1
    pr = BreakEvenPrior()
    pr.put("k", dict(state="on", left=0, cool=32, pms=26.0, pcost=None))
    be2 = BreakEven(margin=0.02, plain_n=4, prior=pr, key="k")
    for _ in range(6):
        be2.observe(2, 1, 40.0, spec=True)
    assert be2.state == "off"                                         # judged with the prior's plain reference, no drop


def batched(width=8, plain=3.0):
    """a batched width's gate that knows its plain price (ms a token) and has a long winning history"""
    be = BreakEven(width=width, plain_n=4)
    for _ in range(4):
        be.observe(0, 1, plain, spec=False)
    for _ in range(40):
        be.observe(105, 128, 145.0, spec=True)                       # repeated text: every draft kept, ~2.6 x plain
    assert be.state == "on"
    return be


def test_batched_width_leaves_a_losing_run_despite_a_winning_history():
    be = batched()
    n = 0
    while be.state == "on":
        be.observe(105, 22, 145.0, spec=True)                        # half the plain rate
        n += 1
    assert n <= 4 and be.run_off and be.state == "off"


def test_batched_width_leaves_a_losing_run_after_a_cold_first_round():
    """a first round that paid first-use costs: the rounds before the first plain measure are dropped, the losing-run rule still applies"""
    be = BreakEven(width=8, plain_n=4)
    for ms in (526.0, 120.0, 120.0, 120.0, 120.0, 120.0):
        be.observe(56, 56, ms, spec=True)
    for k in range(4):
        be.observe(0, 1, 3.0, ref=0 < k < 3, spec=False)
    assert be.n["be_cold_outlier"] == 1 and be.n_spec == 0        # its first-use rounds are no evidence
    for _ in range(20):
        be.observe(105, 128, 145.0, spec=True)                       # a winning wave
    n = 0
    while be.state == "on" and n < 100:
        be.observe(105, 22, 145.0, spec=True)
        n += 1
    assert n <= 4 and be.run_off


def test_batched_width_keeps_a_noisy_winner_and_a_lone_stall():
    be, rng = batched(), random.Random(1)
    for i in range(400):
        be.observe(105, rng.randint(40, 72), 145.0, spec=True)       # 56 tokens a round on average, plain's is 48
        if i % 50 == 25:
            be.observe(105, 56, 300.0, spec=True)                    # one stall
        if be.want_plain:
            be.observe(0, 1, 3.0, spec=False)
    assert be.state == "on" and not be.run_off


def test_one_lane_has_no_recent_loss_rule():
    be = batched(width=1)
    for _ in range(4):
        be.observe(105, 22, 145.0, spec=True)
    assert be.state == "on"


def test_losing_run_verdict_ends_with_its_requests():
    from kyojin_core.spec.policy import BreakEvenGate

    class Req:
        pass

    gate = BreakEvenGate({8: batched()})
    be, old, new = gate.be(8), [Req() for _ in range(8)], [Req() for _ in range(8)]
    while be.state == "on":
        gate.lanes(8, old)
        be.observe(105, 22, 145.0, spec=True)
    gate.lanes(8, old)
    assert gate.plain_left(8) > 0
    gate.lanes(8, old[:1] + new[1:])                                  # one of the losing requests still runs
    assert gate.plain_left(8) > 0
    gate.lanes(8, new)
    assert gate.plain_left(8) == 0 and be.state == "on"


def test_losing_run_of_requests_that_ended_at_the_off():
    """the burst ends on the round that turns the width off: the next requests do not inherit the verdict"""
    from kyojin_core.spec.policy import BreakEvenGate

    class Req:
        pass

    gate = BreakEvenGate({8: batched()})
    be, old = gate.be(8), [Req() for _ in range(8)]
    while be.state == "on":
        gate.lanes(8, old)
        be.observe(105, 22, 145.0, spec=True)
    gate.lanes(8, [Req() for _ in range(8)])
    assert be.state == "on"
