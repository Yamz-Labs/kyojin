"""KYOJIN_SPEC_POLICY_FROZEN keeps the floor guard: BreakEven judges the frozen table's modelled ms (spec/policy.draft_policy arms it with
model=cost, no prior), so a low-acceptance request still falls back to plain and its verdicts never depend on the wall clock. Before, frozen mode
turned BreakEven off: Mac fixed-depth drafters drafted all through low-acceptance prose (ERNIE 0.93, Inkling 2 0.87 x plain)."""
import random

from kyojin_core.spec import policy as P
from kyojin_core.spec.adapt import PolicyDepth


def _table(plain=1.0):
    c = P.CostModel()
    c.v = {1: 1.0, 2: 1.2, 3: 1.4, 4: 1.6}
    c.fill, c.step, c.plain = 0.3, 0.1, plain
    c.frozen = True
    return c


def _drive(be, accept, n=300, seed=0):
    """a non-pipelined engine: drafting rounds of 3 (accept + 1 emitted), plain rounds of 1; walls random (the clock must not matter)"""
    rng, states = random.Random(seed), []
    for _ in range(n):
        if be.go():
            be.observe(3, accept + 1, rng.uniform(1.0, 40.0))
        else:
            be.observe(0, 1, rng.uniform(1.0, 40.0))
        states.append(be.state)
    return states


def test_round_ms_and_table_roundtrip():
    c = _table(plain=0.8)
    assert c.round_ms(0) == 1.0 and abs(c.round_ms(3) - (1.6 + 0.3 + 0.2)) < 1e-9
    d = P.CostModel()
    d.load(c.to_dict())
    assert d.plain == 0.8 and d.round_ms(3) == c.round_ms(3)


def test_modelled_gate_is_clock_free_and_keeps_the_floor():
    lo = [_drive(P.BreakEven(plain_n=2, model=_table()), accept=0, seed=s) for s in (0, 1, 2)]
    assert lo[0] == lo[1] == lo[2]                                     # same tokens, any clock: same verdicts
    assert "off" in lo[0]                                               # 1 token / 2.1 modelled ms < 1 / 1.0 plain: plain
    hi = _drive(P.BreakEven(plain_n=2, model=_table()), accept=3)
    assert "off" not in hi                                              # 4 tokens / 2.1 ms > plain: keeps drafting


def test_draft_policy_arms_the_modelled_gate_in_frozen_mode(monkeypatch):
    dep = PolicyDepth(3)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY_FROZEN", "1")
    pol = P.draft_policy(dep, 3, pipe=True, one_row_plain=False, prior=P.BreakEvenPrior(), key="k", cost=_table())
    assert pol.be is not None and pol.be.model is not None and pol.be.prior is None
    assert P.draft_policy(dep, 3, pipe=True, one_row_plain=False, cost=_table(plain=None)).be is None    # no plain price: no gate (as before)
    assert P.draft_policy(dep, 3, pipe=True, one_row_plain=False).be is None
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    assert P.draft_policy(dep, 3, pipe=True, one_row_plain=False, cost=_table()).be is None              # the kill switch still wins
    monkeypatch.delenv("KYOJIN_SPEC_POLICY_FROZEN")
    monkeypatch.delenv("KYOJIN_SPEC_GATE")
    pol = P.draft_policy(dep, 3, pipe=True, one_row_plain=False, prior=P.BreakEvenPrior(), key="k", cost=_table())
    assert pol.be is not None and pol.be.model is None                  # default mode: the wall-clock gate, unchanged


def test_host_cost_prices_a_spec_round_and_survives_freeze_and_load():
    """a spec round pays the host's serial bookkeeping on top of its timed draft + verify (a pipelined plain token hides it): the frozen table
    carries it, in plain-step units, and a round that drafted nothing does not pay it"""
    cm = P.CostModel()
    cm.v = {1: 10.0, 2: 12.0, 3: 14.0, 4: 16.0}
    cm.fill, cm.step, cm.plain, cm.host = 2.0, 0.2, 9.0, 1.0
    base = cm.round_ms(3)
    assert abs(base - (16.0 + 2.0 + 0.4 + 1.0)) < 1e-9
    assert cm.round_ms(0) == cm.verify(1)
    t = cm.freeze()
    assert t["host"] is not None and abs(t["host"] - 0.1) < 0.021        # 1 ms / 10 ms plain step, 2 % steps
    cm2 = P.CostModel()
    cm2.load(t)
    assert cm2.host == t["host"] and abs(cm2.round_ms(3) - cm.round_ms(3)) < 1e-9
    cm3 = P.CostModel()
    cm3.load({k: v for k, v in t.items() if k != "host"})                  # a table saved before the field: no host cost
    assert cm3.host is None and cm3.round_ms(3) < cm2.round_ms(3)


def test_verify_sample_above_rows_times_one_row_is_capped():
    """a verify pass that paid a one-off (graph capture, kernel tuning) is priced at most rows x the one-row pass: no row, and no other row through the
    common residual, ends up costing 3-18 x its real price (Strix GLM 32K gate read verify(2) 163 ms vs a 44 ms step and shut spec off for good)"""
    from kyojin_core.spec.policy import CostModel
    c = CostModel()
    for _ in range(6):
        c.obs_verify(1, 44.0)
    c.obs_verify(2, 800.0)                                      # a cold first two-row pass
    assert c.v[2] <= 2 * 44.0 + 1e-6
    c.obs_verify(2, 800.0)                                      # the second (provisional) one
    assert c.v[2] <= 2 * c.v[1] + 1e-6
    c.obs_verify(8, 800.0)
    assert c.v[8] <= 8 * c.v[1] + 1e-6 and c.v[1] < 60.0
