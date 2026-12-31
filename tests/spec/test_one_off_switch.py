"""BreakEven over the depth controller: one off switch, probes that draft, rounds judged by what their drafts were worth."""
import random
from types import SimpleNamespace

import pytest

from kyojin_core.spec.breakeven import BreakEvenPrior
from kyojin_core.spec.heads.paired_mtp import CapturedConf, ConfStages
from kyojin_core.spec.policy import CostModel, SpecController, best_draft_len, draft_policy, policy_config

PLAIN, VERIFY = 12.6, {1: 13.8, 2: 15.7, 3: 16.8, 4: 17.9, 5: 18.8, 6: 19.8, 7: 20.8, 8: 21.8}       # ms, a hybrid MoE whose plain stretches run pipelined


class Text:
    """rounds of (confidence, true acceptance) draws; a chain head that pays each draft alone"""
    def __init__(self, law, seed):
        self.r, self.law, self.t = random.Random(seed), law, 0.0

    def new_round(self):
        rows = [self.law(self.r) for _ in range(8)]
        self.ps = [p for p, _ in rows]
        self.acc = next((j for j, (_, a) in enumerate(rows) if self.r.random() >= a), 8)

    def _more(self, n):
        a, self.have = self.have, self.have + n
        self.t += (0.6 + 1.15 * n) / 1e3
        return list(range(a, self.have)), self.ps[a:self.have]

    def propose_conf(self, k):
        self.have = 0
        return self._more(k)

    extend_conf = _more


def serve(law, n_new, prior, cost, seed=0, sig=1):
    tx = Text(law, seed)
    ctl = SpecController(dict(policy_config(), maxd=7, ng_match=0), head_depth=1, cost=cost, conf=True, clock=lambda: tx.t)
    dp = draft_policy(None, 7, ctl=ctl, pipe=True, one_row_plain=False, prior=prior, key="k", cost=cost, sig=sig)
    n, drafted = 0, 0
    while n < n_new:
        run = min(dp.plain_run(), n_new - n)
        for k in range(1, run + 1):
            tx.t += PLAIN / 1e3
            dp.observe_plain(PLAIN, ref=1 < k < run)
        n += run
        if run:
            continue
        tx.new_round()
        t0 = tx.t
        d = dp.round(tx, n_new - n)
        t1 = tx.t
        tx.t += VERIFY[len(d) + 1] / 1e3
        a = min(tx.acc, len(d))
        dp.observe(len(d), a + 1, a, 1e3 * (tx.t - t0), ctl_ms=1e3 * (tx.t - t1))
        n, drafted = n + a + 1, drafted + bool(d)
    dp.close()
    return n / tx.t / 1e3 * PLAIN, dp, drafted                              # speed as a multiple of plain


def good(r):
    return (0.9, 0.9) if r.random() < 0.6 else (0.4, 0.4)


def bad(r):
    return 0.15, 0.1


def boastful(r):
    return 0.95, 0.1


def test_a_text_after_a_losing_one_still_drafts():
    """the losing request leaves its verdict behind; the next text is another one: it must reach its own speed, not stay plain behind a second switch"""
    for seed in range(6):
        prior, cost = BreakEvenPrior(), CostModel()
        serve(bad, 400, prior, cost, seed, sig=1)
        x, dp, _ = serve(good, 400, prior, cost, seed + 50, sig=2)
        assert x > 1.2, (seed, x, dp.stats())
        assert not dp.ctl.off and dp.ctl.n["off_rounds"] == 0


def test_a_controller_alone_keeps_its_own_switch():
    ctl = SpecController(policy_config(), head_depth=1, cost=CostModel())
    dp = draft_policy(None, 7, ctl=ctl, pipe=False, one_row_plain=True)
    assert dp.be is None and ctl.own_gate


@pytest.mark.parametrize("law", [bad, boastful])
def test_a_losing_text_costs_little(law):
    """an over-confident head included: its bins learn the real rate, so the calibrated tokens of a round do not keep a loss running"""
    prior, cost = BreakEvenPrior(), CostModel()
    xs = [serve(law, 600, prior, cost, s, sig=s)[0] for s in range(6)]
    assert min(xs) > 0.95, xs


def test_expected_tokens_are_reaches_and_plain_is_never_extrapolated():
    c = CostModel()
    c.v, c.fill, c.step = {1: 10.0, 2: 12.0, 3: 14.0, 4: 16.0}, 1.0, 1.0
    # acceptances 0.5 each: 1.5 / 13, 1.75 / 16, 1.875 / 19 tokens per ms -> one draft (a plain sum would claim 2.5 / 19 and pick three)
    assert best_draft_len(c, [0.5] * 3, 1, 3) == 1
    del c.v[1]
    assert best_draft_len(c, [0.5] * 3, 1, 3) == 3                          # no plain step measured: the horizon, not a third of a 3-row pass


def test_a_head_says_how_its_first_stage_is_paid():
    assert ConfStages.conf_open(SimpleNamespace(_conf_own=lambda k: k)) == 1
    assert ConfStages.conf_open(SimpleNamespace(_conf_own=lambda k: CapturedConf._conf_own(SimpleNamespace(depth=3), k))) == 3


def test_a_probe_drafts_where_the_table_says_none():
    """a switch that is off reopens on what its probes draft: a probe round of no draft measures nothing, the request would stay plain to its end"""
    cost = CostModel()
    cost.v = {1: 40.0, 2: 52.0, 3: 61.0, 4: 68.0}
    tx = Text(good, 0)
    tx.new_round()
    ctl = SpecController(dict(policy_config(), maxd=7, ng_match=0), head_depth=1, cost=cost, conf=True, clock=lambda: tx.t)
    for r in ctl.pos + ctl.cal + ctl.cal_tail:
        for _ in range(30):
            r.add(0.0)                                                      # the text so far rejected every draft
    ctl.off, ctl.burst, ctl.mode, ctl.n["head_rounds"] = True, 2, "head", 30
    assert len(ctl.draft(tx, 100)) == 1
    ctl.off = False                                                         # outside a probe the table is followed
    tx.new_round()
    ctl.mode = "head"
    assert ctl.draft(tx, 100) == []
