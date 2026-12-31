"""spec.policy.DraftPolicy: the one draft policy object of GraphSpec (torch solo) and MlxEngine (and SpecState.adapt for run_batch)."""
import pytest

from kyojin_core.spec.adapt import CooldownDepth, PolicyDepth, RateDepth
from kyojin_core.spec.policy import DraftPolicy, draft_policy


class Dr:
    def __init__(self):
        self.asked = []

    def propose(self, k):
        self.asked.append(k)
        return list(range(100, 100 + k))


class Ctl:
    def __init__(self, mode="head", d=(7, 8)):
        self.mode, self.d, self.log = mode, list(d), []

    def reset(self, ids):
        self.log.append(("reset", list(ids)))

    def push(self, toks):
        self.log.append(("push", list(toks)))

    def decide(self, left):
        self.log.append(("decide", left))
        return self.mode

    def draft(self, dr, left):
        return list(self.d)

    def observe(self, accepted, emitted, ms, drafted, captured=False):
        self.log.append(("observe", accepted, emitted, ms, drafted, captured))
        return "k"

    def stats(self):
        return {"ctl": 1}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_SPEC_GATE",):
        monkeypatch.delenv(k, raising=False)


def test_arming_rule_one_for_both_engines(monkeypatch):
    # no controller: armed when the request drafts
    assert draft_policy(PolicyDepth(4), 4).be is not None
    assert draft_policy(PolicyDepth(4), 4, drafts=False).be is None
    assert draft_policy(PolicyDepth(0), 0).be is None
    # over a controller: MLX with pipelined plain stretches; torch (plain decode = the one-row round: the controller's depth 0 already
    # is the plain reference) never
    assert draft_policy(PolicyDepth(4), 4, ctl=Ctl(), one_row_plain=True).be is None
    assert draft_policy(PolicyDepth(4), 4, ctl=Ctl(), one_row_plain=False, pipe=False).be is None
    p = draft_policy(PolicyDepth(4), 4, ctl=Ctl(), one_row_plain=False, pipe=True)
    assert p.be is not None and p.be.plain_n == 4
    assert draft_policy(PolicyDepth(4), 4).be.plain_n == 2
    assert draft_policy(PolicyDepth(4), 4).be is not None
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")
    assert draft_policy(PolicyDepth(4), 4).be is None


def test_fixed_depth_round_caps_by_left_and_catches_up_when_not_plain():
    dr, calls = Dr(), []
    p = DraftPolicy(PolicyDepth(4))
    assert p.round(dr, 2, catch_up=lambda: calls.append(1)) == [100, 101] and not p.plain and calls == [1]
    # no room to draft: not a plain round (its rows feed the head), so the head still catches up first
    assert p.round(dr, 0, catch_up=lambda: calls.append(2)) == [] and not p.plain and calls == [1, 2]
    assert p.round(dr, 3, hold=True, catch_up=lambda: calls.append(3)) == [] and p.plain and calls == [1, 2]
    assert dr.asked == [2]


def test_controller_plain_and_held_rounds():
    c = Ctl(mode="plain")
    p = DraftPolicy(PolicyDepth(4), ctl=c)
    assert p.round(Dr(), 3) == [] and p.plain and not p.be_plain
    p.observe(0, 1, 0, 1.0)
    assert c.log[-1][0] == "observe"                                  # a controller's own plain round is observed
    n = len(c.log)
    assert p.round(Dr(), 3, hold=True) == [] and len(c.log) == n      # held: not decided
    p.update(1, 2)                                                    # a controller-driven depth: the source is not updated


def test_spec_flag_on_controller_rounds_follows_the_plain_reference():
    seen = []

    class Be:
        def go(self):
            return True

        def observe(self, d, e, ms, spec=None, **note):
            seen.append(spec)

    DraftPolicy(PolicyDepth(4), ctl=Ctl(), be=Be(), one_row_plain=True).observe(0, 1, 0, 1.0)
    DraftPolicy(PolicyDepth(4), ctl=Ctl(), be=Be(), pipe=True, one_row_plain=False).observe(0, 1, 0, 1.0)
    DraftPolicy(PolicyDepth(4), be=Be(), pipe=True, one_row_plain=False).observe(0, 1, 0, 1.0)
    assert seen == [None, True, True]


def test_plain_run_only_on_pipelined_engines():
    p = draft_policy(PolicyDepth(4), 4, pipe=True, one_row_plain=False)
    assert p.plain_run() == 0
    p.be.state, p.be.left = "off", 9
    assert p.plain_run() == 9
    q = draft_policy(PolicyDepth(4), 4)
    q.be.state, q.be.left = "off", 9
    assert q.plain_run() == 0 and q.round(Dr(), 4) == [] and q.be_plain


def test_cooldown_depth_is_the_former_graph_spec_rule():
    c = CooldownDepth(3, min_rate=2.0)
    assert c.next_depth(room=2) == 2 and c.next_depth() == 3
    c.update(0, 3)                                                    # ema 0.7 * 2.5 + 0.3 = 2.05
    assert c.cool == 0
    c.update(0, 3)                                                    # 1.735 < 2.0: 6 plain rounds, back-off 12
    assert (c.cool, c.back, c.ema) == (6, 12, 2.5)
    assert [c.next_depth() for _ in range(7)] == [0] * 6 + [3]
    c.update(0, 0)                                                    # a round without drafts does not count
    assert c.ema == 2.5
    for _ in range(3):
        c.update(3, 3)
    assert c.back == 6


def test_depth_protocol_drives_run_batch_state():
    g = RateDepth(4)
    p = DraftPolicy(g)
    assert p.next_depth(room=2) <= 2
    s0 = g.S
    p.update(2, 3)
    assert g.S != s0
