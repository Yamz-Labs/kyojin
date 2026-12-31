from kyojin_core.spec.policy import CostModel


def test_cold_first_verify_is_replaced_by_second():
    c = CostModel()
    c.obs_verify(4, 270.0)          # first pass: kernel build
    c.obs_verify(4, 56.0)
    assert c.v[4] == 56.0
    c.obs_verify(4, 60.0)           # third: regular EMA
    assert 56.0 < c.v[4] < 60.0


def test_cold_first_fill_is_replaced_by_second():
    c = CostModel()
    c.obs_fill(1030.0)
    c.obs_fill(6.0)
    assert c.fill == 6.0
    c.obs_fill(10.0)
    assert 6.0 < c.fill < 10.0


def test_cold_first_obs_still_drafts_next_round():
    from kyojin_core.spec.policy import SpecController
    c = SpecController()
    c.cost.obs_verify(4, 269.0)
    c.cost.obs_verify(1, 23.0)
    c.cost.obs_fill(1030.0)
    c.tok, c.ms = 3.0, 1300.0
    d, _ = c._best([0.95, 0.9, 0.9], c.cost.fill_price(), step=0.001, have=3)
    assert d > 0                      # the cold passes are provisional: drafting measures them again
    c.cost.obs_verify(4, 56.0)
    c.cost.obs_fill(6.0)
    assert c.cost.verify(4) == 56.0 and c.cost.fill_price() == 6.0


def test_two_provisional_cold_rows_and_freeze_clear():
    c = CostModel()
    c.obs_verify(1, 23.0); c.obs_verify(1, 23.0)       # confirmed row 1
    c.obs_verify(3, 250.0); c.obs_verify(4, 269.0)     # two cold provisional rows
    assert c.verify(4) == 23.0 and c.verify(3) == 23.0
    c.freeze()
    assert not c.prov
    assert c.verify(4) > 0


def test_provisional_cold_wide_row_does_not_latch_the_next_request_at_zero_drafts():
    """#127 latch: a cold first request at 32K leaves one provisional 3-row verify sample (2 drafts, 1 accepted); using it
    to interpolate verify(2) made the first draft look unprofitable, and because d=0 never re-measures row 3 every later
    request stayed at drafted 0. A fresh controller on the same cost table must still draft once and measure it."""
    from kyojin_core.spec.policy import SpecController, policy_config

    class Dr:
        def propose_conf(self, k):
            return [7][:k], [0.5] * min(k, 1)

        def extend_conf(self, n):
            return [], []

    c = CostModel()
    for _ in range(5):
        c.obs_verify(1, 22.0)            # the cold request's one-row rounds (confirmed)
    c.obs_verify(3, 50.0)                # its single 2-draft round (provisional, cold)
    assert 3 in c.prov
    v1, v2 = c.verify(1), c.verify(2)
    assert v1 is not None and v2 is not None and v2 <= v1 + 1e-9
    ctl = SpecController(policy_config(maxd=3, ng_match=0), head_depth=1, cost=c, conf=True)
    assert ctl.decide(7) == "head"
    assert ctl.draft(Dr(), 7) == [7]


def test_confirmed_cold_row_two_does_not_latch_the_next_request_at_zero_drafts():
    """#127 latch on served MLX: the cold 32K request took two 1-draft rounds (one accepted, one rejected with the rewind in ctl_ms), so
    row 2 got confirmed at >1.5x row 1 instead of staying provisional. A fresh controller then chose d=0, which never re-measures row 2,
    and all later requests stayed at drafted 0. The first head round of a fresh request must probe depth 1 and replace that stale row."""
    from kyojin_core.spec.policy import SpecController, policy_config

    class Dr:
        def __init__(self, p=0.4):
            self.p = p

        def propose_conf(self, k):
            return [7][:k], [self.p] * min(k, 1)

        def extend_conf(self, n):
            return [], []

    c = CostModel()
    for _ in range(4):
        c.obs_verify(1, 20.0)
    c.obs_verify(2, 35.0)                # first cold 1-draft round (provisional)
    c.obs_verify(2, 35.0)                # second 1-draft round (rejected + rewind, now confirmed)
    v1, v2 = c.verify(1), c.verify(2)
    assert 2 not in c.prov and v1 is not None and v2 is not None and v2 / v1 > 1.5
    ctl = SpecController(policy_config(maxd=3, ng_match=0), head_depth=1, cost=c, conf=True)
    assert ctl.decide(7) == "head"
    assert ctl.draft(Dr(), 7) == [7]
    assert 2 in c.prov
    ctl.observe(1, 2, 22.0, 1)           # clean accepted round at prose 32K: replaces the stale row 2
    assert c.verify(2) == 22.0
    ctl.mode = "head"
    assert ctl.decide(7) == "head"
    assert ctl.draft(Dr(), 7) == [7]     # drafting resumes, no d=0 latch


def test_mlx_head_controller_arms_copy_priority_lookup():
    """The MLX head controller keeps the lookup enabled: copy-context priority drafts a qualified span ahead of the head,
    while the measured copy gate (/ acceptance guard) keeps an under-confident head's prose from being replaced."""
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.spec.policy import CostModel, policy_config

    class Dr:
        def propose_conf(self, k):
            return [7], [0.4]

        def extend_conf(self, n):
            return [], []

    eng = object.__new__(MlxEngine)
    eng.drafter, eng.spec_depth, eng.spec_cost = Dr(), 3, CostModel()
    ctl = MlxEngine._spec_policy(eng, None)
    assert ctl is not None and ctl.head and ctl.ng is not None
    assert policy_config()["ng_match"] > 0


def test_breakeven_one_stalled_round_does_not_end_drafting():
    from kyojin_core.spec.policy import BreakEven
    be = BreakEven()
    be.out_k = 3.0
    be.pms = 23.0
    be.state = "on"
    for _ in range(12):
        be.observe(3, 4, 45.0)
    assert be.state == "on"
    be.observe(3, 3, 244.0)             # a stall
    assert be.state == "on"


def test_a_cold_first_step_is_free_until_the_next_one_replaces_it():
    from kyojin_core.spec.policy import CostModel
    m = CostModel()
    m.obs_step(41.8)
    assert m.step_price() == 0.0
    m.obs_step(5.0)
    assert m.step_price() == m.step == 5.0
    m.obs_step(7.0)
    assert 5.0 < m.step < 7.0
