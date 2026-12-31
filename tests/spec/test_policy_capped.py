from kyojin_core.spec import policy as P


class _Cost:
    def __init__(self, frozen=False):
        self.frozen, self.t = frozen, None

    def load(self, t):
        self.t = t


def test_capped_config_clamps_to_cap_and_horizon():
    assert P.capped_config(None, 3)["maxd"] == min(3, int(P.policy_config()["maxd"]))
    assert P.capped_config(None, 0)["maxd"] == 1


def test_load_shared_cost(monkeypatch):
    monkeypatch.setattr(P, "_SHARED", {"k": {"x": 1}})
    monkeypatch.setattr(P, "frozen_mode", lambda: "1")
    c = _Cost(); P.load_shared_cost(c, "k"); assert c.t == {"x": 1}
    c = _Cost(); P.load_shared_cost(c, "other"); assert c.t is None
    c = _Cost(frozen=True); P.load_shared_cost(c, "k"); assert c.t is None
    monkeypatch.setattr(P, "frozen_mode", lambda: None)
    c = _Cost(); P.load_shared_cost(c, "k"); assert c.t is None


class _Head:
    draft_more = None

    def __init__(self, block, max_draft=None):
        self.block = block
        if max_draft:
            self.max_draft = max_draft


class _Dr:
    def __init__(self, head):
        self.head = head

    def propose_conf(self, k):
        return [], []


def test_draft_cap_reads_the_heads_own_horizon():
    assert P.draft_cap(_Dr(_Head(5, 5))) == 5                      # every slot of the block is a draft
    assert P.draft_cap(_Dr(_Head(16, 15))) == 15
    assert P.draft_cap(_Dr(_Head(8))) == 7                         # no horizon given: the anchor takes one slot


def test_a_one_pass_block_is_read_whole_and_a_chain_one_by_one():
    from kyojin_core.spec.stepper_spec import SpecPolicy
    chain = _Head(5, 5)
    chain.draft_more = lambda *a: ([], [])
    for dr, first in ((_Dr(_Head(5, 5)), 5), (_Dr(chain), 1), (_Dr(None), 1)):
        eng = SpecPolicy()
        eng.drafter, eng.spec_depth, eng.spec_cost = dr, 5, P.CostModel()
        ctl = eng._spec_policy(None)
        assert (ctl.s1, ctl.maxd) == (first, 5)


def test_block_stages_bind_at_the_block_and_keep_the_fixed_depth(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.spec.heads import mhc_dspark, mtp_meta, pack_heads
    monkeypatch.setattr(mtp_meta, "has_mhc_dspark", lambda cfg, W: True)
    monkeypatch.setattr(mtp_meta, "mhc_dspark_tap_names", lambda cfg: ("t",))
    monkeypatch.setattr(mhc_dspark, "MhcDsparkHead", lambda *a: SimpleNamespace(block=5, depth=3, window=128, n_stages=3))
    monkeypatch.delenv("KYOJIN_SPEC_DEPTH", raising=False)
    b = pack_heads.own_head(pack_heads.Target("torch", None, None, {}), {})
    assert (b.depth, b.depth_fixed) == (5, 3)                      # the controller's horizon / rounds without a controller
    monkeypatch.setenv("KYOJIN_SPEC_DEPTH", "2")
    b = pack_heads.own_head(pack_heads.Target("torch", None, None, {}), {})
    assert (b.depth, b.depth_fixed) == (2, 2)
