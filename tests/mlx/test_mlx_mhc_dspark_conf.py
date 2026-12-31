"""mHC DSpark block head (spec/heads/mhc_dspark): the confidences reach the measured-depth policy (propose_conf / extend_conf over one block
pass, spec/drafters.BlockConf) and the fixed-depth rule keeps its threshold cut."""
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.engine.state_iface import DraftHeadIface  # noqa: E402
from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402


class _Head(DraftHeadIface):
    OPS, block, max_draft, depth, conf_threshold = "mlx", 5, 5, 3, 0.4
    new_state = staticmethod(lambda: SimpleNamespace(n_ctx=0))
    clear = staticmethod(lambda st: setattr(st, "n_ctx", 0))

    def __init__(self):
        self.calls = 0

    def draft_conf(self, st, anchor, pos, depth):
        self.calls += 1
        if pos != st.n_ctx:
            return [], []
        return [11, 12, 13, 14, 15][:depth], [0.9, 0.8, 0.3, 0.6, 0.1][:depth]

    draft, cut = MhcDsparkHead.draft, MhcDsparkHead.cut


def _drafter(n_ids=4, n_ctx=3):
    d = ContextDrafter(_Head())
    d.reset(list(range(n_ids)))
    d.state.n_ctx = n_ctx
    return d


def test_propose_conf_keeps_the_block_and_extend_serves_it_without_device_work():
    d = _drafter()
    assert d.propose_conf(1) == ([11], [0.9])
    assert d.extend_conf(2) == ([12, 13], [0.8, 0.3])                  # below the threshold too: the controller calibrates it
    assert d.extend_conf(9) == ([14, 15], [0.6, 0.1])
    assert d.extend_conf(1) == ([], [])
    assert d.head.calls == 1 and d.stats == {"calls": 1, "drafted": 5}


def test_propose_conf_out_of_step_or_empty_drafts_nothing():
    d = _drafter(n_ctx=2)                                              # the head has not seen the anchor's row yet
    assert d.propose_conf(3) == ([], []) and d.extend_conf(2) == ([], [])
    assert _drafter().propose_conf(0) == ([], [])


def test_fixed_depth_rule_cuts_at_the_threshold():
    d = _drafter()
    assert d.propose(5) == [11, 12]                                    # 0.3 < 0.4 stops the run
    assert d.propose(1) == [11]
    assert d.propose(0) == []


def test_the_engine_sees_a_confidence_drafter():
    assert callable(getattr(ContextDrafter, "propose_conf", None)) and callable(getattr(ContextDrafter, "extend_conf", None))
