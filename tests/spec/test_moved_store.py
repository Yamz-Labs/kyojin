"""a captured graph reads and writes its stores by pointer: a store moved to another buffer of the same capacity is another capture key, whatever the kind of state.
Replayed on the old buffer, a draft graph wrote its rows into the memory of the main model's recurrent state and the served text turned to NaN.
And a draft whose probability is not finite is never verified."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.engine.graph_decode_ops import state_caps, window_free  # noqa: E402
from kyojin_core.spec import head_ops as HO, lane_rounds as LR  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import HeadArena  # noqa: E402

Z = torch.zeros
NAN = float("nan")
KINDS = {
    "keys": lambda: {"kk": Z(2, 8, 4), "vv": Z(2, 8, 4), "n": 3},
    "packed": lambda: {"kk": Z(1, 8, 4), "vv": Z(1, 8, 4), "sk": Z(1, 8), "sv": Z(1, 8), "n": 3},
    "latent": lambda: {"k": Z(8, 4), "n": 3},
    "latent8": lambda: {"k": Z(8, 4), "ks": Z(8), "n": 3},
    "turbo": lambda: {"_tqfmt": 1, "tq_kw": Z(1, 2, 8), "n": 3},
    "kpool": lambda: {"pk": Z(8, 4), "gt_buf": Z(4, 4), "ik_buf": Z(4, 4)},
    "qsa": lambda: {"blk_k": Z(8, 4), "tail_k": Z(4, 4)},
    "kda": lambda: {"hist": Z(3, 8), "S": Z(2, 4, 4)},
    "gdn": lambda: {"conv": Z(1, 8, 4), "rec": Z(1, 2, 2, 4, 4)},
}


@pytest.mark.parametrize("kind", KINDS)
def test_a_store_moved_at_the_same_capacity_changes_the_key(kind):
    st = KINDS[kind]()
    states = {"a": st}
    was = state_caps(states)
    assert state_caps(states) == was                                 # nothing moved: the graph is replayed
    for name, buf in [(k, v) for k, v in st.items() if torch.is_tensor(v)]:
        st[name] = buf.clone()
        assert state_caps(states) != was and window_free(state_caps(states)) != window_free(was), name
        st[name] = buf
        assert state_caps(states) == was


def test_the_head_arena_takes_a_head_over_its_own_store():
    ar = HeadArena(2, 2, 16, "cpu", margin_gib=0.0)
    m = types.SimpleNamespace(state={"kv": {"kk": torch.ones(2, 16, 16, dtype=torch.float16), "vv": torch.ones(2, 16, 16, dtype=torch.float16), "n": 5}})
    was = state_caps(m.state)
    assert ar.adopt(1, m) and state_caps(m.state) == was              # nothing moved: a graph captured on the store stays good
    assert ar.ready(1, m) and ar.stores[1][0] is m.state["kv"]["kk"]


def test_drafts_stop_at_a_probability_that_is_not_finite():
    assert HO.sure([5, 6, 7], [0.9, NAN, 0.8]) == ([5], [0.9])
    assert HO.sure([5, 6], [NAN, NAN]) == ([], []) and HO.sure([5], [float("inf")]) == ([], [])
    assert HO.sure([5, 6], [0.9, 0.1]) == ([5, 6], [0.9, 0.1]) and HO.sure([5, 6], []) == ([5, 6], [])


class _Head:
    """N lanes in one launch, or one drafter alone"""
    ps = [NAN, NAN]
    depth = 2

    def propose_conf(self, k, whole=False):
        return [0, 0][:k], self.ps[:k]

    def propose(self, k):
        return self.propose_conf(k)[0]

    @classmethod
    def batch_propose(cls, drs, depth):
        return [[4, 5], [0, 0]], [[0.9, 0.8], [NAN, NAN]]


def test_a_joint_round_drafts_nothing_for_the_lane_that_is_not_finite(monkeypatch):
    monkeypatch.setattr(LR, "tokens_left", lambda s: 9)
    drafts, fused = LR.lane_drafts([types.SimpleNamespace(dr=_Head(), s=None) for _ in "ab"], 2)
    assert fused and drafts == [[4, 5], []]
    b = LoopBatchDraft([_Head(), _Head()])
    b.want_ps = True
    b.run(None)
    assert b.last_ps == [[0.9, 0.8], []]


@pytest.mark.parametrize("whole", [False, True])
def test_one_user_goes_on_plain(monkeypatch, whole):
    from kyojin_core.spec.policy import SpecController
    ctl = SpecController(head_depth=2, conf=True)
    ctl.mode = "head"
    monkeypatch.setattr(ctl, "_whole_len", lambda dr, k: k if whole else 0)
    assert list(ctl.draft(_Head(), 2)) == [] and list(ctl.ps) == []
