"""The rows of a shared verify pass go to the likeliest drafts (spec.policy.draft_budget / BatchLength.share / lane_rounds.lane_drafts)."""
from types import SimpleNamespace

from kyojin_core.spec.lane_rounds import lane_drafts
from kyojin_core.spec.policy import BatchLength, draft_budget


def test_rows_go_to_the_best_prefixes():
    ps = [[0.9, 0.9, 0.9], [0.3, 0.99, 0.99], [0.8, 0.1, 0.9], []]
    assert draft_budget(ps, 3, 3) == [2, 0, 1, 0]                      # 0.9, 0.81, then 0.8 before 0.729
    assert draft_budget(ps, 4, 3) == [3, 0, 1, 0]
    assert draft_budget(ps, 6, 3) == [3, 2, 1, 0]                      # a sure draft behind a doubtful one is worth their product
    assert draft_budget(ps, 99, 2) == [2, 2, 2, 0]                     # the cap per lane, and no row past a lane's drafts
    assert draft_budget(ps, 0, 3) == [0, 0, 0, 0]


def test_a_length_is_the_rows_of_the_round():
    ln = BatchLength(15)
    assert ln.ks == [15, 7, 3] and ln.cap(3, 8) == 7 and ln.cap(15, 8) == 15 and ln.cap(3, 1) == 3
    ks = ln.share([[0.9] * 7] + [[0.2] * 7] * 7, 1)
    assert sum(ks) == 8 and ks[0] == 3                                  # 8 rows for 8 lanes, at most cap(1) for the sure one
    assert ln.ks == [15, 7, 3, 2, 1]                                    # one and two drafts a lane became lengths
    lone = BatchLength(15)
    assert lone.share([[0.9] * 3], 3) == [3] and lone.ks == [15, 7, 3]  # one lane: unchanged


def _lane(toks, ps, left=50):
    class Dr:
        @classmethod
        def batch_propose(cls, drafters, depth):
            return [d.toks[:depth] for d in drafters], [d.ps[:depth] for d in drafters]
    dr = Dr()
    dr.toks, dr.ps = toks, ps
    return SimpleNamespace(dr=dr, s=SimpleNamespace(max_new=left, n_gen=0))


def test_lane_drafts_shares_the_rows():
    lanes = [_lane([1, 2, 3, 4], [0.9] * 4), _lane([5, 6, 7, 8], [0.1] * 4)]
    for d in lanes:
        d.dr.__class__ = lanes[0].dr.__class__
    assert lane_drafts(lanes, 1, BatchLength(15)) == ([[1, 2], []], True)
    assert lane_drafts(lanes, 1) == ([[1], [5]], True)
