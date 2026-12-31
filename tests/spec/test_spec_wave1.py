# SPDX-License-Identifier: MIT
"""Wave 1A common-engine specs: split k=0 / k>=1 calibration and >4K blind-zone copy spans."""
import random

from kyojin_core.spec import policy as P


class _ConfDr:
    depth = 1
    needs_taps = False

    def __init__(self, out, p=0.9):
        self.out = list(out)
        self.p = float(p)

    def propose_conf(self, k):
        n = min(k, len(self.out))
        return self.out[:n], [self.p] * n

    def extend_conf(self, n):
        return [], []


def _controller(**kw):
    c = P.policy_config()
    c.update(maxd=7, ng_match=16, ng_k=4, ng_cmin=3)
    c.update(kw)
    ctl = P.SpecController(c, head_depth=3, cost=P.CostModel(), conf=True)
    ctl.mode = "head"
    return ctl


def test_first_position_and_tail_calibration_are_split():
    ctl = _controller()
    b = ctl._calib(0.9)
    p0 = ctl._acal(0, 0.9)
    p1 = ctl._acal(1, 0.9)

    # tail misses must teach cal_tail, never the k=0 confidence table
    ctl._assist_n = None
    ctl.ps = [0.9, 0.9]
    for _ in range(8):
        ctl.mode = "head"
        ctl.observe(1, 2, 10.0, 2)                         # first token accepted, tail rejected
    assert ctl._acal(1, 0.9) < p1
    assert ctl.cal[b].n > 0 and ctl.cal_tail[b].n > 0
    assert ctl._acal(0, 0.9) > ctl._acal(1, 0.9)

    # a first-position miss teaches cal, not cal_tail
    q0 = ctl._acal(0, 0.9)
    ctl.mode = "head"
    ctl.ps = [0.9]
    ctl.observe(0, 1, 10.0, 1)
    assert ctl._acal(0, 0.9) < q0


def _blind_prompt():
    rnd = random.Random(7)
    pre = list(range(1000, 1016))
    copy = [7001 + i for i in range(10)]
    ids = [rnd.randint(1, 900) for _ in range(120)] + pre + copy
    ids += [rnd.randint(1, 900) for _ in range(4300)] + pre
    return ids, copy, pre


def test_ngram_index_full_prompt_and_blind_metadata():
    ids, copy, _ = _blind_prompt()
    ix = P.CopyIndex(16, min_match=16)
    ix.reset(ids)
    mi = ix.match_info(7, 3)
    assert mi is not None
    assert mi[0] == copy[:7]
    assert mi[1] > P.BLIND_WINDOW
    assert mi[2] >= 16


def test_head_blind_zone_assist_extends_agreeing_chain_and_calibrates_copy_apart():
    ids, copy, _ = _blind_prompt()
    ctl = _controller()
    ctl.reset(ids)
    ctl.mode = "head"
    dr = _ConfDr([copy[0]])
    out = ctl.draft(dr, 7)
    assert out == copy[:7]
    assert ctl._assist_n == 1 and len(ctl.ps) == 7
    # only the neural first position is in pos; the copied tail stays in ngp/copy
    ctl.observe(2, 3, 10.0, len(out))
    assert ctl.copy.n > 0
    assert ctl.pos[0].n > 0 and all(r.n == 0 for r in ctl.pos[1:])


def test_head_blind_zone_assist_replaces_uncertain_first_draft():
    ids, copy, _ = _blind_prompt()
    ctl = _controller()
    ctl.reset(ids)
    ctl.mode = "head"
    ctl.copy = P.Rate(0.9, 2.0, 0.97)
    dr = _ConfDr([999999], p=0.2)
    out = ctl.draft(dr, 7)
    assert out == copy[:7]
    assert ctl._assist_n == 0


def test_head_below_4k_does_not_take_copy_span():
    rnd = random.Random(3)
    pre = list(range(1000, 1016))
    copy = [7001 + i for i in range(10)]
    ids = pre + copy + [rnd.randint(1, 900) for _ in range(2000)] + pre
    ctl = _controller()
    ctl.reset(ids)
    ctl.mode = "head"
    out = ctl.draft(_ConfDr([copy[0]]), 7)
    assert out == [copy[0]]
    assert ctl._assist_n is None
