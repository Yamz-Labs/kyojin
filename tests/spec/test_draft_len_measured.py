"""The shared draft length is a measured choice (spec.policy.best_draft_len): net tokens per second =
accepted tokens per pass / (draft cost + verify cost), per pack and backend, never a constant depth.

The case that motivated it: GLM-class pack 8K decode on ROCm fell 34.8 -> 22.8 tok/s while the
accepted tokens per pass rose 2.0-2.6 -> 7.4-7.7: verifying 8 rows of an EXL3 MoE costs far more than the 7 drafts pay."""
import math

import pytest

from kyojin_core.spec.policy import CostModel, SpecController, best_draft_len, draft_cap, policy_config


def _cost(table, fill=0.0, step=0.0):
    c = CostModel()
    c.v = {r: float(ms) for r, ms in table.items()}
    c.fill = float(fill)
    c.step = float(step)
    return c


def _argmax(cost, acc, s1, cap):
    """independent oracle: argmax over 0..cap of (1 + sum of the reaches acc[0] * .. * acc[j], j < d) / (fill + step * max(0, d - s1) + verify(d + 1)), plain = 1 / verify(1)"""
    fl, st = float(cost.fill or 0.0), float(cost.step or 0.0)
    best, rate = 0, 1.0 / cost.verify(1)
    for d in range(1, cap + 1):
        tok = 1.0 + sum(math.prod(acc[i] if i < len(acc) else acc[-1] for i in range(j + 1)) for j in range(d))
        sec = fl + st * max(0, d - int(s1)) + cost.verify(d + 1)
        if tok / sec > rate * (1 + 1e-9):
            best, rate = d, tok / sec
    return best


GLM_ROCM = {1: 28.7, 2: 46.0, 3: 66.0, 4: 120.0, 5: 180.0, 6: 270.0, 7: 370.0, 8: 490.0}   # measured 8K decode, EXL3 MoE on ROCm


def test_a_long_draft_that_loses_its_cost_is_not_chosen():
    """GLM ROCm-like table: 7 drafts accepted 7.4/pass but verify(8) 490 ms -> the measured length stays short (never 7)."""
    acc = [0.98, 0.97, 0.96, 0.95, 0.94, 0.93, 0.92]
    c = _cost(GLM_ROCM, fill=5.0, step=10.0)
    d = best_draft_len(c, acc, s1=3, cap=7)
    assert d == _argmax(c, acc, 3, 7)
    assert 0 < d <= 3 and d != 7
    # the chosen length's net rate is at least the plain step's (d = 0 only when nothing pays)
    v1, vd = c.verify(1), c.verify(d + 1)
    assert v1 is not None and vd is not None and d > 0
    assert (1 + sum(math.prod(acc[:j + 1]) for j in range(d))) / (5.0 + 10.0 * max(0, d - 3) + vd) >= 1.0 / v1


def test_no_draft_length_pays_returns_zero_plain():
    """ernie-like slow verify: verify(5) 180 ms vs plain 60 ms -> d = 0 (plain rounds), never a losing draft."""
    c = _cost({1: 60.0, 2: 120.0, 3: 150.0, 4: 180.0, 5: 180.0}, fill=22.0, step=0.0)
    acc = [0.5, 0.4, 0.3, 0.2]
    assert best_draft_len(c, acc, s1=4, cap=4) == 0 == _argmax(c, acc, 4, 4)


def test_dflash_16_block_and_mtp_3_share_the_same_rule():
    """the same measured rule holds for a 16-token block drafter (one fill makes the block, no chain step) and an MTP head
    (a 3-token head + paid extensions): the horizon is the pack's cap, the length is the argmax of the measured net rate."""
    acc7 = [0.95] * 7
    acc15 = [0.95] * 15
    # a 16-token DFlash block: one fill makes up to 15 drafts; verify grows linearly (8 + 3 rows ms)
    df = _cost({r: 8.0 + 3.0 * r for r in range(1, 17)}, fill=6.0, step=99.0)
    d_df = best_draft_len(df, acc15, s1=15, cap=15)
    assert d_df == _argmax(df, acc15, 15, 15)
    assert d_df > 7, "a 16-token block must be considered past the old 7-draft constant"
    # a 3-token MTP head: extensions pay a 4 ms chain step each
    mt = _cost({r: 8.0 + 3.0 * r for r in range(1, 9)}, fill=6.0, step=4.0)
    d_mt = best_draft_len(mt, acc7, s1=3, cap=7)
    assert d_mt == _argmax(mt, acc7, 3, 7)
    assert d_mt != d_df


def test_caps_come_from_the_drafter_not_one_constant():
    class DFlash:                                       # a 16-token block drafter (one pass -> up to 15 drafts)
        max_draft, block = 15, 16

    class DSpark:                                       # an 8-token rnn block drafter (block - 1)
        block = 8
        depth = 4

    class MTP:                                          # a 3-token chain head (extensions up to maxd)
        depth = 3

    assert draft_cap(DFlash(), 7) == 15
    assert draft_cap(DSpark(), 7) == 7
    assert draft_cap(MTP(), 7) == 7
    assert draft_cap(None, 7) == 7
    assert draft_cap(DFlash(), 7) != draft_cap(MTP(), 7)


def test_before_warmup_the_pack_cap_is_the_horizon():
    """no measured row yet: no cost to divide by -> the pack's cap (the caller's depth bound), never 0"""
    c = CostModel()
    assert best_draft_len(c, [0.9] * 7, 3, 7) == 7
    assert best_draft_len(c, [0.9] * 15, 15, 15) == 15


class _Head:
    """a 3-token head + paid extensions, all drafts accepted with the given acceptance"""
    def __init__(self, p=0.95):
        self.p, self.ext, self.depth = p, 0, 3

    def propose_conf(self, k):
        return list(range(1, min(k, 3) + 1)), [self.p] * min(k, 3)

    def extend_conf(self, n):
        return list(range(100, 100 + n)), [self.p] * n


def _controller(table, fill, step, p=0.95, maxd=7, cfg=None):
    c = dict(cfg or policy_config())
    c["maxd"] = maxd
    ctl = SpecController(c, head_depth=3, cost=_cost(table, fill=fill, step=step), conf=True)
    for r in ctl.pos:
        r.n, r.s = 50.0, 50.0 * p
    ctl.mode = "head"
    return ctl


def test_controller_drafts_the_measured_length_not_the_deepest_chain():
    """the same controller + head: the GLM ROCm table drafts a short chain (<= 3); a cheap verify table lets it draft deeper."""
    glm = _controller(GLM_ROCM, 5.0, 10.0)
    d_glm = glm.draft(_Head(), 20)
    assert 1 <= len(d_glm) <= 3, len(d_glm)
    cheap = _controller({r: 8.0 + 1.0 * r for r in range(1, 9)}, 3.0, 1.0)
    d_cheap = cheap.draft(_Head(), 20)
    assert len(d_cheap) > len(d_glm)
