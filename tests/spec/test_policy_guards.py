"""Spec cost model / controller guards (spec/policy.py): a non-positive or NaN timing is no measurement (it would wedge the verify / fill / step
EMA at 0, after which every row looks free), and the controller's plain-step rate reads the cost model's verify(1) (monotone envelope) when
row 1 is in the table, never a row-1 cost extrapolated from wider passes."""
import math

import pytest

from kyojin_core.spec.policy import CostModel, SpecController


@pytest.mark.parametrize("bad", [0.0, -3.0, float("nan")])
def test_non_positive_timings_are_ignored(bad):
    c = CostModel()
    c.obs_verify(2, 10.0)
    c.obs_fill(4.0)
    c.obs_step(2.0)
    before = (dict(c.v), c.fill, c.step)
    c.obs_verify(2, bad)
    c.obs_verify(3, bad)
    c.obs_fill(bad)
    c.obs_step(bad)
    assert (dict(c.v), c.fill, c.step) == before


def test_first_timing_zero_does_not_wedge():
    c = CostModel()
    c.obs_fill(0.0)
    c.obs_step(0.0)
    c.obs_verify(1, 0.0)
    assert c.fill is None and c.step is None and c.v == {}
    c.obs_fill(5.0)
    c.obs_verify(1, 8.0)
    assert c.fill == 5.0 and c.v == {1: 8.0}


def test_plain_rate_reads_verify_1_when_row_1_is_in_the_table():
    """row 1 in the table: _R reads verify(1), the monotone envelope (a 1-row pass never priced above a measured 2-row pass); row 1 absent:
    no plain rate (not extrapolated from wider passes, which would make plain look cheap and stop drafting)"""
    c = CostModel()
    c.obs_verify(2, 20.0)
    sc = SpecController(cost=c)
    assert sc._v1() is None and sc._R() == 0.0
    c.seed({1: 0.050})                                          # a seeded row 1 (50 ms) above the measured 2-row pass (20 ms)
    assert c.v[1] == 50.0 and math.isclose(c.verify(1), 20.0)
    assert math.isclose(sc._v1(), 20.0) and math.isclose(sc._R(), 1.0 / 20.0)
