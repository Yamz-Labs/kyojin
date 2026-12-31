import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from smoke_stats import robust_spread  # noqa: E402


def test_below_min_n_keeps_bench_spread():
    # the 16:39 rocm-apu fn base: 4 samples, bench spread 0.109 stays as is
    assert robust_spread([34.79, 28.04, 30.17, 31.53], 0.109) == 0.109


def test_one_outlier_is_dropped():
    sp = robust_spread([31.5, 31.6, 31.4, 31.5, 31.7, 28.0], 0.12)
    assert sp is not None and sp < 0.02


def test_two_bad_samples_still_count():
    sp = robust_spread([31.5, 31.6, 31.4, 28.0, 31.7, 27.9], 0.13)
    assert sp > 0.08


def test_steady_cell_unchanged_in_practice():
    sp = robust_spread([22.67, 22.70, 22.68, 22.69, 22.70, 22.66], 0.0018)
    assert sp < 0.002


def test_empty_or_none():
    assert robust_spread(None, 0.05) == 0.05
    assert robust_spread([], None) is None
