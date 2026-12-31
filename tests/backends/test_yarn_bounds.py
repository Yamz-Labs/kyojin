"""yarn_ramp: one correction range for the torch, numpy and mlx rope tables (reference = the DeepSeek correction formula)."""
import math

import numpy as np
import pytest

from kyojin_core.backends.yarn_bounds import yarn_ramp


def _ref(dim, base, bf, bs, orig):
    c = lambda r: dim * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
    low, high = max(math.floor(c(bf)), 0), min(math.ceil(c(bs)), dim - 1)
    return low, (high + 0.001 if low == high else high) - low


@pytest.mark.parametrize("dim,base,orig", [(64, 160000.0, 65536), (64, 10000.0, 4096), (128, 1e6, 8192)])
def test_ramp_matches_reference(dim, base, orig):
    assert yarn_ramp(dim, base, 32, 1, orig)[0] == _ref(dim, base, 32, 1, orig)[0]
    assert math.isclose(yarn_ramp(dim, base, 32, 1, orig)[1], _ref(dim, base, 32, 1, orig)[1], rel_tol=1e-9)
