# SPDX-License-Identifier: MIT
"""A sampled verify as the target row it implies: accepted(d, row) = n, row[n] = its draw, on the device rule and on the host rule."""
import numpy as np
import pytest

from kyojin_core.server.api import Sampling
from kyojin_core.spec import sampler as S
from kyojin_core.spec.round import accepted


def _rows(best, V=32):
    lg = np.full((len(best), V), -20.0, dtype=np.float32)
    lg[np.arange(len(best)), best] = 20.0
    return lg


CASES = [([5, 6, 7], [5, 6, 7, 9], 3), ([5, 6, 7], [5, 1, 7, 9], 1), ([5, 6], [4, 6, 9], 0), ([], [9], 0)]


@pytest.mark.parametrize("d,best,n", CASES)
def test_host_row(d, best, n):
    row = S.SampledRows([S.make_pick(Sampling(temperature=0.5, seed=1))]).tokens(type("V", (), {"logits": [_rows(best)]}), [[3, *d]], 0)
    assert accepted(d, row) == n and row[n] == best[n]


@pytest.mark.parametrize("d,best,n", CASES)
def test_device_row(d, best, n):
    torch = pytest.importorskip("torch")
    pick = S.make_pick(Sampling(temperature=0.5, seed=1))
    for dd in (d, torch.tensor(d, dtype=torch.long)):              # host drafts, device drafts
        row = S.target_row(torch.from_numpy(_rows(best)), dd, pick).tolist()
        assert len(row) == len(d) + 1 and accepted(d, row) == n and row[n] == best[n]
