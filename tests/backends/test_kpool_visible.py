# SPDX-License-Identifier: MIT
"""kpool_visible (integer count of the k-pool groups a row sees) == the [T, P] mask sum it replaces in the indexers' prefill path."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.graph.kpool_plan import visible_groups
from kyojin_core.graph.ops import get_ops


def kpool_visible(pos, P, k, tail):
    return visible_groups(get_ops("torch"), pos, P, k, tail)


def _mask_count(pos, P, k, select_tail):
    gend = torch.arange(P) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if select_tail else (gend[None] <= pos[:, None])
    return vis.sum(1)


def test_kpool_visible_matches_mask_sum():
    g = torch.Generator().manual_seed(0)
    for k in (1, 2, 4, 8, 16):
        for _ in range(40):
            n0 = int(torch.randint(0, 3000, (1,), generator=g))
            T = int(torch.randint(1, 300, (1,), generator=g))
            pos = torch.arange(n0, n0 + T)
            P = (n0 + T) // k
            for tail in (True, False):
                got = kpool_visible(pos, P, k, tail)
                assert torch.equal(got, _mask_count(pos, P, k, tail)), (k, n0, T, tail)
                assert got.dtype == torch.long


def test_kpool_visible_scalar_row_and_clamp():
    for k in (1, 4):
        for p in range(0, 40):
            pos = torch.tensor(p)
            for P in (0, 3, 50):
                for tail in (True, False):
                    want = int(_mask_count(pos.reshape(1), P, k, tail)[0])
                    assert int(kpool_visible(pos, P, k, tail)) == want
