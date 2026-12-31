# SPDX-License-Identifier: MIT
"""The k best of each row as a function of the scores alone: among equal scores the lower id wins, and the ids come in a fixed order. torch.topk promises neither: the
ROCm kernel of short rows hands out its output slots with an atomic add, so equal scores at the cut fall to the wave that comes first (60 calls on one unchanged
[2048, 774] tensor: 60 answers)."""
from __future__ import annotations

import torch

SORT_WIDTH, SORT_ELEMS, FEW = 1024, 1 << 18, 64
# rows of that width, or that many scores in all: the stable sort; more: `scan`. ms, torch.topk -> sort / scan, n 512, gfx1151 | RTX 3090:
#   [2048, 774] 1.26 -> .30 / 1.29 | .52 -> .26 / .54      [2048, 1280] .48 -> .75 / .53 | .32 -> .36 / .38      [2048, 4096] 1.12 -> 2.56 / 1.65 | .49 -> .85 / .62

# more than FEW scores for each one kept (a drafter's candidates or a sampler's shortlist out of a vocabulary): `cut_set`, which reads again only the rows with
# equal scores at the cut; any row count, one row too (a full sort of a vocabulary for 1024 ids is the dearer pass)


def scan(x, n: int):
    """x [T, P] on the GPU -> int64 [T, n]: topk gives the n-th largest value only; one pass over each row writes the ids above it, ascending, then the lowest ids
    that equal it, ascending"""
    from kyojin_core.backends.triton_kpool_ids import cut_ties
    v, i = x.topk(n, dim=1, sorted=False)
    low = v.amin(1)
    return cut_ties(x, low, n - (v > low[:, None]).sum(1), i.contiguous())              # over topk's ids: a row of nan keeps ids inside the row


def cut_set(x, n: int):
    """x [T, P > n] on the GPU -> the n best ids of each row in no fixed order. topk keeps the n + 1 largest and the unique smallest of them is dropped (its slot takes
    the last kept id). A row is ambiguous when that smallest value appears twice (a tie across the cut, or fewer than n + 1 finite scores): cut_ties rewrites those rows
    alone, the ids above the value first"""
    from kyojin_core.backends.triton_kpool_ids import cut_ties
    v, i = x.topk(n + 1, dim=1, sorted=False)
    low, j = v.min(1, keepdim=True)
    out = i.scatter(1, j, i[:, n:])[:, :n].contiguous()
    above = (v > low).sum(1)
    return cut_ties(x, low[:, 0], torch.where(above < n, n - above, 0), out)


def top_ids(x, n: int):
    """x [.., P] -> int64 [.., n]: the n best of the last axis, equal scores to the lower id, in an order fixed by the scores and the shape. No host sync"""
    P = int(x.shape[-1])
    s = x.reshape(-1, P)
    if x.is_cuda and 0 < n < P and P > SORT_WIDTH and (P > FEW * n or s.numel() > SORT_ELEMS):
        try:
            i = cut_set(s, int(n)).sort(1).values if P > FEW * n else scan(s, int(n))
            return i.reshape(*x.shape[:-1], n)
        except ImportError:                                                            # no triton: the sort
            pass
    return torch.sort(x, dim=-1, descending=True, stable=True).indices[..., :n]


def top_sorted(x, n: int):
    """(values, ids) of the n best of the last axis, values descending, equal scores by id"""
    i = top_ids(x, n)
    v, j = torch.sort(x.gather(-1, i), dim=-1, descending=True, stable=True)
    return v, i.gather(-1, j)
