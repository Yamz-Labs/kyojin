# SPDX-License-Identifier: MIT
"""DSA token indexer scores, ONE implementation: score[t, n] = sum_h w[t, h] * relu(q[t, h, :] . ik[n, :]), -inf where ipos[n] > pos[t].

`tokidx_scores_torch` is the plain-torch chain (any device, bit-identical wherever it is called: one expression); `scores` is the
fused Triton kernel pick (tokidx_triton.token_scores) where q / ik qualify, else the torch chain (the kernel accumulates in another
summation order, so callers that must keep exact bits - the static-buffer decode path - call `tokidx_scores_torch` directly).
Inputs: q [T, H, d] fp32, ik [N, d] fp32, w [T, H] fp32, pos [T] (non-decreasing), ipos [N] -> [T, N] fp32.
"""
from __future__ import annotations

import torch


def tokidx_scores_torch(q, ik, w, pos, ipos):
    """reference scores [T, n] on any device (-inf where invisible): the ONE fp32 score chain of the DSA indexer"""
    sc = (torch.relu(torch.einsum("thd,nd->thn", q, ik)) * w[:, :, None]).sum(1)
    return sc.masked_fill(~(ipos[None, :] <= pos[:, None]), float("-inf"))


def token_scores_ok(q, ik) -> bool:
    """shape / dtype predicate of the fused score kernel (tokidx_triton.token_scores), without importing triton"""
    d = q.shape[-1]
    return q.is_cuda and q.dtype == torch.float32 and ik.dtype == torch.float32 and d % 16 == 0 and d in (16, 32, 48, 64, 96, 128, 256)


def scores(q, ik, w, pos, ipos):
    """scores [T, n] on the device: the fused Triton score kernel where it applies, else the torch chain"""
    if token_scores_ok(q, ik):
        from kyojin_core.backends import tokidx_triton as TT
        return TT.token_scores(q, ik, w, pos, ipos)
    return tokidx_scores_torch(q, ik, w, pos, ipos)
