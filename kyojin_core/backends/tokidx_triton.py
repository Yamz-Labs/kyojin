# SPDX-License-Identifier: MIT
"""Fused Triton DSA token-indexer score kernel + sparse top-K GQA (CUDA & ROCm).

`token_scores`: sc[t, n] = sum_h w[t, h] * relu(q[t, h, :] . ik[n, :]), -inf where ipos[n] > pos[t]. One launch per (row block, key
block); the [T, H, N] fp32 intermediates of the einsum / relu / mul / sum chain are never written (6 GB per 32K-key block at T=2048, H=4).
fp32 inputs, fp32 FMA outer-product accumulation over d (no tensor-core / TF32 rounding). Same maths as the torch chain with another summation order: scores agree to ~1e-6
relative, exact zeros (relu-0 ties) and -inf stay exact, so the earliest-key tie rule of the caller is unchanged.
"""
from __future__ import annotations


import torch
import triton
import triton.language as tl


@triton.jit
def _token_scores_kernel(Q, IK, W, POS, IPOS, OUT, T, N, s_qt, s_qh, s_ik, s_wt, s_out,
                         H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    mm, mn = rm < T, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in tl.static_range(H):
        s = tl.zeros((BM, BN), dtype=tl.float32)
        for d0 in range(0, D):
            q = tl.load(Q + rm * s_qt + h * s_qh + d0, mask=mm, other=0.0)
            k = tl.load(IK + d0 * s_ik + rn, mask=mn, other=0.0)
            s += q[:, None] * k[None, :]
        w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
        acc += tl.maximum(s, 0.0) * w[:, None]
    pos = tl.load(POS + rm, mask=mm, other=-1)
    ipos = tl.load(IPOS + rn, mask=mn, other=0)
    acc = tl.where(ipos[None, :] <= pos[:, None], acc, float("-inf"))
    tl.store(OUT + rm[:, None] * s_out + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


_CFG = (16, 256, 32, 4)     # BM, BN, BK (unused by the FMA outer-product loop), num_warps: best of the RTX sweep (4.7 TFLOPS fp32)


def token_scores_ok(q, ik) -> bool:
    from kyojin_core.backends.tokidx_scores import token_scores_ok as _ok   # ONE predicate (no triton import there)
    return _ok(q, ik)


def token_scores(q, ik, w, pos, ipos, c0=0, c1=None):
    """q [T, H, D] fp32, ik [N, D] fp32, w [T, H] fp32, pos [T], ipos [N] -> [T, c1 - c0] fp32 scores of keys c0:c1 (-inf where invisible)."""
    T, H, D = q.shape
    c1 = ik.shape[0] if c1 is None else c1
    n = c1 - c0
    q, w = q.contiguous(), w.contiguous()
    ikb = ik[c0:c1].T.contiguous()                                  # [D, n]: the key tile loads coalesced along n
    out = torch.empty(T, n, dtype=torch.float32, device=q.device)
    BM, BN, BK, nw = _CFG
    grid = (triton.cdiv(T, BM), triton.cdiv(n, BN))
    _token_scores_kernel[grid](q, ikb, w, pos.contiguous(), ipos[c0:c1].contiguous(), out, T, n,
                               q.stride(0), q.stride(1), ikb.stride(0), w.stride(0), out.stride(0),
                               H=H, D=D, BM=BM, BN=BN, BK=min(BK, D), num_warps=nw)
    return out
