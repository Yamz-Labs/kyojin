# SPDX-License-Identifier: MIT
"""Fused block-mean top-k indexer scorer: score[t, p] = sum_h relu(q[t, h] . bk[p]) / sqrt(d) for p < cc[t], -inf elsewhere, in one pass over fp16 matrix-unit
dots (fp32 accumulation) -- the einsum form materialises a [T, H, P] fp32 tensor (T=2048, P=32768: 1 GB of traffic per layer)."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps


@triton.jit
def _qsa_score_kernel(Q, BK, CC, OUT, T, P, s_qt, s_qh, s_bp, s_ot, inv,
                      H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rd = tl.arange(0, D)
    mm = rm < T
    mn = rn < P
    bk = tl.load(BK + rn[None, :] * s_bp + rd[:, None], mask=mn[None, :], other=0.0).to(tl.float16)       # [D, BN]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in range(H):
        q = tl.load(Q + rm[:, None] * s_qt + h * s_qh + rd[None, :], mask=mm[:, None], other=0.0).to(tl.float16)
        acc += tl.maximum(tl.dot(q, bk), 0.0)
    cc = tl.load(CC + rm, mask=mm, other=0)
    acc = tl.where(rn[None, :] < cc[:, None], acc * inv, float("-inf"))
    tl.store(OUT + rm[:, None] * s_ot + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


def enabled(q, bk) -> bool:
    return (q.is_cuda and bk.is_cuda and q.dim() == 3 and bk.dim() == 2
            and q.shape[-1] == bk.shape[-1] and caps.tile_width(q.shape[-1]) and q.shape[0] > 16)


def scores(q: torch.Tensor, bk: torch.Tensor, comp_cnt: torch.Tensor, inv: float) -> torch.Tensor:
    """q [T, H, D] (any float dtype), bk [P, D], comp_cnt [T] (blocks visible per row) -> [T, P] fp32"""
    T, H, D = q.shape
    P = bk.shape[0]
    q = q.to(torch.float16)                                     # the kernel's dots are fp16 anyway: casting here (bitwise the same values) halves / quarters the loads
    bk = bk.to(torch.float16)
    q = q if q.stride(-1) == 1 else q.contiguous()
    bk = bk if bk.stride(-1) == 1 else bk.contiguous()
    out = torch.empty((T, P), dtype=torch.float32, device=q.device)
    cc = comp_cnt.to(torch.int32).contiguous()
    if torch.version.hip:                                       # measured on gfx1151 (H 4/8/16, P 2K-16K): 2.3-5.4x the 64x64 fp32-in launch, bitwise equal
        BM, BN, kw = 32, 128, dict(num_warps=4, num_stages=1)
    else:
        BM, BN, kw = 64, 64, dict(num_warps=4)
    grid = (triton.cdiv(T, BM), triton.cdiv(P, BN))
    _qsa_score_kernel[grid](q, bk, cc, out, T, P, q.stride(0), q.stride(1), bk.stride(0), out.stride(0), float(inv), H=H, D=D, BM=BM, BN=BN, **kw)
    return out
