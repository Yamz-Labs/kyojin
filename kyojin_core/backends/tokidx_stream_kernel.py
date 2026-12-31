# SPDX-License-Identifier: MIT
"""Fused DSA indexer scores + candidate collection (see tokidx_stream): the [T, N] scores never reach memory, only the keys with score >= lo[row] are
appended (score, key id) to a per-row buffer through an atomic slot counter. mode 'fp32': FMA outer products (bit-equal to tokidx_triton.token_scores);
mode 'fp16': tensor-core dot on fp16 q / ik with fp32 accumulation (a different score function: selection differs from fp32 on near-ties => approx_eval)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.graph.tokidx_plan import score_cfg

# KERNEL FILE: every @triton.jit function below is a device kernel; every plain def is its launch wrapper (operand layout, output buffers, grid).
# Planning (capacity, tiles, chunking, retry) lives in graph/tokidx_plan.py, the selection algorithm in graph/tokidx_select.py.


@triton.jit
def _collect_kernel(Q, IK, W, POS, IPOS, LO, CS, CI, CNT, T, N, s_qt, s_qh, s_ik, s_wt, s_c, CAP,
                    H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, FP16: tl.constexpr, DOT32: tl.constexpr, DB: tl.constexpr, NSEG: tl.constexpr,
                    AQ=None, BQ=None, KN=None, EKN=None, LB=None, SLACK: tl.constexpr = False, KMAJOR: tl.constexpr = False):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mm, mn = rm < T, rn < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if FP16:
        rd = tl.arange(0, D)
        if NSEG == 1:                                  # one key tile loaded once for all H heads (same dot, same fp32 accumulation order)
            if KMAJOR:                                 # keys as [D, N] (transposed once per call): the key tile is contiguous along N
                k = tl.load(IK + rd[:, None] * s_ik + rn[None, :], mask=mn[None, :], other=0.0)
            else:
                k = tl.load(IK + rn[None, :] * s_ik + rd[:, None], mask=mn[None, :], other=0.0)
            for h in range(H):
                q = tl.load(Q + rm[:, None] * s_qt + h * s_qh + rd[None, :], mask=mm[:, None], other=0.0)
                s = tl.dot(q, k)
                w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
                acc += tl.maximum(s, 0.0) * w[:, None]
        else:
            for h in range(H):
                s = tl.zeros((BM, BN), dtype=tl.float32)
                for c in tl.static_range(NSEG):            # NSEG 3 = hi/lo split [qh,qh,ql] . [kh,kl,kh] ~ fp32 accuracy on the fp16 tensor path
                    k = tl.load(IK + rn[None, :] * s_ik + c * D + rd[:, None], mask=mn[None, :], other=0.0)
                    q = tl.load(Q + rm[:, None] * s_qt + h * s_qh + c * D + rd[None, :], mask=mm[:, None], other=0.0)
                    s = tl.dot(q, k, s)
                w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
                acc += tl.maximum(s, 0.0) * w[:, None]
    elif DOT32:                                # fp32 inputs through tl.dot (ieee): blocked k, not the sequential FMA chain (sum order differs by ulps)
        rd = tl.arange(0, DB)
        for h in range(H):
            s = tl.zeros((BM, BN), dtype=tl.float32)
            for d0 in range(0, D, DB):
                q = tl.load(Q + rm[:, None] * s_qt + h * s_qh + d0 + rd[None, :], mask=mm[:, None], other=0.0)
                k = tl.load(IK + rn[None, :] + (d0 + rd[:, None]) * s_ik, mask=mn[None, :], other=0.0)
                s = tl.dot(q, k, s, input_precision="ieee")
            w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
            acc += tl.maximum(s, 0.0) * w[:, None]
    else:
        for h in range(H):
            s = tl.zeros((BM, BN), dtype=tl.float32)
            for d0 in range(0, D):
                q = tl.load(Q + rm * s_qt + h * s_qh + d0, mask=mm, other=0.0)
                k = tl.load(IK + d0 * s_ik + rn, mask=mn, other=0.0)
                s += q[:, None] * k[None, :]
            w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
            acc += tl.maximum(s, 0.0) * w[:, None]
    pos = tl.load(POS + rm, mask=mm, other=-1)
    ipos = tl.load(IPOS + rn, mask=mn, other=0)
    lo = tl.load(LO + rm, mask=mm, other=float("inf"))
    if SLACK:                                 # fp16 operands: keep every key whose EXACT fp32 score could reach lo (per row / key bound of the rounding error, see graph/tokidx_select._row_bounds)
        aq = tl.load(AQ + rm, mask=mm, other=0.0)
        bq = tl.load(BQ + rm, mask=mm, other=0.0)
        kn = tl.load(KN + rn, mask=mn, other=0.0)
        ekn = tl.load(EKN + rn, mask=mn, other=0.0)
        bnd = (aq[:, None] * kn[None, :] + (aq + bq)[:, None] * ekn[None, :] + (bq * 3.0517578125e-05)[:, None] * kn[None, :]) * 1.0625
        lbv = acc - 2.02 * bnd
        acc = acc + bnd
    cond = (ipos[None, :] <= pos[:, None]) & (acc >= lo[:, None]) & mm[:, None] & mn[None, :]
    ci = cond.to(tl.int32)
    n_tile = tl.sum(ci, axis=1)
    base = tl.atomic_add(CNT + rm, n_tile, mask=mm & (n_tile > 0))
    slot = base[:, None] + tl.cumsum(ci, axis=1) - 1
    ok = cond & (slot < CAP)
    off = rm[:, None].to(tl.int64) * s_c + slot
    tl.store(CS + off, acc, mask=ok)
    if SLACK:
        tl.store(LB + off, lbv, mask=ok)
    tl.store(CI + off, rn[None, :] + tl.zeros((BM, BN), dtype=tl.int32), mask=ok)


@triton.jit
def _sample_scores_kernel(Q, IK, W, POS, IPOS, OUT, T, M, s_qt, s_qh, s_ik, s_wt, s_out,
                          H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """fp16 tensor-core scores [T, M] of the sampled keys (the _bound estimate): sum_h w * relu(q_h . k) in fp32 accumulation, -inf where
    ipos > pos. One launch; keys are read [M, D] with D contiguous (the K-major operand layout of tl.dot)."""
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rd = tl.arange(0, BK)
    mm, mn = rm < T, rn < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for h in range(H):
        s = tl.zeros((BM, BN), dtype=tl.float32)
        for d0 in range(0, D, BK):
            q = tl.load(Q + rm[:, None] * s_qt + h * s_qh + d0 + rd[None, :], mask=mm[:, None], other=0.0)
            k = tl.load(IK + rn[None, :] * s_ik + d0 + rd[:, None], mask=mn[None, :], other=0.0)
            s = tl.dot(q, k, s)
        w = tl.load(W + rm * s_wt + h, mask=mm, other=0.0)
        acc += tl.maximum(s, 0.0) * w[:, None]
    pos = tl.load(POS + rm, mask=mm, other=-1)
    ipos = tl.load(IPOS + rn, mask=mn, other=0)
    acc = tl.where(ipos[None, :] <= pos[:, None], acc, float("-inf"))
    tl.store(OUT + rm[:, None] * s_out + rn[None, :], acc, mask=mm[:, None] & mn[None, :])


_SAMPLE_CFG = (64, 128, 64, 4)     # BM, BN, BK, num_warps: swept on gfx1151 (tools/sweep_collect.py)


def sample_scores(q, iks, w, pos, ipos):
    """fp16 tensor-core scores [T, m] of the m sampled keys iks [m, D] (tokidx_stream._bound): the same expression as the fp32 score
    chain with fp16 operands and fp32 accumulation. It only sets the per-row candidate threshold; the selection stays exact through the
    (cnt <= cap) & (L >= lo) check and exact_guard, so any threshold estimate is safe. -> [T, m] fp32."""
    T, H, D = q.shape
    m = iks.shape[0]
    qh, kh = q.half().contiguous(), iks.half().contiguous()
    out = torch.empty(T, m, dtype=torch.float32, device=q.device)
    BM, BN, BK, nw = _SAMPLE_CFG
    BK = D if D % BK else BK
    grid = (triton.cdiv(T, BM), triton.cdiv(m, BN))
    _sample_scores_kernel[grid](qh, kh, w.contiguous(), pos.contiguous(), ipos.contiguous(), out, T, m,
                                qh.stride(0), qh.stride(1), kh.stride(0), w.stride(0), out.stride(0),
                                H=H, D=D, BM=BM, BN=BN, BK=BK, num_warps=nw)
    return out


def collect(q, ik, w, pos, ipos, lo, cap, mode: str = "fp32", slack=None, qh=None, kh=None, kmajor=None):
    """-> cs [T, cap] fp32, ci [T, cap] int32, cnt [T] int32 (cnt may exceed cap: the caller treats the row as overflowed).
    qh / kh: optional precomputed fp16 copies of q / ik (the fp16 filter's bounds already cast them: no second pass over the keys).
    kmajor: fp16 keys transposed once to [D, N] (the key tile loads contiguous along N, as the DOT32 branch reads them)."""
    T, H, D = q.shape
    N = ik.shape[0]
    w, pos, ipos, lo = w.contiguous(), pos.contiguous(), ipos.contiguous(), lo.contiguous()
    km = False
    if mode == "fp16":
        kk = ik.half() if kh is None else kh
        km = bool(kmajor)
        qk, ikk = (q.half() if qh is None else qh).contiguous(), (kk.T.contiguous() if km else kk.contiguous())
    elif mode == "split":
        QH, KH = q.half(), ik.half()
        ql, kl = (q - QH.float()).half(), (ik - KH.float()).half()
        qk, ikk = torch.cat([QH, QH, ql], -1).contiguous(), torch.cat([KH, kl, KH], -1).contiguous()
    else:
        qk, ikk = q.contiguous(), ik.T.contiguous()
    cs = torch.full((T, cap), float("-inf"), dtype=torch.float32, device=q.device) if slack is not None else torch.empty(T, cap, dtype=torch.float32, device=q.device)
    ci = torch.zeros(T, cap, dtype=torch.int32, device=q.device)
    cnt = torch.zeros(T, dtype=torch.int32, device=q.device)
    BM, BN, nw = score_cfg(mode, torch.version.hip is not None)
    _collect_kernel[(triton.cdiv(T, BM), triton.cdiv(N, BN))](
        qk, ikk, w, pos, ipos, lo, cs, ci, cnt, T, N, qk.stride(0), qk.stride(1), ikk.stride(0), w.stride(0), cs.stride(0), cap, H=H, D=D, BM=BM, BN=BN, FP16=(mode in ("fp16", "split")), KMAJOR=km, NSEG=(3 if mode == "split" else 1), DOT32=(mode == "fp32"), DB=16,
        **({"AQ": slack[0], "BQ": slack[1], "KN": slack[2], "EKN": slack[3], "LB": slack[4], "SLACK": True} if slack is not None else {}), num_warps=nw)
    return cs, ci, cnt
