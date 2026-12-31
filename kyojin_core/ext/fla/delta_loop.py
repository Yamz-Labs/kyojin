"""Gated delta rule of a prompt with a scalar decay: the state loop and the output in one launch (CUDA + ROCm).

Per 64-row chunk, with S the state [K, V] at its start, d the decay cumulated in the chunk and A = (I + beta tril(k k^T d))^-1 (intra.gdn_kkt_solve_kernel):
    e = A beta (v - d (k S))        o = scale (d (q S) + tril(q k^T d_i / d_j) e)        S = S d_last + k^T (e d_last / d)
S stays in registers: neither the state of each chunk nor the products w = A beta d k and u = A beta v go through memory. q k^T has no value head, so it is
computed once per key head (qk_kernel).

HH > 1 steps a row (gated DeltaProduct): a chunk is still BT steps, the first BT // HH * HH of them are the steps of BT // HH whole rows, the others are empty
(k = beta = g = 0). Only the last step of a row has an output: q, o and the rows of q k^T count rows, everything else counts steps.

SEG: several sequences laid end to end, each from a chunk of its own (empty steps between them). One more grid axis: sequence s runs the chunks
span[s, 0] .. span[s, 1] from its state h0[s]; after chunk c the state goes to ht[ends[c]] (ends[c] < 0: nowhere)."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .blocks import exp2
from .intra import gdn_inverse

BT = 64


@triton.jit
def qk_kernel(q, k, y, T, TS, H, K: tl.constexpr, PK: tl.constexpr, BT: tl.constexpr, HH: tl.constexpr, BQ: tl.constexpr):
    """y [rows, H, BT]: the products of row i with the keys of its own chunk (steps past TS are zero)"""
    r = tl.arange(0, BQ)
    t = tl.program_id(0) * (BT // HH) + r
    s = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, PK)
    m_t = (t < T) & (r < BT // HH)
    at = (t.to(tl.int64) * H + tl.program_id(1))[:, None]
    b_q = tl.load(q + at * K + d[None, :], mask=m_t[:, None] & (d[None, :] < K), other=0.0)
    b_k = tl.load(k + (s.to(tl.int64) * H + tl.program_id(1))[:, None] * K + d[None, :], mask=(s[:, None] < TS) & (d[None, :] < K), other=0.0)
    tl.store(y + at * BT + tl.arange(0, BT)[None, :], tl.dot(b_q, tl.trans(b_k)).to(y.dtype.element_ty), mask=m_t[:, None])


@triton.jit
def delta_fused_kernel(q, k, v, g, beta, A, qk, o, h0, ht, span, ends, scale, T, TS, sv, H, HV, REP,
                       K: tl.constexpr, PK: tl.constexpr, V: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, INIT: tl.constexpr, SAVE: tl.constexpr,
                       HH: tl.constexpr, BQ: tl.constexpr, SEG: tl.constexpr):
    """one program = BV value columns of one value head, all chunks (of one sequence) in order"""
    hv = tl.program_id(1)
    h = hv // REP
    cv = tl.program_id(0) * BV + tl.arange(0, BV)
    d = tl.arange(0, PK)
    i = tl.arange(0, BT)
    r = tl.arange(0, BQ)
    s_at = hv.to(tl.int64) * K * V + d[:, None] * V + cv[None, :]
    m_s = (d[:, None] < K) & (cv[None, :] < V)
    S = tl.zeros([PK, BV], tl.float32)
    if SEG:
        seq = tl.program_id(2)
        lo = tl.load(span + 2 * seq) * BT
        hi = tl.load(span + 2 * seq + 1) * BT
        S += tl.load(h0 + seq.to(tl.int64) * HV * K * V + s_at, mask=m_s, other=0.0)
    else:
        lo = 0
        hi = TS
        if INIT:
            S += tl.load(h0 + s_at, mask=m_s, other=0.0)
    for c in range(lo, hi, BT):
        t = c + i                                                     # steps
        t64 = t.to(tl.int64)[:, None]
        m = t < TS
        n = c // BT * (BT // HH) + r                                  # rows
        n64 = n.to(tl.int64)[:, None]
        m_n = (n < T) & (r < BT // HH)
        vn = c // BT * (BT // HH) + i // HH                           # the row of a step
        m_k = m[:, None] & (d[None, :] < K)
        m_v = ((vn < T) & (i < BT // HH * HH))[:, None] & (cv[None, :] < V)
        b_g = tl.load(g + t.to(tl.int64) * HV + hv, mask=m, other=0.0)
        b_b = tl.load(beta + t.to(tl.int64) * HV + hv, mask=m, other=0.0).to(tl.float32)
        g_last = tl.load(g + (tl.minimum(c + BT, TS) - 1).to(tl.int64) * HV + hv)
        dec = exp2(b_g)[:, None]
        if HH == 1:
            g_n = b_g
        else:
            g_n = tl.load(g + (c + r * HH + HH - 1).to(tl.int64) * HV + hv, mask=m_n, other=0.0)
        S16 = S.to(k.dtype.element_ty)
        # q is done before k is read: both in shared memory at once leave room for two programs per SM instead of three
        b_q = tl.load(q + (n64 * H + h) * K + d[None, :], mask=m_n[:, None] & (d[None, :] < K), other=0.0)
        b_o = tl.dot(b_q, S16) * exp2(g_n)[:, None]
        b_k = tl.load(k + (t64 * H + h) * K + d[None, :], mask=m_k, other=0.0)
        kS = tl.dot(b_k, S16)
        b_v = tl.load(v + vn.to(tl.int64)[:, None] * sv + (hv * HH + i % HH)[:, None] * V + cv[None, :], mask=m_v, other=0.0).to(tl.float32)
        b_A = tl.load(A + (t64 * HV + hv) * BT + i[None, :], mask=m[:, None] & (i[:, None] >= i[None, :]), other=0.0)
        e = tl.dot(b_A, ((b_v - dec * kS) * b_b[:, None]).to(b_A.dtype))
        up = e * tl.where(m, exp2(g_last - b_g), 0.0)[:, None]
        S = S * exp2(g_last) + tl.dot(tl.trans(b_k), up.to(k.dtype.element_ty))
        b_a = tl.load(qk + (n64 * H + h) * BT + i[None, :], mask=m_n[:, None], other=0.0).to(tl.float32)
        b_a = tl.where((r[:, None] * HH + HH - 1 >= i[None, :]) & m_n[:, None], b_a * exp2(g_n[:, None] - b_g[None, :]), 0.0)
        b_o += tl.dot(b_a.to(k.dtype.element_ty), e.to(k.dtype.element_ty))
        tl.store(o + (n64 * HV + hv) * V + cv[None, :], (b_o * scale).to(o.dtype.element_ty), mask=m_n[:, None] & (cv[None, :] < V))
        if SEG:
            end = tl.load(ends + c // BT)
            if end >= 0:
                tl.store(ht + end.to(tl.int64) * HV * K * V + s_at, S, mask=m_s)
    if SAVE:
        tl.store(ht + s_at, S, mask=m_s)


TILE = (32, 4, 1)                                                     # (value columns, warps, stages): three programs share the memory of one SM


def fused_pays(T, HV, K, V, cores, hip=False):
    """the chunks of a program run one after the other, so the launch needs programs enough to fill the card; the three-kernel chain spreads the chunks.
    RTX 3090 (82 cores), 8192 rows, programs x K: 192 x 128 2.93 -> 2.13 ms, 128 x 128 2.18 -> 1.54, 64 x 64 1.29 -> 1.21, 36 x 96 0.71 -> 0.79,
    64 x 256 1.29 -> 1.79; up to 512 rows it is even or faster at every shape (one launch less, 0.23 -> 0.18).
    gfx1151 (20 cores), where the states of the chain cost more than the card's caches: 192 x 128 59.7 -> 22.5 ms, 64 x 64 30.4 -> 13.6, 64 x 256
    18.3 -> 12.4 (512 rows 0.49 -> 0.52), 36 x 96 2.36 -> 2.60; 128 rows faster at every shape."""
    programs = HV * triton.cdiv(V, TILE[0])
    if hip:
        return T <= 128 or (programs > 2 * cores and (K <= 128 or T > 512))
    return T <= 512 or (K <= 128 and 4 * programs >= 3 * cores)


def delta_fused(q, k, v, g, beta, scale, initial_state, output_final_state, o_dtype=None, tile=TILE, hh=1, seqs=None):
    """one sequence: q, k [1, T, H, K] l2-normalised, v [1, T, HV, V] (any row stride), g the chunk cumsum in log2, beta [1, T, HV]
    -> (o [1, T, HV, V], final state [1, HV, K, V] fp32 or None).
    hh > 1: v [1, T, HV, hh, V]; k, g, beta on the step axis of the module doc, [1, ceil(T / (BT // hh)) * BT, ...], the empty steps zeroed.
    seqs = (span [N, 2], ends [chunks], states saved): N sequences laid end to end (module doc), initial_state [N, HV, K, V] -> final state [saved, HV, K, V]"""
    (_, T, H, K), TS, HV, V = q.shape, k.shape[1], v.shape[2], v.shape[-1]
    PK, (bv, warps, stages) = triton.next_power_of_2(K), tile
    geo = dict(K=K, PK=PK, BT=BT, HH=hh, BQ=triton.next_power_of_2(BT // hh))
    A = gdn_inverse(k, g, beta, torch.empty(1, TS, HV, BT, dtype=k.dtype, device=k.device))
    qk = torch.empty(T, H, BT, dtype=k.dtype, device=k.device)
    qk_kernel[(triton.cdiv(TS, BT), H)](q, k, qk, T, TS, H, num_warps=4, **geo)
    o = torch.empty(1, T, HV, V, dtype=o_dtype or v.dtype, device=v.device)
    span, ends, saved = seqs or (None, None, 1)
    ht = torch.empty(saved, HV, K, V, dtype=torch.float32, device=v.device) if output_final_state else None
    delta_fused_kernel[(triton.cdiv(V, bv), HV, 1 if seqs is None else span.shape[0])](
        q, k, v, g, beta, A, qk, o, initial_state, ht, span, ends, float(scale), T, TS, v.stride(1), H, HV, HV // H, V=V, BV=bv,
        INIT=initial_state is not None, SAVE=output_final_state and seqs is None, SEG=seqs is not None, num_warps=warps, num_stages=stages, **geo)
    return o, ht
