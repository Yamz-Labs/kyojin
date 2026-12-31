# SPDX-License-Identifier: MIT
"""The attention row library (Triton, CUDA + ROCm): every row kernel of this package (triton_attn_rows, triton_seg_prefill, triton_swa_prefill,
triton_qsa_prefill, triton_dsa_gather, kpool_triton) is built from these roles -- score (`qk`), online softmax (`softmax_step` / `softmax_tile` /
`fold` / `sink_join`), P.V (`pv`), split-K merge (`merge_splits`), KV row write (`kv_write`), rope (`rope_cs` / `rot`) and softmax pooling
(`softpool`). The jit helpers are inlined by Triton: no cost over writing the lines in the kernel."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def load_q(ptr, qm):
    """q tile load: masked (zero-filled) with a row mask, plain without one (recent Triton refuses `other=` with `mask=None`)"""
    if qm is None:
        qd = tl.load(ptr)
    else:
        qd = tl.load(ptr, mask=qm, other=0.0)
    return qd


@triton.jit
def _qk_cols(qb, K, kk, km, sk, sc, qm, KS, sks, c0: tl.constexpr, N: tl.constexpr, TRANS: tl.constexpr, Q8: tl.constexpr):
    """sc += q . K^T over the columns c0 .. c0 + N (arguments of qk)"""
    qd = load_q(qb + c0 + tl.arange(0, N)[None, :], qm)
    if not Q8:
        qd = qd.to(K.dtype.element_ty)
    if TRANS:
        kd = tl.load(K + kk[:, None] * sk + c0 + tl.arange(0, N)[None, :], mask=km[:, None], other=0.0)
        if Q8:
            kd = (kd.to(tl.float32) * tl.load(KS + kk * sks + c0 // 64, mask=km, other=0.0).to(tl.float32)[:, None]).to(qd.dtype)
        sc = tl.dot(qd, tl.trans(kd), sc)
    else:
        kd = tl.load(K + kk[None, :] * sk + c0 + tl.arange(0, N)[:, None], mask=km[None, :], other=0.0)
        if Q8:
            kd = (kd.to(tl.float32) * tl.load(KS + kk * sks + c0 // 64, mask=km, other=0.0).to(tl.float32)[None, :]).to(qd.dtype)
        sc = tl.dot(qd, kd, sc)
    return sc


@triton.jit
def qk(qb, K, kk, km, sk, sc, qm, KS, sks, DA: tl.constexpr, DR: tl.constexpr, BD: tl.constexpr, TRANS: tl.constexpr, Q8: tl.constexpr):
    """sc [M, BN] += q . K^T for the keys kk (mask km): DA columns in BD slices, then DR rope columns. qb = the M query row pointers (row mask qm
    or None), K + kk * sk = the key rows. TRANS loads the key tile [BN, BD] and transposes it, else [BD, BN] directly. Q8: int8 keys with one
    fp16 scale per 64 columns at KS + kk * sks, dequantised to q's dtype."""
    for d0 in tl.static_range(0, DA, BD):
        sc = _qk_cols(qb, K, kk, km, sk, sc, qm, KS, sks, d0, BD, TRANS, Q8)
    if DR > 0:
        sc = _qk_cols(qb, K, kk, km, sk, sc, qm, KS, sks, DA, DR, TRANS, Q8)
    return sc


@triton.jit
def sum_pairs(p):
    """the row sums of p [M, 32], added two by two in the order of Triton's own sum in a tensor-core tile with fewer rows than features. A tile with as many rows
    as features lays its scores out the other way round and its own sum adds in another order: other last bits"""
    x = tl.reshape(p, [p.shape[0], 2, 2, 2, 2, 2])
    return tl.sum(tl.sum(tl.sum(tl.sum(tl.sum(x, 5), 3), 3), 1), 1)


@triton.jit
def softmax_step(m, l, sc, BASE2: tl.constexpr, PAIRS: tl.constexpr = False):
    """online softmax over the masked (-inf) score tile sc [M, BN]: -> (m, l, a, p) with p relative to the new max; the caller rescales acc by a. PAIRS: sum_pairs"""
    mn = tl.maximum(m, tl.max(sc, 1))
    ms = tl.where(mn == float("-inf"), 0.0, mn)
    if BASE2:
        a = tl.exp2(m - ms)
        p = tl.exp2(sc - ms[:, None])
    else:
        a = tl.exp(m - ms)
        p = tl.exp(sc - ms[:, None])
    if PAIRS:
        s = sum_pairs(p)
    else:
        s = tl.sum(p, 1)
    return mn, l * a + s, a, p


@triton.jit
def softmax_tile(sc):
    """one-tile softmax of the masked scores: (row max, exp(sc - max))"""
    m = tl.max(sc, 1)
    ms = tl.where(m == float("-inf"), 0.0, m)
    return m, tl.exp(sc - ms[:, None])


@triton.jit
def pv(acc, p, v, SPLIT: tl.constexpr):
    """acc + p . v in v's dtype; SPLIT (bf16) carries the rounding residue of p in a second dot (error 2^-8 -> 2^-16)"""
    ph = p.to(v.dtype)
    acc = acc + tl.dot(ph, v)
    if SPLIT:
        acc = tl.dot((p - ph.to(tl.float32)).to(v.dtype), v, acc)
    return acc


@triton.jit
def fold(m, l, acc, sc, v, BASE2: tl.constexpr, SPLIT: tl.constexpr):
    """one streaming attention step: the score tile sc and its value tile v folded into (m, l, acc)"""
    m, l, a, p = softmax_step(m, l, sc, BASE2)
    return m, l, pv(acc * a[:, None], p, v, SPLIT)


@triton.jit
def tile_part(qb, K, kk, km, sk, KS, sks, scale, PM, PL, PA, o, BH: tl.constexpr, CH: tl.constexpr, DA: tl.constexpr, DR: tl.constexpr,
              BD: tl.constexpr, BV: tl.constexpr, TRANS: tl.constexpr, Q8: tl.constexpr, SPLIT: tl.constexpr):
    """a whole split that is one tile of CH keys: score, one-tile softmax, P.V in BV column slices -> the partial rows o (arguments of qk)"""
    sc = qk(qb, K, kk, km, sk, tl.zeros((BH, CH), tl.float32), None, KS, sks, DA, DR, BD, TRANS, Q8)
    m, p = softmax_tile(tl.where(km[None, :], sc * scale, float("-inf")))
    tl.store(PM + o, m)
    tl.store(PL + o, tl.sum(p, 1))
    kb = K + kk[:, None] * sk
    for v0 in tl.static_range(0, DA, BV):
        v = tl.load(kb + v0 + tl.arange(0, BV)[None, :], mask=km[:, None], other=0.0)
        if Q8:
            v = (v.to(tl.float32) * tl.load(KS + kk * sks + v0 // 64, mask=km, other=0.0).to(tl.float32)[:, None]).to(qb.dtype.element_ty)
        tl.store(PA + o[:, None] * DA + v0 + tl.arange(0, BV)[None, :], pv(tl.zeros([BH, BV], tl.float32), p, v, SPLIT))


@triton.jit
def sink_join(m, l, snk):
    """the sink logit joins the softmax (no value): -> (max, denominator, factor of the accumulator); no visible key and a -inf sink -> zeros"""
    mx = tl.maximum(m, snk)
    ms = tl.where(mx == float("-inf"), 0.0, mx)
    f = tl.exp(m - ms)
    e = tl.exp(snk - ms)
    return mx, l * f + e, f


@triton.jit
def rope_cs(rh, pos, log_base, DIM: tl.constexpr):
    """(cos, sin) of the rope angles of the pairs rh at position pos (fp32)"""
    ang = pos * tl.exp((-2.0 * rh.to(tl.float32) / float(DIM)) * log_base)
    return tl.cos(ang), tl.sin(ang)


@triton.jit
def rot(x0, x1, c, s):
    return x0 * c - x1 * s, x0 * s + x1 * c


@triton.jit
def softpool(logits, vals):
    """softmax of logits [R, D] over its rows (masked rows are -inf), applied to vals [R, D] -> [D]"""
    ex = tl.exp(logits - tl.max(logits, axis=0)[None, :])
    w = ex / tl.sum(ex, axis=0)[None, :]
    return tl.sum(w * vals, axis=0)


@triton.jit
def _merge_kernel(PM, PL, PA, SINK, OUT, SP, H, HAS_SINK: tl.constexpr, DA: tl.constexpr, BS: tl.constexpr, BDM: tl.constexpr, END: tl.constexpr):
    """grid (T, H, DA / BDM): the SP split-K partials (m, l, acc[DA]) of one (row, head), BS per tile, BDM output columns per program.
    END = BS when all SP partials fit one tile (constant loop bound), else 0 (runtime bound SP)"""
    t = tl.program_id(0)
    h = tl.program_id(1)
    dd = tl.program_id(2) * BDM + tl.arange(0, BDM)
    base = (t * H + h) * SP
    M = tl.full([1], float("-inf"), tl.float32)
    for s0 in range(0, END if END else SP, BS):
        idx = s0 + tl.arange(0, BS)
        M = tl.maximum(M, tl.max(tl.load(PM + base + idx, mask=idx < SP, other=float("-inf")), 0))
    if HAS_SINK:
        snk = tl.load(SINK + h).to(tl.float32)
        M = tl.maximum(M, snk)
    L = tl.zeros([1], tl.float32)
    acc = tl.zeros([BDM], tl.float32)
    for s0 in range(0, END if END else SP, BS):
        idx = s0 + tl.arange(0, BS)
        pm = tl.load(PM + base + idx, mask=idx < SP, other=float("-inf"))
        mk = pm > float("-inf")                 # idle splits (m = -inf) may leave l / acc unwritten: never read them
        w = tl.where(mk, tl.exp(pm - M), 0.0)
        L += tl.sum(w * tl.load(PL + base + idx, mask=mk, other=0.0), 0)
        a = tl.load(PA + (base + idx)[:, None] * DA + dd[None, :], mask=mk[:, None], other=0.0)
        acc += tl.sum(w[:, None] * a, 0)
    if HAS_SINK:
        L += tl.exp(snk - M)
    tl.store(OUT + (t * H + h) * DA + dd, (acc / L).to(OUT.dtype.element_ty))


def alloc_splits(T, H, SP, D, dev):
    """(pm, pl, pa) fp32 split-K partial buffers of merge_splits"""
    return (torch.empty((T, H, SP), dtype=torch.float32, device=dev), torch.empty((T, H, SP), dtype=torch.float32, device=dev),
            torch.empty((T, H, SP, D), dtype=torch.float32, device=dev))


def merge_splits(pm, pl, pa, sinks, out_dtype, out=None, bs=None, bdm=None):
    """merge the split-K partials [T, H, SP(, D)] into [T, H, D] (optional per-head sink logits; `out` written in place when given). bs partials
    per tile, bdm columns per program. Default: 64 columns and every partial in one tile; a wide row (a power of 2 from 512 columns) takes 512 columns
    a program, 16 partials at a time: 64-column programs read it scattered, 2 to 6 times slower on gfx1151 as soon as rows or splits pile up (equal on sm_86)"""
    T, H, SP = pm.shape
    D = pa.shape[-1]
    if out is None:
        out = torch.empty((T, H, D), dtype=out_dtype, device=pm.device)
    if bs is None and bdm is None and D >= 512 and not D & (D - 1):
        bs, bdm = 16, 512
    bdm = min(bdm or 64, D)
    bs = bs or max(16, triton.next_power_of_2(SP))
    _merge_kernel[(T, H, D // bdm)](pm, pl, pa, sinks.float().contiguous() if sinks is not None else pm, out, SP, H,
                                    HAS_SINK=sinks is not None, DA=D, BS=bs, BDM=bdm,
                                    END=bs if SP <= bs else 0, num_warps=4)
    return out


@triton.jit
def _kv_write_kernel(KN, VN, POS, K, V, s_nt, s_nh, s_kh, s_kp, s_vh, s_vp, D: tl.constexpr):
    h = tl.program_id(0).to(tl.int64)       # h * s_kh: n_kv * cap * D passes 2^31 at long context
    t = tl.program_id(1)
    p = tl.load(POS + t).to(tl.int64)
    d = tl.arange(0, D)
    k = tl.load(KN + t * s_nt + h * s_nh + d)
    v = tl.load(VN + t * s_nt + h * s_nh + d)
    tl.store(K + h * s_kh + p * s_kp + d, k.to(K.dtype.element_ty))
    tl.store(V + h * s_vh + p * s_vp + d, v.to(V.dtype.element_ty))


def kv_write(k_new, v_new, pos, K, V) -> None:
    """K / V [n_kv, cap, D][:, pos[t]] = k_new / v_new [T, n_kv, D] (any shape of that size) for device positions pos [T]; one launch"""
    n_kv, _, d = K.shape
    assert (d & (d - 1)) == 0
    kc = k_new.reshape(-1, n_kv, d).contiguous()
    vc = v_new.reshape(-1, n_kv, d).contiguous()
    _kv_write_kernel[(n_kv, kc.shape[0])](kc, vc, pos.reshape(-1), K, V, kc.stride(0), kc.stride(1),
                                          K.stride(0), K.stride(1), V.stride(0), V.stride(1), D=d, num_warps=4)
