"""Triton kernels (CUDA + ROCm) for the row attention ops: `attn_rows`, one split-K "shared KV" attention op (one KV head, k = v prefix, optional
extra rope columns, optional sink), the causal flash kernels of absorbed MLA and one fused window-pool compressor. Built from the row library
triton_row_ops. Used by backends/attn_kernels.py; no model name in here. See docs/ATTN_ROWS.md.

attn_rows: out[t, h, :DA] = softmax_n(scale * (q[t,h,:DA] . K[n,:DA] + q[t,h,DA:] . K[n,DA:])  ++ sink[h]) @ K[n, :DA],  n in [lo[t], hi[t]) of one
or more key sets (e.g. sliding window rows + pooled rows). Split-K partials (m, l, acc) of all sets are merged in a second kernel, so a 1-token
decode over 1M rows still fills the GPU.
pool_compress: softmax over the ratio axis of (gate + ape), weighted sum of kv rows, rmsnorm * w, interleaved rope on the last rope_dim columns."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps
from kyojin_core.backends import triton_seg_prefill as _seg_pf
from kyojin_core.backends.triton_row_ops import (alloc_splits, fold, merge_splits, pv, qk, rot, sink_join, softmax_step, softpool)
from kyojin_core.graph.mla_forward import LOG2E
from kyojin_core.kv import dense_plan as DP
from kyojin_core.kv.packed_plan import cdiv


@triton.jit
def _seg_kernel(Q, K, LO, HI, PM, PL, PA, sq_t, sq_h, sk, scale, SP, SOFF, CHUNK, H,
                BH: tl.constexpr, DA: tl.constexpr, DR: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, SPLIT: tl.constexpr = False):
    t = tl.program_id(0)
    hb = tl.program_id(1)
    s = tl.program_id(2)
    lo, hi = tl.load(LO + t), tl.load(HI + t)
    start = lo + s * CHUNK
    end = tl.minimum(hi, start + CHUNK)
    hh = hb * BH + tl.arange(0, BH)
    qb = Q + t * sq_t + hh[:, None] * sq_h
    m = tl.full([BH], float("-inf"), tl.float32)
    l = tl.zeros([BH], tl.float32)
    acc = tl.zeros([BH, DA], tl.float32)
    for j in range(start, end, BN):
        kk = j + tl.arange(0, BN)
        km = kk < end
        sc = qk(qb, K, kk, km, sk, tl.zeros([BH, BN], tl.float32), None, K, 0, DA, DR, BD, False, False)
        v = tl.load(K + kk[:, None] * sk + tl.arange(0, DA)[None, :], mask=km[:, None], other=0.0)
        m, l, acc = fold(m, l, acc, tl.where(km[None, :], sc * scale, float("-inf")), v, False, SPLIT)
    o = (t * H + hh) * SP + SOFF + s
    tl.store(PM + o, m)
    tl.store(PL + o, l)
    tl.store(PA + o[:, None] * DA + tl.arange(0, DA)[None, :], acc)


def seg_plan(T, H, mx, BN, BH, nsplit=None):
    """(S, chunk) split of one key set of at most mx keys per row; nsplit: long-context decode, a fixed small split count (the chunk grows with the span)"""
    return DP.key_chunks(mx, max(1, min(nsplit, cdiv(mx, BN)) if nsplit else min(cdiv(mx, 256), 512 // (T * H // BH))), BN)


def attn_rows(q, sets, scale, sinks=None, head_dim_v=None, *, BH=16, BN=32, BD=128, warps=8):
    """General row attention. q [T, H, dv + dr]; sets = [(K, lo [T] int32, hi [T] int32[, max_len]), ...]: every set is its own key tensor K [N_i, dv + dr]
    (one KV head, row stride may be larger) and its own [lo, hi) range per row; the softmax runs over the union of all sets plus the sink column
    sinks [H] or None. Values are K[:, :dv] (K = V; the dr trailing columns only join the scores) -> out [T, H, dv] in q.dtype.
    Covers (the caller picks the sets from config values): sliding window = one set with window ranges; window + pool = two sets (ring, pool rows);
    absorbed MLA = one latent set (dv = kv_lora, dr = rope dim); plain causal = one set, lo = 0, hi = n0 + 1 + t. max_len (largest hi - lo) sizes the key
    split; when omitted it is read from the ranges (one host sync)."""
    if len(sets) == 1 and _seg_pf.enabled(q.shape[0]):     # many-row prefill over one key set: triton_seg_prefill (fewer rows: the split-K path below)
        K0, lo0, hi0 = sets[0][0], sets[0][1], sets[0][2]
        da0 = head_dim_v or q.shape[2]
        if _seg_pf.ok(q, K0, da0, q.shape[2] - da0):
            return _seg_pf.seg_prefill(q, K0, lo0, hi0, scale, sinks, da0)
    if q.dtype == torch.float32:          # f32 streams: the kernel's fp16 path (an f32 tile does not fit the 99 KB shared memory of sm86)
        return attn_rows(q.half(), [(K.half(),) + tuple(r) for K, *r in sets], scale, sinks, head_dim_v, BH=BH, BN=BN, BD=BD, warps=warps).float()
    T, H, dk = q.shape
    da = head_dim_v or dk
    dr = dk - da
    assert H % BH == 0 and q.stride(2) == 1 and da % BD == 0 and caps.rope_width(dr)
    parts, SP = [], 0
    mxs = [r[2] if len(r) > 2 else max(1, int((r[1] - r[0]).max())) for _K, *r in sets]
    nsplit = None
    if T <= 16 and BH == 16 and BN == 32 and max(mxs) >= 1024 and H % 64 == 0:
        # long-context decode (measured on ERNIE MLA, 64 heads x 576, Strix, 2K..64K keys): ALL heads in one program (the key tile is read once, BH=64), BN=64, ~32 key splits: 1.6 -> 0.58 ms @32K, 2.9 -> 1.07 @64K, 0.46 -> 0.19 @8K
        BH, BN, warps, nsplit = 64, 64, 8, 32
    for (K, lo, hi, *_r), mx in zip(sets, mxs):
        assert K.stride(1) == 1 and K.shape[1] == dk
        S, chunk = seg_plan(T, H, mx, BN, BH, nsplit)
        parts.append((K, lo.to(torch.int32).contiguous(), hi.to(torch.int32).contiguous(), S, chunk, SP))
        SP += S
    pm, pl, pa = alloc_splits(T, H, SP, da, q.device)
    for K, lo, hi, S, chunk, off in parts:
        _seg_kernel[(T, H // BH, S)](q, K, lo, hi, pm, pl, pa, q.stride(0), q.stride(1), K.stride(0), float(scale), SP, off, chunk, H,
                                     BH=BH, DA=da, DR=dr, BN=BN, BD=BD, SPLIT=q.dtype == torch.bfloat16, num_warps=warps, num_stages=1)
    return merge_splits(pm, pl, pa, sinks, q.dtype, bs=8, bdm=da)


@triton.jit
def _latent_cols(K, KS, kk, km, sk, sks, c0, half, like, N: tl.constexpr, Q8: tl.constexpr):
    """columns c0 .. c0 + N of the latent rows kk, in like's dtype. The product (group scale, or two halves given by the host, exact; a factor 1.0 is folded away) keeps the tile in registers:
    a tile loaded straight to shared memory holds a buffer per use, and the large tiles no longer fit"""
    v = tl.load(K + kk[:, None] * sk + c0 + tl.arange(0, N)[None, :], mask=km[:, None], other=0.0).to(tl.float32)
    if Q8:
        v = v * tl.load(KS + kk[:, None] * sks + ((c0 + tl.arange(0, N)) // 64)[None, :], mask=km[:, None], other=0.0).to(tl.float32)
    else:
        v = v * half + v * half
    return v.to(like.dtype.element_ty)


@triton.jit
def _latent_dec_kernel(Q, K, KS, POS, PM, PL, PA, sq_t, sq_h, sk, sks, scale, half, SP, H, BH: tl.constexpr, CH: tl.constexpr, DA: tl.constexpr,
                       DR: tl.constexpr, BD: tl.constexpr, Q8: tl.constexpr, SPLIT: tl.constexpr):
    """grid (H / BH, SP, T): row t attends the latent rows [0, pos_t + 1) in SP contiguous chunks. The latent row is key and value: its DA columns are read
    once per step, in 4 tiles that serve the score and the output."""
    c, t = tl.program_id(1), tl.program_id(2)
    hh = tl.program_id(0) * BH + tl.arange(0, BH)
    qb = Q + t * sq_t + hh[:, None] * sq_h
    qc = qb + tl.arange(0, BD)[None, :]
    hi = tl.load(POS + t).to(tl.int32) + 1
    chunk = ((hi + SP - 1) // SP + CH - 1) // CH * CH
    start = c * chunk
    end = tl.minimum(hi, start + chunk)
    m = tl.full((BH,), float("-inf"), tl.float32)
    l = tl.zeros((BH,), tl.float32)
    a0 = tl.zeros((BH, BD), tl.float32)
    a1 = tl.zeros((BH, BD), tl.float32)
    a2 = tl.zeros((BH, BD), tl.float32)
    a3 = tl.zeros((BH, BD), tl.float32)
    for k0 in range(start, end, CH):
        ks = k0 + tl.arange(0, CH)
        km = ks < end
        kk = tl.where(km, ks, 0).to(tl.int64)
        v0 = _latent_cols(K, KS, kk, km, sk, sks, 0, half, Q, BD, Q8)
        sc = tl.dot(tl.load(qc), tl.trans(v0))
        v1 = _latent_cols(K, KS, kk, km, sk, sks, BD, half, Q, BD, Q8)
        sc = tl.dot(tl.load(qc + BD), tl.trans(v1), sc)
        v2 = _latent_cols(K, KS, kk, km, sk, sks, 2 * BD, half, Q, BD, Q8)
        sc = tl.dot(tl.load(qc + 2 * BD), tl.trans(v2), sc)
        v3 = _latent_cols(K, KS, kk, km, sk, sks, 3 * BD, half, Q, BD, Q8)
        sc = tl.dot(tl.load(qc + 3 * BD), tl.trans(v3), sc)
        if DR > 0:
            vr = _latent_cols(K, KS, kk, km, sk, sks, DA, half, Q, DR, Q8)
            sc = tl.dot(tl.load(qb + DA + tl.arange(0, DR)[None, :]), tl.trans(vr), sc)
        m, l, a, p = softmax_step(m, l, tl.where(km[None, :], sc * scale, float("-inf")), False)
        a0 = pv(a0 * a[:, None], p, v0, SPLIT)
        a1 = pv(a1 * a[:, None], p, v1, SPLIT)
        a2 = pv(a2 * a[:, None], p, v2, SPLIT)
        a3 = pv(a3 * a[:, None], p, v3, SPLIT)
    o = (t * H + hh) * SP + c
    tl.store(PM + o, m)
    tl.store(PL + o, l)
    pa = PA + o[:, None] * DA + tl.arange(0, BD)[None, :]
    tl.store(pa, a0)
    tl.store(pa + BD, a1)
    tl.store(pa + 2 * BD, a2)
    tl.store(pa + 3 * BD, a3)


def latent_tiles(cap: int, q8: bool):
    """(splits, keys per step, heads per tile, warps) of latent_decode, from the store alone: a verify row has the bits of the one-row step. RTX 3090, 64 heads,
    512 + 64 columns, one row, 16 heads per tile and two reads of the row -> these: fp16 8K 106 -> 56 us, 32K 361 -> 164, 128K 1388 -> 604; 8 bits 151 -> 76,
    600 -> 217, 2331 -> 802. 64 heads per tile do not fit shared memory in fp16. A build without latent_q8_wide takes the 16-bit tile on both stores."""
    sp = 16 if cap <= 2048 else 32 if cap <= 65536 else 64
    if not (q8 and caps.build().latent_q8_wide):
        return sp, 32, 32, 4
    return (sp, 64, 32, 8) if cap <= 16384 else (64, 64, 64, 8)


def latent_decode(q, k_buf, pos, scale, sinks, da, out_dtype, ks=None, *, SP=None, CH=None, BH=None, warps=None):
    """absorbed MLA decode over every live latent row, capture-safe: q [T, H, da + dr] (fp16 / bf16), k_buf [CAP, da + dr] in q's dtype or int8 codes with
    their fp16 group scales ks, device pos [T] -> [T, H, da]"""
    T, H, D = q.shape
    SP, CH, BH, warps = (a or b for a, b in zip((SP, CH, BH, warps), latent_tiles(k_buf.shape[0], ks is not None)))
    while H % BH:
        BH //= 2
    pm, pl, pa = alloc_splits(T, H, SP, da, q.device)
    _latent_dec_kernel[(H // BH, SP, T)](
        q, k_buf, k_buf if ks is None else ks, pos.reshape(-1), pm, pl, pa, q.stride(0), q.stride(1), k_buf.stride(0), 0 if ks is None else ks.stride(0),
        float(scale), 0.5, SP, H, BH=BH, CH=CH, DA=da, DR=D - da, BD=da // 4, Q8=ks is not None, SPLIT=q.dtype == torch.bfloat16,
        num_warps=warps, num_stages=1)
    return merge_splits(pm, pl, pa, sinks, out_dtype)


@triton.jit
def _pool_kernel(KV, SC, ENT, HD, R: tl.constexpr, BC: tl.constexpr):
    b = tl.program_id(0)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    r = tl.arange(0, R)
    off = (b * R + r[:, None]) * HD + c[None, :]
    tl.store(ENT + b * HD + c, softpool(tl.load(SC + off), tl.load(KV + off)))


@triton.jit
def _pool_norm_rope_kernel(ENT, W, COS, SIN, OUT, eps, HD: tl.constexpr, RD: tl.constexpr):
    b = tl.program_id(0)
    d = tl.arange(0, HD)
    e = tl.load(ENT + b * HD + d)
    r = tl.rsqrt(tl.sum(e * e, 0) / HD + eps)
    LEAD: tl.constexpr = HD - RD
    mk = d < LEAD
    tl.store(OUT + b * HD + d, e * r * tl.load(W + d).to(tl.float32), mask=mk)
    i = tl.arange(0, RD // 2)
    a = tl.load(ENT + b * HD + LEAD + 2 * i) * r * tl.load(W + LEAD + 2 * i).to(tl.float32)
    bb = tl.load(ENT + b * HD + LEAD + 2 * i + 1) * r * tl.load(W + LEAD + 2 * i + 1).to(tl.float32)
    c, s = tl.load(COS + b * (RD // 2) + i), tl.load(SIN + b * (RD // 2) + i)
    y0, y1 = rot(a, bb, c, s)
    tl.store(OUT + b * HD + LEAD + 2 * i, y0)
    tl.store(OUT + b * HD + LEAD + 2 * i + 1, y1)


def pool_compress(kvc, sc, w, cos, sin, eps, rope_dim):
    """kvc, sc [B, R, HD] fp32 (sc already + ape; R power of two) -> pooled, normed, roped entries [B, HD] fp32"""
    B, R, HD = kvc.shape
    ent = torch.empty(B, HD, dtype=torch.float32, device=kvc.device)
    out = torch.empty_like(ent)
    BC = 64
    _pool_kernel[(B, HD // BC)](kvc.contiguous(), sc.contiguous(), ent, HD, R=R, BC=BC, num_warps=8)
    _pool_norm_rope_kernel[(B,)](ent, w.contiguous(), cos.contiguous(), sin.contiguous(), out, float(eps), HD=HD, RD=rope_dim, num_warps=4)
    return out


@triton.jit
def _causal_rows_kernel(Q, K, PM, PL, PA, sq_t, sq_h, sk, scale, T, N0, H, SP, CH,
                        BR: tl.constexpr, BH: tl.constexpr, DA: tl.constexpr, DR: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,
                        DIRECT: tl.constexpr = False):
    """grid (row blocks, head blocks, key slices of CH, a multiple of BN): BR causal rows x BH heads per program, one KV tile load for all of
    them; row t sees keys [0, N0 + 1 + t). DIRECT: one slice, the sink (PM = sink logits [H]) joins here and the row is written to PA =
    out [T, H, DA]; else the slice's (m, l, acc) partials for _merge_kernel. Rows past T repeat the last row and store nothing."""
    tb = tl.program_id(0)
    hb = tl.program_id(1)
    s = tl.program_id(2)
    M: tl.constexpr = BR * BH
    mm = tl.arange(0, M)
    row = tb * BR + mm // BH
    hh = hb * BH + mm % BH
    rv = row < T
    rowc = tl.minimum(row, T - 1)
    hi = N0 + 1 + rowc
    hmax = N0 + 1 + tl.minimum(tb * BR + BR - 1, T - 1)
    start = s * CH
    end = tl.minimum(hmax, start + CH)
    qb = Q + rowc[:, None] * sq_t + hh[:, None] * sq_h
    m = tl.full([M], float("-inf"), tl.float32)
    l = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, DA], tl.float32)
    for j in range(start, end, BN):
        kk = j + tl.arange(0, BN)
        km = kk[None, :] < hi[:, None]
        kmk = kk < end
        sc = qk(qb, K, kk, kmk, sk, tl.zeros([M, BN], tl.float32), None, K, 0, DA, DR, BD, False, False)
        v = tl.load(K + kk[:, None] * sk + tl.arange(0, DA)[None, :], mask=kmk[:, None], other=0.0)
        m, l, acc = fold(m, l, acc, tl.where(km, sc * scale, float("-inf")), v, False, False)
    if DIRECT:
        m, l, f = sink_join(m, l, tl.load(PM + hh).to(tl.float32))
        acc = acc * f[:, None] / l[:, None]
        tl.store(PA + (rowc[:, None] * H + hh[:, None]) * DA + tl.arange(0, DA)[None, :], acc.to(PA.dtype.element_ty), mask=rv[:, None])
    else:
        o = (rowc * H + hh) * SP + s
        tl.store(PM + o, m, mask=rv)
        tl.store(PL + o, l, mask=rv)
        tl.store(PA + o[:, None] * DA + tl.arange(0, DA)[None, :], acc, mask=rv[:, None])


@triton.jit
def _mha_rows_kernel(Q, KN, KP, V, OUT, LSE, sq_t, sq_h, skn_n, skn_h, skp_n, sv_n, sv_h, so_t, so_h, qscale, T, QP0, KP0, NK,
                     D1: tl.constexpr, D2: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """causal flash attention of BM query rows x ONE head against a block of NK decompressed keys (per-head nope part KN [NK, H, D1 + D2], shared rope
    part KP [NK, DR], per-head values V [NK, H, DV]); query row t sits at absolute position QP0 + t, key j at KP0 + j, visible iff key pos <= query pos.
    Writes the normalized block output OUT [T, H, DV] (fp32) and its base-2 log-sum-exp LSE [T, H] (-inf when the row sees no key of the block)."""
    tb = tl.program_id(0)
    h = tl.program_id(1)
    rows = tb * BM + tl.arange(0, BM)
    rv = rows < T
    rowc = tl.minimum(rows, T - 1)
    hi = tl.minimum(QP0 + rowc - KP0 + 1, NK)                       # visible keys of each row: [0, hi)
    hmax = tl.minimum(QP0 + tl.minimum(tb * BM + BM - 1, T - 1) - KP0 + 1, NK)
    full = tl.maximum(tl.minimum(QP0 + tb * BM - KP0 + 1, NK), 0) // BN * BN
    qb = Q + rowc[:, None] * sq_t + h * sq_h
    q1 = tl.load(qb + tl.arange(0, D1)[None, :])
    if D2 > 0:
        q2 = tl.load(qb + D1 + tl.arange(0, D2)[None, :])
    qr = tl.load(qb + D1 + D2 + tl.arange(0, DR)[None, :])
    kb = KN + h * skn_h
    vb = V + h * sv_h
    m = tl.full([BM], float("-inf"), tl.float32)
    l = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, DV], tl.float32)
    for j in range(0, full, BN):
        kk = j + tl.arange(0, BN)
        sc = tl.dot(q1, tl.load(kb + kk[None, :] * skn_n + tl.arange(0, D1)[:, None]))
        if D2 > 0:
            sc = tl.dot(q2, tl.load(kb + kk[None, :] * skn_n + D1 + tl.arange(0, D2)[:, None]), sc)
        sc = tl.dot(qr, tl.load(KP + kk[None, :] * skp_n + tl.arange(0, DR)[:, None]), sc)
        v = tl.load(vb + kk[:, None] * sv_n + tl.arange(0, DV)[None, :])
        m, l, acc = fold(m, l, acc, sc * qscale, v, True, False)
    for j in range(full, hmax, BN):
        kk = j + tl.arange(0, BN)
        km = kk[None, :] < hi[:, None]
        kmk = kk < hmax
        sc = tl.dot(q1, tl.load(kb + kk[None, :] * skn_n + tl.arange(0, D1)[:, None], mask=kmk[None, :], other=0.0))
        if D2 > 0:
            sc = tl.dot(q2, tl.load(kb + kk[None, :] * skn_n + D1 + tl.arange(0, D2)[:, None], mask=kmk[None, :], other=0.0), sc)
        sc = tl.dot(qr, tl.load(KP + kk[None, :] * skp_n + tl.arange(0, DR)[:, None], mask=kmk[None, :], other=0.0), sc)
        v = tl.load(vb + kk[:, None] * sv_n + tl.arange(0, DV)[None, :], mask=kmk[:, None], other=0.0)
        m, l, acc = fold(m, l, acc, tl.where(km, sc * qscale, float("-inf")), v, True, False)
    ok = l > 0
    acc = acc / tl.where(ok, l, 1.0)[:, None]
    tl.store(OUT + rowc[:, None] * so_t + h * so_h + tl.arange(0, DV)[None, :], acc, mask=rv[:, None])
    tl.store(LSE + rowc * (so_t // DV) + h, tl.where(ok, m + tl.log2(tl.where(ok, l, 1.0)), float("-inf")), mask=rv)


def _split_pow2(d):
    """d = d1 + d2 with d1 the largest power of two <= d and d2 a power of two or 0 (192 -> 128 + 64); None when d does not split that way"""
    d1 = 1 << (d.bit_length() - 1)
    d2 = d - d1
    return (d1, d2) if d1 >= 16 and (d2 == 0 or (d2 >= 16 and d2 & (d2 - 1) == 0)) else None


def mla_mha_ok(hd, rope_dim, vd, da):
    nope = hd - rope_dim
    return nope > 0 and _split_pow2(nope) is not None and rope_dim and caps.rope_width(rope_dim) and vd in (64, 128, 256) and da % 16 == 0


_MHA_FIT: dict = {}                                              # (device, widths, tiles) -> tiles that launched: 128 x 64 at key and value 256 need 112 KB of
                                                                 # shared memory, a consumer card has 99


def mla_mha_rows(q, kn, kp, v, scale, n0, b0, *, BM=128, BN=64):
    """the per-head block launch of graph/mla_forward.heads_prefill: q [T, H, nope + dr] fp16 rows at positions n0 .., keys b0 .. (kn [NK, H, nope],
    kp [NK, dr], v [NK, H, dv]) -> (out [T, H, dv] normalized over the block, its base-2 log-sum-exp [T, H]) fp32, no sink"""
    T, H, _ = q.shape
    dv = v.shape[2]
    D1, D2 = _split_pow2(kn.shape[2])
    out = torch.empty(T, H, dv, dtype=torch.float32, device=q.device)
    lse = torch.empty(T, H, dtype=torch.float32, device=q.device)

    def launch(bm, bn):
        _mha_rows_kernel[(triton.cdiv(T, bm), H)](q, kn, kp, v, out, lse, q.stride(0), q.stride(1), kn.stride(0), kn.stride(1), kp.stride(0),
                                                  v.stride(0), v.stride(1), out.stride(0), out.stride(1), float(scale) * LOG2E, T, n0, b0, kn.shape[0],
                                                  D1=D1, D2=D2, DR=kp.shape[1], DV=dv, BM=bm, BN=bn, num_warps=8, num_stages=1)
        return out, lse
    return DP.launch_fit(_MHA_FIT, (str(q.device), D1, D2, kp.shape[1], dv, BM, BN), (BM, BN),
                         lambda bm, bn: (bm // 2, bn) if bm > 32 else (bm, bn // 2) if bn > 16 else None, launch)


def mla_rows_attention(q, K, sinks, scale, n0, *, da):
    """causal prompt rows of absorbed MLA over one latent key set: q [T, H, da + dr] at positions n0 .., K [n0 + T, da + dr] -> [T, H, da] in q.dtype.
    64-key tiles, fp32 streams rounded to fp16, bf16 without the residue dot"""
    dt = q.dtype
    if dt == torch.float32:
        q, K = q.half(), K.half()
    T, H, dk = q.shape
    if torch.version.hip or da > 256:
        hi = n0 + 1 + torch.arange(T, device=q.device, dtype=torch.int32)
        return _seg_pf.seg_prefill(q, K, torch.zeros_like(hi), hi, scale, sinks, da, bn=64, residue=False).to(dt)
    # BACKEND-ONLY: RTX 3090, latent 256 + 32, 16 heads, 2048 rows: 20.2 ms here, 21.2 ms in seg_prefill at 32K keys (3.33 / 3.57 at 6K), same bits.
    # Wider latents do not fit the shared memory of sm_86 with these fixed tiles; seg_prefill steps its tiles down
    sinks = torch.full((H,), float("-inf"), device=q.device) if sinks is None else sinks.float().contiguous()
    out = torch.empty(T, H, da, dtype=q.dtype, device=q.device)
    _causal_rows_kernel[(triton.cdiv(T, 8), H // 8, 1)](q, K, sinks, None, out, q.stride(0), q.stride(1), K.stride(0), float(scale), T, n0, H, 1, n0 + T,
                                                        BR=8, BH=8, DA=da, DR=dk - da, BN=64, BD=min(da, 128), DIRECT=True, num_warps=8, num_stages=1)
    return out.to(dt)


_FIT: dict = {}                                                  # (device, shape, flags) -> tiles that launched


def mla_rows_split_attention(q, K, sinks, scale, n0, *, da, BN=64, S=16, warps=8):
    """few-row (spec verify, T = 2..16) causal attention for absorbed MLA, split over the keys: grid (row blocks, head blocks, S key slices), partials merged by
    `_merge_kernel`. One program covers BR rows x BH heads (BR = T rounded up to a power of 2: tl.arange needs one; M = BR * BH <= 64) so the key tiles
    are read once for all rows; rows past T load the last row and store nothing. S slices fill the GPU at long ctx."""
    if q.dtype == torch.float32:
        return mla_rows_split_attention(q.half(), K.half(), sinks, scale, n0, da=da, BN=BN, S=S, warps=warps).float()
    T, H, dk = q.shape
    dr = dk - da
    BR, BH = (2, 16) if T <= 5 else (8, 8) if T <= 8 else (triton.next_power_of_2(T), 4)   # resident micro-bench (Strix, 8K / 32K / 128K ctx): best config per row count
    assert H % BH == 0 and K.stride(1) == 1 and q.stride(2) == 1 and da % 128 == 0 and dr and caps.rope_width(dr)
    hmax = n0 + T

    def launch(BN):
        Sn, CH = DP.key_chunks(hmax, S, BN)
        pm, pl, pa = alloc_splits(T, H, Sn, da, q.device)
        _causal_rows_kernel[(triton.cdiv(T, BR), H // BH, Sn)](q, K, pm, pl, pa, q.stride(0), q.stride(1), K.stride(0), float(scale), T, n0, H, Sn, CH,
                                                               BR=BR, BH=BH, DA=da, DR=dr, BN=BN, BD=128,
                                                               num_warps=warps, num_stages=1)
        return Sn, pm, pl, pa

    # consumer NVIDIA parts (~100 KB shared / block) cannot hold the BN = 64 tile set: halve BN until it fits
    S, pm, pl, pa = DP.launch_fit(_FIT, (str(q.device), BR, BH, da, dr, q.dtype, K.dtype, BN, warps), (BN,), lambda bn: (bn // 2,) if bn > 16 else None, launch)
    return merge_splits(pm, pl, pa, sinks, q.dtype, bs=8, bdm=da)
