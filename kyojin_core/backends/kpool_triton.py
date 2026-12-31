# SPDX-License-Identifier: MIT
"""Portable Triton capture-safe sparse k-pool indexer + MLA decode kernels (CUDA & ROCm).
- `kpool_update_step`: single-launch device-pos staging write + pool compression on pool boundary.
- `mla_kv_write_pos_multi`: single-launch device-pos latent (+ optional interleaved RoPE tail) write into the 16-bit or q8 static MLA KV buffer.
- `mla_sparse_decode`: split-K Triton sparse MLA decode over selected top-k pools + current tail (zero full-ctx scan).
Every decode is one kernel over T >= 1 rows (grid (.., chunks, T)), built from the row library `triton_row_ops`."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps
from kyojin_core.backends.triton_row_ops import (alloc_splits, fold, merge_splits, pv, qk, rope_cs, rot, softmax_tile, softpool, tile_part)


@triton.jit
def _blk_sel(TOP_P, VALID_P, POS, c, jj, top_off, pos_off, N_TOP, N_POOL_CHUNKS,
             KPOOL: tl.constexpr, PPC: tl.constexpr, SELECT_TAIL: tl.constexpr):
    """Key rows of split chunk c: selected pool blocks (c < N_POOL_CHUNKS) or the current tail block -> (mask, row index)."""
    if c < N_POOL_CHUNKS:
        p_loc = jj // KPOOL
        p_off = jj % KPOOL
        slot = c * PPC + p_loc
        in_r = slot < N_TOP
        pid = tl.load(TOP_P + top_off + slot, mask=in_r, other=0).to(tl.int64)
        vld = tl.load(VALID_P + top_off + slot, mask=in_r, other=0) != 0
        km = in_r & vld
        kk = tl.where(km, pid * KPOOL + p_off, 0)
    else:
        posv = tl.load(POS + pos_off).to(tl.int64)
        if SELECT_TAIL:
            t0 = posv - (posv % KPOOL)
        else:
            rem = (posv + 1) % KPOOL
            t0 = (posv + 1) - rem
            t0 = tl.where(rem == 0, posv + 1, t0)
        kk_raw = t0 + jj
        km = kk_raw <= posv
        kk = tl.where(km, kk_raw, 0)
    return km, kk


@triton.jit
def _pool_cols(v_new, g_new, cols, APE, VALBUF, GTBUF, s_a, s_v, s_g, K: tl.constexpr, KPAD: tl.constexpr,
               VAL=None, GT=None, s_vt=0, s_gt=0, t: tl.constexpr = 0):
    """the columns cols of a full pool: softmax(gt + ape) . val over its K staged rows, the last one (v_new, g_new) from registers"""
    rk = tl.arange(0, KPAD)
    km = rk < K
    km_prev = rk < (K - 1)
    is_last = rk[:, None] == (K - 1)
    v_prev = tl.load(VALBUF + rk[:, None] * s_v + cols[None, :], mask=km_prev[:, None], other=0.0).to(tl.float32)
    g_prev = tl.load(GTBUF + rk[:, None] * s_g + cols[None, :], mask=km_prev[:, None], other=0.0).to(tl.float32)
    if t > 0:
        v_prev = _launch_rows(v_prev, VAL, VALBUF, s_vt, cols, t, K, KPAD)
        g_prev = _launch_rows(g_prev, GT, GTBUF, s_gt, cols, t, K, KPAD)
    ape = tl.load(APE + rk[:, None] * s_a + cols[None, :], mask=km[:, None], other=0.0).to(tl.float32)
    logits = tl.where(is_last, g_new[None, :], g_prev) + ape
    return softpool(tl.where(km[:, None], logits, float("-inf")), tl.where(is_last, v_new[None, :], v_prev))


@triton.jit
def _kpool_update_step_kernel(
    IK_ptr, GT_ptr, APE_ptr, IKBUF_ptr, GTBUF_ptr, PK_ptr, POS_ptr,
    s_ib0, s_gb0, s_pk0,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    D: tl.constexpr,
):
    """Single-program T=1 k-pool staging write; compresses into PK[pos // K] when pos % K == K - 1."""
    p = tl.load(POS_ptr).to(tl.int32)
    slot = p % K
    rd = tl.arange(0, D)
    ik = tl.load(IK_ptr + rd).to(tl.float32)
    gt = tl.load(GT_ptr + rd).to(tl.float32)
    tl.store(IKBUF_ptr + slot * s_ib0 + rd, ik)
    tl.store(GTBUF_ptr + slot * s_gb0 + rd, gt)
    if slot == K - 1:
        tl.store(PK_ptr + (p // K) * s_pk0 + rd, _pool_cols(ik, gt, rd, APE_ptr, IKBUF_ptr, GTBUF_ptr, D, s_ib0, s_gb0, K, KPAD))


def kpool_update_step(
    ik: torch.Tensor,
    gt: torch.Tensor,
    ape: torch.Tensor,
    ik_buf: torch.Tensor,
    gt_buf: torch.Tensor,
    pk: torch.Tensor,
    pos: torch.Tensor,
    k: int,
) -> None:
    """In-place device-pos k-pool staging + compression (zero host sync, capture-safe)."""
    d = ik.shape[-1]
    kpad = triton.next_power_of_2(k)
    assert d > 0 and (d & (d - 1)) == 0 and d <= 256 and kpad <= 32
    _kpool_update_step_kernel[(1,)](
        ik.reshape(-1).contiguous(),
        gt.reshape(-1).contiguous(),
        ape.reshape(k, d).float().contiguous(),
        ik_buf, gt_buf, pk, pos.reshape(-1),
        ik_buf.stride(0), gt_buf.stride(0), pk.stride(0),
        K=k, KPAD=kpad, D=d, num_warps=4,
    )


@triton.jit
def _mla_kv_write_pos_multi_kernel(
    KVA_ptr, POS_ptr, KBUF_ptr, BASE_ptr,
    s_it, s_k0, log_base,
    R: tl.constexpr,
    P: tl.constexpr,
    BR: tl.constexpr,
    BP: tl.constexpr,
    SLIDE: tl.constexpr,
):
    """Single-launch device-pos MLA KV write for T >= 1 rows: kva [T, R+P], pos [T]."""
    t = tl.program_id(0)
    p = tl.load(POS_ptr + t).to(tl.int64)
    src = KVA_ptr + t * s_it
    row = p
    if SLIDE:                                                  # a windowed store holds positions from BASE on; the rope keeps the position
        row = p - tl.load(BASE_ptr).to(tl.int64)
    dst = KBUF_ptr + row * s_k0
    for d0 in tl.static_range(0, R, BR):
        rd = d0 + tl.arange(0, BR)
        m = rd < R
        v = tl.load(src + rd, mask=m, other=0.0)
        tl.store(dst + rd, v.to(KBUF_ptr.dtype.element_ty), mask=m)
    if P > 0:
        half = P // 2
        rh = tl.arange(0, BP)
        mh = rh < half
        c, s = rope_cs(rh, p.to(tl.float32), log_base, P)
        x0 = tl.load(src + R + 2 * rh, mask=mh, other=0.0).to(tl.float32)
        x1 = tl.load(src + R + 2 * rh + 1, mask=mh, other=0.0).to(tl.float32)
        y0, y1 = rot(x0, x1, c, s)
        tl.store(dst + R + 2 * rh, y0.to(KBUF_ptr.dtype.element_ty), mask=mh)
        tl.store(dst + R + 2 * rh + 1, y1.to(KBUF_ptr.dtype.element_ty), mask=mh)


def mla_kv_write_pos_multi(
    kva: torch.Tensor,
    pos: torch.Tensor,
    k_buf: torch.Tensor,
    R: int,
    P: int,
    rope_base: float,
    base: torch.Tensor | None = None,
) -> None:
    """Single-launch device-pos MLA KV write for T >= 1 rows; base [1] int32: the position of the buffer's first row."""
    assert caps.rope_width(P), f"unsupported MLA rope_dim P={P}"
    T = int(kva.shape[0])
    kc = kva.reshape(T, -1).contiguous()
    bp = triton.next_power_of_2(max(1, P // 2)) if P > 0 else 1
    _mla_kv_write_pos_multi_kernel[(T,)](
        kc, pos.reshape(-1), k_buf, pos if base is None else base,
        kc.stride(0), k_buf.stride(0), float(math.log(rope_base)) if P > 0 else 0.0,
        R=R, P=P, BR=128, BP=bp, SLIDE=base is not None, num_warps=4,
    )


@triton.jit
def _mla_kv_write_q8_kernel(
    KVA_ptr, POS_ptr, KBUF_ptr, KS_ptr,
    s_it, s_k0, s_s0, log_base,
    R: tl.constexpr,
    P: tl.constexpr,
    BP: tl.constexpr,
):
    """q8 store write (kv/mla_q8.py): kva [T, R+P] -> int8 codes at KBUF[pos[t]] + one fp16 scale per 64-value group (the RoPE tail P is one group)."""
    t = tl.program_id(0)
    p = tl.load(POS_ptr + t).to(tl.int64)
    src = KVA_ptr + t * s_it
    dst = KBUF_ptr + p * s_k0
    sdst = KS_ptr + p * s_s0
    rd = tl.arange(0, 64)
    for g in tl.static_range(0, R // 64):
        v = tl.load(src + g * 64 + rd).to(tl.float32)
        s16 = tl.maximum(tl.max(tl.abs(v), 0) / 127.0, 1e-8).to(tl.float16)
        q = tl.floor(v / s16.to(tl.float32) + 0.5)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(dst + g * 64 + rd, q.to(tl.int8))
        tl.store(sdst + g, s16)
    if P > 0:
        half = P // 2
        rh = tl.arange(0, BP)
        mh = rh < half
        c, sn = rope_cs(rh, p.to(tl.float32), log_base, P)
        x0 = tl.load(src + R + 2 * rh, mask=mh, other=0.0).to(tl.float32)
        x1 = tl.load(src + R + 2 * rh + 1, mask=mh, other=0.0).to(tl.float32)
        y0, y1 = rot(x0, x1, c, sn)
        am = tl.maximum(tl.max(tl.abs(y0), 0), tl.max(tl.abs(y1), 0))
        s16 = tl.maximum(am / 127.0, 1e-8).to(tl.float16)
        sf = s16.to(tl.float32)
        q0 = tl.minimum(tl.maximum(tl.floor(y0 / sf + 0.5), -127.0), 127.0)
        q1 = tl.minimum(tl.maximum(tl.floor(y1 / sf + 0.5), -127.0), 127.0)
        tl.store(dst + R + 2 * rh, q0.to(tl.int8), mask=mh)
        tl.store(dst + R + 2 * rh + 1, q1.to(tl.int8), mask=mh)
        tl.store(sdst + R // 64, s16)


def mla_kv_write_q8(kva: torch.Tensor, pos: torch.Tensor, k_buf: torch.Tensor, ks: torch.Tensor, R: int, P: int, rope_base: float) -> None:
    """Capture-safe device-pos write of T >= 1 rows into the q8 latent store (same contract as mla_kv_write_pos_multi)"""
    assert P % 64 == 0 and caps.rope_width(P) and R % 64 == 0, f"unsupported q8 MLA R={R} P={P}"
    T = int(kva.shape[0])
    kc = kva.reshape(T, -1).contiguous()
    bp = triton.next_power_of_2(max(1, P // 2)) if P > 0 else 1
    _mla_kv_write_q8_kernel[(T,)](
        kc, pos.reshape(-1), k_buf, ks, kc.stride(0), k_buf.stride(0), ks.stride(0), float(math.log(rope_base)) if P > 0 else 0.0,
        R=R, P=P, BP=bp, num_warps=2,
    )

def _wmma(q):
    """rocm/kernels/mla_dec_wmma for a HIP tensor, else None (the Triton kernels run)"""
    if not (q.is_cuda and getattr(torch.version, "hip", None)):
        return None
    try:
        from kyojin_core.backends.rocm.kernels import mla_dec_wmma
    except ImportError:
        return None
    return mla_dec_wmma


@triton.jit
def _mla_dec_kernel(
    Q, KBUF, KS, TOP_P, VALID_P, POS, PM, PL, PA,
    sq_t, sq_h, sk, sks, scale, SP, H, N_TOP, N_POOL_CHUNKS,
    BH: tl.constexpr,
    CH: tl.constexpr,
    DA: tl.constexpr,
    DR: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    KPOOL: tl.constexpr,
    PPC: tl.constexpr,
    SELECT_TAIL: tl.constexpr,
    SPLIT: tl.constexpr,
    Q8: tl.constexpr,
):
    """the split-K MLA decode over selected keys, grid (H / BH, SP, T): chunks 0..N_POOL_CHUNKS-1 score the selected pools, the last one the current
    tail, one tile each (every live key: triton_attn_rows.latent_decode)"""
    hb = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.program_id(2)
    hh = hb * BH + tl.arange(0, BH)
    qb = Q + t * sq_t + hh[:, None] * sq_h
    o = (t * H + hh) * SP + c
    km, kk = _blk_sel(TOP_P, VALID_P, POS, c, tl.arange(0, CH), t * N_TOP, t, N_TOP, N_POOL_CHUNKS, KPOOL, PPC, SELECT_TAIL)
    tile_part(qb, KBUF, kk, km, sk, KS, sks, scale, PM, PL, PA, o, BH, CH, DA, DR, BD, BV, False, Q8, SPLIT)


def _mla_splitk(qc, k_buf, pos, SP, scale, sinks, da, out_dtype, *, ks=None, ch=64, sel=(None, None, 0, 0), kpool=1,
                select_tail=False, **launch):
    """one _mla_dec_kernel launch over SP splits + the merge: qc [T, H, DA+DR] -> [T, H, DA]"""
    T, H, D = qc.shape
    tp, vp, n_top, n_pool_chunks = sel
    pm, pl, pa = alloc_splits(T, H, SP, da, qc.device)
    _mla_dec_kernel[(H // 16, SP, T)](
        qc, k_buf, k_buf if ks is None else ks, tp, vp, pos.reshape(-1), pm, pl, pa, qc.stride(0), qc.stride(1), k_buf.stride(0),
        0 if ks is None else ks.stride(0), float(scale), SP, H, n_top, n_pool_chunks, BH=16, CH=ch, DA=da, DR=D - da, BD=64, BV=64,
        KPOOL=kpool, PPC=ch // kpool, SELECT_TAIL=select_tail, SPLIT=qc.dtype == torch.bfloat16, Q8=ks is not None, num_warps=4, **launch)
    return merge_splits(pm, pl, pa, sinks, out_dtype)


def mla_sparse_decode(q, k_buf, top_p, valid_p, pos, kpool: int, select_tail: bool, scale: float, sinks, da: int, ks=None) -> torch.Tensor:
    """Capture-safe sparse MLA decode for T >= 1 rows: q [T, H, DA+DR], k_buf [CAP, DA+DR], top_p / valid_p [T, N_TOP], pos [T] -> [T, H, DA].
    A q8 latent store (ks: int8 codes + fp16 group scales, kv/mla_q8.py) is dequantised in the tile loads, q kept in fp16 / bf16."""
    T, H, D = q.shape
    DR = D - da
    assert caps.rope_width(DR), f"unsupported MLA rope_dim DR={DR}"
    assert H % 16 == 0 and da % 64 == 0 and kpool > 0 and (kpool & (kpool - 1)) == 0 and kpool <= 64
    pos = pos.reshape(-1)
    qc = _full_q(q, k_buf, ks)
    tp = top_p.reshape(T, -1)
    wmma = _wmma(q)                                     # gfx11 WMMA, when it covers the call
    if wmma is not None:
        o = wmma.sparse_decode(qc, k_buf, tp, valid_p.reshape(T, -1), pos, kpool, select_tail, scale, sinks, da, ks=ks)
        if o is not None:
            return o.to(q.dtype)
    tp = tp.contiguous()
    vp = valid_p.reshape(T, -1).to(torch.int8).contiguous()
    n_top = int(tp.shape[1])
    n_pool_chunks = max(1, (n_top + 64 // kpool - 1) // (64 // kpool)) if n_top > 0 else 0
    return _mla_splitk(qc, k_buf, pos, n_pool_chunks + 1, scale, sinks, da, q.dtype, ks=ks, sel=(tp, vp, n_top, n_pool_chunks),
                       kpool=kpool, select_tail=select_tail)


def mla_decode_rows(q, k_bufs, kss, bases, pos, scale: float, sinks, da: int, *, window: int = 0, sel=None, rows_each: int):
    """the step rows of several latent stores in one launch: q [T, H, DA+DR], T = rows_each rows of every store in turn, k_bufs / kss / bases one entry a
    store (scales None: 16-bit; base: int32 [1], the position of a sliding store's first row, None), pos [T] -> [T, H, DA]. sel: (top_p, valid_p, kpool,
    select_tail) of the T rows. None = each store by itself (no gfx11 kernel for it, or a tuned pick of another kernel)."""
    wmma = _wmma(q)
    if wmma is None:
        return None
    k0, s0 = k_bufs[0], kss[0]
    if sel is None and not window:
        from kyojin_core.backends.kpool_mla_op import mla_full_decode_stored
        kv_fmt = "q8" if s0 is not None else str(k0.dtype).replace("torch.", "")
        if mla_full_decode_stored(q.device, rows_each, q.shape[1], da, q.shape[2] - da, _full_q(q[:1], k0, s0).dtype, kv_fmt) == "triton":
            return None
    qc = _full_q(q, k0, s0)
    pos = pos.reshape(-1)
    if not wmma.rows_supported(qc, k_bufs, kss, pos, da):
        return None
    from kyojin_core.backends.torch_static_store import address_table
    base = address_table(q.device, tuple((k.data_ptr(), 0 if s is None else s.data_ptr(), 0 if b is None else b.data_ptr())
                                         for k, s, b in zip(k_bufs, kss, bases) for _ in range(rows_each)))
    if base is None:                                                  # a capture takes only a table an eager step made
        return None
    if sel is not None:
        sel = (sel[0].contiguous(), sel[1].to(torch.int8).contiguous(), sel[2], sel[3])
    o = wmma.decode_rows(qc, k0, s0, base, pos, scale, sinks, da, window=int(window), sel=sel, rows_each=rows_each)
    return None if o is None else o.to(q.dtype)


@triton.jit
def _kpool_rms_rope_update_step_kernel(
    VAL_ptr, GT_ptr, APE_ptr, NORM_ptr, VALBUF_ptr, GTBUF_ptr, PK_ptr, POS_ptr,
    s_v0, s_g0, s_a0, s_p0, log_base, eps,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    HALF: tl.constexpr,
):
    """Single-program T=1 Hy4 kpool staging write; flushes softmax(gt+ape)*val -> RMSNorm -> norm RoPE tail into PK[pos//K] when pos%K == K-1."""
    _rms_rope_row(VAL_ptr, GT_ptr, APE_ptr, NORM_ptr, VALBUF_ptr, GTBUF_ptr, PK_ptr, tl.load(POS_ptr).to(tl.int32), 0, 0, s_v0, s_g0, s_a0, s_p0,
                  log_base, eps, 0, K, KPAD, D, RD, HALF)


@triton.jit
def _kpool_rms_rope_update_rows_kernel(
    VAL_ptr, GT_ptr, APE_ptr, NORM_ptr, VALBUF_ptr, GTBUF_ptr, PK_ptr, POS_ptr, VREC_ptr, GREC_ptr,
    s_vt, s_gt, s_v0, s_g0, s_a0, s_p0, s_vr, s_vr0, s_gr, s_gr0, log_base, eps,
    T: tl.constexpr,
    REC: tl.constexpr,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    HALF: tl.constexpr,
):
    """The T rows of one session in one program, in row order. REC: after each row but the last, the staging buffers into VREC[t] / GREC[t]."""
    rd = tl.arange(0, D)
    for t in tl.static_range(0, T):
        _rms_rope_row(VAL_ptr + t * s_vt, GT_ptr + t * s_gt, APE_ptr, NORM_ptr, VALBUF_ptr, GTBUF_ptr, PK_ptr, tl.load(POS_ptr + t).to(tl.int32),
                      s_vt, s_gt, s_v0, s_g0, s_a0, s_p0, log_base, eps, t, K, KPAD, D, RD, HALF)
        if REC and t < T - 1:
            for i in tl.static_range(0, K):
                tl.store(VREC_ptr + t * s_vr + i * s_vr0 + rd, tl.load(VALBUF_ptr + i * s_v0 + rd))
                tl.store(GREC_ptr + t * s_gr + i * s_gr0 + rd, tl.load(GTBUF_ptr + i * s_g0 + rd))


@triton.jit
def _launch_rows(held, ROW, BUF, s_t, cols, t: tl.constexpr, K: tl.constexpr, KPAD: tl.constexpr):
    """held [KPAD, cols] (staged rows read from memory), the slots rows 0..t-1 of this launch wrote taken from their input rows, rounded as the buffer
    rounds them: another warp stored them and nothing orders its store before this load. ROW: input row t; rows are consecutive positions."""
    back = tl.arange(0, KPAD) - (K - 1)                     # slot i holds row t + back[i]
    new = (back < 0) & (back >= -t)
    v = tl.load(ROW + back[:, None] * s_t + cols[None, :], mask=new[:, None], other=0.0).to(BUF.dtype.element_ty).to(tl.float32)
    return tl.where(new[:, None], v, held)


@triton.jit
def _rms_rope_row(
    VAL_ptr, GT_ptr, APE_ptr, NORM_ptr, VALBUF_ptr, GTBUF_ptr, PK_ptr, p,
    s_vt, s_gt, s_v0, s_g0, s_a0, s_p0, log_base, eps,
    t: tl.constexpr,
    K: tl.constexpr,
    KPAD: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    HALF: tl.constexpr,
):
    slot = p % K
    rd = tl.arange(0, D)
    vr = tl.load(VAL_ptr + rd).to(tl.float32)
    gr = tl.load(GT_ptr + rd).to(tl.float32)
    tl.store(VALBUF_ptr + slot * s_v0 + rd, vr)
    tl.store(GTBUF_ptr + slot * s_g0 + rd, gr)
    if slot == K - 1:
        pl = _pool_cols(vr, gr, rd, APE_ptr, VALBUF_ptr, GTBUF_ptr, s_a0, s_v0, s_g0, K, KPAD, VAL_ptr, GT_ptr, s_vt, s_gt, t)
        inv = tl.math.rsqrt(tl.sum(pl * pl, axis=0) * (1.0 / D) + eps)
        nw = tl.load(NORM_ptr + rd).to(tl.float32)
        pn = pl * inv * nw
        p_idx = p // K
        dst = PK_ptr + p_idx * s_p0
        tl.store(dst + rd, pn, mask=(rd < (D - RD)))
        # Norm (interleaved pair) RoPE on trailing RD dims: [D - RD, D)
        rh = tl.arange(0, HALF)
        i0 = (D - RD) + 2 * rh
        i1 = i0 + 1
        # even / odd columns pooled on their own, without a shared-memory gather
        x0 = _pool_cols(tl.load(VAL_ptr + i0).to(tl.float32), tl.load(GT_ptr + i0).to(tl.float32), i0, APE_ptr, VALBUF_ptr, GTBUF_ptr,
                        s_a0, s_v0, s_g0, K, KPAD, VAL_ptr, GT_ptr, s_vt, s_gt, t) * inv * tl.load(NORM_ptr + i0).to(tl.float32)
        x1 = _pool_cols(tl.load(VAL_ptr + i1).to(tl.float32), tl.load(GT_ptr + i1).to(tl.float32), i1, APE_ptr, VALBUF_ptr, GTBUF_ptr,
                        s_a0, s_v0, s_g0, K, KPAD, VAL_ptr, GT_ptr, s_vt, s_gt, t) * inv * tl.load(NORM_ptr + i1).to(tl.float32)
        c, s = rope_cs(rh, (p_idx * K).to(tl.float32), log_base, RD)
        y0, y1 = rot(x0, x1, c, s)
        tl.store(dst + i0, y0)
        tl.store(dst + i1, y1)


@triton.jit
def _kpool_score_kernel(IQ, WT, PK, POS, SC, cap, s_pk, s_sc,
                        H: tl.constexpr, D: tl.constexpr, BJ: tl.constexpr, DK: tl.constexpr, K: tl.constexpr, TAIL: tl.constexpr):
    """indexer scores of one row over a block of BJ pooled keys: sum_h wt[h] * relu(iq[h] . pk[j]) in fp32 (ieee products), -inf where the pooled
    block is not visible (its last position gend = j K + K - 1 >= pos with the tail selected, > pos otherwise) or past the capacity. Blocks
    with no visible key read nothing. grid (cdiv(cap, BJ), rows)."""
    jb = tl.program_id(0)
    r = tl.program_id(1)
    j = jb * BJ + tl.arange(0, BJ)
    p = tl.load(POS + r)
    gend = j.to(tl.int64) * K + (K - 1)
    if TAIL:
        vis = (gend < p) & (j < cap)
    else:
        vis = (gend <= p) & (j < cap)
    out = tl.full((BJ,), float("-inf"), tl.float32)
    if jb * BJ * K + (K - 1) < p + (0 if TAIL else 1):
        dd = tl.arange(0, DK)
        hh = tl.arange(0, H)
        sc = tl.zeros((BJ, H), tl.float32)
        for c in tl.static_range(0, D, DK):                  # d in slices: the fp32 operand tiles stay in registers
            kb = tl.load(PK + j.to(tl.int64)[:, None] * s_pk + c + dd[None, :], mask=vis[:, None], other=0.0)
            q = tl.load(IQ + (r * H + hh)[:, None] * D + c + dd[None, :])
            sc += tl.dot(kb, tl.trans(q), input_precision="ieee")
        w = tl.load(WT + r * H + hh)
        out = tl.where(vis, tl.sum(tl.maximum(sc, 0.0) * w[None, :], 1), out)
    tl.store(SC + r.to(tl.int64) * s_sc + j, out, mask=j < cap)


def kpool_scores_ok(H: int, d: int) -> bool:
    """the fused indexer scorer covers H heads of d dims (tl.dot operand shapes)"""
    return 16 <= H <= 64 and (H & (H - 1)) == 0 and d in (64, 128)


def kpool_scores(iq: torch.Tensor, wt: torch.Tensor, pk: torch.Tensor, pos: torch.Tensor, cap: int, k: int, select_tail: bool,
                 out: torch.Tensor | None = None) -> torch.Tensor:
    """fused k-pool indexer scores, rows r = 0..R-1: iq [R, H, d] fp32, wt [R, H] fp32, pos [R] (device), pk = the pooled keys [>= cap, d] fp32
    -> [R, cap] fp32:
    sum_h wt[r, h] * relu(iq[r, h] . pk[j]) where the pooled block j is visible from pos[r], else -inf (the einsum + mask of kpool_indexer;
    the same fp32 products, another summation order). The visible blocks only are read. out: the fp32 rows of a multi-session score matrix written
    in place, [cap] for one row or [R, cap] (a column slice: the matrix may be wider than cap)."""
    R, H, d = iq.shape
    sc = torch.empty((R, cap), dtype=torch.float32, device=iq.device) if out is None else out.view(R, cap) if out.ndim == 1 else out
    assert sc.shape == (R, cap) and sc.stride(1) == 1
    BJ = 64
    _kpool_score_kernel[(triton.cdiv(cap, BJ), R)](
        iq.contiguous(), wt.contiguous(), pk, pos.reshape(-1), sc, int(cap), int(pk.stride(0)), int(sc.stride(0)),
        H=H, D=d, BJ=BJ, DK=32, K=int(k), TAIL=bool(select_tail), num_warps=4,
    )
    return sc


def kpool_rms_rope_update_step(
    val: torch.Tensor,
    gt: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    val_buf: torch.Tensor,
    gt_buf: torch.Tensor,
    pk: torch.Tensor,
    pos: torch.Tensor,
    k: int,
    rope_dim: int,
    rope_base: float,
    eps: float,
) -> None:
    """In-place device-pos Hy4 kpool staging + softmax-pool + RMSNorm + norm-RoPE tail (zero host sync, capture-safe)."""
    d = int(val.shape[-1])
    kpad = triton.next_power_of_2(k)
    half = rope_dim // 2
    assert d > 0 and (d & (d - 1)) == 0 and d <= 256 and kpad <= 32
    assert rope_dim > 0 and rope_dim <= d and (half & (half - 1)) == 0
    ape_c = ape.float().contiguous()
    _kpool_rms_rope_update_step_kernel[(1,)](
        val.reshape(-1).contiguous(),
        gt.reshape(-1).contiguous(),
        ape_c,
        norm_w.float().contiguous(),
        val_buf, gt_buf, pk, pos.reshape(-1),
        val_buf.stride(0), gt_buf.stride(0), ape_c.stride(0), pk.stride(0),
        math.log(float(rope_base)), float(eps),
        K=k, KPAD=kpad, D=d, RD=rope_dim, HALF=half, num_warps=4,
    )


def kpool_rms_rope_update_rows(val: torch.Tensor, gt: torch.Tensor, ape: torch.Tensor, norm_w: torch.Tensor, val_buf: torch.Tensor,
                               gt_buf: torch.Tensor, pk: torch.Tensor, pos: torch.Tensor, k: int, rope_dim: int, rope_base: float, eps: float,
                               val_rec: torch.Tensor | None = None, gt_rec: torch.Tensor | None = None) -> None:
    """kpool_rms_rope_update_step over the T rows of val / gt [T, d] at pos [T], one launch. val_rec / gt_rec [>= T - 1, k, d]: the staging buffers
    after each row but the last (state_iface rewinds to that row)."""
    T, d = val.shape
    kpad = triton.next_power_of_2(k)
    half = rope_dim // 2
    assert d > 0 and (d & (d - 1)) == 0 and d <= 256 and kpad <= 32
    assert rope_dim > 0 and rope_dim <= d and (half & (half - 1)) == 0
    assert pos.numel() == T and (val_rec is None) == (gt_rec is None)
    ape_c, val_c, gt_c = ape.float().contiguous(), val.contiguous(), gt.contiguous()
    rec = val_rec is not None
    vr, gr = (val_rec, gt_rec) if rec else (val_buf, gt_buf)
    _kpool_rms_rope_update_rows_kernel[(1,)](
        val_c, gt_c, ape_c, norm_w.float().contiguous(), val_buf, gt_buf, pk, pos.reshape(-1).contiguous(), vr, gr,
        val_c.stride(0), gt_c.stride(0), val_buf.stride(0), gt_buf.stride(0), ape_c.stride(0), pk.stride(0),
        vr.stride(0) if rec else 0, vr.stride(1) if rec else 0, gr.stride(0) if rec else 0, gr.stride(1) if rec else 0,
        math.log(float(rope_base)), float(eps), T=T, REC=rec, K=k, KPAD=kpad, D=d, RD=rope_dim, HALF=half, num_warps=4,
    )


@triton.jit
def _mla_window_dec_kernel(
    Q, KBUF, POS_ptr, PM, PL, PA,
    sqt, sqh, sk, scale, SP, H, WINDOW,
    BH: tl.constexpr,
    CH: tl.constexpr,
    DA: tl.constexpr,
    DR: tl.constexpr,
    BD: tl.constexpr,
    BV: tl.constexpr,
    SPLIT: tl.constexpr,
):
    """grid (H / BH, SP, T): row t attends [max(0, pos_t - WINDOW + 1), pos_t], split across SP chunks of CH keys."""
    hb = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.program_id(2)
    hh = hb * BH + tl.arange(0, BH)
    hi = tl.load(POS_ptr + t).to(tl.int32) + 1
    ks = tl.maximum(hi - WINDOW, 0) + c * CH + tl.arange(0, CH)
    km = ks < hi
    kk = tl.where(km, ks, 0).to(tl.int64)
    o = (t * H + hh) * SP + c
    tile_part(Q + t * sqt + hh[:, None] * sqh, KBUF, kk, km, sk, KBUF, 0, scale, PM, PL, PA, o, BH, CH, DA, DR, BD, BV, True, False, SPLIT)


def mla_window_decode(q, k_buf, pos, window: int, scale: float, sinks, da: int) -> torch.Tensor:
    """Capture-safe windowed MLA decode for T >= 1 rows: q [T, H, DA+DR], k_buf [CAP, DA+DR], device pos [T] (each row own position) -> [T, H, DA]."""
    T, H, D = q.shape
    DR = D - da
    assert caps.rope_width(DR) and H % 16 == 0 and da % 64 == 0 and window > 0
    pos = pos.reshape(-1)
    qc = q.to(k_buf.dtype).contiguous()
    wmma = _wmma(q)
    if wmma is not None:
        o = wmma.window_decode(qc, k_buf, pos, int(window), scale, sinks, da)
        if o is not None:
            return o.to(q.dtype)
    CH = 64
    SP = max(1, (int(window) + CH - 1) // CH)
    pm, pl, pa = alloc_splits(T, H, SP, da, q.device)
    _mla_window_dec_kernel[(H // 16, SP, T)](
        qc, k_buf, pos, pm, pl, pa, qc.stride(0), qc.stride(1), k_buf.stride(0), float(scale), SP, H, int(window),
        BH=16, CH=CH, DA=da, DR=DR, BD=64, BV=64, SPLIT=k_buf.dtype == torch.bfloat16, num_warps=4)
    return merge_splits(pm, pl, pa, sinks, q.dtype)


def _mla_dec_hip(qc, k_buf, pos, scale, sinks, da, out_dtype, ks=None):
    """gfx11 WMMA split-K path (rocm/kernels/mla_dec_wmma) when it covers the call, else None (Triton path below)."""
    wmma = _wmma(qc)
    if wmma is None:
        return None
    o = wmma.mla_decode(qc, k_buf, pos.reshape(-1), scale, sinks, da, ks=ks)
    return None if o is None else o.to(out_dtype)


def mla_full_q8_in_place(H: int, da: int, dr: int) -> bool:
    """whether the full-context decode reads a q8 latent store (int8 codes + fp16 group scales) in place:
    supported on both CUDA and ROCm via the gfx11 WMMA kernel or the portable Triton Q8 full-decode kernels."""
    from kyojin_core.backends.kpool_mla_op import q8_shape_supported
    return torch.cuda.is_available() and q8_shape_supported(H, da, dr)


def _full_q(q, k_buf, ks):
    """the query operand: the cache dtype for a 16-bit cache, fp16 / bf16 for a q8 store (codes dequantised to the q dtype)"""
    if ks is None:
        return q.to(k_buf.dtype).contiguous()
    return (q if q.dtype in (torch.float16, torch.bfloat16) else q.to(torch.float16)).contiguous()


def _mla_full_triton(
    qc: torch.Tensor,
    k_buf: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None,
    da: int,
    out_dtype: torch.dtype,
    ks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Portable Triton split-K full-context MLA decode (T >= 1, 16-bit or Q8 KV cache) on CUDA & ROCm."""
    from kyojin_core.backends.triton_attn_rows import latent_decode
    return latent_decode(qc, k_buf, pos, scale, sinks, da, out_dtype, ks)


def mla_full_decode(
    q: torch.Tensor,
    k_buf: torch.Tensor,
    pos: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None,
    da: int,
    ks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture-safe full-context unmasked MLA decode for T >= 1 rows: q [T, H, DA+DR], k_buf [CAP, DA+DR], device pos [T] -> [T, H, DA].
    ks: fp16 group scales of a q8 store (k_buf int8 codes), supported in place by both gfx11 WMMA and Triton Q8."""
    from kyojin_core.backends.kpool_mla_op import mla_full_decode_stored

    T, H, D = q.shape
    DR = D - da
    assert caps.rope_width(DR) and H % 16 == 0 and da % 64 == 0
    if ks is not None:
        assert DR % 64 == 0 and caps.rope_width(DR), f"unsupported q8 MLA rope_dim DR={DR}"
    qc = _full_q(q, k_buf, ks)
    kv_fmt = "q8" if ks is not None else str(k_buf.dtype).replace("torch.", "")
    if mla_full_decode_stored(q.device, T, H, da, DR, qc.dtype, kv_fmt) != "triton":
        o = _mla_dec_hip(qc, k_buf, pos, scale, sinks, da, q.dtype, ks)
        if o is not None:
            return o
    return _mla_full_triton(qc, k_buf, pos, scale, sinks, da, q.dtype, ks=ks)


@triton.jit
def _base(ptr):
    """a session's offset from the address table; the table only holds whole 16 bytes (torch_static_store.session_table), 4 elements at least: a load without a
    known divisor is read element by element on AMD"""
    return tl.multiple_of(tl.load(ptr), 4)


@triton.jit
def _swa_pool_stage_kernel(
    KV_ptr, KG_ptr, CAPE_ptr,
    RING_ptr, KVC_ptr, SC_ptr, ENT_ptr,
    RREC_ptr, KREC_ptr, SREC_ptr, POS_ptr, SESS_ptr,
    s_kv0, s_kg0, s_r0, s_kb0, s_sb0, s_rr0, s_kr0, s_sr0, W_CAP,
    T: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    RATIO: tl.constexpr,
    SAVE_REC: tl.constexpr,
    SESS: tl.constexpr = False,
):
    """Capture-safe T-row SWA ring write + optional backup (SAVE_REC) + pool compression for verify rows (T<=8, RATIO==0 or RATIO>=16).
    SESS: grid (.., N), T = 1: row s of KV / KG / POS is session s's, SESS_ptr [N, 5] = the elements from each state pointer to its ring, pool, kvc, sc, ent."""
    if SESS:
        s = tl.program_id(1).to(tl.int64)
        KV_ptr, KG_ptr, POS_ptr, RING_ptr = KV_ptr + s * s_kv0, KG_ptr + s * s_kg0, POS_ptr + s, RING_ptr + _base(SESS_ptr + s * 5)
        if RATIO > 0:
            KVC_ptr, SC_ptr, ENT_ptr = KVC_ptr + _base(SESS_ptr + s * 5 + 2), SC_ptr + _base(SESS_ptr + s * 5 + 3), ENT_ptr + _base(SESS_ptr + s * 5 + 4)
    d0 = tl.program_id(0) * BD
    rd = d0 + tl.arange(0, BD)
    # Phase 1: if any row t hits a pool boundary, compress from untouched prior KVC/SC + read-only KG[0..t] BEFORE mutating KVC/SC.
    if RATIO > 0:
        for t in tl.static_range(T):
            p = tl.load(POS_ptr + t).to(tl.int32)
            if (p % RATIO) == (RATIO - 1):
                rk = tl.arange(0, RATIO)
                t_start = RATIO - 1 - t
                km_prev = rk < t_start
                u_idx = tl.where(km_prev, 0, rk - t_start)
                k_prev = tl.load(KVC_ptr + rk[:, None] * s_kb0 + rd[None, :], mask=km_prev[:, None], other=0.0).to(tl.float32)
                s_prev = tl.load(SC_ptr + rk[:, None] * s_sb0 + rd[None, :], mask=km_prev[:, None], other=0.0).to(tl.float32)
                if T == 1:                                  # one new row: plain row loads (broadcast over the ratio axis)
                    k_cur = tl.load(KG_ptr + rd).to(tl.float32)[None, :]
                    s_cur = tl.load(KG_ptr + D + rd).to(tl.float32)[None, :]
                else:
                    k_cur = tl.load(KG_ptr + u_idx[:, None] * s_kg0 + rd[None, :], mask=~km_prev[:, None], other=0.0).to(tl.float32)
                    s_cur = tl.load(KG_ptr + u_idx[:, None] * s_kg0 + D + rd[None, :], mask=~km_prev[:, None], other=0.0).to(tl.float32)
                k_all = tl.where(km_prev[:, None], k_prev, k_cur)
                s_all = tl.where(km_prev[:, None], s_prev, s_cur)
                ape = tl.load(CAPE_ptr + rk[:, None] * D + rd[None, :]).to(tl.float32)
                tl.store(ENT_ptr + rd, softpool(s_all + ape, k_all))
        if T > 1:                                   # one row: the slot it writes is not among those read above
            tl.debug_barrier()
    # Phase 2: backup old slots (if SAVE_REC) and write all T distinct ring + staging slots.
    for t in tl.static_range(T):
        p = tl.load(POS_ptr + t).to(tl.int32)
        rslot = p % W_CAP
        if SAVE_REC:
            old_kv = tl.load(RING_ptr + rslot * s_r0 + rd)
            tl.store(RREC_ptr + t * s_rr0 + rd, old_kv)
        kv = tl.load(KV_ptr + t * s_kv0 + rd)
        tl.store(RING_ptr + rslot * s_r0 + rd, kv.to(RING_ptr.dtype.element_ty))
        if RATIO > 0:
            slot = p % RATIO
            if SAVE_REC:
                tl.store(KREC_ptr + t * s_kr0 + rd, tl.load(KVC_ptr + slot * s_kb0 + rd))
                tl.store(SREC_ptr + t * s_sr0 + rd, tl.load(SC_ptr + slot * s_sb0 + rd))
            kvc = tl.load(KG_ptr + t * s_kg0 + rd).to(tl.float32)
            sc = tl.load(KG_ptr + t * s_kg0 + D + rd).to(tl.float32)
            tl.store(KVC_ptr + slot * s_kb0 + rd, kvc)
            tl.store(SC_ptr + slot * s_sb0 + rd, sc)


@triton.jit
def _swa_pool_norm_rope_kernel(
    ENT_ptr, CNORM_ptr, FREQS_ptr, POOL_ptr, POS_ptr, SESS_ptr,
    s_p0, eps,
    T: tl.constexpr,
    D: tl.constexpr,
    RATIO: tl.constexpr,
    R2: tl.constexpr,
    L: tl.constexpr,
    SESS: tl.constexpr = False,
):
    """Single-program RMSNorm + YARN RoPE if any row t in [0, T) hit a pool boundary (at most 1 boundary since T<=8 < RATIO>=16).
    SESS: grid (N,), T = 1, one program per session (the table of _swa_pool_stage_kernel)."""
    if SESS:
        s = tl.program_id(0).to(tl.int64)
        POS_ptr, POOL_ptr, ENT_ptr = POS_ptr + s, POOL_ptr + _base(SESS_ptr + s * 5 + 1), ENT_ptr + _base(SESS_ptr + s * 5 + 4)
    hit_p = -1
    for t in tl.static_range(T):
        pt = tl.load(POS_ptr + t).to(tl.int32)
        if (pt % RATIO) == (RATIO - 1):
            hit_p = pt
    if hit_p < 0:
        return
    rd = tl.arange(0, D)
    ent = tl.load(ENT_ptr + rd).to(tl.float32)
    inv = tl.rsqrt(tl.sum(ent * ent, axis=0) / D + eps)
    cn = tl.load(CNORM_ptr + rd).to(tl.float32)
    ent_n = ent * inv * cn
    pool_id = hit_p // RATIO
    tl.store(POOL_ptr + pool_id * s_p0 + rd, ent_n.to(POOL_ptr.dtype.element_ty), mask=rd < L)
    ri = tl.arange(0, R2)
    ev_i = L + 2 * ri
    od_i = L + 2 * ri + 1
    ev = tl.load(ENT_ptr + ev_i).to(tl.float32) * inv * tl.load(CNORM_ptr + ev_i).to(tl.float32)
    od = tl.load(ENT_ptr + od_i).to(tl.float32) * inv * tl.load(CNORM_ptr + od_i).to(tl.float32)
    ang = (pool_id * RATIO).to(tl.float64) * tl.load(FREQS_ptr + ri)
    k_r = tl.floor(ang * (1.0 / 6.283185307179586) + 0.5)
    rr = (ang - k_r * 6.283185307179586).to(tl.float32)
    co = tl.cos(rr)
    si = tl.sin(rr)
    tl.store(POOL_ptr + pool_id * s_p0 + ev_i, (ev * co - od * si).to(POOL_ptr.dtype.element_ty))
    tl.store(POOL_ptr + pool_id * s_p0 + od_i, (ev * si + od * co).to(POOL_ptr.dtype.element_ty))


def swa_pool_update(
    kv: torch.Tensor,
    kg: torch.Tensor | None,
    cape: torch.Tensor | None,
    cnorm: torch.Tensor | None,
    freqs: torch.Tensor | None,
    ring_buf: torch.Tensor,
    kvc_buf: torch.Tensor | None,
    sc_buf: torch.Tensor | None,
    ent_buf: torch.Tensor | None,
    pool: torch.Tensor,
    pos: torch.Tensor,
    window: int,
    ratio: int,
    rope_dim: int,
    eps: float,
    rrec: torch.Tensor | None = None,
    krec: torch.Tensor | None = None,
    srec: torch.Tensor | None = None,
    sess: torch.Tensor | None = None,
) -> None:
    """Capture-safe SWA ring write (T >= 1 rows) + optional verify backup + pool compression (D=128..512, ratio<=256; T > 1 needs ratio >= 16).
    kv [T, D] or [D] for T = 1, kg [T, 2 D], pos [T].
    sess int64 [N, 5]: the rows are one of each of N sessions, whose ring, pool, kvc, sc and ent lie that many elements after the tensors given (bases and table: torch_static_store.session_table)."""
    T, N = int(pos.numel()), 0 if sess is None else int(sess.shape[0])
    D = int(ring_buf.shape[1])
    W_CAP = int(ring_buf.shape[0])
    BD = 32 if ratio >= 64 else 64
    kvc_t = kv.reshape(T, -1).contiguous()
    kg_t = kg.reshape(T, -1).contiguous() if ratio else kvc_t
    T = 1 if N else T
    dummy = ring_buf
    save_rec = rrec is not None and (not ratio or (krec is not None and srec is not None))
    pos_t = pos.reshape(-1).contiguous()
    _swa_pool_stage_kernel[(D // BD, N) if N else (D // BD,)](
        kvc_t, kg_t,
        cape.reshape(-1).contiguous() if ratio else dummy,
        ring_buf,
        kvc_buf if ratio else dummy,
        sc_buf if ratio else dummy,
        ent_buf if ratio else dummy,
        rrec if save_rec else None,                # unused pointers as None: every tensor argument costs launch time (ROCm)
        krec if (save_rec and ratio) else None,
        srec if (save_rec and ratio) else None,
        pos_t, sess,
        kvc_t.stride(0),
        kg_t.stride(0) if ratio else 1,
        ring_buf.stride(0),
        kvc_buf.stride(0) if ratio else 1,
        sc_buf.stride(0) if ratio else 1,
        rrec.stride(0) if save_rec else 1,
        krec.stride(0) if (save_rec and ratio) else 1,
        srec.stride(0) if (save_rec and ratio) else 1,
        W_CAP,
        T=T, D=D, BD=BD, RATIO=int(ratio), SAVE_REC=int(save_rec), SESS=N > 0, num_warps=4,
    )
    if ratio > 0:
        _swa_pool_norm_rope_kernel[(max(N, 1),)](
            ent_buf,
            cnorm.reshape(-1).contiguous(),
            freqs.reshape(-1).contiguous(),
            pool,
            pos_t, sess,
            pool.stride(0),
            float(eps),
            T=T, D=D, RATIO=int(ratio), R2=max(1, int(rope_dim) // 2), L=D - int(rope_dim), SESS=N > 0,
            num_warps=4,
        )


@triton.jit
def _swa_pool_dec_kernel(
    Q, RING, POOL, POS_ptr, SESS_ptr, PM, PL, PA,
    sqt, sqh, sr, sp_str, scale, SP, SP_WIN, SP_POOL, H, W, W_CAP,
    RATIO: tl.constexpr,
    BH: tl.constexpr,
    CH: tl.constexpr,
    DA: tl.constexpr,
    BD: tl.constexpr,
    SPLIT: tl.constexpr,
    SESS: tl.constexpr = False,
):
    """grid (H / BH, SP, T): circular-ring window (chunks < SP_WIN, one tile each) + compressed pool (the others) split-K attention.
    SESS: row t reads the ring and the pool of session t (the table of _swa_pool_stage_kernel)."""
    hb = tl.program_id(0)
    c = tl.program_id(1)
    t = tl.program_id(2)
    if SESS:
        RING, POOL = RING + _base(SESS_ptr + t * 5), POOL + _base(SESS_ptr + t * 5 + 1)
    hh = hb * BH + tl.arange(0, BH)
    qb = Q + t * sqt + hh[:, None] * sqh
    p_cur = tl.load(POS_ptr + t).to(tl.int32)
    m = tl.full((BH,), float("-inf"), tl.float32)
    l = tl.zeros((BH,), tl.float32)
    acc = tl.zeros((BH, DA), tl.float32)
    if c < SP_WIN:
        hi = p_cur + 1
        ks = tl.maximum(hi - W, 0) + c * CH + tl.arange(0, CH)
        km = ks < hi
        kk = tl.where(km, ks % W_CAP, 0).to(tl.int64)
        sc = qk(qb, RING, kk, km, sr, tl.zeros((BH, CH), tl.float32), None, RING, 0, DA, 0, BD, True, False)
        m, p = softmax_tile(tl.where(km[None, :], sc * scale, float("-inf")))
        l = tl.sum(p, 1)
        v = tl.load(RING + kk[:, None] * sr + tl.arange(0, DA)[None, :], mask=km[:, None], other=0.0)
        acc = pv(acc, p, v, SPLIT)
    elif RATIO > 0:
        np_ = (p_cur + 1) // RATIO
        chunk = ((np_ + SP_POOL - 1) // SP_POOL + CH - 1) // CH * CH
        start = (c - SP_WIN) * chunk
        end = tl.minimum(np_, start + chunk)
        for j0 in range(start, end, CH):
            ks = j0 + tl.arange(0, CH)
            km = ks < end
            kk = tl.where(km, ks, 0).to(tl.int64)
            sc = qk(qb, POOL, kk, km, sp_str, tl.zeros((BH, CH), tl.float32), None, POOL, 0, DA, 0, BD, True, False)
            v = tl.load(POOL + kk[:, None] * sp_str + tl.arange(0, DA)[None, :], mask=km[:, None], other=0.0)
            m, l, acc = fold(m, l, acc, tl.where(km[None, :], sc * scale, float("-inf")), v, False, SPLIT)
    o = (t * H + hh) * SP + c
    tl.store(PM + o, m)
    tl.store(PL + o, l)
    tl.store(PA + o[:, None] * DA + tl.arange(0, DA)[None, :], acc)


def swa_pool_decode(
    q: torch.Tensor,
    ring_buf: torch.Tensor,
    pool: torch.Tensor,
    pos: torch.Tensor,
    window: int,
    ratio: int,
    scale: float,
    sinks: torch.Tensor | None,
    sess: torch.Tensor | None = None,
) -> torch.Tensor:
    """Capture-safe SWA circular-ring + compressed-pool decode for T >= 1 rows: q [T, H, D], pos [T] -> [T, H, D]. sess: as swa_pool_update, row t is session t's."""
    T, H, D = q.shape
    CH = 32 if D >= 512 else 64
    SP_WIN = max(1, (int(window) + CH - 1) // CH)
    SP_POOL = 8 if ratio > 0 else 0
    SP = SP_WIN + SP_POOL
    qc = q.to(ring_buf.dtype).contiguous()
    pm, pl, pa = alloc_splits(T, H, SP, D, q.device)
    _swa_pool_dec_kernel[(H // 16, SP, T)](
        qc, ring_buf, pool, pos.reshape(-1).contiguous(), sess, pm, pl, pa, qc.stride(0), qc.stride(1), ring_buf.stride(0), pool.stride(0),
        float(scale), SP, SP_WIN, max(1, SP_POOL), H, int(window), int(ring_buf.shape[0]),
        RATIO=int(ratio), BH=16, CH=CH, DA=D, BD=64, SPLIT=ring_buf.dtype == torch.bfloat16, SESS=sess is not None, num_warps=4, num_stages=1)
    return merge_splits(pm, pl, pa, sinks, q.dtype)


@triton.jit
def _mean_cols(k_new, cols, TAIL, s_t, R: tl.constexpr, RPAD: tl.constexpr):
    """the columns cols of a full block: the mean of its R staged rows, the last one (k_new) from registers"""
    rk = tl.arange(0, RPAD)
    prev = tl.load(TAIL + rk[:, None] * s_t + cols[None, :], mask=(rk < (R - 1))[:, None], other=0.0).to(tl.float32)
    return tl.sum(tl.where(rk[:, None] == (R - 1), k_new[None, :], prev), axis=0) * (1.0 / R)


@triton.jit
def _qsa_update_step_kernel(
    KRAW_ptr, KNORM_ptr, TAIL_ptr, BLK_ptr, POS_ptr,
    s_t0, s_b0, log_base, eps,
    R: tl.constexpr,
    RPAD: tl.constexpr,
    D: tl.constexpr,
    RD: tl.constexpr,
    HALF: tl.constexpr,
    SESS_ptr=None,
    SESS: tl.constexpr = False,
):
    """One program per T=1 QSA staging write; compresses mean + RMSNorm(1+k_norm) + NeoX RoPE into BLK[pos // R] when pos % R == R - 1.
    SESS: program n = row n of KRAW / POS into session n's own ring and blocks, SESS_ptr [N, 2] the fp32 elements from TAIL / BLK to them (session_table)."""
    if SESS:
        n = tl.program_id(0)
        KRAW_ptr, POS_ptr = KRAW_ptr + n * D, POS_ptr + n
        TAIL_ptr, BLK_ptr = TAIL_ptr + tl.multiple_of(tl.load(SESS_ptr + n * 2), 4), BLK_ptr + tl.multiple_of(tl.load(SESS_ptr + n * 2 + 1), 4)
    p = tl.load(POS_ptr).to(tl.int32)
    slot = p % R
    rd = tl.arange(0, D)
    kr = tl.load(KRAW_ptr + rd).to(tl.float32)
    tl.store(TAIL_ptr + slot * s_t0 + rd, kr)
    if slot == R - 1:
        mean_k = _mean_cols(kr, rd, TAIL_ptr, s_t0, R, RPAD)
        inv = tl.math.rsqrt(tl.sum(mean_k * mean_k, axis=0) * (1.0 / D) + eps)
        kw = tl.load(KNORM_ptr + rd).to(tl.float32)
        kn = mean_k * inv * (1.0 + kw)
        blk_id = p // R
        dst = BLK_ptr + blk_id * s_b0
        tl.store(dst + rd, kn, mask=(rd >= RD))

        rh = tl.arange(0, HALF)
        kr0 = tl.load(KRAW_ptr + rh).to(tl.float32)
        kr1 = tl.load(KRAW_ptr + rh + HALF).to(tl.float32)
        m0 = _mean_cols(kr0, rh, TAIL_ptr, s_t0, R, RPAD)
        m1 = _mean_cols(kr1, rh + HALF, TAIL_ptr, s_t0, R, RPAD)
        x0 = m0 * inv * (1.0 + tl.load(KNORM_ptr + rh).to(tl.float32))
        x1 = m1 * inv * (1.0 + tl.load(KNORM_ptr + rh + HALF).to(tl.float32))
        c, s = rope_cs(rh, (blk_id * R).to(tl.float32), log_base, RD)
        y0, y1 = rot(x0, x1, c, s)
        tl.store(dst + rh, y0)
        tl.store(dst + rh + HALF, y1)


def qsa_update_step(
    k_raw: torch.Tensor,
    k_norm: torch.Tensor,
    tail_k: torch.Tensor,
    blk_k: torch.Tensor,
    pos: torch.Tensor,
    r: int,
    rope_dim: int,
    rope_base: float,
    eps: float,
    sess: torch.Tensor | None = None,
) -> None:
    """In-place device-pos QSA staging + block-mean compression with NeoX RoPE (zero host sync, capture-safe).
    sess: one row of each of N sessions, k_raw [N, D], pos [N]; tail_k / blk_k the bases and sess the table of torch_static_store.session_table."""
    d = int(k_raw.shape[-1])
    rpad = triton.next_power_of_2(r)
    half = rope_dim // 2
    assert d > 0 and (d & (d - 1)) == 0 and d <= 256 and rpad <= 32
    assert rope_dim > 0 and rope_dim <= d and (half & (half - 1)) == 0
    _qsa_update_step_kernel[(1 if sess is None else sess.shape[0],)](
        k_raw.reshape(-1).contiguous(),
        k_norm.reshape(-1).contiguous(),
        tail_k, blk_k, pos.reshape(-1),
        tail_k.stride(0), blk_k.stride(0),
        float(math.log(rope_base)), float(eps),
        R=r, RPAD=rpad, D=d, RD=rope_dim, HALF=half, SESS_ptr=sess, SESS=sess is not None, num_warps=4,
    )


@triton.jit
def _gqa_sparse_dec_kernel(
    Q, KBUF, VBUF, TOP_P, VALID_P, POS, PM, PL, PA,
    sq_t, sq_h, sk_h, sk_p, sv_h, sv_p, scale, H, SP, N_TOP, N_POOL_CHUNKS,
    GRP: tl.constexpr,
    BG: tl.constexpr,
    KPOOL: tl.constexpr,
    PPC: tl.constexpr,
    CH: tl.constexpr,
    D: tl.constexpr,
    SELECT_TAIL: tl.constexpr,
    SESS_ptr=None,
    SESS: tl.constexpr = False,
):
    """grid (n_kv, SP, T): chunks 0..N_POOL_CHUNKS-1 score the selected blocks, the last one the current tail.
    SESS: row t reads session t's own store, SESS_ptr [T, 3] = the elements from KBUF / VBUF to it (session_table), its rows a kv head."""
    kvh = tl.program_id(0).to(tl.int64)       # kvh * sk_h: n_kv * cap * D passes 2^31 at long context
    c = tl.program_id(1)
    t = tl.program_id(2)
    if SESS:
        KBUF, VBUF = KBUF + tl.multiple_of(tl.load(SESS_ptr + t * 3), 8), VBUF + tl.multiple_of(tl.load(SESS_ptr + t * 3 + 1), 8)
        sk_h = tl.load(SESS_ptr + t * 3 + 2) * D
        sv_h = sk_h
    gl = tl.arange(0, BG)
    gm = gl < GRP
    hh = kvh * GRP + gl
    km, kk = _blk_sel(TOP_P, VALID_P, POS, c, tl.arange(0, CH), t * N_TOP, t, N_TOP, N_POOL_CHUNKS, KPOOL, PPC, SELECT_TAIL)
    rd = tl.arange(0, D)
    o = (t * H + hh) * SP + c
    if tl.sum(km.to(tl.int32), 0) == 0:                        # no block in this chunk (a short conversation under a large budget): an idle split
        tl.store(PM + o, tl.full([BG], float("-inf"), tl.float32), mask=gm)
    else:
        qd = tl.load(Q + t * sq_t + hh[:, None] * sq_h + rd[None, :], mask=gm[:, None], other=0.0).to(KBUF.dtype.element_ty)   # q cast in registers (no host cast launch)
        kd = tl.load(KBUF + kvh * sk_h + kk[None, :] * sk_p + rd[:, None], mask=km[None, :], other=0.0)
        m, p = softmax_tile(tl.where(km[None, :], tl.dot(qd, kd) * scale, float("-inf")))
        tl.store(PM + o, m, mask=gm)
        tl.store(PL + o, tl.sum(p, 1), mask=gm)
        vd = tl.load(VBUF + kvh * sv_h + kk[:, None] * sv_p + rd[None, :], mask=km[:, None], other=0.0)
        tl.store(PA + o[:, None] * D + rd[None, :], tl.dot(p.to(vd.dtype), vd), mask=gm[:, None])


def gqa_sparse_decode(q, k_buf, v_buf, top_p, valid_p, pos, kpool: int, select_tail: bool, scale: float, out=None, num_warps: int = 4, sess=None, n_kv=None) -> torch.Tensor:
    """Capture-safe sparse GQA decode for T >= 1 rows: q [T, H, D] (any float dtype), k_buf / v_buf [n_kv, CAP, D], top_p / valid_p [T, N_TOP],
    pos [T] -> [T, H, D] in q's dtype (written into `out` [T, H, D] contiguous when given).
    sess [T, 3]: row t is session t's, k_buf / v_buf the bases (torch_static_store.session_table) of stores of their own lengths."""
    T, H, D = q.shape
    n_kv = n_kv or k_buf.shape[0]
    grp = H // n_kv
    assert H % n_kv == 0 and caps.tile_width(D) and kpool > 0 and (kpool & (kpool - 1)) == 0 and kpool <= 64
    BG = max(16, triton.next_power_of_2(grp))
    CH = 64
    PPC = CH // kpool
    tp = top_p.reshape(T, -1).contiguous()
    vp = valid_p.reshape(T, -1)
    vp = (vp.view(torch.int8) if vp.dtype == torch.bool else vp.to(torch.int8)).contiguous()   # bool bytes read as int8: no cast launch
    n_top = int(tp.shape[1])
    n_pool_chunks = max(1, (n_top + PPC - 1) // PPC) if n_top > 0 else 0
    SP = n_pool_chunks + 1
    qc = q.contiguous()
    pm, pl, pa = alloc_splits(T, H, SP, D, q.device)
    _gqa_sparse_dec_kernel[(n_kv, SP, T)](
        qc, k_buf, v_buf, tp, vp, pos.reshape(-1), pm, pl, pa, qc.stride(0), qc.stride(1), k_buf.stride(0), k_buf.stride(1),
        v_buf.stride(0), v_buf.stride(1), float(scale), H, SP, n_top, n_pool_chunks,
        GRP=grp, BG=BG, KPOOL=kpool, PPC=PPC, CH=CH, D=D, SELECT_TAIL=select_tail, SESS_ptr=sess, SESS=sess is not None, num_warps=num_warps)
    return merge_splits(pm, pl, pa, None, q.dtype, out=out)


@triton.jit
def _kpool_pf_score_mm_kernel(AH, AL, BH, BL, WT, SC, T, P, start, H: tl.constexpr, D: tl.constexpr, KP: tl.constexpr, TAIL: tl.constexpr,
                              TB: tl.constexpr, BP: tl.constexpr, BD: tl.constexpr, MODE: tl.constexpr):
    """GEMM form of the k-pool scorer: rows m = t * H + h of A = iq [T * H, D] against B = pk [P, D], epilogue relu * WT[m] summed over the
    H rows of each token -> SC [T, P] fp32 (-inf where invisible). TB tokens per tile (TB * H rows), K loop in BD columns.
    MODE 1: fp32 operands (AH, BH), ieee dot. MODE 2: fp32 operands split into fp16 hi (AH, BH) + lo (AL, BL) parts (power-of-two pre-scaled by the
    caller, the scale folded into WT), three fp16 dots hi.hi + lo.hi + hi.lo with fp32 accumulation."""
    pp = tl.program_id(0)                                                   # key groups fastest: consecutive programs share the A rows
    pt = tl.program_id(1)
    BM: tl.constexpr = TB * H
    t = pt * TB + tl.arange(0, TB)
    p = pp * BP + tl.arange(0, BP)
    tm = t < T
    out = SC + t[:, None].to(tl.int64) * P + p[None, :]
    om = tm[:, None] & (p[None, :] < P)
    pmax = start + tl.minimum(pt * TB + TB - 1, T - 1)
    first_end = pp * BP * KP + (KP - 1)
    if TAIL:
        skip = first_end >= pmax
    else:
        skip = first_end > pmax
    if skip:
        tl.store(out, tl.full([TB, BP], float("-inf"), dtype=tl.float32), mask=om)
    else:
        m = pt * BM + tl.arange(0, BM)
        mm = m < T * H
        acc = tl.zeros([BM, BP], dtype=tl.float32)
        for d0 in range(0, D, BD):
            dd = d0 + tl.arange(0, BD)
            ao = m[:, None].to(tl.int64) * D + dd[None, :]
            bo = p[None, :].to(tl.int64) * D + dd[:, None]
            a = tl.load(AH + ao, mask=mm[:, None], other=0.0)
            b = tl.load(BH + bo, mask=p[None, :] < P, other=0.0)
            if MODE == 1:
                acc = tl.dot(a, b, acc, input_precision="ieee")
            else:
                al = tl.load(AL + ao, mask=mm[:, None], other=0.0)
                bl = tl.load(BL + bo, mask=p[None, :] < P, other=0.0)
                acc = tl.dot(a, b, acc)
                acc = tl.dot(al, b, acc)
                acc = tl.dot(a, bl, acc)
        w = tl.load(WT + m, mask=mm, other=0.0)
        sc = tl.sum(tl.reshape(tl.maximum(acc, 0.0) * w[:, None], [TB, H, BP]), axis=1)
        pos = start + t
        gend = p * KP + (KP - 1)
        if TAIL:
            vis = gend[None, :] < pos[:, None]
        else:
            vis = gend[None, :] <= pos[:, None]
        tl.store(out, tl.where(vis, sc, float("-inf")), mask=om)


@triton.jit
def _split16_kernel(X, S, HI, LO, N, BLOCK: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(X + o, mask=m, other=0.0)
    xs = x * tl.load(S)
    hi = xs.to(tl.float16)
    tl.store(HI + o, hi, mask=m)
    tl.store(LO + o, (xs - hi.to(tl.float32)).to(tl.float16), mask=m)


def _split16(x):
    """fp32 x -> (hi, lo, s): fp16 parts of x * s, s a power of two putting max |x * s| near 2^14; hi + lo == x * s to ~2^-22 relative.
    No host sync, one pass: the scale comes from a device-side amax (aminmax, no |x| temporary; float64 frexp
    so s is the same power of two as the host math) and one Triton kernel writes hi and lo. Returns (hi, lo, s) with s a 0-d fp32 tensor
    (power of two, exact in fp32): every caller multiplies/divides by it only through tensor math."""
    x = x.contiguous()
    n = x.numel()
    hi = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    lo = torch.empty_like(hi)
    if n == 0:
        return hi, lo, torch.ones((), dtype=torch.float32, device=x.device)
    mn, mx = torch.aminmax(x)
    amax = torch.maximum(mx, -mn).double()
    ok = (amax > 0) & torch.isfinite(amax)
    e = torch.frexp(16384.0 / torch.where(ok, amax, torch.ones_like(amax))).exponent    # v = m * 2^e, m in [0.5, 1): floor(log2 v) = e - 1
    s = torch.where(ok, torch.ldexp(torch.ones_like(amax), e - 1), torch.ones_like(amax)).float()
    BLOCK = 4096
    _split16_kernel[(triton.cdiv(n, BLOCK),)](x, s, hi, lo, n, BLOCK=BLOCK, num_warps=4)
    return hi, lo, s


def kpool_pf_scores_f32(iq, pk, wt, start: int, kpool: int, tail: bool, mode: str = "split", tb: int = 4, bp: int = 64, bd: int = 32, nw: int = 4):
    """fp32-grade k-pool scores of T prefill rows: iq [T, H, d] fp32, pk [P, d] fp32, wt [T, H] fp32 -> sc [T, P] fp32 (-inf where invisible),
    no [T * H, P] temporary. mode 'split' (fp16 hi/lo WMMA x3, ~2^-22 relative products) or 'ieee' (fp32 FMA dot). Maths: the fp32 einsum of
    graph/kpool_block.buffered (relu(iq . pk) * wt summed over heads)."""
    T, H, d = iq.shape
    P = pk.shape[0]
    sc = torch.empty(T, P, dtype=torch.float32, device=iq.device)
    a, b = iq.float().reshape(T * H, d).contiguous(), pk.float().contiguous()
    w = wt.float().contiguous()
    al = bl = None
    if mode == "split":
        a, al, sa = _split16(a)
        b, bl, sb = _split16(b)
        w = (w / sa) / sb                                          # exact: powers of two; relu(x * c) = c * relu(x) for c > 0
    m = 2 if mode == "split" else 1
    _kpool_pf_score_mm_kernel[(triton.cdiv(P, bp), triton.cdiv(T, tb))](a, al if m == 2 else a, b, bl if m == 2 else b, w, sc, T, P, int(start),
                                                                        H=H, D=d, KP=int(kpool), TAIL=int(bool(tail)), TB=tb, BP=bp, BD=bd,
                                                                        MODE=m, num_warps=nw)
    return sc


@triton.jit
def _kpool_topn_kernel(S, V, I, OK, P, n, s_row, BP: tl.constexpr):
    """row r of the k-pool scores [R, P] -> its n largest: values descending, ties to the lower block id (the order torch.topk(sorted=True) returns
    for distinct scores), ids as int64, ok = isfinite(value). One program per row, n argmax passes over the row held in registers."""
    r = tl.program_id(0)
    offs = tl.arange(0, BP)
    x = tl.load(S + r * s_row + offs, mask=offs < P, other=float("-inf"))
    taken = offs < 0
    for j in range(n):
        m = tl.max(tl.where(taken, float("-inf"), x), 0)
        idx = tl.min(tl.where((x == m) & (~taken), offs, BP), 0)           # lower id first; a taken slot is never picked again (all -inf rows stay distinct)
        tl.store(V + r * n + j, m)
        tl.store(I + r * n + j, idx.to(tl.int64))
        tl.store(OK + r * n + j, (m > float("-inf")).to(tl.uint8))
        taken = taken | (offs == idx)


def kpool_topn_ok(sc: torch.Tensor, n: int) -> bool:
    return (sc.is_cuda and sc.dim() == 2 and sc.dtype in (torch.float32, torch.float16, torch.bfloat16) and 0 < n <= min(64, sc.shape[1]) and sc.shape[1] <= 8192
            and sc.stride(1) == 1 and sc.shape[0] <= 64)


_ROW_IDS = {}


def _row_ids(R: int, P: int, device) -> torch.Tensor:
    """[R, P] int64 0..P-1 per row, built once per (R, P, device) and kept (read-only: safe inside CUDA graphs)"""
    key = (R, P, device)
    t = _ROW_IDS.get(key)
    if t is None:
        t = _ROW_IDS[key] = torch.arange(P, dtype=torch.int64, device=device).expand(R, P).contiguous()
    return t


def kpool_topn(sc: torch.Tensor, n: int):
    """(top_v, top_p, valid_p) of `sc.topk(n, dim=1)` + `isfinite(top_v)` (n == P: the row itself as a set, see below) in ONE launch (the stock path is gatherTopK + radixSort + isfinite per
    indexer layer, ~35 us each on a 3090); outside the kernel contract (prompt rows) torch_topk.top_ids: the same picks, in its own order. Capture-safe (no host sync)."""
    if sc.is_cuda and sc.dim() == 2 and n == sc.shape[1] and sc.stride(1) == 1:
        # the whole row is selected (the static capacity is below the top-n): the consumers read (ids, ok) as a SET (block mask), so no ordering
        # pass is needed: ids ascending (cached, no launch), ok = isfinite(score)
        return sc, _row_ids(sc.shape[0], n, sc.device), torch.isfinite(sc)
    if not kpool_topn_ok(sc, n):
        if sc.is_cuda and sc.dim() == 2 and 0 < n <= min(1024, sc.shape[1]) and sc.shape[1] <= 8192:
            from kyojin_core.backends import caps as _caps
            if 0 < sc.shape[0] <= (64 if sc.shape[1] >= _caps.build().topn_select_rows else 16):
                from kyojin_core.ext import portable_glue as _pg
                hit = _pg.try_portable_topn(sc, n)
                if hit is not None:
                    return hit
        from kyojin_core.backends.torch_topk import top_ids
        top_p = top_ids(sc, n)
        top_v = sc.gather(1, top_p)
        return top_v, top_p, torch.isfinite(top_v)
    R, P = sc.shape
    v = torch.empty((R, n), dtype=sc.dtype, device=sc.device)
    i = torch.empty((R, n), dtype=torch.int64, device=sc.device)
    ok = torch.empty((R, n), dtype=torch.bool, device=sc.device)
    _kpool_topn_kernel[(R,)](sc, v, i, ok.view(torch.uint8), P, n, sc.stride(0), BP=triton.next_power_of_2(P), num_warps=4 if P > 1024 else 1)
    return v, i, ok
