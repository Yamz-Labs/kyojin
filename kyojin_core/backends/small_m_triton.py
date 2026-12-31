"""Triton small-M (decode / verify, M <= 16 rows) batched GEMV: out[b] = x[b] @ w[b] for fp16 x / w (fp32 accumulate, fp16 out) with arbitrary w strides.
hipBLASLt / rocBLAS pick a 128x128 tile for these shapes (M = 1..4) and run ~4x slower than the weight bytes need; this kernel streams w once.
Pure Triton (CUDA + ROCm), keyed by op + shapes only. Parity oracle = torch.bmm."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

MAX_M = 16


@triton.jit
def _bmm_sm_k(x_ptr, w_ptr, o_ptr, M, K, N, sxb, sxm, sxk, swb, swk, swn, sob, som, son, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    n0 = tl.program_id(1) * BN
    rm = tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + b * sxb + rm[:, None] * sxm + rk[None, :] * sxk, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + b * swb + rk[:, None] * swk + rn[None, :] * swn, mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc = tl.dot(x, w, acc)
    tl.store(o_ptr + b * sob + rm[:, None] * som + rn[None, :] * son, acc.to(o_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def _cfg(K: int, kcont: bool):
    """(BN, BK, warps) per weight streaming order, from the cold (8 rotating weight copies) sweep on gfx1151: k-contiguous weights want a long k tile and a narrow n tile"""
    if kcont:
        return (16, 256, 2) if K >= 384 else (32, 128, 2)
    return (128, 32, 2) if K >= 384 else (128, 32, 4)


def bmm_small_m(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [B, M, K] fp16, w [B, K, N] fp16 (any strides) -> [B, M, N] fp16"""
    B, M, K = x.shape
    N = w.shape[2]
    BN, BK, warps = _cfg(K, w.stride(1) == 1 and w.stride(2) != 1)
    o = torch.empty((B, M, N), dtype=x.dtype, device=x.device)
    _bmm_sm_k[(B, triton.cdiv(N, BN))](x, w, o, M, K, N, *x.stride(), *w.stride(), *o.stride(), BN=BN, BK=BK, BM=16, num_warps=warps)
    return o


@triton.jit
def _bmm_q8_k(x_ptr, q_ptr, s_ptr, o_ptr, M, K, N, sxb, sxm, sxk, sob, som, son, BN: tl.constexpr, BK: tl.constexpr, BM: tl.constexpr,
              KN: tl.constexpr, BF16: tl.constexpr = False):
    b = tl.program_id(0).to(tl.int64)
    n0 = tl.program_id(1) * BN
    rm = tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    nb = K // 32
    qb = q_ptr + b * N * K
    sb = s_ptr + b * N * nb
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):                                                    # BK divides K (a multiple of 32)
        rk = k0 + tl.arange(0, BK)
        rj = k0 // 32 + tl.arange(0, BK // 32)
        x = tl.load(x_ptr + b * sxb + rm[:, None] * sxm + rk[None, :] * sxk, mask=rm[:, None] < M, other=0.0).to(tl.bfloat16 if BF16 else tl.float16)
        if KN:                                                                    # [K, N] blocks (n contiguous): no transpose before the dot
            q = tl.load(qb + rk[:, None] * N + rn[None, :], mask=rn[None, :] < N, other=0)
            sc = tl.load(sb + rj[:, None] * N + rn[None, :], mask=rn[None, :] < N, other=0.0).to(tl.float32)
            w = tl.reshape(tl.reshape(q.to(tl.float32), (BK // 32, 32, BN)) * sc[:, None, :], (BK, BN)).to(tl.bfloat16 if BF16 else tl.float16)
            acc = tl.dot(x, w, acc)
        else:
            q = tl.load(qb + rn[:, None] * K + rk[None, :], mask=rn[:, None] < N, other=0)
            sc = tl.load(sb + rn[:, None] * nb + rj[None, :], mask=rn[:, None] < N, other=0.0).to(tl.float32)
            w = tl.reshape(tl.reshape(q.to(tl.float32), (BN, BK // 32, 32)) * sc[:, :, None], (BN, BK)).to(tl.bfloat16 if BF16 else tl.float16)
            acc = tl.dot(x, tl.trans(w), acc)
    if BF16:
        tl.store(o_ptr + b * sob + rm[:, None] * som + rn[None, :] * son, acc.to(o_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))
    else:
        tl.store(o_ptr + b * sob + rm[:, None] * som + rn[None, :] * son, acc.to(tl.float16).to(o_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def q8_blocks(w: torch.Tensor, kn: bool = True, lossy: bool = False):
    """w [B, N, K] (K % 32 == 0) -> Q8_0 blocks of 32 along K (q int8, s fp16 = amax / 127).
    lossy=False (default): only returns blocks that give back w's fp16 copy (w.half(), the absorb weight the fp16 bmm reads) EXACTLY:
    fp16(q * s) == w.half() for every value, else None.
    lossy=True: standard max-abs Q8_0 quantization (int8 in [-127, 127], fp16 scale = amax / 127) for any finite floating weight.
    kn: stored q [B, K, N], s [B, K / 32, N] (n contiguous, the faster read); else [B, N, K] / [B, N, K / 32]."""
    B, N, K = w.shape
    if K % 32 or not w.is_floating_point():
        return None
    if lossy:
        v = w.float().reshape(B, N, K // 32, 32)
        if not bool(torch.isfinite(v).all()):
            return None
        s = (v.abs().amax(-1).double() / 127.0).to(torch.float16)
        if not bool(torch.isfinite(s).all()):
            return None
        sf = s.float()[..., None]
        if not bool(torch.isfinite((127.0 * sf).half()).all()):
            return None
        q = torch.where(sf > 0, torch.round(v.double() / torch.where(sf > 0, sf, 1.0).double()), 0.0).clamp_(-127, 127).to(torch.int8).reshape(B, N, K)
        if kn:
            return q.transpose(1, 2).contiguous(), s.transpose(1, 2).contiguous()
        return q.contiguous(), s.contiguous()
    t = w.to(torch.float16).reshape(B, N, K // 32, 32)
    v = t.float()
    s0 = (v.abs().amax(-1).double() / 127).to(torch.float16)                         # fp64 division: correctly rounded on every device
    s = q = done = None
    for step in (0, -1, 1):                                                         # fp16 rounding of the values can move amax / 127 one ulp off the stored scale
        c = (s0.view(torch.int16) + step).view(torch.float16) if step else s0           # (s0 > 0: its fp16 neighbours, by bit pattern)
        cf = c.float()[..., None]
        cq = torch.where(cf > 0, torch.round(v.double() / torch.where(cf > 0, cf, 1.0).double()), 0.0).clamp_(-127, 127).float()
        ok = ((cq * cf).to(torch.float16) == t).all(-1)                                # the value the kernel rebuilds: (q * s) in fp32, rounded to fp16
        if s is None:
            s, q, done = c.clone(), cq, ok
            continue
        new = ok & ~done
        s = torch.where(new, c, s)
        q = torch.where(new[..., None], cq, q)
        done = done | ok
        if bool(done.all()):
            break
    if not bool(done.all()):
        return None
    q = q.to(torch.int8).reshape(B, N, K)
    if kn:
        return q.transpose(1, 2).contiguous(), s.transpose(1, 2).contiguous()
    return q.contiguous(), s.contiguous()


def bmm_small_m_q8(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, out_dtype=None) -> torch.Tensor:
    """x [B, M, K] (fp16 / fp32, any strides, rounded to fp16 like bmm_small_m's input), (q, s) = q8_blocks of the [B, N, K] weight (either layout) ->
    x @ w^T [B, M, N] rounded to fp16 (bmm_small_m's result), returned in out_dtype (default x.dtype): ~0.53 x the bytes of the fp16 copy"""
    B, M, K = x.shape
    kn = s.shape[1] * 32 == K                                                      # [B, K / 32, N] scales: the n-contiguous layout
    N = q.shape[2] if kn else q.shape[1]
    dt = out_dtype or x.dtype
    o = torch.empty((B, M, N), dtype=dt, device=x.device)
    BN, BK, warps = _Q8_CFG
    while K % BK:                                                                  # K % 32 == 0: halve to a divisor
        BK //= 2
    _bmm_q8_k[(B, triton.cdiv(N, BN))](x, q, s, o, M, K, N, *x.stride(), *o.stride(), BN=BN, BK=BK, BM=16, KN=kn,
                                      BF16=(x.dtype == torch.bfloat16 or dt == torch.bfloat16), num_warps=warps)
    return o


_Q8_CFG = (64, 32, 2)                                                              # cold sweep on gfx1151 (MLA k_b / v_b, 1-4 rows): n-contiguous blocks, one block per k step
