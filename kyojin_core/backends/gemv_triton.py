"""Skinny (decode, T <= MT) grouped GEMV that reads the weight in place at full memory width: y[t, g*R + r] = sum_k x[t, g*K + k] * w[g*R + r, k].
No tensor cores, no hi/lo split: fp32 FMA on the raw weight (bf16 / fp16 / fp32 / fp8 e4m3fn bytes), several rows per program, K split in wide vector loads.
Used by group_linear (o_group projection, fp8) and the router logits (bf16 weight, fp32 stream) on CUDA and ROCm (Triton)."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends import caps as _caps


@triton.jit
def _fp8(b):
    b = b.to(tl.int32)
    mag = ((b & 0x7F) << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    return tl.where((b & 0x80) != 0, -mag, mag)


@triton.jit
def _gemv_k(x_ptr, w_ptr, s_ptr, y_ptr, K, R, G, KB, SC: tl.constexpr, FP8: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)
    g = tl.program_id(1)
    t = tl.program_id(2).to(tl.int64)
    n = pn * BN + tl.arange(0, BN)
    nm = n < R
    wb = w_ptr + (g * R + n).to(tl.int64)[:, None] * K
    xb = x_ptr + t * G * K + g.to(tl.int64) * K
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        km = k < K
        x = tl.load(xb + k, mask=km, other=0.0).to(tl.float32)
        w = tl.load(wb + k[None, :], mask=nm[:, None] & km[None, :], other=0)
        if FP8:
            w = _fp8(w)
            if SC:                                               # 128 x 128 block scale grid [rows/128, K/128] of the whole [G*R, K] weight
                w = w * tl.load(s_ptr + ((g * R + n) // 128).to(tl.int64)[:, None] * KB + (k // 128)[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        acc += w.to(tl.float32) * x[None, :]
    y = tl.sum(acc, axis=1)
    tl.store(y_ptr + t * G * R + (g * R + n), y.to(y_ptr.dtype.element_ty), mask=nm)


@triton.jit
def _gemv_mk(x_ptr, w_ptr, s_ptr, y_ptr, T, K, R, G, KB, SC: tl.constexpr, FP8: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TT: tl.constexpr):
    """Multi-row variant: one program per (row tile, group) loads each weight tile (and scale tile) ONCE and accumulates all T rows (TT = T padded to a power of 2)."""
    pn = tl.program_id(0)
    g = tl.program_id(1)
    t = tl.arange(0, TT).to(tl.int64)
    tm = t < T
    n = pn * BN + tl.arange(0, BN)
    nm = n < R
    wb = w_ptr + (g * R + n).to(tl.int64)[:, None] * K
    xb = x_ptr + t[:, None] * G * K + g.to(tl.int64) * K
    acc = tl.zeros((TT, BN, BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        km = k < K
        x = tl.load(xb + k[None, :], mask=tm[:, None] & km[None, :], other=0.0).to(tl.float32)
        w = tl.load(wb + k[None, :], mask=nm[:, None] & km[None, :], other=0)
        if FP8:
            w = _fp8(w)
            if SC:
                w = w * tl.load(s_ptr + ((g * R + n) // 128).to(tl.int64)[:, None] * KB + (k // 128)[None, :], mask=nm[:, None] & km[None, :], other=0.0)
        acc += w.to(tl.float32)[None, :, :] * x[:, None, :]
    y = tl.sum(acc, axis=2)
    tl.store(y_ptr + t[:, None] * G * R + (g * R + n)[None, :], y.to(y_ptr.dtype.element_ty), mask=tm[:, None] & nm[None, :])


@triton.jit
def _round16(v, R: tl.constexpr):
    """fp32 v rounded through bf16 (R 1) or fp16 (R 2) and back; R 0: unchanged"""
    if R == 1:
        return v.to(tl.bfloat16).to(tl.float32)
    elif R == 2:
        return v.to(tl.float16).to(tl.float32)
    else:
        return v


@triton.jit
def _half_sat_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    v = tl.load(x_ptr + o, mask=m, other=0.0).to(tl.float32)
    v = tl.where(v > 65504.0, 65504.0, tl.where(v < -65504.0, -65504.0, v))            # a NaN stays one, as in torch's clamp
    tl.store(y_ptr + o, v.to(tl.float16), mask=m)


def half_sat(x: torch.Tensor) -> torch.Tensor:
    """x.float().clamp(-65504, 65504).to(fp16), contiguous, in one launch; fp16 x: as it is"""
    if x.dtype == torch.float16:
        return x.contiguous()
    if not _caps.on_accel(x):
        return x.float().clamp(-65504.0, 65504.0).to(torch.float16).contiguous()
    x = x.contiguous()
    y = torch.empty_like(x, dtype=torch.float16)
    _half_sat_k[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), BLOCK=1024, num_warps=4)
    return y


@triton.jit
def _gemv_1row(x_ptr, w_ptr, s_ptr, y_ptr, T: tl.constexpr, K, R, G, KB, SC: tl.constexpr, FP8: tl.constexpr, BK: tl.constexpr,
               XR: tl.constexpr = 0, XC: tl.constexpr = 0, BIAS: tl.constexpr = False):
    """One output row per program, wide contiguous K burst (BK = 2048..4096) with statically unrolled vector accumulators
    for T <= 8: eliminates multi-row DRAM page conflicts, [T, BN, BK] VGPR spill, and per-step cross-warp tl.sum barriers
    on gfx1151 (tl.sum is hoisted out of the k0 loop and reduced once per row after the loop).
    One BK and one warp count at every T: a row has the bits it has alone. The third grid axis takes T more rows of x each.
    XR: x rounded on load; XC: the sum rounded before the store; BIAS: fp values [G * R] in s_ptr, added to the fp32 sum."""
    n = tl.program_id(0)
    g = tl.program_id(1)
    row = g.to(tl.int64) * R + n
    wb = w_ptr + row * K
    stride_x = tl.full((), G, tl.int64) * K
    stride_y = tl.full((), G, tl.int64) * R
    t0 = tl.program_id(2).to(tl.int64) * T
    xb = x_ptr + t0 * stride_x + g.to(tl.int64) * K
    yb = y_ptr + t0 * stride_y + row
    a0 = tl.zeros((BK,), dtype=tl.float32)
    if T > 1:
        a1 = tl.zeros((BK,), dtype=tl.float32)
    if T > 2:
        a2 = tl.zeros((BK,), dtype=tl.float32)
    if T > 3:
        a3 = tl.zeros((BK,), dtype=tl.float32)
    if T > 4:
        a4 = tl.zeros((BK,), dtype=tl.float32)
    if T > 5:
        a5 = tl.zeros((BK,), dtype=tl.float32)
    if T > 6:
        a6 = tl.zeros((BK,), dtype=tl.float32)
    if T > 7:
        a7 = tl.zeros((BK,), dtype=tl.float32)
    s_row = (row // 128) * KB
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        km = k < K
        w = tl.load(wb + k, mask=km, other=0)
        if FP8:
            wf = _fp8(w)
            if SC:
                wf = wf * tl.load(s_ptr + s_row + (k // 128), mask=km, other=0.0)
        else:
            wf = w.to(tl.float32)
        a0 += wf * _round16(tl.load(xb + 0 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 1:
            a1 += wf * _round16(tl.load(xb + 1 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 2:
            a2 += wf * _round16(tl.load(xb + 2 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 3:
            a3 += wf * _round16(tl.load(xb + 3 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 4:
            a4 += wf * _round16(tl.load(xb + 4 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 5:
            a5 += wf * _round16(tl.load(xb + 5 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 6:
            a6 += wf * _round16(tl.load(xb + 6 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
        if T > 7:
            a7 += wf * _round16(tl.load(xb + 7 * stride_x + k, mask=km, other=0.0).to(tl.float32), XR)
    b = 0.0
    if BIAS:
        b = tl.load(s_ptr + row).to(tl.float32)
    tl.store(yb + 0 * stride_y, _round16(tl.sum(a0, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 1:
        tl.store(yb + 1 * stride_y, _round16(tl.sum(a1, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 2:
        tl.store(yb + 2 * stride_y, _round16(tl.sum(a2, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 3:
        tl.store(yb + 3 * stride_y, _round16(tl.sum(a3, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 4:
        tl.store(yb + 4 * stride_y, _round16(tl.sum(a4, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 5:
        tl.store(yb + 5 * stride_y, _round16(tl.sum(a5, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 6:
        tl.store(yb + 6 * stride_y, _round16(tl.sum(a6, axis=0) + b, XC).to(y_ptr.dtype.element_ty))
    if T > 7:
        tl.store(yb + 7 * stride_y, _round16(tl.sum(a7, axis=0) + b, XC).to(y_ptr.dtype.element_ty))


def row_tile(N, K, dt):
    """(BK, warps) of dense_rows for a weight [N, K], the same at every row count. gfx1151 and RTX 3090 sweeps over N 32..65536, K 512..8192, 1..8 rows.
    With hoisted vector accumulators in _gemv_1row, nw >= BK // 512 keeps T=8 accumulator state <= 128 VGPRs/thread (zero spill, bitwise T-invariant)."""
    wide = dt == torch.float32
    bk = min(triton.next_power_of_2(K), 2048 if wide and K >= 4096 else 4096)
    nw = 2 if K <= 1024 else (8 if wide and N >= K >= 2048 else 4)
    nw = max(nw, 8 if bk >= 4096 else (4 if bk >= 2048 else 2))
    return bk, nw


def dense_rows(x, w, bias=None, out_dtype=None, xr=0, xc=0):
    """x [T, K] @ w [N, K].T + bias, one weight row a program for up to 8 rows of x, in one launch (more rows: more programs, each the same fp32 ops)"""
    (T, K), N = x.shape, w.shape[0]
    y = torch.empty((T, N), dtype=out_dtype or x.dtype, device=w.device)
    bk, nw = row_tile(N, K, w.dtype)
    each = max(T, 1) if T <= 8 else 8 if T % 8 == 0 else 4 if T % 4 == 0 else 1
    _gemv_1row[(N, 1, T // each)](x, w, y if bias is None else bias, y, T=each, K=K, R=N, G=1, KB=0, SC=False, FP8=False, BK=bk, XR=xr, XC=xc, BIAS=bias is not None, num_warps=nw)
    return y


def gemv_ok(x, w, groups):
    ok = w.dtype in (torch.float32, torch.float16, torch.bfloat16, getattr(torch, "float8_e4m3fn", None))
    return (x.dim() == 2 and 1 <= x.shape[0] <= 16 and x.dtype in (torch.float32, torch.float16, torch.bfloat16) and ok and w.dim() == 2 and w.shape[0] % groups == 0 and (getattr(w, "fp8_scale", None) is None or (w.shape[0] // groups) % 128 == 0)
            and x.shape[1] == groups * w.shape[1] and x.is_cuda and w.is_cuda)


def gemv(x, w, groups=1, out_dtype=None):
    """x [1, G*K] -> [1, G*R] (out_dtype default x.dtype)"""
    fp8 = w.dtype == getattr(torch, "float8_e4m3fn", None)
    R = w.shape[0] // groups
    K = w.shape[1]
    wv = w.contiguous()
    if fp8:
        wv = wv.view(torch.uint8)
    T = x.shape[0]
    y = torch.empty(T, groups * R, dtype=out_dtype or x.dtype, device=x.device)
    bk = 1024 if fp8 else 512
    bn = 2
    nw = 4
    sc = getattr(w, "fp8_scale", None)
    args = (x.contiguous(), wv, sc if sc is not None else y, y)
    kb = sc.shape[1] if sc is not None else 0
    use_1row = _caps.current(torch).gemv_1row
    if use_1row and 1 <= T <= 8 and K >= 1024 and R * groups >= 256:
        bk1 = 4096 if K >= 3072 else (2048 if K >= 1536 else 1024)
        nw1 = 8 if bk1 >= 4096 else (4 if bk1 >= 2048 else 2)   # hoisted vector accumulators: <= 128 VGPRs/thread at T=8 (16 at T=1), no spill
        _gemv_1row[(R, groups)](*args, T=T, K=K, R=R, G=groups, KB=kb, SC=sc is not None, FP8=fp8, BK=bk1, num_warps=nw1)
        return y
    if T >= 2:
        tt = triton.next_power_of_2(T)
        bk = max(128, min(bk, 8192 // (tt * bn)))          # [TT, BN, BK] fp32 accumulator stays <= 8K values per program (register budget)
        _gemv_mk[(triton.cdiv(R, bn), groups)](*args, T, K, R, groups, kb, SC=sc is not None, FP8=fp8, BN=bn, BK=bk, TT=tt, num_warps=nw)
        return y
    _gemv_k[(triton.cdiv(R, bn), groups, T)](*args, K, R, groups, kb, SC=sc is not None, FP8=fp8, BN=bn, BK=bk, num_warps=nw)
    return y
