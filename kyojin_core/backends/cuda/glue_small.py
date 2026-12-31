# SPDX-License-Identifier: MIT
"""Small one-launch glue kernels for the CUDA decode step (T <= 8 rows), generic by shape / dtype:
  sigmoid_gate  out = x * sigmoid(g), fp32 math, one launch instead of sigmoid + mul (Ref: TorchRef.sigmoid_gate, round_sigmoid=False)
  small_linear  fp32 decode rows x small bf16 / fp16 weight: one GEMV launch with the roundings of x.to(w.dtype) @ w.T instead of
                activation cast + split dot + reduce + output cast.
  rel_table     rel-bias table of decode rows (R [T <= 4, H, 16] @ table^(T)): one launch, bit-identical to the cuBLAS sgemm (+ cast) it replaces.
"""
from __future__ import annotations


import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from kyojin_core.graph.exl3_block import with_twin

SMALL_W = 1 << 16                                                    # elements: tiny weights only (gate / sink projections)
SMALL_N, SMALL_K = 256, 8192   # or narrow ones (N outputs <= 256, e.g. conv-tap projections 32 x 2304): RTX 3090
                                                                     # graph replay, T 1..4, N 24..256, K 2304 / 5120: 2.0-3.8 us vs cuBLAS 6.1-14 us
                                                                     # (tools/bench_small_linear.py)


@triton.jit
def _sig_gate_k(X, G, OUT, OUT16, N, C, XS, GS, BLOCK: tl.constexpr, SIDE: tl.constexpr, STRIDED: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    xi, gi = i, i
    if STRIDED:                                                       # rows of C values, XS / GS elements apart (slices of a wider product)
        xi = i + (i // C) * (XS - C)
        gi = i + (i // C) * (GS - C)
    x = tl.load(X + xi, mask=m, other=0.0).to(tl.float32)
    g = tl.load(G + gi, mask=m, other=0.0).to(tl.float32)
    sig = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-g))                # IEEE expf / division: the bits of torch.sigmoid (fp32)
    tl.store(OUT + i, (x * sig).to(OUT.dtype.element_ty), mask=m)
    if SIDE:
        tl.store(OUT16 + i, tl.minimum(tl.maximum(x * sig, -65504.0), 65504.0).to(tl.float16), mask=m)


# BACKEND-ONLY: one-launch sigmoid + mul kernel; max abs diff vs block_math.sigmoid_gate 0.0 (fp32 x, bf16 g, [T, 4096]), speedup 1.51x (T 1) / 1.52x (T 8) / 2.72x (T 512), RTX 3090
def sigmoid_gate_ok(x, g) -> bool:
    return (torch.is_tensor(x) and torch.is_tensor(g) and x.is_cuda and x.shape == g.shape and x.dim() == 2 and 1 <= x.numel() < 2 ** 31
            and x.dtype in (torch.float32, torch.float16) and g.dtype in (torch.float32, torch.float16, torch.bfloat16))


def sigmoid_gate(x, g):
    x, g = (t if t.stride(1) == 1 else t.contiguous() for t in (x, g))
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n, C = x.numel(), x.shape[1]
    strided = x.stride(0) != C or g.stride(0) != C
    side = x.dtype == torch.float32 and x.shape[0] <= 64               # few rows: the saturated fp16 copy the next product reads
    y16 = torch.empty(x.shape, dtype=torch.float16, device=x.device) if side else None
    _sig_gate_k[(triton.cdiv(n, 1024),)](x, g, out, y16, n, C, x.stride(0), g.stride(0), BLOCK=1024, SIDE=side, STRIDED=strided, num_warps=4)
    return with_twin(out, y16) if side else out


@triton.jit
def _tau(POS, t, inv_floor, alpha):
    """1 + alpha ln(max(1, (pos + 1) * fl32(1 / floor))) with torch's roundings: the scalar division is a multiply by the fp32 reciprocal (div_true by a
    CPU scalar), log = libdevice logf, every op rounded on its own (launched with enable_fp_fusion=False)"""
    p = (tl.load(POS + t) + 1).to(tl.float32)
    return libdevice.log(tl.maximum(p * inv_floor, 1.0)) * alpha + 1.0


@triton.jit
def _pos_tau_k(POS, OUT, inv_floor, alpha):
    t = tl.program_id(0)
    tl.store(OUT + t, _tau(POS, t, inv_floor, alpha))


@triton.jit
def _pos_scale_k(X, POS, OUT, N, inv_floor, alpha, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    tau = _tau(POS, t, inv_floor, alpha)
    x = tl.load(X + t * N + i, mask=m, other=0.0)
    tl.store(OUT + t * N + i, x * tau, mask=m)


def pos_scale_ok(x, pos) -> bool:
    return (torch.is_tensor(x) and torch.is_tensor(pos) and x.is_cuda and pos.is_cuda and x.dtype == torch.float32
            and x.dim() == 3 and 0 < x.shape[0] <= 64 and pos.dim() == 1 and pos.shape[0] == x.shape[0] and pos.dtype in (torch.int32, torch.int64)
            and x.is_contiguous() and pos.is_contiguous())


def _f32(alpha, floor):
    """fl32(1 / floor), fl32(alpha)"""
    import numpy as np
    return float(np.float32(1.0) / np.float32(floor)), float(np.float32(alpha))


def pos_tau(pos, *, alpha, floor):
    """the position temperature 1 + alpha ln(max(1, (pos + 1) / floor)) [T] fp32 of int positions [T], one launch, torch's bits"""
    out = torch.empty(pos.shape[0], dtype=torch.float32, device=pos.device)
    _pos_tau_k[(pos.shape[0],)](pos.contiguous(), out, *_f32(alpha, floor), num_warps=1, enable_fp_fusion=False)
    return out


def pos_scale(x, pos, *, alpha, floor):
    """x [T, H, D] * (1 + alpha ln(max(1, (pos+1)/floor)))[:, None, None] in one launch (8 torch launches), bit-identical to TorchRef.pos_scale"""
    T = x.shape[0]
    n = x.numel() // T
    out = torch.empty_like(x)
    _pos_scale_k[(T, triton.cdiv(n, 1024))](x, pos, out, n, *_f32(alpha, floor), BLOCK=1024, num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _gemv_round_k(X, W, OUT, K, N, BK: tl.constexpr):
    """out[t, n] = round_w(sum_k round_w(x[t, k]) * w[n, k]) in x's dtype, fp32 accumulate: the numerics of (x.to(w.dtype) @ w.T).to(x.dtype)"""
    n, t = tl.program_id(0), tl.program_id(1)
    acc = tl.zeros([BK], dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        m = k < K
        x = tl.load(X + t * K + k, mask=m, other=0.0).to(W.dtype.element_ty).to(tl.float32)
        w = tl.load(W + n * K + k, mask=m, other=0.0).to(tl.float32)
        acc += x * w
    tl.store(OUT + t * N + n, tl.sum(acc, 0).to(W.dtype.element_ty).to(OUT.dtype.element_ty))


def small_linear_ok(x, weight) -> bool:
    """decode rows (T <= 8) x small 2-D weight on CUDA: fp32 rows x bf16 / fp16 (tiny or narrow), or fp16 rows x fp32 (tiny: GDN a / b,
    shared-expert gate), or 16-bit rows x 16-bit (tiny; 2048 wide, 1 / 8 rows, one launch against cuBLAS's dot + reduce or GEMM: N 1 3.4 / 3.4 -> 1.6 / 1.7 us,
    N 8 3.4 / 7.4 -> 1.7 / 1.7; no further from the exact product). The sum order of a half weight
    differs from cuBLAS's split dot, so a bf16-rounded output can move one ulp; against an fp64-sum reference the Inkling2 teacher-forced
    decode is closer than cuBLAS (KL 3.5e-6 vs 9.1e-6, same top-1 383/384; tools/decode_kl.py) and 2.2 % faster per step on the RTX 3090"""
    if not (torch.is_tensor(weight) and x.is_cuda and weight.is_cuda and x.dim() == weight.dim() == 2 and 0 < x.shape[0] <= 8
            and x.shape[1] == weight.shape[1]):
        return False
    tiny = weight.numel() <= SMALL_W
    if x.dtype == torch.float32:
        return weight.dtype in (torch.bfloat16, torch.float16) and (tiny or (weight.shape[0] <= SMALL_N and weight.shape[1] <= SMALL_K))
    half = (torch.float16, torch.bfloat16)
    return tiny and x.dtype in half and (weight.dtype in half or (x.dtype == torch.float16 and weight.dtype == torch.float32))


def small_linear(x, weight):
    """one launch for (x.to(w.dtype) @ w.T).to(x.dtype) (instead of cast + dot + reduce + cast), same roundings"""
    T, K = x.shape
    N = weight.shape[0]
    out = torch.empty(T, N, dtype=x.dtype, device=x.device)
    _gemv_round_k[(N, T)](x.contiguous(), weight.contiguous(), out, K, N, BK=512, num_warps=4)
    return out


@triton.jit
def _halves(x, BE: tl.constexpr, M: tl.constexpr):
    """[BE, 2M] -> (even columns, odd columns), each [BE, M]: register moves only"""
    return tl.split(tl.reshape(x, [BE, M, 2]))


@triton.jit
def _col(x, BE: tl.constexpr):
    return tl.reshape(x, [BE])


@triton.jit
def _cols16(tile, BE: tl.constexpr):
    """the 16 columns of a [BE, 16] register tile, k = 0..15, peeled off with reshape/split (register moves, exact)"""
    e0, e1 = _halves(tile, BE, 8)                 # columns k with bit0 = 0 / 1
    e00, e10 = _halves(e0, BE, 4)                 # k = 0,4,8,12 / 2,6,10,14
    e01, e11 = _halves(e1, BE, 4)                 # k = 1,5,9,13 / 3,7,11,15
    c0, c4 = _halves(e00, BE, 2)                  # 0,8 / 4,12
    c2, c6 = _halves(e10, BE, 2)                  # 2,10 / 6,14
    c1, c5 = _halves(e01, BE, 2)                  # 1,9 / 5,13
    c3, c7 = _halves(e11, BE, 2)                  # 3,11 / 7,15
    k0, k8 = _halves(c0, BE, 1)
    k4, k12 = _halves(c4, BE, 1)
    k2, k10 = _halves(c2, BE, 1)
    k6, k14 = _halves(c6, BE, 1)
    k1, k9 = _halves(c1, BE, 1)
    k5, k13 = _halves(c5, BE, 1)
    k3, k11 = _halves(c3, BE, 1)
    k7, k15 = _halves(c7, BE, 1)
    return (_col(k0, BE), _col(k1, BE), _col(k2, BE), _col(k3, BE), _col(k4, BE), _col(k5, BE), _col(k6, BE), _col(k7, BE),
            _col(k8, BE), _col(k9, BE), _col(k10, BE), _col(k11, BE), _col(k12, BE), _col(k13, BE), _col(k14, BE), _col(k15, BE))


@triton.jit
def _rel_table_k(R, P, OUT, T, H, E, s_rt, s_rh, s_pk, s_pe, BE: tl.constexpr):
    """out[t, h, e] = sum_k R[t, h, k] * P[k, e], NR = 16, fp32, k ascending with one fma per k from 0: bit-identical to the cuBLAS sgemm
    (tools/bench_rel_table.py). One program per (head, BE columns): the [BE, 16] table tile is read once (coalesced for the [E, 16] Inkling
    layout), its columns peeled off with reshape/split (no arithmetic), then reused for the T rows."""
    h = tl.program_id(0)
    e = tl.program_id(1) * BE + tl.arange(0, BE)
    me = e < E
    kk = tl.arange(0, 16)
    tile = tl.load(P + e[:, None] * s_pe + kk[None, :] * s_pk, mask=me[:, None], other=0.0).to(tl.float32)
    k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15 = _cols16(tile, BE)
    for t in range(T):
        R0 = R + t * s_rt + h * s_rh
        acc = tl.zeros([BE], dtype=tl.float32)
        acc += tl.load(R0 + 0) * k0
        acc += tl.load(R0 + 1) * k1
        acc += tl.load(R0 + 2) * k2
        acc += tl.load(R0 + 3) * k3
        acc += tl.load(R0 + 4) * k4
        acc += tl.load(R0 + 5) * k5
        acc += tl.load(R0 + 6) * k6
        acc += tl.load(R0 + 7) * k7
        acc += tl.load(R0 + 8) * k8
        acc += tl.load(R0 + 9) * k9
        acc += tl.load(R0 + 10) * k10
        acc += tl.load(R0 + 11) * k11
        acc += tl.load(R0 + 12) * k12
        acc += tl.load(R0 + 13) * k13
        acc += tl.load(R0 + 14) * k14
        acc += tl.load(R0 + 15) * k15
        tl.store(OUT + (t * H + h) * E + e, acc, mask=me)


def rel_table_ok(R, table) -> bool:
    """decode rows of the rel-bias table (TorchRef.rel_bias_table: R [T <= 4, H, NR = 16] fp32 @ table^(T)): one Triton launch instead of
    the cuBLAS sgemm (+ the table cast when it is not fp32), bit-identical. T > 4 stays on cuBLAS (faster there), and so do < 24 rows (T x H):
    cuBLAS picks another algorithm (sum order) for those."""
    return (torch.is_tensor(R) and torch.is_tensor(table) and R.is_cuda and table.is_cuda and R.dtype == torch.float32
            and R.dim() == 3 and 0 < R.shape[0] <= 4 and R.shape[0] * R.shape[1] >= 24 and R.shape[2] == 16 and R.stride(2) == 1 and table.dim() == 2
            and table.dtype in (torch.float32, torch.float16, torch.bfloat16) and R.shape[2] in table.shape)


def rel_table(R, table, extent):
    """== TorchRef.rel_bias_table(R, extent=extent, table=table): R @ table when table is [NR, extent], else R @ table.T -> [T, H, E] fp32"""
    T, H, NR = R.shape
    if table.shape[-1] == extent and table.shape[0] == NR:
        E, s_pk, s_pe = table.shape[1], table.stride(0), table.stride(1)
    else:
        assert table.shape[1] == NR
        E, s_pk, s_pe = table.shape[0], table.stride(1), table.stride(0)
    out = torch.empty(T, H, E, dtype=torch.float32, device=R.device)
    BE = 32 if T == 1 else 64                                        # RTX 3090 [1, 24, 16] x [1024, 16]: 3.28 -> 2.25 us (T 1), 3.34 -> 3.13 (T 4)
    _rel_table_k[(H, triton.cdiv(E, BE))](R, table, out, T, H, E, R.stride(0), R.stride(1), s_pk, s_pe, BE=BE, num_warps=1)
    return out
