# SPDX-License-Identifier: MIT
"""int8 x int8 -> int32 prefill GEMM for the DENSE linears (any stored format: FP8 / FP8 block / NVFP4 / affine / plain fp16) on the M5 Neural Accelerator
(`mpp::tensor_ops::matmul2d`, int8 operands: 116-145 TOPS against 86-99 TFLOPS for the fp16 matmul MLX runs on the same shapes). The routed-expert counterpart is `foreign_pfq8`.

Weight side: NO resident copy (rule: no second resident copy of weight data). Every call decodes the stored weight to fp16 (`DevPack.dequant()`, the kernel the fp16 prefill
path runs anyway) and quantizes it in ONE row-quant launch: ONE fp32 scale per output row (amax / 127 over the whole K reduction, round half even). The only approximation is this
8-bit re-grid. The int8 weight + scale are graph temporaries of the call (n * k bytes + 4 n), freed with the call; the extra cost over the fp16 path is one read of the fp16
decode and one write of n * k bytes, amortised over the rows of the chunk.

Activation side: dynamic int8, one fp32 scale per (row, block of QB = 128 consecutive K) exactly like foreign_pfq8 (`quant_rows`, one launch): the kernel runs the matmul2d of
every block into an int32 partial (exact: 128 * 127 * 127) and sums partial * xs[row, block] in fp32, so an outlier channel only costs the 127 other elements of its block.
Epilogue: acc * wscale[col], written as fp16 (clamped to +-65504).

Everything but `linear` / `_kern` is plain mx ops (CPU-testable, see tests/test_pfi8.py)."""
from __future__ import annotations

import mlx.core as mx

from . import foreign_metal as FM
from . import foreign_pfq8 as Q8
from . import kernels as KN

BM, BK = 128, 128
MIN_NK = 1 << 22      # smaller matrices (router, compressors, indexer projections) keep the fp16 matmul
MIN_N = 4096          # narrower outputs lose to the fp16 matmul (2048 x 4096 x0.93 incl. quant_rows)
MIN_K = 4096          # K = 2048 inputs (the down projections) lose (4096 x 2048 x0.62: the per-block scale flush and quant_rows do not amortize)
# Only weights stored below 8 bits (4-bit nibble / k-quant formats) take the int8 GEMM: their int8 re-grid is finer than the stored grid and the int8 activation
# noise stays small next to the 4-bit weight noise. 8-bit and fp16 weights (fp8, fp8 block, q8_0, dense) keep the fp16 matmul: on an all-fp8 dense model the int8
# activations alone cost KL ~1.5e-2 (fake-quant at 32 / 64 / 128 blocks alike).


MIN_ROWS = 2048       # below this the fp16 matmul keeps the call (the per-tile fixed cost does not amortize, the MTP / verify rows stay exact)
HOOK_ROWS = 1024      # cheap pre-check of the DevPack hooks; `why_not` decides
# K block of the int8 scales, one activation scale per (row, block) and one weight scale per (column, block). Q27 NVFP4 8K chunk vs the fp16 path
# (tools/pf_flag_ab.py): 128 = +17.0 % chunk speed, KL 7.1e-4; one weight scale per row = +21.9 %, KL 0.95-1.23e-3 (over the 1e-3 gate);
# 64 = +3.7 %, KL 5.6e-4.
QB = 128


def why_not(dev, R: int) -> str:
    """Flag audit: why `linear` does not take (dev, R rows) ('' = it takes it)."""
    if getattr(dev, "E", None):
        return "experts"
    if R < MIN_ROWS:
        return "rows<min"
    if (dev.fmt == "dense" or dev.fmt in FM.FORMATS8):
        return "fmt8"
    n, k = int(dev.n), int(dev.k)
    if n % 64 or k % 256 or k % BK:
        return "shape"
    if n * k < MIN_NK or n < MIN_N or k < MIN_K:
        return "small"
    return ""


def quant_stored(dev):
    """(int8 [n, k], fp32 [n, k / QB]) of a 4-bit block matrix straight from its stored bytes (FM.deq_nib_i8_source): bit for bit
    quant_rows(dev.dequant(), QB), without writing and re-reading the n x k fp16 matrix."""
    n, k, fmt, rowgs = int(dev.n), int(dev.k), dev.fmt, bool(dev.rowgs)
    kern = KN._kern(("pfi8_quant_stored", fmt, rowgs), name=f"kyojin_pfi8_quant_{fmt}" + ("r" if rowgs else ""), input_names=FM.inputs(fmt)[1:],
                    output_names=["o", "osc"], header=FM.header(fmt, "mma", False), source=FM.deq_nib_i8_source(fmt, rowgs))
    return kern(inputs=dev.mats(), template=[("KIN", k)], grid=(k // 8, n, 1), threadgroup=(32, 1, 1), output_shapes=[(n, k), (n, k // QB)],
                output_dtypes=[mx.int8, mx.float32])


def weights(dev, qb: int = 0):
    """(int8 [n, k], fp32 [n]) of a DevPack's dequantized weight, built ON THE FLY for ONE call (rule: no second resident copy of the weight data). The stored weight is decoded
    to fp16 by the same kernel the fp16 prefill path runs (dense packs: their resident fp16), then ONE row-quant launch (foreign_pfq8.quant_rows with qb == k: per-row amax / 127, round half
    even, == quant_weight) writes the int8 codes and the row scale. The caller frees both after the GEMM (transient n * k bytes + the fp16 decode, which the fp16 path pays too).
    4-bit block formats at the served block size (qb == QB) skip the fp16 matrix (`quant_stored`, same bits)."""
    n, k = int(dev.n), int(dev.k)
    if qb == QB and dev.fmt in FM.FORMATS and k % 256 == 0:       # size-ok: quantization blocks
        return quant_stored(dev)
    full = dev.w if dev.fmt == "dense" else dev.dequant()
    if full.dtype != mx.float16:
        full = full.astype(mx.float16)
    if qb:                                                       # block-scaled: one scale per (row, qb block of K), [n, k / qb]
        return Q8.quant_rows(full, qb)
    q, s = Q8.quant_rows(full, k)
    return q, s.reshape(n)


_DENSE_SRC = r"""
    threadgroup uint4 Wsv[2 * 4 * BK];
    threadgroup int8_t* Ws = (threadgroup int8_t*)Wsv;
    const uint ti = threadgroup_position_in_grid.y, c = threadgroup_position_in_grid.x;
    if (ti >= tb[0]) return;
    const uint rs = ti * uint(BM);
    const int rows = int(min(uint(BM), off[0] - rs));
""" + Q8._TILE_HEAD + r"""    constexpr uint CAPN = 32u;
    const uint16_t cap = cT.get_capacity();
    float acc[CAPN];
    ushort rloc[CAPN], cloc[CAPN];
    threadgroup float xsT[2 * BM];
    threadgroup float wsT[2 * 64];                                   // WB: the 64 columns' weight scales of the current / next K block
    for (uint i = 0; i < CAPN; ++i) {
        acc[i] = 0.0f; rloc[i] = 0; cloc[i] = 0;
        if (i < cap && cT.is_valid_element(uint16_t(i))) {
            cT[i] = 0;
            const auto ix = cT.get_multidimensional_index(uint16_t(i));
            rloc[i] = ushort(tm) + ushort(ix[1]); cloc[i] = ushort(tn) + ushort(ix[0]);
        }
    }
    #define PFI8_XS(BLK) if (lid < uint(BM)) xsT[((BLK) & 1) * BM + lid] = int(lid) < rows ? xs[ulong(rs + lid) * uint(KB) + uint(BLK)] : 0.0f; \
        if (WB && lid >= uint(BM) && lid < uint(BM) + 64u) wsT[((BLK) & 1) * 64 + lid - uint(BM)] = wsc[ulong(c0 + lid - uint(BM)) * uint(KB) + uint(BLK)];
    PFI8_XS(0)
    constexpr uint ITEMS = (64u * uint(BK) / 16u + 2u * uint(BM) - 1u) / (2u * uint(BM));
    uint4 wq[ITEMS];
    #define PFI8_LD(KB_) \
        for (uint u = 0; u < ITEMS; ++u) { \
            const uint it = lid + u * nthr; \
            if (it < 64u * wpr) { \
                wq[u] = *(const device uint4*)(w + ulong(c0 + it / wpr) * uint(K) + uint(KB_) * uint(BK) + (it % wpr) * 16u); \
            } \
        }
    #define PFI8_ST(BUF) \
        for (uint u = 0; u < ITEMS; ++u) { \
            const uint it = lid + u * nthr; \
            if (it < 64u * wpr) Wsv[(uint(BUF) * 64u + it / wpr) * wpr + (it % wpr)] = wq[u]; \
        }
    PFI8_LD(0)
    PFI8_ST(0)
    if (K / BK > 1) { PFI8_LD(1) }
    for (int kb = 0; kb < K / BK; ++kb) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kb % QBS == 0 && kb / QBS + 1 < KB) { PFI8_XS(kb / QBS + 1) }
        if (rsg > 0) {
            auto sA = tA.slice(kb * BK, 0);
            auto sB = tB.slice(0, int(tn) + 64 * (kb & 1));
            op.run(sA, sB, cT);
        }
        if (kb + 1 < K / BK) { PFI8_ST((kb + 1) & 1) }
        if (kb + 2 < K / BK) { PFI8_LD(kb + 2) }
        if ((kb + 1) % QBS == 0) {
            const uint xb = ((kb / QBS) & 1) * uint(BM), wb = ((kb / QBS) & 1) * 64u;
            for (uint i = 0; i < CAPN; ++i) {
                if (i < cap) { acc[i] += float(cT[i]) * xsT[xb + rloc[i]] * (WB ? wsT[wb + cloc[i]] : 1.0f); if (QBS > 1) cT[i] = 0; }
            }
        }
    }
    if (rsg == 0) return;
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (!cT.is_valid_element(i)) continue;
        const auto ix = cT.get_multidimensional_index(i);
        const uint col = uint(ix[0]), r = uint(ix[1]);
        if (int(r) >= rsg) continue;
        const uint rr = rs + uint(tm) + r, cc = c0 + uint(tn) + col;
        y[ulong(rr) * uint(N) + cc] = half(clamp(WB ? acc[i] : acc[i] * wsc[cc], -65504.0f, 65504.0f));
    }
"""


def _kern():
    key = ("pfi8_dense",)
    return KN._cache.get(key) or KN._kern(key, name=lambda: "kyojin_pfi8_dense", input_names=["x", "w", "wsc", "xs", "tb", "off"], output_names=["y"], header=Q8._hdr(), source=_DENSE_SRC)


def _tb_off(S: int):
    import numpy as np
    return KN.const(("tb_off", S, BM), lambda: (mx.array(np.array([-(-S // BM), 0], np.uint32)), mx.array(np.array([S, 0], np.uint32))))


def gemm_i8(x_i8, x_scale, w_i8, w_scale, qb: int = BK, bk: int = BK):
    """x_i8 int8 [S, k] (natural K order), x_scale float32 [S, k / qb], w_i8 int8 [n, k], w_scale float32 [n] (one per row) or [n, k / qb] (block-scaled,
    then bk == qb) -> half [S, n] ~= (x * xs) @ (w * ws).T. bk = matmul2d K step (64 or 128)."""
    S, K = int(x_i8.shape[0]), int(x_i8.shape[1])
    N = int(w_i8.shape[0])
    wb = int(w_scale.ndim == 2)
    assert N % 64 == 0 and K % 256 == 0 and bk in (64, 128) and qb % bk == 0 and (not wb or qb == bk)
    tb, off = _tb_off(S)
    grid = ((N // 64) * 32, -(-S // BM) * 2, BM // 32)
    return _kern()(inputs=[x_i8, w_i8, w_scale, x_scale, tb, off], template=[("BM", BM), ("BK", bk), ("N", N), ("K", K), ("QBS", qb // bk), ("KB", K // qb), ("WB", wb)],
                   grid=grid, threadgroup=(32, 2, BM // 32), output_shapes=[(S, N)], output_dtypes=[mx.float16])[0]


def linear(dev, x2):
    """x2 half [R, k] @ the DevPack's weight.T as fp16 through the int8 GEMM, or None if (dev, R) is not eligible (`why_not`)."""
    R = int(x2.shape[0])
    if why_not(dev, R):
        return None
    if x2.dtype != mx.float16:
        x2 = mx.clip(x2.astype(mx.float32), -65504.0, 65504.0).astype(mx.float16)      # as foreign_linear.sat16
    xi, xsc = Q8.quant_rows(x2, QB)
    w8, ws = weights(dev, QB)                                                              # transient: lives in this call's graph only (see `weights`)
    return gemm_i8(xi, xsc, w8, ws, QB, QB)
