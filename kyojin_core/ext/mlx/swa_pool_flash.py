# SPDX-License-Identifier: MIT
"""Single-KV-head (k = v) prompt attention over a sliding window + a growing pool of compressed entries + a per-head sink, as ONE kernel on
the M5 neural accelerators (Metal 4 `matmul2d`). Mechanism of `attn_swa_pool` (DS4.1 / ERNIE class), contiguous prompt chunk:
    out[t, h] = softmax_j( scale * q[t, h] . key_j ; window keys: 0 <= qpos[t] - kpos[j] < window, kpos[j] >= 0
                                                    pool entry i: (i + 1) * ratio <= qpos[t] + 1 ; [sink[h]] ) @ key_j
keys [NW ring rows | T chunk rows] (chunk row t at NW + t), pool [NP, hd].

Layout: a simdgroup owns 16 consecutive rows of q [T * H, hd] = 16 heads of ONE position (H % 16 == 0), so its rows share one key list:
the window range [NW + t - window + 1, NW + t] and the visible pool prefix, no masked tile and no mask tensor. The key list is short
(window + pool), so the scores of all its tiles are computed first (S = Q K^T, fp32 accumulate), exponentiated against the running row max
and kept as fp16 P in threadgroup memory [16, LMAX]; tiles seen before the final max are rescaled in place. Then O = P V is computed in
DC-wide column slices (a 16 x hd fp32 accumulator would not fit the registers at hd 512) and written straight to out [T, H * hd] in the
output dtype: no q / output transpose, no key gather, no score matrix in memory.
"""
from __future__ import annotations

import functools

import mlx.core as mx
from .attn_flash_pf import enabled, nax_kernel  # noqa: F401  (`enabled` is this kernel's gate too)

BK = 32
DC = 128
NSG_MAX = 2           # ERNIE 8K p0 8192: NSG 1 / 2 / 4 = 6.33 / 5.26 / 5.94 ms
TG_BYTES = 24576        # threadgroup memory budget for the P tiles of the simdgroups


# params: 0 T, 1 H, 2 NW (ring rows before the chunk), 3 NP (pool rows), 4 window, 5 ratio
_SOURCE = r"""
    constexpr int HD = HD_;
    constexpr int BKT = BK_;
    constexpr int NS = NSG_;
    constexpr int LM = LMAX_;               // P columns per row (tile aligned)
    constexpr int NTW = NTW_;               // max window tiles
    constexpr int NT = LM / BKT;            // max tiles (window + pool)
    constexpr int DCW = DC_;
    constexpr int NB = BKT / 16;
    constexpr float L2E = 1.4426950408889634f;
    const int T = params[0], H = params[1], NW = params[2], NP = params[3], WIN = params[4], RATIO = params[5];
    const float sc2 = scale[0] * L2E;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ln = thread_index_in_simdgroup;
    const int r0 = (int(threadgroup_position_in_grid.x) * NS + int(sg)) * 16;     // first row of q [T * H, HD]
    if (r0 >= T * H) return;
    const int t = r0 / H, h0 = r0 - t * H;
    const int qp = qpos[t];
    // cooperative layout of a 16 x N matmul2d destination (measured on M5, tools/nax_coop_layout.py)
    const int rb = int((ln >> 1) & 3) + 4 * int((ln >> 4) & 1);
    const int cb = 4 * int(ln & 1) + 8 * int((ln >> 3) & 1);

    threadgroup half Ps[NS][16 * LM];
    threadgroup half* Pt = Ps[sg];

    const int wend = NW + t + 1;                            // window keys [wlo, wend)
    const int wlo = max(0, wend - WIN);
    const int ntw = (wend - wlo + BKT - 1) / BKT;
    const int nv = min(NP, (qp + 1) / RATIO);              // visible pool entries
    const int ntp = (nv + BKT - 1) / BKT;
    const int nt = ntw + ntp;

    tensor<device QT, dextents<int32_t, 2>, tensor_inline> tQ((device QT*)(q + ulong(r0) * HD), dextents<int32_t, 2>(HD, 16), array<int32_t, 2>{1, HD});
    constexpr auto dS = matmul2d_descriptor(16, BKT, HD, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dS, execution_simdgroup> mS;

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float mh[NT][2];
    for (int ti = 0; ti < nt; ++ti) {
        const bool win = ti < ntw;
        const int k0 = win ? wlo + ti * BKT : (ti - ntw) * BKT;
        const int nk = win ? min(BKT, wend - k0) : min(BKT, nv - k0);
        device const KT* kbase = win ? (device const KT*)(k + ulong(k0) * HD) : (device const KT*)(pool + ulong(k0) * HD);
        tensor<device KT, dextents<int32_t, 2>, tensor_inline> tK((device KT*)kbase, dextents<int32_t, 2>(HD, nk), array<int32_t, 2>{1, HD});
        float ok[NB * 4];
        #pragma unroll
        for (int b = 0; b < NB; ++b)
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int j = 16 * b + cb + c;
                bool v = j < nk;
                if (win && v) {
                    const int kp = kpos[k0 + j];
                    v = kp >= 0 && kp <= qp && qp - kp < WIN;
                }
                ok[4 * b + c] = v ? 0.0f : -INFINITY;
            }
        auto cS = mS.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        mS.run(tQ, tK, cS);
        float mt[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int i = 0; i < NB * 8; ++i) {
            const float sv = cS[i] * sc2 + ok[4 * (i >> 3) + (i & 3)];
            cS[i] = sv;
            mt[(i >> 2) & 1] = max(mt[(i >> 2) & 1], sv);
        }
        float al[2];
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            mt[e] = max(mt[e], simd_shuffle_xor(mt[e], 1));
            mt[e] = max(mt[e], simd_shuffle_xor(mt[e], 8));
            const float mn = max(m[e], mt[e]);
            al[e] = m[e] == -INFINITY ? 0.0f : fast::exp2(m[e] - mn);
            m[e] = mn;
            mh[ti][e] = mn;
        }
        float ls[2] = {0.0f, 0.0f};
        #pragma unroll
        for (int i = 0; i < NB * 8; ++i) {
            const int e = (i >> 2) & 1, b = i >> 3, c = i & 3;
            const float p = m[e] == -INFINITY ? 0.0f : fast::exp2(cS[i] - m[e]);
            ls[e] += p;
            Pt[(rb + 8 * e) * LM + ti * BKT + 16 * b + cb + c] = half(p);
        }
        l[0] = l[0] * al[0] + ls[0];
        l[1] = l[1] * al[1] + ls[1];
    }
    // tiles written before the final row max: rescale in place (each lane touches only the elements it wrote)
    for (int ti = 0; ti < nt; ++ti) {
        #pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float f = mh[ti][e] == -INFINITY ? 0.0f : fast::exp2(mh[ti][e] - m[e]);
            if (f != 1.0f) {
                #pragma unroll
                for (int b = 0; b < NB; ++b)
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        threadgroup half* pp = Pt + (rb + 8 * e) * LM + ti * BKT + 16 * b + cb + c;
                        *pp = half(float(*pp) * f);
                    }
            }
        }
    }
    float f[2];
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        float lt = l[e];
        lt += simd_shuffle_xor(lt, 1);
        lt += simd_shuffle_xor(lt, 8);
        float a = 1.0f;
        if (HAS_SINK) {
            const float s2 = float(sinks[h0 + rb + 8 * e]) * L2E;
            const float mn = max(m[e], s2);
            a = m[e] == -INFINITY ? 0.0f : fast::exp2(m[e] - mn);
            lt = lt * a + fast::exp2(s2 - mn);
        }
        f[e] = lt > 0.0f ? a / lt : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto dO = matmul2d_descriptor(16, DCW, BKT, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dO, execution_simdgroup> mO;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP0(Pt, dextents<int32_t, 2>(BKT, 16), array<int32_t, 2>{1, LM});
    tensor<device KT, dextents<int32_t, 2>, tensor_inline> tV0((device KT*)k, dextents<int32_t, 2>(DCW, BKT), array<int32_t, 2>{1, HD});
    for (int d0 = 0; d0 < HD; d0 += DCW) {
        auto cO = mO.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
        #pragma unroll
        for (uint16_t i = 0; i < cO.get_capacity(); ++i) cO[i] = 0.0f;
        for (int ti = 0; ti < nt; ++ti) {
            const bool win = ti < ntw;
            const int k0 = win ? wlo + ti * BKT : (ti - ntw) * BKT;
            const int nk = win ? min(BKT, wend - k0) : min(BKT, nv - k0);
            device const KT* vbase = win ? (device const KT*)(k + ulong(k0) * HD + d0) : (device const KT*)(pool + ulong(k0) * HD + d0);
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tPk(Pt + ti * BKT, dextents<int32_t, 2>(nk, 16), array<int32_t, 2>{1, LM});
            tensor<device KT, dextents<int32_t, 2>, tensor_inline> tV((device KT*)vbase, dextents<int32_t, 2>(DCW, nk), array<int32_t, 2>{1, HD});
            mO.run(tPk, tV, cO);
        }
        #pragma unroll
        for (int i = 0; i < DCW / 2; i += 4) {
            const int e = (i >> 2) & 1, b = i >> 3;
            device OT* o = out + ulong(r0 + rb + 8 * e) * HD + d0 + 16 * b + cb;
            o[0] = OT(cO[i] * f[e]); o[1] = OT(cO[i + 1] * f[e]); o[2] = OT(cO[i + 2] * f[e]); o[3] = OT(cO[i + 3] * f[e]);
        }
    }
"""


@functools.cache
def _kernel(hd: int, bk: int, nsg: int, lmax: int, ntw: int, dc: int, has_sink: bool):
    src = (_SOURCE.replace("HD_", str(hd)).replace("BK_", str(bk)).replace("NSG_", str(nsg)).replace("LMAX_", str(lmax))
           .replace("NTW_", str(ntw)).replace("DC_", str(dc)).replace("HAS_SINK", "1" if has_sink else "0"))
    return nax_kernel(f"kyojin_swa_pool_flash_{hd}_{bk}_{nsg}_{lmax}_{dc}_{int(has_sink)}", "q k pool sinks qpos kpos params scale", src)


def _plan(window: int, n_pool: int, bk: int | None = None):
    bk = bk or BK
    ntw = (window + bk - 1) // bk + 1                               # an unaligned window range spans one tile more at most
    npad = ((max(n_pool, 1) + 63) // 64) * 64                       # few compiled variants as the pool grows
    lmax = (ntw + (npad + bk - 1) // bk) * bk
    nsg = max(1, min(4, TG_BYTES // (16 * lmax * 2)))
    return ntw, lmax, nsg


def supported(q3, keys, pool, *, window: int) -> bool:
    """q3 [T, H, hd] (H % 16 == 0), keys [NW + T, hd], pool [NP, hd] or None; hd % DC == 0; the P tiles of one simdgroup fit the budget."""
    if q3.ndim != 3 or keys.ndim != 2 or q3.shape[1] % 16 or q3.shape[2] % DC or keys.shape[1] != q3.shape[2]:
        return False
    if pool is not None and pool.shape[0] and (pool.ndim != 2 or pool.shape[1] != q3.shape[2]):
        return False
    _, lmax, _ = _plan(window, 0 if pool is None else int(pool.shape[0]))
    return 16 * lmax * 2 <= TG_BYTES


def attend(q3, keys, kpos, qpos, pool, sinks, *, window: int, ratio: int, scale: float, dtype=mx.float16, out_dtype=mx.float32):
    """q3 [T, H, hd]; keys [NW + T, hd] = [ring | chunk rows], kpos [NW + T] int (-1 = empty); qpos [T] int; pool [NP, hd] or None
    (entry i visible once (i + 1) * ratio <= qpos + 1); sinks [H] or None -> [T, H * hd] out_dtype. Inputs cast to `dtype` (fp16 / bf16)."""
    T, H, hd = q3.shape
    NW = keys.shape[0] - T
    NP = 0 if pool is None else int(pool.shape[0])
    ntw, lmax, nsg = _plan(window, NP)
    nsg = min(nsg, NSG_MAX)
    qdt = dtype                                                     # a fp32 q read by matmul2d next to fp16 keys: 3e-2 error (measured)
    q2 = mx.contiguous(q3.astype(qdt).reshape(T * H, hd))
    k2 = mx.contiguous(keys.astype(dtype))
    p2 = mx.contiguous(pool.astype(dtype)) if NP else mx.zeros((1, hd), dtype=dtype)
    sk = sinks.astype(mx.float32) if sinks is not None else mx.zeros((1,), dtype=mx.float32)
    params = mx.array([T, H, NW, NP, int(window), int(ratio or (1 << 30))], dtype=mx.int32)
    kern = _kernel(hd, BK, nsg, lmax, ntw, DC, sinks is not None)
    rows = 16 * nsg
    return kern(inputs=[q2, k2, p2, sk, qpos.astype(mx.int32), kpos.astype(mx.int32), params, mx.array([scale], dtype=mx.float32)],
                template=[("QT", qdt), ("KT", dtype), ("OT", out_dtype)],
                grid=(((T * H + rows - 1) // rows) * 32 * nsg, 1, 1), threadgroup=(32 * nsg, 1, 1),
                output_shapes=[(T, H * hd)], output_dtypes=[out_dtype])[0]
