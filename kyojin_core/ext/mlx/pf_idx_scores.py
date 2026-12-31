# SPDX-License-Identifier: MIT
"""DS4.1 indexer for prefill (S > 1, batch 1): the query rotary + FP4 round trip as one kernel, the head-weighted score reduction as one kernel.

Stock chain (per layer owning an indexer, prefill): `_apply_index_rotary` (complex64 view, several passes) then `fake_quant_fp4_ue8m0` (about 20 elementwise passes
over [T, 32, 128]) then `_index_scores` (a [T * 32, Tc] matmul written to memory, relu, weight, head sum: three more passes over T x 32 x Tc values).

`fq4_rot`: one simdgroup per (t, head) row, 4 values per lane, bit-identical to the stock chain (the rotary result is rounded to half before the FP4 step, as the
stock chain does). `scores_mm`: MLX matmul per block of queries, then ONE kernel for relu * head weight, head sum and the causal mask.

`fscore` (E3, KYOJIN_PF_IDX_FSCORE): the same scores with the product never leaving the threadgroup: one query row per threadgroup, a 32-head x 32-key matmul2d
tile per simdgroup, the product rounded to half (as the materialised half product is), relu * head weight and the head sum in the `idx_score.score_post` order, causal mask in the
same kernel. It replaces the matmul + post pair of `scores_range` and drops the [T * 32, Tc] half product (the largest buffer of the old chain).
"""
from __future__ import annotations


import mlx.core as mx

from .modeldesc import KERNEL as KG
from . import idx_score as IS
from . import idx_topk as IT
from . import metal_nax as NX
from . import kernels as KN

METAL_OPT = (mx.metal.is_available() and mx.default_device() == mx.gpu)

KEY_TILE = 4096                         # the vendor key tile width (language.py INDEX_SCORE_TILE)
FSCORE_TPT = 8                          # 128-key tiles a fused-score threadgroup walks (one query row per threadgroup)

_FQ4_ROT = """
    // q [R, 128] half rows (R = T * n_heads), cos / sin [T, rd/2] float (row t = position), rd = rope dim (64). Row r belongs to position t = r / NH.
    const uint lane = thread_index_in_simdgroup;
    const uint r = thread_position_in_grid.y;
    const uint NH = prm[0], RD = prm[1];
    const uint t = r / NH;
    const uint e0 = lane * 4;                                  // 4 consecutive elements of the 128
    float v[4];
    for (uint j = 0; j < 4; ++j) v[j] = float(q[ulong(r) * 128 + e0 + j]);
    if (e0 >= 128 - RD) {                                      // rotary pairs (2i, 2i+1) inside the last RD entries
        const uint p0 = (e0 - (128 - RD)) / 2;
        for (uint j = 0; j < 2; ++j) {
            const float c = cs[ulong(t) * (RD / 2) + p0 + j], s = sn[ulong(t) * (RD / 2) + p0 + j];
            const float a = v[2 * j], b = v[2 * j + 1];
            v[2 * j] = float(half(a * c - b * s));             // rounded to half like the stock chain (astype(dtype) after the rotary)
            v[2 * j + 1] = float(half(a * s + b * c));
        }
    }
    // FP4 round trip, blocks of 32 = 8 lanes
    float amax = max(max(abs(v[0]), abs(v[1])), max(abs(v[2]), abs(v[3])));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, 6.0f * exp2(-126.0f));
    const uint bits = as_type<uint>(amax * (1.0f / 6.0f));
    const uint ex = (bits >> 23) + ((bits & 0x7fffff) != 0 ? 1u : 0u);
    const float scale = as_type<float>(ex << 23);
    for (uint j = 0; j < 4; ++j) {
        const float x = clamp(v[j] / scale, -6.0f, 6.0f);
        const float m = abs(x);
        uint idx = (m > 0.25f) + (m > 1.25f) + (m > 2.5f) + (m > 5.0f) + (m >= 0.75f) + (m >= 1.75f) + (m >= 3.5f);
        const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float sg = x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        out[ulong(r) * 128 + e0 + j] = half((sg * lut[idx]) * scale);
    }
"""
_kern: dict = {}


def fq4_rot(q, cos, sin, rope_dim: int):
    """q [1, T, NH, 128] half; cos / sin [T, rope_dim // 2] float32 -> same shape, rotary on the last `rope_dim` entries then FP4 (ue8m0, blocks of 32) round trip."""
    _, T, NH, D = q.shape
    assert D == 128 and q.dtype == mx.float16
    k = KN._kern(None, "kyojin_dsidx_fq4rot", "q cs sn prm", "out", _FQ4_ROT, "")
    prm = mx.array([NH, rope_dim] + [0] * 14, dtype=mx.uint32)
    return k(inputs=[q.reshape(-1, 128), cos.astype(mx.float32), sin.astype(mx.float32), prm], grid=(32, T * NH, 1), threadgroup=(32, 1, 1),
             output_shapes=[(T * NH, 128)], output_dtypes=[mx.float16])[0].reshape(q.shape)




def scores_range(q, keys, w, start: int, ratio: int, t0: int, n: int, max_elems: int | None = None, n0: int = 0):
    """Rows [t0, t0 + n) of the score matrix: [n, Tc] float32, the values of the full matrix for those rows. Split again over queries by `max_elems` (the matmul
    product [n * 32, Tc] half is the largest single buffer here); every row is computed on its own, so where the splits fall changes no value.
    n0: keys are the past columns n0 .. n0 + Tc - 1 (a slice; the causal mask uses the absolute column)."""
    if fscore_ok(q, keys, w):
        return fscore(q, keys, w, start, ratio, t0, n, n0)
    NH, D = q.shape[2], q.shape[3]
    Tc = keys.shape[1]
    max_elems = max_elems or IS.block_elems()                                          # the shared indexer block budget (one number for every indexer)
    kt = keys[0].T
    bt = max(1, min(n, max_elems // (NH * Tc)))
    kw = KEY_TILE if (bt < n and Tc > KEY_TILE) else Tc     # E2: tile the keys so the row micro-block stays large
    if kw != Tc:
        bt = max(min(n, 4), min(n, max_elems // (NH * kw)))                              # >= 4 rows: the matmul bits of 1-3 row blocks differ from the larger ones
    outs = []
    for s0 in range(t0, t0 + n, bt):
        rows_n = min(bt, t0 + n - s0)
        qb = q[0, s0:s0 + rows_n].reshape(-1, D)
        tiles = []
        for a in range(0, (Tc // kw) * kw, kw):                                             # the last tile takes the remainder (a 1-column tile would run another matmul kernel)
            wd = Tc - a if a + 2 * kw > Tc else kw
            m = qb @ (kt if kw == Tc else kt[:, a:a + wd])                                  # [rows * 32, wd] half
            rows = m.shape[0] // NH
            tiles.append(IS.score_post(m, w[0, s0:s0 + rows], IS.causal_lim(start, ratio, s0, rows), n0 + a, NH, wd, zinit=True))
        outs.append(tiles[0] if len(tiles) == 1 else mx.concatenate(tiles, axis=1))
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


_FSCORE = """
    // E3: one query row per threadgroup (grid.y: 128-key tiles), 32 heads x 32 keys per simdgroup tile. The product stays in the threadgroup; keys are read
    // straight from device memory. Values are the ones the matmul + idx_score.score_post pair give: the product rounded to half, relu, times the half head weight, in fp32,
    // heads summed in the order 0..31; the causal mask is applied here.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.x;
    const uint Tc = prm[0], start = prm[1], ratio = prm[2], t0 = prm[3], n0 = prm[4], TPT = prm[5];
    threadgroup half Qs[32 * 128];
    threadgroup float Wh[32];
    threadgroup float scr[4][32 * 33];                                  // one [32 keys, 32 heads] tile per simdgroup, 33 floats per key (no bank conflicts)
    for (uint i = tid; i < 32u * 128u; i += 128u) Qs[i] = Q[ulong(t) * 32 * 128 + i];
    if (tid < 32u) Wh[tid] = float(w[ulong(t) * 32 + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint clen = (start + t0 + t + 1) / ratio;
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup half*)Qs, dextents<int32_t, 2>(128, 32));
    for (uint j = 0; j < TPT; ++j) {
        const uint k0 = (threadgroup_position_in_grid.y * TPT + j) * 128 + sg * 32;
        if (k0 >= Tc) break;
        const uint ks = k0 + 32u > Tc ? Tc - 32u : k0;              // a tail tile reads the last 32 keys (a few recomputed, never out of bounds)
        const uint rem = min(32u, Tc - k0);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*)(K + ulong(ks) * 128), dextents<int32_t, 2>(128, 32));
        auto cT = op.get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                scr[sg][uint(ix[1]) * 33 + uint(ix[0])] = float(half(cT[i]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < rem) {
            float s = 0.0f;
            const uint lk = k0 + lane - ks;
            for (uint h = 0; h < 32; ++h) s += metal::max(scr[sg][lk * 33 + h], 0.0f) * Wh[h];
            const uint n = k0 + lane;
            S[ulong(t) * Tc + n] = n + n0 < clen ? s : -INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def fscore_ok(q, keys, w) -> bool:
    """The fused score kernel needs the DS4.1 indexer shapes, half operands and a GPU with matmul2d (the NAX probe)."""
    return bool(METAL_OPT and keys.ndim == 3 and q.dtype == mx.float16 and w.dtype == mx.float16 and keys.dtype == mx.float16
                and q.shape[2] == KG.IDX_HEADS and q.shape[3] == KG.IDX_DIM and keys.shape[1] >= 128 and NX.nax_available())


def fscore(q, keys, w, start: int, ratio: int, t0: int, n: int, n0: int = 0):
    """[n, Tc] float32: `scores_range` for rows [t0, t0 + n) in one launch, without the [n * 32, Tc] half product (same values, see _FSCORE)."""
    Tc = keys.shape[1]
    k = KN._kern(None, "kyojin_dsidx_fscore", "Q K w prm", "S", _FSCORE, NX.HEADER_NAX)
    prm = mx.array([Tc, start, ratio, t0, n0, FSCORE_TPT] + [0] * 10, dtype=mx.uint32)
    return k(inputs=[q[0][t0:t0 + n].reshape(-1, 128), keys[0], w[0][t0:t0 + n], prm], grid=(n * 128, -(-Tc // (128 * FSCORE_TPT)), 1),
             threadgroup=(128, 1, 1), output_shapes=[(n, Tc)], output_dtypes=[mx.float32])[0]


def topk_block(sc, k: int):
    """sort(argsort(-sc)[:, :k]) of one block of scores, by the exact radix select (`idx_topk.topk_exact`)"""
    return IT.topk_exact(sc, min(k, sc.shape[1]))


_POST_G = """
    // M [R, 32, C] half (q . gathered keys), w [R, 32] half, pos [R, C] uint (absolute key column, 0xFFFFFFFF = not a candidate) -> S [R, C] float32,
    // the same sum_h w * relu(M) as idx_score.score_post in the same order; causal: pos < (start + t0 + t + 1) / ratio else -inf
    const uint n = thread_position_in_grid.x, t = thread_position_in_grid.y;
    const uint C = prm[0], t0 = prm[1], start = prm[2], ratio = prm[3];
    if (n >= C) return;
    const uint clen = (start + t0 + t + 1) / ratio;
    float acc = 0.0f;
    const device half* mp = M + ulong(t) * 32 * C + n;
    for (uint h = 0; h < 32; ++h) acc += max(float(mp[ulong(h) * C]), 0.0f) * float(w[ulong(t) * 32 + h]);
    S[ulong(t) * C + n] = pos[ulong(t) * C + n] < clen ? acc : -INFINITY;
"""
