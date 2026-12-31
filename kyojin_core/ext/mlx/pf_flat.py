# SPDX-License-Identifier: MIT
"""Prefill flatness past 128K (cloud/opflat-2): the terms of one prompt chunk that grow with the past and are not the indexer's own arithmetic.

Model of one 8192-row chunk (DS4.1: 3 plain indexer layers at index ratio 2, the candidate source at ratio 1, four candidate consumers at ratio 1; Tc = keys):
  indexer FLOPs      2 x 32 x 128 x T x Tc per layer, ~0.83 s per 1M keys at the 83 TFLOP/s fscore roof   grows with Tc, exact arithmetic: NOT removable here
  score traffic      [rows, Tc] fp32 scores written once, read ~5x (select_candidate_blocks, radix top-k)   grows with Tc: levers `bmax` / `selfuse`
  consumer gather    per layer: strided read of the [T, Tc] candidate mask (8 GB at 1M), argsort over Tc / 8 blocks per row   grows with Tc: lever `cand_ids`
  consumer rescoring gather of the kept 16K keys per row into [rows, 16K, 128] and a batched matmul: constant in Tc, ~100 ms per layer: lever `gscore`

Levers (all exact: same indices as the stock chain, see tests/test_pf_flat.py):

  bmax     (from BMAX_MIN keys)  a plain indexer layer, and with `gscore` the candidate source, never builds the [rows, Tc] scores.
           One fused kernel scores like `fscore` but writes only the max of each 8-key block ([rows, Tc / 8], 1/32 of the bytes). The best blocks come from the
           exact radix select on those maxima (idxfast.topk_mt), the picked blocks are rescored (gather + the same score order) and the exact top-k of that
           small set is the answer. Exactness is the argument of idxblk: if a top-k key lay in an unpicked block B, the k picked blocks would hold k keys
           ranked before B's best, hence before it. The scores of the rescored keys are the ones the full-width path computes (bitwise, as `cand_topk` already relies on).
           The candidate source needs more than the top-k: its candidate blocks are the top `candidate_topk_blocks` block maxima with the last visible block always
           kept, ties to the lower block, only blocks with a finite maximum (select_candidate_blocks); the same ranking gives them from the same maxima. The top-k of the
           whole row lies inside the top-k blocks, hence inside the candidate blocks, so the source rescoring them yields its top-k as well.
  gscore    rescoring of picked blocks in one kernel: the 8-key blocks are staged straight from the key array into threadgroup memory and
           fed to the same matmul2d as `fscore`; the [rows, 8 x blocks, 128] gathered copy and its batched matmul disappear.
  cand_ids  the candidate source hands the kept block ids of each row ([T, K] int32, ascending) to its consumers through `cache.cand_ids`
           instead of the [T, Tc] bool mask they each re-read (strided) and argsort over Tc / 8 blocks: one cumsum + scatter in the source layer (or nothing, with `bmax`).
  selfuse   candidate source on the stock path: `idxfast.select_fused` (top-k and the candidate mask in one exact pass) instead of the vendor
           select_candidate_blocks plus a second radix top-k over the same scores.

`HITS` counts the calls of each path."""
from __future__ import annotations

import mlx.core as mx

from . import idx_topk as IT
from . import metal_nax as NX
from . import kernels as KN
from .msl import derive
from kyojin_core.graph import block_select as SB
from kyojin_core.graph.mla_block import scan_rows

METAL_OPT = (mx.metal.is_available() and mx.default_device() == mx.gpu)

BMAX_MIN = 61440                        # keys from which a plain / source layer takes the block-max path (61440 = 120K tokens at ratio 2: a "128K" band holds ~65.2K pooled keys and must take it; V1: 65536)
I8_MARGIN = 32                          # blocks picked beyond topk, so the rare rounded (row, head) cannot push a true top-k block out
I8_SRC_MARGIN = 128                     # candidate source: blocks picked beyond the candidate count and rescored exactly

BS = 8                                  # keys per block (the vendor candidate block size; the kernels are written for 8)
I8_MAX_OFFGRID = 0.01                                                          # keys off the int8 grid above this share: the half first pass stays
_I8_GRID = None
I8_TPT = 32                             # 128-key tiles per threadgroup of the int8 first pass (more: fewer query copies)
HEADS = 16                              # int8 first pass of a plain / source layer: query heads per row (4, 8 or 16). Share of the exact top 512 kept on real
                                        # texts of 131K to 292K tokens, 8 | 16 heads: plain layers 0.77-0.87 | 0.97-0.99, candidate source 0.87-0.89 | 0.99
HEADS_M = 1024                          # blocks that subset keeps per row, all rescored exactly
SRC_FULL_ROWS = 1024                    # candidate source: up to this many rows the first pass scores all heads in half. The source keeps nearly every block it picks
                                        # (2048 of 2176), so a head subset loses blocks no later layer can read; few rows make the full pass cheap (0 = never)
HITS = {"bmax": 0, "i8": 0}      # paths taken: block-max layers, those on the int8 first pass


# ----------------------------------------------------------------------------------------------------------------- block-max score kernel
_BM_OLD = """        if (lane < rem) {
            float s = 0.0f;
            const uint lk = k0 + lane - ks;
            for (uint h = 0; h < 32; ++h) s += metal::max(scr[sg][lk * 33 + h], 0.0f) * Wh[h];
            const uint n = k0 + lane;
            S[ulong(t) * Tc + n] = n + n0 < clen ? s : -INFINITY;
        }
"""
_BM_NEW = """        float s = -INFINITY;
        if (lane < rem) {
            float acc = 0.0f;
            const uint lk = k0 + lane - ks;
            for (uint h = 0; h < 32; ++h) acc += metal::max(scr[sg][lk * 33 + h], 0.0f) * Wh[h];
            const uint n = k0 + lane;
            s = n + n0 < clen ? acc : -INFINITY;
        }
        s = metal::max(s, simd_shuffle_xor(s, 1u));              // max over the 8 lanes (= 8 keys) of a block; k0 is a multiple of 32, so blocks never straddle tiles
        s = metal::max(s, simd_shuffle_xor(s, 2u));
        s = metal::max(s, simd_shuffle_xor(s, 4u));
        if ((lane & 7u) == 0u && k0 + lane < Tc) S[ulong(t) * ((Tc + 7u) >> 3) + ((k0 + lane) >> 3)] = s;
"""


def bmax_source() -> str:
    """The `fscore` kernel body with its write replaced by the block maximum (same products, same head order, same causal mask)."""
    from . import pf_idx_scores as PI
    return derive(PI._FSCORE, (_BM_OLD, _BM_NEW))


def bmax_scores(q, keys, w, start: int, ratio: int, t0: int, n: int):
    """[n, ceil(Tc / 8)] float32: for rows [t0, t0 + n) the maximum over each 8-key block of the indexer scores (causal -inf included), i.e.
    `scores_range(...).reshape(blocks, 8).max(-1)` without the [n, Tc] scores in memory."""
    from . import pf_idx_scores as PI
    Tc = keys.shape[1]
    k = KN._kern((), "kyojin_pfflat_bmax", "Q K w prm", "S", bmax_source, NX.HEADER_NAX)
    prm = mx.array([Tc, start, ratio, t0, 0, PI.FSCORE_TPT] + [0] * 10, dtype=mx.uint32)
    return k(inputs=[q[0][t0:t0 + n].reshape(-1, 128), keys[0], w[0][t0:t0 + n], prm], grid=(n * 128, -(-Tc // (128 * PI.FSCORE_TPT)), 1), threadgroup=(128, 1, 1),
             output_shapes=[(n, -(-Tc // BS))], output_dtypes=[mx.float32])[0]


# ----------------------------------------------------------------------------------------------------------------- int8 first pass
# matmul2d takes int8 x int8 -> int32 at twice the half x half rate (135 against 67 TFLOP/s, M5 Ultra, real keys). The FP4 grid fits: each value is m * 2^s with few
# significant bits, so one power of two per key (per query head) maps a row to int8 without loss in nearly all cases (real keys >= 99.9 %, query heads >= 99.3 %). Those
# powers of two fold into the head weight and the key's score, the int32 sum is the exact fp32 sum of the half path, and only the half rounding of the head product goes.
# The first pass only ranks blocks: the picked blocks (topk + I8_MARGIN) are rescored by the exact half kernel, so a returned score is always the exact one.
_I8PACK = """
    // A [R, 128] half -> Y [R, 128] int8, E [R] float: Y[r] * E[r] == A[r] when A[r] lies on the int8 grid of its own power of two (else rounded). One row per simdgroup.
    const uint r = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    float4 v;
    for (uint j = 0; j < 4; ++j) v[j] = float(A[ulong(r) * 128 + lane * 4 + j]);
    const float m = simd_max(metal::max(metal::max(fabs(v.x), fabs(v.y)), metal::max(fabs(v.z), fabs(v.w))));
    const float e = m > 0.0f ? ceil(log2(m / 127.0f)) : 0.0f;
    const float up = exp2(e), dn = exp2(-e);
    for (uint j = 0; j < 4; ++j) Y[ulong(r) * 128 + lane * 4 + j] = char(clamp(rint(v[j] * dn), -127.0f, 127.0f));
    if (lane == 0u) E[r] = up;
"""


def i8pack(a):
    """a [R, 128] half -> (int8 [R, 128], float32 [R] power of two): a[r] == codes[r] * scale[r] on the int8 grid."""
    k = KN._kern(None, "kyojin_pfflat_i8pack", "A", "Y E", _I8PACK, "")
    R = a.shape[0]
    return k(inputs=[a], grid=(R * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(R, 128), (R,)], output_dtypes=[mx.int8, mx.float32])


def i8_on_grid(keys) -> bool:
    """Once per process, on 4096 keys: a pack off the int8 grid would only rank by rounded values, so the half first pass stays (no silent recall loss on another quant format)."""
    global _I8_GRID
    if _I8_GRID is None:
        a = keys[0, :4096]
        c, s = i8pack(a)
        bad = mx.any(c.astype(mx.float32) * s[:, None] != a.astype(mx.float32), axis=1)
        _I8_GRID = float(mx.mean(bad.astype(mx.float32))) <= I8_MAX_OFFGRID
    return _I8_GRID


def i8_source() -> str:
    """The block-max kernel on int8 operands: the int32 product goes straight to fp32 (no half rounding), head scales are in w, the key's scale multiplies its sum."""
    return derive(bmax_source(),
                  ("threadgroup half Qs[32 * 128];", "threadgroup int8_t Qs[32 * 128];"),
                  ("if (tid < 32u) Wh[tid] = float(w[ulong(t) * 32 + tid]);", "if (tid < 32u) Wh[tid] = w[ulong(t) * 32 + tid];"),
                  ("tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup half*)Qs,", "tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup int8_t*)Qs,"),
                  ("tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*)(K + ulong(ks) * 128),", "tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tK((device int8_t*)(K + ulong(ks) * 128),"),
                  ("decltype(tQ), float>()", "decltype(tQ), int32_t>()"),
                  ("= float(half(cT[i]));", "= float(cT[i]);"),
                  ("s = n + n0 < clen ? acc : -INFINITY;", "s = n + n0 < clen ? acc * E[n] : -INFINITY;"))


# ----------------------------------------------------------------------------------------------------------------- first pass on a query-head subset
# The int8 block-max pass is one matmul2d tile per query row: [32 keys x 32 head slots x 128] per op.run, 257 TFLOP/s on the M5 (17.1 ms for 8192 rows x
# 65536 keys, no post), 24.7 ms for the whole kernel. A NARROWER tile is not cheaper: with 16 or 8 head slots the same tile still costs 16.5 ms (134 / 67
# TFLOP/s), because matmul2d prices the tile, not the flop. What pays is FILLING the 32 slots with 32 / N query rows of the same key tile: N = 16 puts two
# rows per tile (15.8 ms, 64 % of today), N = 8 four (8.1 ms, 33 %), the keys read once for all of them.
# The head sum of a row covers only its own N slots, so the block maxima rank blocks on a partial score; the blocks picked (topk + margin, or HEADS_M)
# are rescored by the exact all-head half kernel (`select_from_blocks`), so a returned score is always the exact one and only the candidate set is
# approximate. The heads of a row are the N of largest |w| * ||q_h|| (idxan3's metric: the offline study whose recall the flags quote), row-local, so the
# packed tile keeps the per-row choice; the instantiated descriptor keeps 32 head slots (32 keys, 32 slots, 128), the layout `i8_source` writes.

def head_sel(q, w, nh: int):
    """[T, nh] int32: for each row the nh heads it scores in the first pass, the largest |w| * ||q_h|| first (row-local, so a 32-slot head tile can carry
    32 / nh rows). Computed in row blocks of 2048 to keep the fp32 square transient small."""
    T = q.shape[1]
    out = []
    for a in range(0, T, 2048):
        x = q[0, a:min(a + 2048, T)].astype(mx.float32)
        met = mx.abs(w[0, a:min(a + 2048, T)].astype(mx.float32)) * mx.sqrt(mx.sum(x * x, axis=-1))
        out.append(mx.argsort(-met, axis=-1)[:, :nh])
    return out[0] if len(out) == 1 else mx.concatenate(out, axis=0)


def head_rows(qi, w8, sel, nh: int):
    """(qs [T * nh, 128] int8, ws [T * nh] float32): the per-row head subset in the order a 32-slot head tile reads (32 / nh consecutive rows fill one tile).
    The tail group repeats the last row; `bmax_i8_rows` drops those rows from the block maxima."""
    T = sel.shape[0]
    K = 32 // nh
    qs = mx.take_along_axis(qi.reshape(T, 32, qi.shape[-1]), sel[..., None], axis=1).reshape(T * nh, qi.shape[-1])
    ws = mx.take_along_axis(w8, sel, axis=1).reshape(T * nh)
    pad = (-T) % K
    if pad:                                                     # the last group holds fewer than K rows: the missing ones repeat the last row and are sliced off
        qs = mx.concatenate([qs] + [qs[-nh:]] * pad, axis=0)
        ws = mx.concatenate([ws] + [ws[-nh:]] * pad, axis=0)
    return qs, ws


def i8_rows_source(nh: int) -> str:
    """`i8_source` with 32 / nh query rows per 32-slot head tile: the same Q / key tile, the same matmul2d, the same int32 product, one head sum per row
    (heads slot * nh .. slot * nh + nh - 1), one causal length and one block-max reduction per row."""
    K = 32 // nh
    s = derive(i8_source(), ("const uint clen = (start + t0 + t + 1) / ratio;", "const uint row0 = t0 + t * %du;" % K))
    head = s.split("        float s = -INFINITY;")
    assert len(head) == 2, "pf_idx_scores._FSCORE post changed: update pf_flat.i8_rows_source"
    return head[0] + f"""
        float v[{K}];
        if (lane < rem) {{
            const uint lk = k0 + lane - ks;
            const uint n = k0 + lane;
            for (uint sl = 0; sl < {K}u; ++sl) {{
                float acc = 0.0f;
                for (uint h = 0; h < {nh}u; ++h) acc += metal::max(scr[sg][lk * 33 + sl * {nh}u + h], 0.0f) * Wh[sl * {nh}u + h];
                v[sl] = n + n0 < (start + row0 + sl + 1) / ratio ? acc * E[n] : -INFINITY;
            }}
        }} else {{
            for (uint sl = 0; sl < {K}u; ++sl) v[sl] = -INFINITY;
        }}
        for (uint sl = 0; sl < {K}u; ++sl) {{                  // max over the 8 lanes (= 8 keys) of a block, per row; blocks never straddle tiles
            float b = metal::max(v[sl], simd_shuffle_xor(v[sl], 1u));
            b = metal::max(b, simd_shuffle_xor(b, 2u));
            b = metal::max(b, simd_shuffle_xor(b, 4u));
            if ((lane & 7u) == 0u && k0 + lane < Tc) S[ulong(t * {K}u + sl) * ((Tc + 7u) >> 3) + ((k0 + lane) >> 3)] = b;
        }}
    }}
"""


def bmax_i8_rows(qs, ki, ws, ke, start: int, ratio: int, t0: int, n: int, nh: int):
    """[n, ceil(Tc / 8)] block maxima of rows [t0, t0 + n) on nh heads per row: qs [T * nh, 128] int8 and ws [T * nh] float32 from `head_rows` (T a multiple
    of K = 32 // nh rows), ki [Tc, 128], ke [Tc]. K rows per threadgroup, one tile read of the keys for all of them."""
    Tc = ki.shape[0]
    K = 32 // nh
    g0, g1 = t0 // K, -(-(t0 + n) // K)
    k = KN._kern("bmi8x%d" % nh, "kyojin_pfflat_bmax_i8x%d" % nh, "Q K w E prm", "S", lambda: i8_rows_source(nh), NX.HEADER_NAX)
    tpt = I8_TPT
    prm = mx.array([Tc, start, ratio, g0 * K, 0, tpt] + [0] * 10, dtype=mx.uint32)
    out = k(inputs=[qs[g0 * 32:g1 * 32], ki, ws[g0 * 32:g1 * 32], ke, prm], grid=((g1 - g0) * 128, -(-Tc // (128 * tpt)), 1), threadgroup=(128, 1, 1),
            output_shapes=[((g1 - g0) * K, -(-Tc // BS))], output_dtypes=[mx.float32])[0]
    return out[t0 - g0 * K:t0 - g0 * K + n]


# ----------------------------------------------------------------------------------------------------------------- ranking of the block maxima
def _ops():
    from kyojin_core.backends.mlx_mla_dsa import _DSA
    return _DSA


def _best(o, bm, k: int, lens):
    """graph/block_select.best_columns on the exact radix select"""
    return IT.topk(bm, k, lens.astype(mx.int32))


_GSCORE = """
    // rescoring of picked 8-key blocks: one query row per threadgroup (NSG simdgroups), 4 blocks (32 keys) per simdgroup tile, staged from the key array into
    // threadgroup memory, then the same 32 heads x 32 keys matmul2d / half rounding / head order / causal mask as the fused score kernel.
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint t = threadgroup_position_in_grid.x;
    const uint Tc = prm[0], start = prm[1], ratio = prm[2], t0 = prm[3], KB = prm[4], TPT = prm[5];
    threadgroup half Qs[32 * 128];
    threadgroup float Wh[32];
    threadgroup half stage[NSG][32 * 128];                              // a simdgroup's 32 staged keys; the same bytes later hold its [32 keys, 33] float score tile
    for (uint i = tid; i < 32u * 128u; i += NSG * 32u) Qs[i] = Q[ulong(t) * 32 * 128 + i];
    if (tid < 32u) Wh[tid] = float(w[ulong(t) * 32 + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint clen = (start + t0 + t + 1) / ratio;
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ((threadgroup half*)Qs, dextents<int32_t, 2>(128, 32));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tK((threadgroup half*)stage[sg], dextents<int32_t, 2>(128, 32));
    threadgroup float* scr = (threadgroup float*)stage[sg];
    for (uint j = 0; j < TPT; ++j) {
        const uint tile = (threadgroup_position_in_grid.y * NSG + sg) * TPT + j;      // 4 blocks per tile
        if (tile * 4u >= KB) break;
        const uint b4 = tile * 4u + (lane >> 3);
        const int id = b4 < KB ? ids[ulong(t) * KB + b4] : -1;
        const uint pos = uint(max(id, 0)) * 8u + (lane & 7u);
        const bool ok = id >= 0 && pos < Tc;
        const device uint4* src = (const device uint4*)(K + ulong(ok ? pos : 0u) * 128);
        threadgroup uint4* dst = (threadgroup uint4*)(stage[sg] + lane * 128);
        for (uint c = 0; c < 16; ++c) dst[c] = ok ? src[c] : uint4(0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto cT = op.get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        simdgroup_barrier(mem_flags::mem_threadgroup);                                // every lane has read the staged keys before the tile overwrites them
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                scr[uint(ix[1]) * 33 + uint(ix[0])] = float(half(cT[i]));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float s = 0.0f;
        for (uint h = 0; h < 32; ++h) s += metal::max(scr[lane * 33 + h], 0.0f) * Wh[h];
        S[ulong(t) * KB * 8u + tile * 32u + lane] = (ok && pos < clen) ? s : -INFINITY;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
GS_NSG = 2
GS_TPT = 4


def _gscore_kernel(q, keys, w, ids, start: int, ratio: int, t0: int):
    r, K = ids.shape
    if K % 4:
        ids = mx.pad(ids, [(0, 0), (0, 4 - K % 4)], constant_values=-1)
        K = ids.shape[1]
    k = KN._kern((), "kyojin_pfflat_gscore", "Q K w ids prm", "S", lambda: _GSCORE.replace("NSG", str(GS_NSG)), NX.HEADER_NAX)
    prm = mx.array([keys.shape[1], start, ratio, t0, K, GS_TPT] + [0] * 10, dtype=mx.uint32)
    return k(inputs=[q[0][t0:t0 + r].reshape(-1, 128), keys[0], w[0][t0:t0 + r], ids, prm],
             grid=(r * 32 * GS_NSG, -(-(K // 4) // (GS_NSG * GS_TPT)), 1), threadgroup=(32 * GS_NSG, 1, 1), output_shapes=[(r, K * 8)], output_dtypes=[mx.float32])[0]


def gathered_scores(q, keys, kb, w, ids, start: int, ratio: int, t0: int, max_elems: int = 1 << 26):
    """[r, K * 8] float32 scores of the keys of the blocks `ids` [r, K] of each row (rows t0 .. t0 + r), -inf for none / not yet visible; column j is the key
    8 * ids[j // 8] + j % 8. kb: keys [nblk, 8, 128] padded to whole blocks (`key_blocks`). Same values as the full-width scores at those columns."""
    r, K = ids.shape
    from . import pf_idx_scores as PI
    if PI.fscore_ok(q, keys, w):
        return _gscore_kernel(q, keys, w, ids, start, ratio, t0)[:, :K * BS]
    NH, D = q.shape[2], q.shape[3]
    C = K * BS
    k = KN._kern(None, "kyojin_dsidx_post_g", "M w pos prm", "S", PI._POST_G, "")
    pos = SB.positions(_ops(), ids, BS).astype(mx.uint32)
    bt = max(1, min(r, max_elems // (NH * C), (1 << 26) // C))
    outs = []
    for a in range(0, r, bt):
        rr = min(bt, r - a)
        kg = kb[mx.maximum(ids[a:a + rr], 0)].reshape(rr, C, D)
        m = q[0, t0 + a:t0 + a + rr].reshape(rr, NH, D) @ kg.swapaxes(1, 2)
        prm = mx.array([C, t0 + a, start, ratio] + [0] * 12, dtype=mx.uint32)
        outs.append(k(inputs=[m, w[0, t0 + a:t0 + a + rr], pos[a:a + rr], prm], grid=(C, rr, 1), threadgroup=(min(C, 256), 1, 1),
                      output_shapes=[(rr, C)], output_dtypes=[mx.float32])[0])
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0)


# ----------------------------------------------------------------------------------------------------------------- entry points (the prompt row kit)
def bmax_ok(q, keys, w, topk: int, start: int, ratio: int, cand_blocks: int = 0) -> bool:
    """the block-max path serves this layer: enough keys, and every row sees at least `topk` keys (so no row has -inf filler picks). cand_blocks > 0 is the
    candidate source: the top-k of a row lies in its top-k blocks, and the forced last block takes one of the candidate slots"""
    from . import pf_idx_scores as PI
    return (keys.shape[1] >= max(BMAX_MIN, 8 * max(topk, cand_blocks)) and 1 <= topk <= (start + 1) // ratio and (not cand_blocks or cand_blocks > topk)
            and PI.fscore_ok(q, keys, w))


def _first_pass(q, keys, w, start: int, ratio: int, seqlen: int, pick: int, margin: int, i8: bool):
    """(make(t0, n) -> block maxima of rows [t0, t0 + n), blocks to keep per row) of a layer whose exact ranking keeps `pick` blocks. i8: int8 operands, packed
    per call (no state to keep in step with the keys), and `margin` more blocks for the rounded head product. The int8 pass scores HEADS query heads a row."""
    if not i8:
        return (lambda t0, n: bmax_scores(q, keys, w, start, ratio, t0, n)), max(pick, HEADS_M)
    ki, ke = i8pack(keys[0])
    qi, qe = i8pack(q[0].reshape(-1, q.shape[3]))
    w8 = w[0].astype(mx.float32) * qe.reshape(seqlen, q.shape[2])
    pick = max(pick + margin, HEADS_M)
    qs, ws = head_rows(qi, w8, head_sel(q, w, HEADS), HEADS)
    return (lambda t0, n: bmax_i8_rows(qs, ki, ws, ke, start, ratio, t0, n, HEADS)), pick


def block_topk(q, keys, w, start: int, ratio: int, topk: int, cand_blocks: int = 0):
    """(top-k key positions [T, topk] int32 ascending, kept block ids [T, cand_blocks] | None) without any [T, Tc] scores or mask: first pass, block pick,
    exact all-head scores of the picked blocks. cand_blocks > 0 is the candidate source: its pick follows the candidate ranking. A returned score is always
    exact; only the picked set may be approximate."""
    source, o = cand_blocks > 0, _ops()
    i8 = not (source and q.shape[1] <= SRC_FULL_ROWS) and i8_on_grid(keys)
    HITS["bmax"] += 1
    HITS["i8"] += i8
    make, pick = _first_pass(q, keys, w, start, ratio, q.shape[1], cand_blocks or topk, I8_SRC_MARGIN if source else I8_MARGIN, i8)
    kb = SB.key_blocks(o, keys[0], BS)

    def red(t0, bm):
        clen = (start + t0 + mx.arange(bm.shape[0]) + 1) // ratio
        ids = SB.pick_blocks(o, bm, clen, pick, BS, source, _best)
        sc = gathered_scores(q, keys, kb, w, ids, start, ratio, t0)
        top = SB.top_of_blocks(o, sc, ids, topk, BS)
        if not source:
            return top
        return top, ids if pick == cand_blocks else SB.rerank_blocks(o, sc, ids, clen, cand_blocks, BS, _best)      # the exact ranking keeps what it picks

    got = scan_rows(o, make, q.shape[1], red)
    return got if source else (got, None)
