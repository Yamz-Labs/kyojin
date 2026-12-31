"""The K best keys of many prompt rows, straight from the scoring product: the [rows, keys] scores never reach memory (Metal, matrix units).

best_rows = idx_topk.topk(idx_score.score_rows(..), k), the same ids: a sample of the keys gives each row a bound (idx_topk.sample_plan), the scoring tile of
idx_score keeps the keys at or above it with their score, one threadgroup per row ranks those. A row whose bound misled (fewer than k kept, or more than the room)
is scored and ranked whole by its threadgroup, with the same product."""
# SPDX-License-Identifier: MIT
from __future__ import annotations

import mlx.core as mx

from . import idx_score as IS
from . import idx_topk as IT
from . import kernels as KN
from . import msl as MSL

ROWS = 2048                 # rows of a launch: their candidates take 80 MB
HEADS_MAX, WIDTH_MAX = 8, 128      # what the threadgroup of `_PICK` holds of a row's queries and products

# a digit of the need-th largest: hist (256 bins) -> dg[0] the bin, dg[1] the count above it, dg[2] all, dg[3] its own count
_HEADER = IS._HEADER_NAX + """
inline void kp_digit(threadgroup atomic_uint* hist, threadgroup uint* red, threadgroup uint* dg, uint need, uint tid, uint sg, uint lane) {
    const uint c = atomic_load_explicit(&hist[255u - tid], memory_order_relaxed);
    uint all;
    const uint b = tg_excl_scan(c, red, sg, lane, 8u, all);
    if (b < need && b + c >= need) { dg[0] = 255u - tid; dg[1] = b; dg[3] = c; }
    if (tid == 0u) { dg[2] = all; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
"""

# sc [rows, M] of the sampled keys -> lo [rows]: the image (fkey) of the RANK-th best rounded down, 1 (every finite score) where there are no more than RANK
_BOUND = """
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint M = prm[0], RANK = prm[1];
    const device float* s = sc + ulong(threadgroup_position_in_grid.x) * M;
    threadgroup atomic_uint hist[256];
    threadgroup uint red[8], dg[4];
    uint pre = 0u, need = RANK;
    for (int sh = 24; sh >= 8; sh -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < M; i += 256u) {
            const uint k = fkey(s[i]);
            if (k != 0u && (sh == 24 || (k >> (sh + 8)) == pre)) { atomic_fetch_add_explicit(&hist[(k >> sh) & 255u], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kp_digit(hist, red, dg, need, tid, sg, lane);
        if (sh == 24 && dg[2] <= need) { pre = 0u; break; }
        pre = (pre << 8) | dg[0];
        need -= dg[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { lo[threadgroup_position_in_grid.x] = metal::max(1u, pre << 8); }
"""


def _collect_src() -> str:
    """idx_score's tile; its epilogue keeps (image, id) of the scores from the row's bound on"""
    a = "        if (lane < rem) {\n"
    b = "        simdgroup_barrier(mem_flags::mem_threadgroup);\n    }\n"
    src = IS._SLICE
    i = src.index(a)
    j = src.index(b, i)
    return MSL.derive(src[:i], ("threadgroup int Ln[32];", "threadgroup int Ln[32];\n    threadgroup uint Lo[32];"),
                      ("Ln[tid] = lim[t0 + tid];", "Ln[tid] = lim[t0 + tid]; Lo[tid] = lo[t0 + tid];")) + """        const uint n = k0 + lane;
        threadgroup const half* p = scr[sg] + metal::min(n - ks, 31u) * 33;
        for (uint r = 0; r < rows; ++r) {
            float s = metal::max(float(p[r * H]), 0.0f) * Wh[r * H];
            for (uint h = 1; h < uint(H); ++h) { const float x = metal::max(float(p[r * H + h]), 0.0f) * Wh[r * H + h]; s = s + x; }
            const uint key = lane < rem && int(n) < Ln[r] ? fkey(s) : 0u, hit = key >= Lo[r];
            const uint all = simd_sum(hit);
            if (all == 0u) { continue; }
            uint at = 0u;
            if (lane == 0u) { at = atomic_fetch_add_explicit(&cnt[t0 + r], all, memory_order_relaxed); }
            at = simd_broadcast(at, 0) + simd_prefix_exclusive_sum(hit);
            if (hit != 0u && at < uint(CAP)) { ((device packed_uint2*)cand)[ulong(t0 + r) * CAP + at] = packed_uint2(key, n); }
        }
""" + src[j:]


_PICK = """
    const uint tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint Tc = prm[0], t = threadgroup_position_in_grid.x, c = cnt[t], n = metal::min(uint(metal::max(lim[t], 0)), Tc);
    const device packed_uint2* cd = (const device packed_uint2*)cand + ulong(t) * CAP;
    device int* o = out + ulong(t) * K;
    const bool good = c <= uint(CAP) && (c >= uint(K) || lo[t] <= 1u);
    threadgroup uint pool[4352];                                  // the bitmap of the picked ids, or the queries and products of a row scored whole
    threadgroup atomic_uint hist[256];
    threadgroup uint red[8], dg[4];
    threadgroup half* Qs = (threadgroup half*)pool;
    threadgroup float* scr = (threadgroup float*)(pool + 16 * D) + sg * uint(H) * 33u;
    constexpr auto desc = matmul2d_descriptor(32, 32, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    if (!good) {
        for (uint i = tid; i < 32u * uint(D); i += 256u) { Qs[i] = i < uint(H) * uint(D) ? half(Q[ulong(t) * H * D + i]) : 0.0h; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the image of key b + tid of the whole row, 0 past its last
    auto whole = [&](uint b) -> uint {
        const uint k0 = b + sg * 32u;
        if (k0 >= Tc) { return 0u; }
        const uint ks = metal::min(k0, Tc - 32u), id = k0 + lane;
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(Qs, dextents<int32_t, 2>(D, 32));
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tK((device half*)(keys + ulong(ks) * D), dextents<int32_t, 2>(D, 32));
        auto cT = op.template get_destination_cooperative_tensor<decltype(tK), decltype(tQ), float>();
        op.run(tK, tQ, cT);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                const auto ix = cT.get_multidimensional_index(i);
                if (uint(ix[0]) < uint(H)) { scr[uint(ix[1]) * uint(H) + uint(ix[0])] = float(half(cT[i])); }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* p = scr + metal::min(id - ks, 31u) * uint(H);
        float s = metal::max(p[0], 0.0f) * w[ulong(t) * H];
        for (uint h = 1; h < uint(H); ++h) { const float x = metal::max(p[h], 0.0f) * w[ulong(t) * H + h]; s = s + x; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        return id < n ? fkey(s) : 0u;
    };
    // the K-th best (image, lower id first): 4 digits of the image, then 3 of the id where equal images are more than the places left (a row scored whole is read
    // in key order: its first `need` equal images)
    uint T0 = 0u, I0 = 0u, need = uint(K);
    bool every = good && c <= uint(K);
    uint kmin = ~0u, kmax = 0u;
    for (uint p = 0; p < (good ? 7u : 4u) && !every; ++p) {
        const uint sh = p < 4u ? 24u - 8u * p : 48u - 8u * p;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint len = good ? c : n;
        for (uint i = 0; i < len; i += 256u) {
            uint k = 0u, id = i + tid;
            if (good) { if (id < c) { const uint2 x = uint2(cd[id]); k = x.x; id = x.y; } } else { k = whole(i); if (p == 0u && k != 0u) { kmin = metal::min(kmin, k); kmax = metal::max(kmax, k); } }
            const uint v = p < 4u ? k : 0xFFFFFFu - id;
            if (k != 0u && (p < 4u ? (p == 0u || (k >> (sh + 8u)) == T0) : k == T0 && (p == 4u || (v >> (sh + 8u)) == I0))) {
                atomic_fetch_add_explicit(&hist[(v >> sh) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kp_digit(hist, red, dg, need, tid, sg, lane);
        if (p == 0u && !good) {                                                // one pile of equal scores: ranked by this pass
            pool[4224 + sg] = simd_min(kmin); pool[4232 + sg] = simd_max(kmax);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            kmin = pool[4224]; kmax = pool[4232];
            for (uint g = 1; g < 8u; ++g) { kmin = metal::min(kmin, pool[4224 + g]); kmax = metal::max(kmax, pool[4232 + g]); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kmin == kmax && dg[2] > need) { T0 = kmin; break; }
        }
        if (p == 0u && dg[2] <= need) { every = true; }
        else if (p < 4u) { T0 = (T0 << 8) | dg[0]; need -= dg[1]; } else { I0 = (I0 << 8) | dg[0]; need -= dg[1]; }
        const bool last = p == 3u && dg[3] <= need;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (last) { break; }
    }
    #define IN(k, id) ((k) != 0u && (every || (k) > T0 || ((k) == T0 && 0xFFFFFFu - (id) >= I0)))
    uint done = 0u;
    if (good) {
        const uint most = metal::min(c, uint(K));
        for (uint b = 0; b < n && done < most; b += 131072u) {                 // the ids in order: a bitmap of 131072 keys at a time
            const uint words = metal::min(4096u, (n - b + 31u) >> 5), per = (words + 255u) >> 8;
            for (uint i = tid; i < words; i += 256u) { pool[i] = 0u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < c; i += 256u) {
                const uint2 x = uint2(cd[i]);
                if (x.y >= b && x.y - b < 131072u && IN(x.x, x.y)) { atomic_fetch_or_explicit((threadgroup atomic_uint*)&pool[(x.y - b) >> 5], 1u << (x.y & 31u), memory_order_relaxed); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint e = metal::min(words, (tid + 1u) * per);
            uint mine = 0u, all;
            for (uint i = tid * per; i < e; ++i) { mine += popcount(pool[i]); }
            uint at = done + tg_excl_scan(mine, red, sg, lane, 8u, all);
            for (uint i = tid * per; i < e; ++i) { for (uint m = pool[i]; m != 0u; m &= m - 1u) { o[at++] = int(b + i * 32u + ctz(m)); } }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            done += all;
        }
    } else {
        for (uint b = 0; b < n && done < uint(K); b += 256u) {
            const uint k = whole(b), same = k != 0u && !every && k == T0;
            uint all, eq;
            const uint before = tg_excl_scan(same, red, sg, lane, 8u, eq), in = k != 0u && (every || k > T0 || (same != 0u && before < need));
            need -= metal::min(need, eq);
            const uint at = done + tg_excl_scan(in, red, sg, lane, 8u, all);
            if (in != 0u) { o[at] = int(b + tid); }
            done += all;
        }
    }
    for (uint i = done + tid; i < uint(K); i += 256u) { o[i] = -1; }
"""


def takes(q, w, keys, n: int, k: int) -> bool:
    """rows x heads x width over n keys [C, D] fp16 this selection covers: the product idx_score.slice_scores takes, a row long enough for a sampled bound"""
    H, D = q.shape[1:]
    return q.shape[0] >= IS.SLICE_ROWS and H <= HEADS_MAX and D <= WIDTH_MAX and n < 1 << 24 and IS._slice_takes(q, w, keys, "dense", n) and IT.sample_plan(n, k) is not None


def best_rows(q: mx.array, w: mx.array, keys: mx.array, lens: mx.array, n: int, k: int) -> mx.array:
    """q [T, H, D], w fp32 [T, H], keys fp16 [C, D], lens int32 [T] the keys a row sees -> int32 [T, k]: its k best keys among the first n, ascending, ties to the
    lower key, -1 past the last. Where `takes`"""
    T, H, D = q.shape
    M, step, rank, _ = IT.sample_plan(n, k)
    j = mx.arange(M, dtype=mx.uint32)
    some = keys[(j * step + ((j * 2654435761) >> 7) % step).astype(mx.int32)]                  # the sampled keys, spread like idx_topk.select_sampled's
    q, lens = q.astype(mx.float16), mx.minimum(lens.astype(mx.int32), n)
    bound = KN._kern(None, "kyojin_idx_bound", "sc prm", "lo", _BOUND, _HEADER)
    collect = KN._kern(None, "kyojin_idx_collect", "Q K w lim lo prm", "cnt cand", _collect_src, _HEADER, atomic_outputs=True)
    pick = KN._kern(None, "kyojin_idx_pick", "Q keys w lim lo cnt cand prm", "out", _PICK, _HEADER)
    tpt, cap, out = IS.SLICE_TPT if n < IS.SLICE_LONG else IS.SLICE_TPT_LONG, IT.SAMPLE_ROOM, []
    for at in range(0, T, ROWS):
        r = max(0, min(at, T - IS.SLICE_ROWS))                                                 # a short tail takes rows already done along: the product keeps its route
        qr, wr, lr = (mx.contiguous(x[r:at + ROWS]) for x in (q, w, lens))
        R = qr.shape[0]
        lo = bound(inputs=[IS.slice_scores(qr, wr, some, lr // step, M), mx.array([M, rank], dtype=mx.uint32)], grid=(R * 256, 1, 1), threadgroup=(256, 1, 1),
                   output_shapes=[(R,)], output_dtypes=[mx.uint32])[0]
        prm = mx.array([n, R] + [0] * 6, dtype=mx.uint32)
        cnt, cand = collect(inputs=[qr, keys, wr, lr, lo, prm], template=[("H", H), ("D", D), ("TPT", tpt), ("TR", 0), ("CAP", cap)],
                            grid=(-(-R * H // 32) * IS.SLICE_KEYS, -(-n // (IS.SLICE_KEYS * tpt)), 1), threadgroup=(IS.SLICE_KEYS, 1, 1),
                            output_shapes=[(R,), (R, cap, 2)], output_dtypes=[mx.uint32, mx.uint32], init_value=0)
        ids = pick(inputs=[qr, keys, wr, lr, lo, cnt, cand, prm], template=[("H", H), ("D", D), ("K", k), ("CAP", cap)], grid=(R * 256, 1, 1),
                   threadgroup=(256, 1, 1), output_shapes=[(R, k)], output_dtypes=[mx.int32])[0]
        out.append(ids[at - r:] if at > r else ids)
    return out[0] if len(out) == 1 else mx.concatenate(out)
