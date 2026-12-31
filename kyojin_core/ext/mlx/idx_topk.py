# SPDX-License-Identifier: MIT
"""The DSA indexer top-k op on MLX, ONE module for every pack that carries an indexer (Nano, DS4.1, GLM).

topk is the entry: the k best keys of each row (ties to the LOWER key index, returned ascending by key index, -1 where a row has fewer than k finite scores).
Its routes (single-source core, one radix threadgroup per row, multi-threadgroup histogram) are chosen by the shape and return the same indices.
The other batchings of the selection: topk_exact (-inf fillers kept, in index order), select / select_sessions (one row, S rows of their own length),
select_fused (top-k and candidate mask of a candidate-source layer in one pass).

The candidate-block mask / block ids of a candidate-source layer (candidate_mask, candidate_blocks, candidate_mask_sessions) are the
block-level part of the same selection.
"""
from __future__ import annotations


import mlx.core as mx

from .idx_score import _HEADER, _nomask, _run as _launch
from . import kernels as KN
from . import msl as MSL

_k: dict = {}


def topk_exact(sc, k: int):
    """[R, S] -> [R, k] int32: the stock `sort(argsort(-sc)[:, :k])` bit for bit (equal scores: lower index first, -inf fillers included, in index order).
    GPU: the batched `select`, one radix threadgroup per row."""
    R, S = sc.shape
    if mx.default_device() == mx.gpu and 0 < k <= S:
        return select_sessions(sc, S, mx.full((R,), S, dtype=mx.int32), R, k)
    return mx.sort(mx.argsort(-sc, axis=-1)[..., :k], axis=-1).astype(mx.int32)


def topk_finite(sc, k: int):
    """`topk_exact` with a -1 tail where a row has fewer than k finite scores (-inf = not selectable: causal tail, candidate mask)."""
    S = sc.shape[1]
    ix = topk_exact(sc, k)
    bad = mx.logical_not(mx.take_along_axis(sc, ix, axis=-1) > -mx.inf)
    ix = mx.sort(mx.where(bad, S, ix), axis=-1)
    return mx.where(ix >= S, -1, ix).astype(mx.int32)


_HDR = """using namespace metal;
inline uint idxf_key16(ushort b) {
    if ((b & 0x7FFF) == 0) b = 0;
    return (b & 0x8000) ? uint(ushort(~b)) : uint(b | 0x8000);
}
inline uint idxf_key32(uint b) {
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline uint idxf_ekey(const device half* s, uint i) { return idxf_key16(as_type<ushort>(s[i])); }
inline uint idxf_ekey(const device bfloat16_t* s, uint i) { return idxf_key16(as_type<ushort>(s[i])); }
inline uint idxf_ekey(const device float* s, uint i) { return idxf_key32(as_type<uint>(s[i])); }
inline uint idxf_bkey16(float m) { return idxf_key16(as_type<ushort>(half(m))); }
inline uint idxf_bkey32(float m) { return idxf_key32(as_type<uint>(m)); }
"""

_ROW_DIMS = r"""    const uint Tm = dims[0];
    const uint NC = dims[1];
    const uint tg = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint u = tg / NC;
    const uint c = tg % NC;
    const uint L = min(uint(max(lens[u], 0)), uint(Tm));
    const device T* sc = scores + ulong(u) * Tm;"""


# Partial 8-bit histograms of pass P over the chunks of every row. FUSE = 1 also histograms the block-max keys (BS keys per block, the last
# block of a row excluded from the block partials and pinned to the top by the consumers). Thread i of a threadgroup owns block b0 + i and reads
# its BS scores once, feeding the element partials and, fused, the block partials (second half of `part`) from that single read.
_HIST = r"""
""" + _ROW_DIMS + r"""
    threadgroup atomic_uint pe[256];
    threadgroup atomic_uint pbf[256];
    for (uint b = tid; b < 256u; b += 256u) { atomic_store_explicit(&pe[b], 0u, memory_order_relaxed); if (FUSE) atomic_store_explicit(&pbf[b], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint shift = 8u * (NP - 1u - PS);
    const uint nel = (L + BS - 1) / BS;
    const uint lastb = (L - 1) / BS;
    const uint b0 = c * 256, b1 = min(nel, b0 + 256u);
    const uint bb = b0 + tid;
    if (bb < b1) {
        const uint t0 = bb * BS;
        const uint te = min(L, t0 + BS);
        float bm = -INFINITY;
        for (uint t = t0; t < te; ++t) {
            bm = max(bm, float(sc[t]));
            const uint ek = idxf_ekey(sc, t);
            if (PS == 0 || (ek >> (shift + 8u)) == st[ulong(u) * 4 + 0]) atomic_fetch_add_explicit(&pe[(ek >> shift) & 255u], 1u, memory_order_relaxed);
        }
        if (FUSE && bb != lastb) {
            const uint bk = (KW == 16) ? idxf_bkey16(bm) : idxf_bkey32(bm);
            if (PS == 0 || (bk >> (shift + 8u)) == st[ulong(u) * 4 + 2]) atomic_fetch_add_explicit(&pbf[(bk >> shift) & 255u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < 256u; b += 256u) {
        part[(ulong(u) * NC + c) * 512 + b] = atomic_load_explicit(&pe[b], memory_order_relaxed);
        if (FUSE) part[(ulong(u) * NC + c) * 512 + 256 + b] = atomic_load_explicit(&pbf[b], memory_order_relaxed);
    }
"""

# Reduce one row's partials (NC x 256) and extend the K-th key prefix by the next byte.
# above[u] = keys strictly above pre[u] so far; Kd is min(K, count) for the element (KDE) or block (KDB) side.
_THRESH = r"""
    const uint Tm = dims[0];
    const uint NC = dims[1];
    const uint u = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    uint cole = 0, colb = 0;
    for (uint c = 0; c < NC; ++c) {
        cole += part[(ulong(u) * NC + c) * 512 + tid];
        if (FUSE) colb += part[(ulong(u) * NC + c) * 512 + 256 + tid];
    }
    threadgroup uint rede[256], redb[256];
    rede[tid] = cole;
    if (FUSE) redb[tid] = colb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const uint L = min(uint(max(lens[u], 0)), uint(Tm));
        const uint nel = (L + BS - 1) / BS;
        uint need = (KDE < L ? KDE : L) - st[ulong(u) * 4 + 1];
        uint cum = 0, b = 255;
        for (;;) { uint h = rede[b]; if (cum + h >= need || b == 0) break; cum += h; --b; }
        stn[ulong(u) * 4 + 0] = (st[ulong(u) * 4 + 0] << 8) | b;
        stn[ulong(u) * 4 + 1] = st[ulong(u) * 4 + 1] + cum;
        if (FUSE) {
            const uint nd = nel > 0 ? nel - 1 : 0;
            uint needb = (KDB < nd ? KDB : nd) - st[ulong(u) * 4 + 3];
            uint cum2 = 0, b2 = 255;
            for (;;) { uint h = redb[b2]; if (cum2 + h >= needb || b2 == 0) break; cum2 += h; --b2; }
            stn[ulong(u) * 4 + 2] = (st[ulong(u) * 4 + 2] << 8) | b2;
            stn[ulong(u) * 4 + 3] = st[ulong(u) * 4 + 3] + cum2;
        }
    }
"""

# Per (row, chunk) counts of keys strictly above / equal to the K-th key (elements; FUSE: and blocks, last block excluded like the stock nd).
_COUNT = r"""
""" + _ROW_DIMS + r"""
    const uint nel = (L + BS - 1) / BS;
    const uint nd = nel > 0 ? nel - 1 : 0;
    const uint lastb = (L - 1) / BS;
    const uint T0 = st[ulong(u) * 4 + 0];
    const uint T0b = st[ulong(u) * 4 + 2];
    const bool alle = L <= KDE;
    const bool allb = nd <= KDB;
    const uint b0 = c * 256, b1 = min(nel, b0 + 256u);
    const uint bb = b0 + tid;
    uint gt = 0, eq = 0, gtb = 0, eqb = 0;
    if (bb < b1) {
        const uint t0 = bb * BS;
        const uint te = min(L, t0 + BS);
        float bm = -INFINITY;
        for (uint t = t0; t < te; ++t) {
            bm = max(bm, float(sc[t]));
            if (alle) { gt += 1; continue; }
            const uint ek = idxf_ekey(sc, t);
            gt += (ek > T0); eq += (ek == T0);
        }
        if (FUSE && bb != lastb && bb < nd) {
            if (allb) { gtb += 1; }
            else {
                const uint bk = (KW == 16) ? idxf_bkey16(bm) : idxf_bkey32(bm);
                gtb += (bk > T0b); eqb += (bk == T0b);
            }
        }
    }
    threadgroup uint sh[4][256];
    sh[0][tid] = gt; sh[1][tid] = eq; sh[2][tid] = gtb; sh[3][tid] = eqb;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (uint i = 0; i < 256; ++i) { s0 += sh[0][i]; s1 += sh[1][i]; s2 += sh[2][i]; s3 += sh[3][i]; }
        cnt[(ulong(u) * NC + c) * 4 + 0] = s0; cnt[(ulong(u) * NC + c) * 4 + 1] = s1;
        cnt[(ulong(u) * NC + c) * 4 + 2] = s2; cnt[(ulong(u) * NC + c) * 4 + 3] = s3;
    }
"""

# Exclusive prefix of the counts over a row's chunks: OFF[u, c] = (selected elements before c, equal elements before c,
# greater blocks before c, equal blocks before c); TAKE[u] = (element ties still needed, block ties still needed, totals).
_PREFIX = r"""
    const uint Tm = dims[0];
    const uint NC = dims[1];
    const uint u = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint L = min(uint(max(lens[u], 0)), uint(Tm));
    const uint nel = (L + BS - 1) / BS;
    const uint nd = nel > 0 ? nel - 1 : 0;
    const uint Ke = KDE < L ? KDE : L;
    const uint Kb = FUSE ? (KDB < nd ? KDB : nd) : 0;
    if (tid == 0) {
        uint gte = 0, gtbe = 0;
        for (uint c = 0; c < NC; ++c) {
            gte += cnt[(ulong(u) * NC + c) * 4 + 0];
            if (FUSE) gtbe += cnt[(ulong(u) * NC + c) * 4 + 2];
        }
        const uint needE = Ke > gte ? Ke - gte : 0;
        const uint needB = FUSE ? (Kb > gtbe ? Kb - gtbe : 0) : 0;
        uint se = 0, ee = 0, gb = 0, eb = 0;
        for (uint c = 0; c < NC; ++c) {
            const uint gt = cnt[(ulong(u) * NC + c) * 4 + 0];
            const uint eq = cnt[(ulong(u) * NC + c) * 4 + 1];
            const uint g2 = cnt[(ulong(u) * NC + c) * 4 + 2];
            const uint e2 = cnt[(ulong(u) * NC + c) * 4 + 3];
            off[(ulong(u) * NC + c) * 4 + 0] = se; off[(ulong(u) * NC + c) * 4 + 1] = ee;
            off[(ulong(u) * NC + c) * 4 + 2] = gb; off[(ulong(u) * NC + c) * 4 + 3] = eb;
            const uint rem = needE > ee ? needE - ee : 0;
            const uint take = eq < rem ? eq : rem;
            se += gt + take;
            ee += take;
            if (FUSE) {
                const uint remb = needB > eb ? needB - eb : 0;
                const uint takeb = e2 < remb ? e2 : remb;
                gb += g2 + takeb;
                eb += takeb;
            }
        }
        take[ulong(u) * 4 + 0] = needE;
        take[ulong(u) * 4 + 1] = needB;
        take[ulong(u) * 4 + 2] = se;
        take[ulong(u) * 4 + 3] = gb;
    }
"""

# Compact in ascending index order: elements to out[u, 0..K-1] (-1 tail from chunk 0); FUSE: kept blocks expanded to the bool mask
# (last block: finite only). Item (tid, j) of a chunk is global index c * CS + tid * BS + j: ascending in (tid, j).
_WRITE = r"""
""" + _ROW_DIMS + r"""
    const uint nel = (L + BS - 1) / BS;
    const uint lastb = (L - 1) / BS;
    const uint nd = nel > 0 ? nel - 1 : 0;
    const uint T0 = st[ulong(u) * 4 + 0];
    const uint T0b = st[ulong(u) * 4 + 2];
    const uint b0 = c * 256, b1 = min(nel, b0 + 256u);
    const uint off0 = off[(ulong(u) * NC + c) * 4 + 0];
    const uint eq0 = off[(ulong(u) * NC + c) * 4 + 1];
    const uint gtb0 = off[(ulong(u) * NC + c) * 4 + 2];
    const uint eqb0 = off[(ulong(u) * NC + c) * 4 + 3];
    const uint needE = take[ulong(u) * 4 + 0];
    const uint needB = take[ulong(u) * 4 + 1];
    const uint totE = take[ulong(u) * 4 + 2];
    const bool alle = L <= KDE;
    const bool allb = FUSE && nd <= KDB;
    threadgroup uint pse[256], eqe[256], gbb[256], ebb[256];
    uint eqi = 0, seli = 0, gbi = 0, ebi = 0;
    float bmax = -INFINITY;
    const uint bb = b0 + tid;
    if (bb < b1) {
        const uint t0 = bb * BS;
        const uint te = min(L, t0 + BS);
        for (uint t = t0; t < te; ++t) {
            bmax = max(bmax, float(sc[t]));
            if (alle) { seli += 1; continue; }
            const uint ek = idxf_ekey(sc, t);
            eqi += (ek == T0);
        }
        if (FUSE) {
            if (allb) { gbi = 1; }
            else {
                const uint bk = (KW == 16) ? idxf_bkey16(bmax) : idxf_bkey32(bmax);
                gbi = (bk > T0b); ebi = (bk == T0b);
            }
        }
    }
    pse[tid] = 0; eqe[tid] = eqi; gbb[tid] = gbi; ebb[tid] = ebi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ebe = eq0;
    for (uint i = 0; i < tid; ++i) ebe += eqe[i];
    uint ebprep = eqb0;
    for (uint i = 0; i < tid; ++i) ebprep += ebb[i];
    if (!alle && bb < b1) {
        const uint t0 = bb * BS;
        const uint te = min(L, t0 + BS);
        uint ein = 0;
        for (uint t = t0; t < te; ++t) {
            const uint ek = idxf_ekey(sc, t);
            if (ek > T0) seli += 1;
            else if (ek == T0) { if (ebe + (ein++) < needE) seli += 1; }
        }
    }
    pse[tid] = seli;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = off0;
    for (uint i = 0; i < tid; ++i) base += pse[i];
    if (bb < b1) {
        const uint t0 = bb * BS;
        const uint te = min(L, t0 + BS);
        if (alle) {
            for (uint t = t0; t < te; ++t) out[ulong(u) * K + base + (t - t0)] = int(t);
        } else {
            uint ein = 0, s = 0;
            for (uint t = t0; t < te; ++t) {
                const uint ek = idxf_ekey(sc, t);
                bool sel = ek > T0;
                if (ek == T0) sel = (ebe + (ein++) < needE);
                if (sel) out[ulong(u) * K + base + (s++)] = int(t);
            }
        }
    }
    if (FUSE) {
        if (bb == lastb && bb < nel) {
            for (uint t = bb * BS; t < L; ++t) mout[ulong(u) * Tm + t] = (bmax > -INFINITY);
        } else if (bb < b1 && bb != lastb && bb < nd) {
            bool keep = allb || (gbi == 1) || (ebi == 1 && (ebprep < needB));
            keep = keep && (bmax > -INFINITY);
            const uint t0 = bb * BS;
            const uint te = min(L, t0 + BS);
            for (uint t = t0; t < te; ++t) mout[ulong(u) * Tm + t] = keep;
        }
        {   // columns at or past the row's width are never candidates: written too, the output buffer is a recycled one (its old bytes leak otherwise)
            const uint z0 = max(L, bb * BS), z1 = min(Tm, (bb + 1) * BS);
            for (uint t = z0; t < z1; ++t) mout[ulong(u) * Tm + t] = false;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0 && c == 0) {
        for (uint i = totE; i < uint(K); ++i) out[ulong(u) * K + i] = -1;
    }
"""



def _dts(dt) -> str:
    return {mx.float16: "f16", mx.bfloat16: "bf16", mx.float32: "f32"}[dt]


def _kernel(name: str, inputs: list, outputs: list, source: str):
    k = KN._kern(None, name, inputs, outputs, source, _HDR)
    return k


def _run(scores: mx.array, lens: mx.array, k: int, kb: int, bs: int, fuse: bool):
    """Shared engine: exact top-k (and, fused, the candidate mask) of scores [N, Tm] with runtime widths lens [N].
    k = elements kept, kb = blocks kept (fused only), bs = block size. Returns (idx [N, k] int32, mask [N, Tm] bool or None)."""
    N, Tm = scores.shape
    assert lens.shape == (N,) and k >= 1 and (not fuse or kb >= 2)
    dt = scores.dtype
    assert dt in (mx.float16, mx.bfloat16, mx.float32), dt
    if N * Tm < 8:                                          # MLX binds fewer than 8 elements in the constant address space, the kernels read a device pointer
        scores = mx.pad(scores.reshape(-1), (0, 8 - N * Tm))
    kw = 16 if dt != mx.float32 else 32
    npass = kw // 8
    assert Tm >= 1
    nc = max(1, -(-Tm // (256 * bs)))
    assert bs >= 1 and 256 * bs >= 1
    tmpl_c = {"BS": bs, "KW": kw, "KDE": k, "KDB": kb - 1 if fuse else 1, "FUSE": fuse}
    dims = mx.array([Tm, nc], dtype=mx.uint32)              # runtime widths: a template width would build ~7 new pipelines (~200 ms) per new Tm
    ncb = nc
    part = mx.zeros((N * ncb, 512), dtype=mx.uint32)
    st = mx.zeros((N, 4), dtype=mx.uint32)
    for p in range(npass):
        kh = _kernel(f"kyojin_idxf_hist_{_dts(dt)}_{int(fuse)}", ["scores", "lens", "st", "dims"], ["part"], _HIST)
        part = kh(inputs=[scores, lens, st, dims], template=[("T", dt), ("PS", p), ("NP", npass), *tmpl_c.items()],
                  grid=(N * ncb * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N * ncb, 512)],
                  output_dtypes=[mx.uint32])[0]
        kt = _kernel("kyojin_idxf_thr", ["part", "lens", "st", "dims"], ["stn"], _THRESH)
        st = kt(inputs=[part, lens, st, dims], template=[*tmpl_c.items()],
                grid=(N * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N, 4)],
                output_dtypes=[mx.uint32])[0]
    kc = _kernel(f"kyojin_idxf_count_{_dts(dt)}_{int(fuse)}", ["scores", "lens", "st", "dims"], ["cnt"], _COUNT)
    cnt = kc(inputs=[scores, lens, st, dims], template=[("T", dt), *tmpl_c.items()],
             grid=(N * ncb * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N * ncb, 4)],
             output_dtypes=[mx.uint32])[0]
    kp = _kernel("kyojin_idxf_prefix", ["cnt", "lens", "dims"], ["off", "take"], _PREFIX)
    off, take = kp(inputs=[cnt, lens, dims], template=[*tmpl_c.items()],
                    grid=(N * 32, 1, 1), threadgroup=(32, 1, 1), output_shapes=[(N * ncb, 4), (N, 4)],
                    output_dtypes=[mx.uint32, mx.uint32])
    kwr = _kernel(f"kyojin_idxf_write_{_dts(dt)}_{int(fuse)}", ["scores", "lens", "st", "off", "take", "dims"], ["out", "mout"], _WRITE)
    mshape = (N, Tm) if fuse else (1,)
    out, mout = kwr(inputs=[scores, lens, st, off, take, dims],
                    template=[("T", dt), ("K", k), *tmpl_c.items()],
                    grid=(N * ncb * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(N, k), mshape],
                    output_dtypes=[mx.int32, mx.bool_])
    return out, (mout if fuse else None)


def topk_mt(scores: mx.array, lens: mx.array, k: int) -> mx.array:
    """The `k` best columns t < lens[u] of scores [N, Tm], int32 [N, k] ascending with a -1 tail: bit-identical to
    dsv4_core.index_topk_rt (and the stock sort/argsort chain), on a multi-threadgroup grid."""
    out, _ = _run(scores, lens, k, 2, 8, False)
    return out


def select_fused(scores: mx.array, lens: mx.array, k: int, topk_blocks: int, block_size: int = 8):
    """Fused exact selection for a candidate-source indexer layer: (idx [N, k] int32, mask [N, Tm] bool), bit-identical to
    (index_topk_rt, candidate_mask_rt). Any block_size with 256 * block_size covering a chunk (one block per thread)."""
    return _run(scores, lens, k, topk_blocks, block_size, True)


_SELECT = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint NT = 1024;
    constexpr uint NS = NT / 32;
    const uint nn = n[0];
    const uint cnt = (MODE == 1) ? ((nn + 7) / 8) : nn;
    const uint Kk = metal::min(uint(K), cnt);
    const uint lastb = (nn - 1) / 8;
    threadgroup atomic_uint hist[256];
    threadgroup uint sh[8];
    threadgroup uint red[NS];
    #define ITEM_KEY(i) ((MODE == 1) ? ((uint(i) == lastb) ? (sizeof(T) == 4 ? 0xFFFFFFFFu : 0xFFFFu) : skey(static_cast<T>(blockmax(sc, nn, uint(i))))) : ((HASV && !vmask[i]) ? 0u : FIN ? fkey(sc[i]) : skey(sc[i])))
    // radix select, NP passes of 8 bits from the top: after pass p `pre` is the top 8 (p + 1) bits of the K-th key, `above` the number of keys strictly above it
    uint pre = 0, above = 0;
    for (uint p = 0; p < uint(NP); ++p) {
        const uint shift = 8u * (uint(NP) - 1u - p);
        if (tid < 256) { atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < cnt; i += NT) {
            const uint k = ITEM_KEY(i);
            if ((p == 0 || (k >> (shift + 8u)) == pre) && !(FIN && k == 0u)) { atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {   // bin of the K-th key: first bin from the top whose running count reaches `need` (255 - t, t = the first thread with an inclusive prefix >= need), parallel scan
            const uint need = Kk - above;
            const uint c = (tid < 256) ? atomic_load_explicit(&hist[255u - tid], memory_order_relaxed) : 0u;
            uint incl = simd_prefix_inclusive_sum(c);
            if (lane == 31) { red[sg] = incl; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint off = 0;
            for (uint g = 0; g < sg; ++g) { off += red[g]; }
            incl += off;
            if (tid < 256) {
                const uint excl = incl - c;
                if ((incl >= need && (tid == 0 || excl < need)) || (tid == 255 && incl < need)) { sh[0] = 255u - tid; sh[1] = above + excl; }
                if (tid == 255) { sh[2] = incl; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (FIN && p == 0 && sh[2] <= Kk) { above = sh[2]; break; }                          // no more finite scores than K: all of them (pre 0)
        pre = (p == 0 ? 0u : (pre << 8)) | sh[0];
        above = sh[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint T0 = pre;
    const uint needTie = Kk - above;
    const uint R = (cnt + NT - 1) / NT;
    const uint lo = tid * R, hi_i = metal::min(lo + R, cnt);
    uint gt = 0, eq = 0;
    for (uint i = lo; i < hi_i; ++i) { uint k = ITEM_KEY(i); gt += (k > T0); eq += (k == T0); }
    uint tot;
    const uint eqPref = tg_excl_scan(eq, red, sg, lane, NS, tot);
    const uint tieTake = (eqPref >= needTie || (FIN && T0 == 0u)) ? 0u : metal::min(eq, needTie - eqPref);
    if (MODE == 0) {
        uint total2;
        uint pos = tg_excl_scan(gt + tieTake, red, sg, lane, NS, total2);
        if (FIN) { for (uint j = total2 + tid; j < uint(K); j += NT) { out[j] = -1; } }      // fewer than K finite scores
        uint seen = 0;
        for (uint i = lo; i < hi_i; ++i) {
            uint k = ITEM_KEY(i);
            if (k > T0) { out[pos++] = int(i); }
            else if (k == T0) { if (seen < tieTake) { out[pos++] = int(i); } seen++; }
        }
    } else {
        uint seen = 0;
        for (uint i = lo; i < hi_i; ++i) {
            uint k = ITEM_KEY(i);
            bool sel = (k > T0);
            if (k == T0) { sel = seen < tieTake; seen++; }
            sel = sel && (blockmax(sc, nn, i) > -INFINITY);
            uint e = metal::min(i * 8 + 8, nn);
            for (uint j = i * 8; j < e; ++j) { out[j] = sel; }
        }
    }
"""


# ---- multi-threadgroup radix select (MODE 0, long key lists): the same passes / tie rule / ascending output as _SELECT, the key list split in chunks of
# SEL_CH keys, one threadgroup each (the one-threadgroup kernel streams every key through one core). Per pass: chunk histograms (HIST), one threadgroup
# sums them and picks the bin (PICK, state = [key prefix, count strictly above]); then chunk counts of the keys above / equal to the K-th key (CNT) and an
# ordered write (OUT: each chunk's offset from the counts of the chunks before it; ties to the lower index).
SEL_CH = 4096
SEL_MULTI_MIN = 65536   # keys from which select() takes the multi-threadgroup path (op bench on real ds41 index scores: 1tg ahead at 32K, multi from 64K)
_SEL_KEY = "#define SKEY(i) ((HASV && !vmask[i]) ? 0u : skey(sc[i]))\n"
_SEL_HIST = _SEL_KEY + r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint g = threadgroup_position_in_grid.x;
    constexpr uint NT = 256;
    const uint nn = n[0];
    const uint shift = 8u * (uint(NP) - 1u - uint(P));
    const uint pre = st[0];
    threadgroup atomic_uint hist[256];
    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b0 = g * uint(CH), b1 = metal::min(b0 + uint(CH), nn);
    uint rb = 0u, rc = 0u;
    for (uint i = b0 + tid; i < b1; i += NT) {
        const uint k = SKEY(i);
        if (P == 0 || (k >> (shift + 8u)) == pre) {
            const uint b = (k >> shift) & 255u;
            if (rc != 0u && b == rb) { ++rc; } else { if (rc != 0u) { atomic_fetch_add_explicit(&hist[rb], rc, memory_order_relaxed); } rb = b; rc = 1u; }
        }
    }
    if (rc != 0u) { atomic_fetch_add_explicit(&hist[rb], rc, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    h[g * 256u + tid] = atomic_load_explicit(&hist[tid], memory_order_relaxed);
"""
def _sel_pick_src(cnt: bool) -> str:
    """One pass's bin of the K-th key from the chunk histograms: state [key prefix, count strictly above] grows by 8 bits. cnt (the second of two passes, over
    h0 / h1): the same launch also writes each chunk's counts above / equal to the K-th key."""
    tail = """    const uint lo8 = sh[0];
    if (tid == 0) { so[0] = (hi8 << 8) | lo8; so[1] = sh[1]; }
    for (uint g = tid; g < G; g += 256u) {
        uint gt = 0u;
        for (uint b = hi8 + 1u; b < 256u; ++b) { gt += h0[g * 256u + b]; }
        for (uint b = lo8 + 1u; b < 256u; ++b) { gt += h1[g * 256u + b]; }
        c[2u * g] = gt;
        c[2u * g + 1u] = h1[g * 256u + lo8];
    }
""" if cnt else "    if (tid == 0) { so[0] = (P == 0 ? 0u : (hi8 << 8)) | sh[0]; so[1] = sh[1]; }\n"
    return r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint nn = n[0];
    const uint G = (nn + uint(CH) - 1u) / uint(CH);
    const uint Kk = metal::min(uint(K), nn);
    const uint hi8 = st[0], above = st[1];
    threadgroup uint red[8];
    threadgroup uint sh[2];
    const uint bin = 255u - tid;
    uint cc = 0u;
    for (uint g = 0; g < G; ++g) { cc += HIST[g * 256u + bin]; }
    const uint need = Kk - above;
    uint incl = simd_prefix_inclusive_sum(cc);
    if (lane == 31) { red[sg] = incl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0;
    for (uint s = 0; s < sg; ++s) { off += red[s]; }
    incl += off;
    const uint excl = incl - cc;
    if ((incl >= need && (tid == 0 || excl < need)) || (tid == 255 && incl < need)) { sh[0] = bin; sh[1] = above + excl; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""".replace("HIST", "h1" if cnt else "h") + tail


_BLOCKMAX = r"""
    const uint i = thread_position_in_grid.x;
    const uint nn = n[0];
    const uint nb = (nn + 7u) / 8u;
    if (i >= nb) { return; }
    const uint lastb = (nn - 1u) / 8u;
    out[i] = (i == lastb) ? static_cast<T>(INFINITY) : static_cast<T>(blockmax(sc, nn, i));
"""

_SEL_CNT = _SEL_KEY + r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x;
    constexpr uint NT = 256;
    const uint nn = n[0];
    const uint T0 = st[0];
    threadgroup uint red[8];
    const uint b0 = g * uint(CH), b1 = metal::min(b0 + uint(CH), nn);
    uint gt = 0u, eq = 0u;
    for (uint i = b0 + tid; i < b1; i += NT) { const uint k = SKEY(i); gt += (k > T0); eq += (k == T0); }
    uint tg_, te_;
    tg_excl_scan(gt, red, sg, lane, NT / 32, tg_);
    tg_excl_scan(eq, red, sg, lane, NT / 32, te_);
    if (tid == 0) { c[2u * g] = tg_; c[2u * g + 1u] = te_; }
"""
_SEL_OUT = _SEL_KEY + r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x;
    constexpr uint NT = 256;
    constexpr uint R = uint(CH) / NT;
    const uint nn = n[0];
    const uint Kk = metal::min(uint(K), nn);
    const uint T0 = st[0];
    const uint needTie = Kk - st[1];
    threadgroup uint red[8];
    uint pg = 0u, pe = 0u;
    for (uint q = tid; q < g; q += NT) { pg += c[2u * q]; pe += c[2u * q + 1u]; }
    uint gtB, eqB;
    tg_excl_scan(pg, red, sg, lane, NT / 32, gtB);
    tg_excl_scan(pe, red, sg, lane, NT / 32, eqB);
    const uint tq = (needTie > eqB) ? metal::min(c[2u * g + 1u], needTie - eqB) : 0u;     // ties this chunk takes (the first needTie ties by index)
    if (c[2u * g] == 0u && tq == 0u) { return; }
    const uint base = gtB + metal::min(eqB, needTie);
    const uint b0 = g * uint(CH), b1 = metal::min(b0 + uint(CH), nn);
    const uint lo = metal::min(b0 + tid * R, b1), hi = metal::min(lo + R, b1);
    uint gt = 0u, eq = 0u;
    for (uint i = lo; i < hi; ++i) { const uint k = SKEY(i); gt += (k > T0); eq += (k == T0); }
    uint tot;
    const uint eqPref = tg_excl_scan(eq, red, sg, lane, NT / 32, tot);
    const uint tieTake = (eqPref >= tq) ? 0u : metal::min(eq, tq - eqPref);
    uint pos = base + tg_excl_scan(gt + tieTake, red, sg, lane, NT / 32, tot);
    uint seen = 0u;
    for (uint i = lo; i < hi; ++i) {
        const uint k = SKEY(i);
        if (k > T0) { out[pos++] = int(i); }
        else if (k == T0) { if (seen < tieTake) { out[pos++] = int(i); } seen++; }
    }
"""


def _sel_kernels():
    return tuple(KN._kern(None, "kyojin_dsa_selm_" + name, ins, outs, src, _HEADER) for name, ins, outs, src in (
        ("hist", "sc n vmask st", "h", _SEL_HIST), ("pick", "h n st", "so", _sel_pick_src(False)), ("cnt", "sc n vmask st", "c", _SEL_CNT),
        ("out", "sc n vmask st c", "out", _SEL_OUT), ("pick_cnt", "h0 h1 n st", "so c", _sel_pick_src(True))))


def select_multi(sc: mx.array, n: mx.array, n_host: int, topk: int, valid: mx.array | None = None) -> mx.array:
    """select() over SEL_CH-key chunks, one threadgroup each: the same indices as the one-threadgroup kernel"""
    kh, kp, kc, ko, kpc = _sel_kernels()
    has = valid is not None
    vm = valid if has else _nomask()
    G = -(-n_host // SEL_CH)
    np_ = _passes(sc)
    st = _k.get("selm_st0")
    if st is None:
        st = _k["selm_st0"] = mx.zeros((2,), dtype=mx.uint32)
    scan_t = [("T", sc.dtype), ("HASV", has), ("CH", SEL_CH)]

    def hist(st, p):
        return _launch(kh, [sc, n, vm, st], [("T", sc.dtype), ("NP", np_), ("P", p), ("HASV", has), ("CH", SEL_CH)], G, 8, (G * 256,), mx.uint32)

    def pick(h, st, p):
        return _launch(kp, [h, n, st], [("P", p), ("K", topk), ("CH", SEL_CH)], 1, 8, (2,), mx.uint32)

    if np_ == 2:                                             # two passes: the second pick and the chunk counts share one launch
        h0 = hist(st, 0)
        st1 = pick(h0, st, 0)
        h1 = hist(st1, 1)
        st, c = kpc(inputs=[h0, h1, n, st1], template=[("K", topk), ("CH", SEL_CH)], grid=(256, 1, 1), threadgroup=(256, 1, 1),
                    output_shapes=[(2,), (G * 2,)], output_dtypes=[mx.uint32, mx.uint32])
    else:
        for p in range(np_):
            st = pick(hist(st, p), st, p)
        c = _launch(kc, [sc, n, vm, st], scan_t, G, 8, (G * 2,), mx.uint32)
    return _launch(ko, [sc, n, vm, st, c], scan_t + [("K", topk)], G, 8, (min(topk, n_host),), mx.int32)


def _passes(sc) -> int:
    """radix passes of 8 bits over a whole key of these scores"""
    return 4 if sc.dtype == mx.float32 else 2


def _select_one(name: str, sc, n, vmask, topk: int, mode: int, np_: int, has: bool, width: int, dt):
    """_SELECT on one row: MODE 0 the `topk` indices, MODE 1 the bool mask of the `topk` best 8-key blocks."""
    k = KN._kern(None, name, "sc n vmask", "out", _SELECT, _HEADER)
    return _launch(k, [sc, n, vmask], [("T", sc.dtype), ("K", topk), ("MODE", mode), ("NP", np_), ("HASV", has), ("FIN", False)], 1, 32, (width,), dt)


def select(sc: mx.array, n: mx.array, n_host: int, topk: int, valid: mx.array | None = None) -> mx.array:
    """Indices (int32, ascending) of the min(topk, n) largest scores, ties to the lower index. `valid` (bool [n]) sends invalid keys to the bottom."""
    if n_host >= SEL_MULTI_MIN:
        return select_multi(sc, n, n_host, topk, valid)
    has = valid is not None
    return _select_one("kyojin_dsa_select", sc, n, valid if has else _nomask(), topk, 0, _passes(sc), has, min(topk, n_host), mx.int32)


def candidate_mask(sc: mx.array, n: mx.array, n_host: int, topk_blocks: int, block: int = 8) -> mx.array:
    """The stock `select_candidate_blocks` for one query: bool [n]."""
    assert block == 8
    return _select_one("kyojin_dsa_candidates", sc, n, _nomask(), topk_blocks, 1, _passes(sc), False, n_host, mx.bool_)


def candidate_blocks(sc: mx.array, n: mx.array, n_host: int, topk_blocks: int, block: int = 8) -> mx.array:
    """Multi-TG candidate block selection: returns ascending int32 [min(topk_blocks, nblk)] (-1 for -inf blocks), last block pinned."""
    assert block == 8
    nblk = (n_host + 7) // 8
    kb = KN._kern(None, "kyojin_dsa_bmax", "sc n", "out", _BLOCKMAX, _HEADER)
    bm = kb(inputs=[sc, n], template=[("T", sc.dtype)], grid=((-(-nblk // 256)) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(nblk,)], output_dtypes=[sc.dtype])[0]
    ids = select(bm, mx.array([nblk], dtype=mx.int32), nblk, topk_blocks)
    return mx.where(bm[ids] > -mx.inf, ids, -1).astype(mx.int32)


def _select_sessions_src() -> str:
    old = "    const uint tid = thread_position_in_threadgroup.x;\n"
    assert _SELECT.count("n[0]") == 1
    new = ("    const uint row = threadgroup_position_in_grid.x;\n    const auto sc = sca + ulong(row) * uint(sca_shape[1]);\n"
           "    device auto* out = outa + ulong(row) * uint(OK);\n" + old)
    return MSL.derive(_SELECT, (old, new)).replace("n[0]", "uint(lens[row])")

def _select_rows(name: str, sc, TM: int, lens, S: int, topk: int, mode: int, np_: int, width: int, dt, finite: bool = False):
    k = KN._kern((), name, "sca lens vmask", "outa", _select_sessions_src, _HEADER)
    return _launch(k, [sc.reshape(S, TM), lens, _nomask()], [("T", sc.dtype), ("K", topk), ("MODE", mode), ("NP", np_), ("HASV", False), ("FIN", finite), ("OK", width)],
                S, 32, (S, width), dt)


def select_sessions(sc: mx.array, TM: int, lens: mx.array, S: int, topk: int) -> mx.array:
    """S one-row `select` (no valid mask) in one launch, one threadgroup per row: sc [S, TM] or flat (scores_sessions) -> int32 [S, topk]."""
    return _select_rows("kyojin_dsa_select_s", sc, TM, lens, S, topk, 0, _passes(sc), topk, mx.int32)


def candidate_mask_sessions(sc: mx.array, TM: int, lens: mx.array, S: int, topk_blocks: int) -> mx.array:
    """S one-row `candidate_mask` in one launch: sc [S * TM] -> bool [S, TM] (row r: the mask of session r on its first n_r entries)."""
    return _select_rows("kyojin_dsa_candidates_s", sc, TM, lens, S, topk_blocks, 1, _passes(sc), TM, mx.bool_)


SAMPLE_MIN = 12           # keys for each one kept from which a row is cut by a sampled bound first (8192 x 16384 keys, k 2048: 3.39 ms whole, 3.80 sampled)
SAMPLE_ROOM = 5120        # candidates a threadgroup holds


def sample_plan(N: int, k: int):
    """(samples M, step between them, rank of the bound in the sample, candidates held) of `select_sampled`; None: the row is ranked whole. The rank is 5
    sigma past the one that would leave k candidates, the room 5 sigma past what that rank leaves; the smallest sample from 4096 up whose room fits."""
    if N < 16384 or N < SAMPLE_MIN * k:
        return None
    M = 4096
    while N // M >= 4:
        step = N // M
        mu = k / step
        rank = int(mu + 5 * mu ** .5) + 2
        room = int(step * (rank + 5 * rank ** .5)) + 64
        if room <= SAMPLE_ROOM:
            return M, step, rank, room
        M *= 2
    return None


def _select_sampled_src() -> str:
    """_SELECT over two stages (the sizes of the sample come in `prm`: one program for every key count): the radix passes rank a sample of the row (3 of the 4 bytes: a bound rounded down), one read of the row keeps the keys from that
    bound on, in key order, and the same passes rank those. Fewer than K or more than CAP of them (a sample that misled, a pile of equal scores): all keys."""
    return MSL.derive(
        _select_sessions_src(),
        ("    // radix select, NP passes", "    threadgroup uint cand[CAP];\n    const uint STEP = prm[1];\n    uint cn = prm[0], want = prm[2];\n    bool comp = false;\n"
         "    #define AT(i) (stage == 0u ? (uint(i) * STEP + ((uint(i) * 2654435761u) >> 7) % STEP) : comp ? cand[i] : uint(i))\n    // radix select, NP passes"),
        ("fkey(sc[i]) : skey(sc[i])", "fkey(sc[AT(i)]) : skey(sc[AT(i)])"),
        ("    uint pre = 0, above = 0;\n    for (uint p = 0; p < uint(NP); ++p) {",
         "    uint pre = 0, above = 0, stage = 0;\n    for (;; ++stage) {\n    pre = 0; above = 0;\n    for (uint p = 0; p < (stage == 0u ? 3u : uint(NP)); ++p) {"),
        ("for (uint i = tid; i < cnt; i += NT)", "for (uint i = tid; i < cn; i += NT)"),
        ("const uint need = Kk - above;", "const uint need = want - above;"),
        ("sh[2] <= Kk", "sh[2] <= want"),
        ("    const uint T0 = pre;\n", """    if (stage == 1u) { break; }
    const uint low = metal::max(1u, pre << 8), RW = (cnt + NT - 1) / NT, w0 = tid * RW, w1 = metal::min(w0 + RW, cnt);
    uint bits[WORDS], got = 0;
    for (uint w = 0; w < WORDS; ++w) { bits[w] = 0u; }
    for (uint i = w0; i < w1; ++i) { const uint in = uint(fkey(sc[i]) >= low); bits[(i - w0) >> 5] |= in << ((i - w0) & 31u); got += in; }
    uint all;
    uint at = tg_excl_scan(got, red, sg, lane, NS, all);
    comp = all >= Kk && all <= CAP;
    if (comp) {
        for (uint w = 0; w < WORDS; ++w) { for (uint b = bits[w]; b != 0u; b &= b - 1u) { cand[at++] = w0 + w * 32u + ctz(b); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cn = comp ? all : cnt;
    want = Kk;
    }
    const uint T0 = pre;
"""),
        ("const uint R = (cnt + NT - 1) / NT;", "const uint R = (cn + NT - 1) / NT;"),
        ("hi_i = metal::min(lo + R, cnt);", "hi_i = metal::min(lo + R, cn);"),
        ("out[pos++] = int(i);", "out[pos++] = int(AT(i));", 2))


def select_sampled(sc: mx.array, k: int) -> mx.array:
    """`select_finite` of fp32 scores in one read of each row and a small exact selection (sample_plan gives its sizes): the same ids"""
    S, N = sc.shape
    words = 1 << max(0, -(-N // 32768) - 1).bit_length()           # keys a thread flags, in 32s: by doublings, so few programs
    kern = KN._kern((), "kyojin_tok_select_smp", "sca lens vmask prm", "outa", _select_sampled_src, _HEADER)
    return _launch(kern, [sc, mx.array([N] * S, dtype=mx.int32), _nomask(), mx.array(sample_plan(N, k)[:3], dtype=mx.uint32)],
                   [("T", sc.dtype), ("K", k), ("MODE", 0), ("NP", 4), ("HASV", False), ("FIN", True), ("OK", k), ("CAP", SAMPLE_ROOM), ("WORDS", words)], S, 32, (S, k), mx.int32)


def select_finite(sc: mx.array, k: int) -> mx.array:
    """the k best finite scores of each row of sc [S, N], one threadgroup per row: int32 [S, k] ascending, ties to the lower key, then -1"""
    S, N = sc.shape
    if sc.dtype == mx.float32 and (S >= 128 or N >= 65536) and sample_plan(N, k) is not None:      # 12 rows x 32768 keys: 0.20 ms whole, 0.23 sampled
        return select_sampled(sc, k)
    return _select_rows("kyojin_tok_select", sc, N, mx.array([N] * S, dtype=mx.int32), S, k, 0, _passes(sc), k, mx.int32, True)


def topk(sc: mx.array, k: int, lens: mx.array | None = None) -> mx.array:
    """THE DSA indexer top-k op: int32 [N, k] indices of the k best keys of each row of sc [N, Tm], ascending, ties to the lower key, -1 where a row has fewer
    than k finite scores. lens int32 [N]: visible keys per row (None: all)."""
    if lens is not None:
        return topk_mt(sc, lens, int(k))
    R, N = sc.shape
    if not 0 < k <= N:
        return topk_mt(sc, mx.full((R,), N, dtype=mx.int32), k)
    if mx.default_device() != mx.gpu:
        return topk_finite(sc, k)
    if R <= 8 and N > SEL_MULTI_MIN:                         # one threadgroup streams a long row through one core: split it (1 x 131K: 92 us, 141 in one)
        from . import gpu_port_glue as _GP
        return _GP.tok_topk(sc, k)
    # BACKEND-ONLY: 256-bin atomic histograms, not portable_tok_topk_core (15 compares a key and digit): 1 x 10K 21 vs 59 us, 1 x 33K 43 vs 89, 512 x 10K 259 vs 434
    return select_finite(sc, k)
