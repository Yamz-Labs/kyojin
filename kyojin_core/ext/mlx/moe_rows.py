# SPDX-License-Identifier: MIT
"""Routed EXL3 experts of a few rows to a prompt piece, planned on the device: the (row, expert) pairs are sorted by expert and cut into row blocks by one
launch, then every block runs the fused trellis decode + matmul2d of metal_nax once. No count comes back to the host, so the call stays lazy (a decode step)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN, metal_nax as NX

# Block shapes (rows, sub-blocks, output columns, k step), tallest first. An expert is cut in blocks of the tallest, its last rows go to the smallest one that holds them: a
# kernel that also has the registers of a taller block is slower on the few rows it is given. Every shape is one launch. us a block, 5120 x 2304 at 3 bits, gate + up + down:
# 64 rows 59, 32 rows 36, 16 rows 29; 128 rows in one block, on registers or on a tile in threadgroup memory: 130 to 258
SHAPES = ((32, 2, 32, 64), (32, 1, 32, 64), (16, 1, 32, 64))

# single-threadgroup sort + fused 256-thread parallel prefix sum for cum, roff, and the block tables (exact order of the serial scan, 1.20x-1.82x faster on M5 Ultra)
_PLAN = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint E = params[0], P = params[1], TOPK = params[2];
    constexpr uint H[NC + 1] = {HEIGHTS, 0u};
    const auto NB = params + 3;                                          // entries of each table
    device uint* const btab[NC] = {TABS};
    for (uint e = tid; e < E; e += 256u) counts[e] = 0u;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint p = tid; p < P; p += 256u) {
        const uint e = uint(ids[p]);
        atomic_fetch_add_explicit(((device atomic_uint*)counts) + uint(rank[e]), 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint sum[8][NC + 1];                                      // rows, then the blocks of each shape: of the simdgroups before
    threadgroup uint base[NC + 1];                                        // of the experts before
    threadgroup uint tot[NC + 1];
    if (tid == 0u) { for (uint k = 0u; k <= NC; ++k) base[k] = 0u; roff[2u * E] = 2u * P; }
    for (uint k = 0u; k < NC; ++k) for (uint i = tid; i < NB[k]; i += 256u) btab[k][i] = 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint e0 = 0u; e0 < E; e0 += 256u) {
        const uint e = e0 + tid;
        const uint c = e < E ? counts[e] : 0u, full = c / H[0], left = c - full * H[0];
        uint n[NC + 1], pre[NC + 1];
        n[0] = c;
        for (uint k = 0u; k < NC; ++k) n[k + 1u] = (k == 0u ? full : 0u) + uint(left > H[k + 1u] && left <= H[k]);
        for (uint k = 0u; k <= NC; ++k) {
            pre[k] = simd_prefix_exclusive_sum(n[k]);
            const uint t = simd_sum(n[k]);
            if (thread_index_in_simdgroup == 0u) sum[simdgroup_index_in_threadgroup][k] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) for (uint k = 0u; k <= NC; ++k) {
            uint a = 0u;
            for (uint s = 0u; s < 8u; ++s) { const uint v = sum[s][k]; sum[s][k] = a; a += v; }
            tot[k] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < E) {
            const uint cv = base[0] + sum[simdgroup_index_in_threadgroup][0] + pre[0];
            cum[e] = cv; cursor[e] = cv; roff[e] = cv; roff[E + e] = P + cv;
            for (uint k = 0u; k < NC; ++k) {
                const uint bo = base[k + 1u] + sum[simdgroup_index_in_threadgroup][k + 1u] + pre[k + 1u], first = k == 0u ? 0u : full;
                for (uint b = 0u; b < n[k + 1u]; ++b) btab[k][bo + b] = (e << 16) | ((first + b) * (H[0] / 16u));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) for (uint k = 0u; k <= NC; ++k) base[k] += tot[k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) { cum[E] = base[0]; cursor[E] = base[0]; }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint p = tid; p < P; p += 256u) {
        const uint e0 = uint(ids[p]);
        const uint e = uint(rank[e0]);
        const uint slot = atomic_fetch_add_explicit(((device atomic_uint*)cursor) + e, 1u, memory_order_relaxed);
        tok[slot] = p / TOPK;
        ids_s[slot] = int(e0);
        wts_s[slot] = wts[p];
        inv[p] = slot;
    }
"""


def block_caps(pairs: int, experts: int, heights: tuple) -> tuple:
    """most blocks of each height that `pairs` pairs over `experts` experts can fill; >= 16: a device buffer, not the constant space"""
    least = (*(h + 1 for h in heights[1:]), 1)                            # rows an expert has left when its last block is of this height
    return tuple(max(16, min(experts, pairs // m) + (pairs // heights[0] if k == 0 else 0)) for k, m in enumerate(least))


def shapes_for(rows: int) -> tuple:
    """the SHAPES worth a launch for a call of `rows` rows: an expert has at most one pair a row, and one that has them nearly all is rare"""
    return tuple(s for i, s in enumerate(SHAPES) if i + 1 == len(SHAPES) or rows > 2 * SHAPES[i + 1][0] * SHAPES[i + 1][1])


def plan(ids, wts, experts: int, topk: int, heights: tuple):
    """ids i32 [P], wts f32 [P] -> (tok, sorted ids, sorted weights, inverse, down offsets [E + 1], gate + up offsets [2 E + 1], a block table for each of
    `heights` (rows, multiples of 16, tallest first): (expert << 16) | first row / 16, then 0xffffffff)"""
    P, nc = int(ids.size), len(heights)
    caps = block_caps(P, experts, heights)
    par, rank = KN.const(("moe_rows", experts, P, topk, heights), lambda: mx.array([experts, P, topk, *caps], dtype=mx.uint32)), KN.const(("moe_rank", experts), lambda: mx.arange(experts, dtype=mx.uint32))
    tabs = [f"btab{k}" for k in range(nc)]
    k = KN._kern(("moe_rows_plan", heights), name="kyojin_moe_rows_plan_" + "_".join(map(str, heights)), input_names=["ids", "wts", "rank", "params"], header="",
                 output_names=["counts", "cum", "cursor", "tok", "ids_s", "wts_s", "inv", "roff", *tabs],
                 source=_PLAN.replace("NC", str(nc)).replace("HEIGHTS", ", ".join(f"{h}u" for h in heights)).replace("TABS", ", ".join(tabs)))
    u, n = mx.uint32, experts
    _, cum, _, tok, ids_s, wts_s, inv, roff, *bt = k(
        inputs=[ids, wts, rank, par], grid=(256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(n,), (n + 1,), (n + 1,), (P,), (P,), (P,), (P,), (2 * n + 1,), *((c,) for c in caps)],
        output_dtypes=[u, u, u, u, mx.int32, mx.float32, u, u] + [u] * nc)
    return tok, ids_s, wts_s, inv, cum, roff, bt


WINDOW = 64 << 20                                     # a pass whose pair rows take more bytes waits for the pass before the last: two passes of buffers in flight at most
_mark: list = [None]


def gemm(stacks, eids, off, x, rows: int, shapes, ks, bts, split: bool = True):
    """expert_gemm over the block tables `bts` of `shapes` -> (Y, the token its reader takes, if any): one launch a shape, all into one Y, one after the other (at the same
    time they are slower: 8 real calls of 4096 rows 27.8 -> 30.3 ms). split: one launch a bitrate too (a kernel that holds the decode of several is slower on every
    expert: 384 experts of 5120 x 2304 at 2 and 3 bits, 2048 rows: 30.0 -> 19.2 ms)"""
    y = last = None
    for shape, bt in zip(shapes, bts):
        for k in ([(k,) for k in ks] if split else [ks]):
            out = NX.expert_gemm(stacks, eids, off, x, rows, 0, shape, ks=k, btab=bt, own=True, into=y, after=last)
            y, last = (out, None) if y is None else (y, out)
    return y, () if last is None else (last,)


def run(pf, x, ids, wts, shapes=None, split=True):
    """x [T, hidden], ids [T, topk], wts [T, topk] -> fp32 [T, hidden]; pf: the MoePrefill whose rotation, activation and combine launches this pass takes"""
    from .moe_prefill import cap_rows
    m, (T, topk) = pf.m, ids.shape
    E, P = m.g.experts, T * topk
    nc, shapes, big = cap_rows(P), shapes or shapes_for(T), 4 * P * m.g.kin > WINDOW
    if big and _mark[0] is not None:
        mx.eval(_mark[0])
    ids, wts = ids.reshape(-1).astype(mx.int32), wts.reshape(-1).astype(mx.float32)
    tok, ids_s, wts_s, inv, cum, roff, bts = plan(ids, wts, E, topk, tuple(s[0] * s[1] for s in shapes))
    eids = KN.const(("moe_eids", E), lambda: mx.arange(E, dtype=mx.int32))
    xh = pf._rot(x, tok, ids_s, P, x.dtype == mx.float16, True, True, nc)
    part, after = gemm((m.g, m.u), eids, roff, xh, 2 * nc, shapes, m.ks_gu, bts, split)
    h = pf._mid(part, ids_s, wts_s, P, True, True, nc, after)
    y, after = gemm((m.d,), eids, cum, h, nc, shapes, m.ks_dn, bts, split)
    y = pf._final(y, inv, ids, wts, T, topk, after)
    if big:
        _mark[0] = y[0, :1] + 0.0
        mx.async_eval(y, _mark[0])
    return y
