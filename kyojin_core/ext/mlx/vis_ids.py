# SPDX-License-Identifier: MIT
"""Row-wise compaction of a visibility mask into key lists: vis [T, S] bool -> ids [1, T, W] int32 (each row's visible columns ascending, -1 padded, W = widest row rounded up to 32).
One threadgroup (256 threads) per row: per-thread segment count, threadgroup exclusive scan, ordered write. Same result as the cumsum + put_along_axis form (bit-identical ids),
without the [T, S] int32 cumsum / scatter temporaries (3.0 ms -> see tools/bench_attn_mac_dsa_idx_pf.py for a T=2048, S=8192 chunk)."""
from __future__ import annotations


import mlx.core as mx
from . import kernels as KN

ENABLE = True          # module switch (tests set False for the cumsum + put reference)
_SRC = r"""
    const int S = dims[0], W = dims[1];
    const uint t = threadgroup_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const device bool* row = vis + ulong(t) * S;
    device int* orow = ids + ulong(t) * W;
    for (uint i = tid; i < uint(W); i += 256) orow[i] = -1;
    const uint Su = uint(S), Wu = uint(W);
    const uint seg = (Su + 255) / 256;
    const uint s0 = min(tid * seg, Su), s1 = min(s0 + seg, Su);
    uint c = 0;
    for (uint i = s0; i < s1; ++i) c += row[i] ? 1u : 0u;
    threadgroup uint part[8];
    const uint inc = simd_prefix_exclusive_sum(c);
    if (lane == 31) part[sg] = inc + c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint g = 0; g < sg; ++g) base += part[g];
    uint o = base + inc;
    for (uint i = s0; i < s1; ++i) if (row[i]) { if (o < Wu) orow[o] = int(i); ++o; }
"""


def supported(vis) -> bool:
    return ENABLE and mx.default_device() == mx.gpu and vis.ndim == 2 and vis.dtype == mx.bool_


def ids_from_vis(vis, W: int):
    """vis [T, S] bool, W the padded width (>= the widest row count) -> [1, T, W] int32"""
    T, S = vis.shape
    k = KN._kern(None, "kyojin_vis_ids", "vis dims", "ids", _SRC, "")
    return k(inputs=[mx.contiguous(vis), mx.array([S, W], dtype=mx.int32)], grid=(T * 256, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(1, T, W)], output_dtypes=[mx.int32])[0]
