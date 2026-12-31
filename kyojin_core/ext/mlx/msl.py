# SPDX-License-Identifier: MIT
"""Metal snippets shared by more than one kernel module, written once and composed into the sources (import: none, text only)."""
from __future__ import annotations

import textwrap

def derive(base: str, *edits) -> str:
    """A kernel body that is `base` with each (old, new[, count]) edit applied in turn; `old` must occur exactly `count` (default 1) times,
    so a change of the base text fails loudly."""
    for old, new, *count in edits:
        n = count[0] if count else 1
        assert base.count(old) == n, f"kernel source changed: {old[:60]!r} found {base.count(old)} times, expected {n}"
        base = base.replace(old, new)
    return base


NAX_HEADER = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
"""

# one key of an online softmax over lane groups: score s (-inf = not visible), running max m, sum l, weighted value acc[NVL] += p * kv
SOFTMAX_STEP = r"""        const float mn = max(m, s);
        const float a = (mn == -INFINITY) ? 1.0f : exp(m - mn);
        const float p = (s == -INFINITY) ? 0.0f : exp(s - mn);
        l = l * a + p;
        for (uint i = 0; i < NVL; ++i) acc[i] = acc[i] * a + p * kv[i];
        m = mn;"""

# merge of the two lane groups of a simdgroup (m, l, acc)
LANE_MERGE = r"""        const float m2 = simd_shuffle_xor(m, ushort(16));
        const float l2 = simd_shuffle_xor(l, ushort(16));
        const float M = max(m, m2);
        const float wa = (m == -INFINITY) ? 0.0f : exp(m - M);
        const float wb = (m2 == -INFINITY) ? 0.0f : exp(m2 - M);
        l = l * wa + l2 * wb;
        for (uint i = 0; i < NVL; ++i) acc[i] = acc[i] * wa + simd_shuffle_xor(acc[i], ushort(16)) * wb;
        m = M;"""

_TG_RMS = r"""if (sgi == 0) { local_sums[lane] = 0.0f; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (lane == 0) { local_sums[sgi] = acc; }
threadgroup_barrier(mem_flags::mem_threadgroup);
if (sgi == 0) {
    acc = simd_sum(local_sums[lane]);
    if (lane == 0) { local_inv[0] = metal::precise::rsqrt(metal::precise::divide(acc, float({dim})) + {eps}); }
}
threadgroup_barrier(mem_flags::mem_threadgroup);"""

_SINKHORN = r"""float row_max = metal::max(metal::max(v.x, v.y), metal::max(v.z, v.w));
float4 e = metal::fast::exp(v - row_max) * active;
float4 r = e * (1.0f / (e.x + e.y + e.z + e.w + EPS)) + EPS * active;
float4 col_inv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + EPS);
r *= col_inv;
for (int iter = 1; iter < ITERS; ++iter) {
    r *= (1.0f / (r.x + r.y + r.z + r.w + EPS)) * active;
    col_inv = 1.0f / (float4(simd_sum(r.x), simd_sum(r.y), simd_sum(r.z), simd_sum(r.w)) + EPS);
    r *= col_inv;
}"""


def pick(name: str, S: int, suffix: str = "", cond: str = "row == {}u") -> str:
    """One of S separately bound buffers `name0..` chosen by an index in the kernel, as a ternary chain (Metal has no array of buffer arguments)."""
    e = f"{name}{S - 1}{suffix}"
    for i in range(S - 2, -1, -1):
        e = f"({cond.format(i)} ? {name}{i}{suffix} : {e})"
    return e


def tg_rms(indent: int, dim: str, eps: str = "EPS") -> str:
    """inverse RMS of `acc` (a simdgroup's sum of squares) over the threadgroup's row of `dim` elements -> local_inv[0]."""
    return textwrap.indent(_TG_RMS.replace("{dim}", dim).replace("{eps}", eps), " " * indent)


def sinkhorn(indent: int) -> str:
    """mHC doubly-stochastic normalisation of the mixing logits v (one float4 column per lane, `active` mask) -> r."""
    return textwrap.indent(_SINKHORN, " " * indent)
