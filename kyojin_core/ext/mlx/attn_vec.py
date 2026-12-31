# SPDX-License-Identifier: MIT
"""MSL steps of the vector decode attention (one threadgroup per head and row, keys dealt to 16-lane groups), shared by the sliding-window + pool
kernel (swa_pool_dec) and the absorbed-MLA kernel (mla_decode_vec): lane dot, per-simdgroup partials, their merge and the fp store."""

# part (one float per lane) -> the 16-lane dot product
LANE_DOT = r"""        part += simd_shuffle_xor(part, ushort(8));
        part += simd_shuffle_xor(part, ushort(4));
        part += simd_shuffle_xor(part, ushort(2));
        part += simd_shuffle_xor(part, ushort(1));
"""

# merge of the simdgroup partials into o / den, given the row max Mx
GROUP_SUM = r"""    float4 o = float4(0.0f);
    for (uint s = 0; s < NSG; ++s) {
        const float ws = (tm[s] == -INFINITY) ? 0.0f : exp(tm[s] - Mx);
        den += ws * tl[s];
        o += ws * ta[s][tid];
    }
"""

NORMALIZE = r"""    o *= (den > 0.0f) ? (1.0f / den) : 0.0f;
"""

STORE4 = r"""po[0] = static_cast<OT>(o.x); po[1] = static_cast<OT>(o.y); po[2] = static_cast<OT>(o.z); po[3] = static_cast<OT>(o.w);
"""

_GROUP_STORE = r"""    threadgroup float4 ta[NSG][DIM / 4];
    threadgroup float tm[NSG];
    threadgroup float tl[NSG];
    if (g == 0) {
        for (uint i = 0; i < NVL; ++i) ta[sg][jl + NL * i] = acc[i];
        if (jl == 0) { tm[sg] = m; tl[sg] = l; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
"""


def group_store(dim: str) -> str:
    """Each simdgroup's (acc, m, l) into threadgroup memory; `dim` is the row width template name."""
    return _GROUP_STORE.replace("DIM", dim)
