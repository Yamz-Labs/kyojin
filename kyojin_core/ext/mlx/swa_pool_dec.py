# SPDX-License-Identifier: MIT
"""Decode attention (1 .. 8 rows) of a single-KV-head (k = v) sliding-window + compressed-pool + sink layer (`attn_swa_pool`: DS4.1 / ERNIE / Hy4 class) as ONE launch.

The op-by-op fp32 core of `MlxSwaPool.attn_swa_pool` for T <= 8 is ~25 dependent launches per layer (three-matmul fp32 products for the ring and the pool scores, masks, concat,
softmax, three-matmul P @ V): ~130 us per layer for ~0.4 MB of keys. Here one kernel does it, no mask tensor, no score matrix in memory:

  grid     one threadgroup (NSG simdgroups) per (head, row). Keys are one shared kv head: ring rows keys [WT, hd] (position kpos, -1 = empty), then pool rows [P, hd].
  keys     dealt to 2 * NSG lane groups of 16 lanes (one key per group per step); a lane owns HD / 64 float4 of the key row and of the output; the dot product is a 4-step xor
           shuffle. Invisible keys (window / causal / empty slot / unfinished pool block) are never loaded. Online softmax per group, merged by shuffle then in threadgroup
           memory together with the sink (it joins the denominator only). Same visibility rules as the stock core:
             ring key j: kpos[j] >= 0, kpos[j] <= pos[r], pos[r] - kpos[j] < window       pool entry i: (i + 1) * ratio <= pos[r] + 1
  dtypes   queries / keys / pool in their own dtype (fp32 state), fp32 scores and accumulation (a plain fp32 dot: not less exact than the stock three-matmul form).
Generic: every size comes from the shapes and the block attrs. On by default on the Metal GPU."""
from __future__ import annotations

import textwrap

import mlx.core as mx
from . import attn_vec as V
from . import msl as MSL
from . import kernels as KN

ENABLE = True
MAX_ROWS = 8
NSG = 4
DT = {mx.float16: "f16", mx.bfloat16: "bf16", mx.float32: "f32"}

_SRC = r"""
    constexpr uint NL = 16;
    constexpr uint NVL = HD / 4 / NL;
    const uint h = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const uint z = threadgroup_position_in_grid.z, T = threadgroups_per_grid.y;          // z = lane (batched decode: one launch for N lanes)
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32u;
    const uint lane = tid % 32u;
    const uint g = lane / NL;
    const uint jl = lane % NL;
    const int pr = pos[z * T + r];
    const int WT = ip[0], PS = ip[1], WIN = ip[2], RATIO = ip[3], P = ip[4 + z];   // PS = pool row stride per lane, P = this lane's finished entries
    keys += ulong(z) * WT * HD; kpos += z * WT; pool += ulong(z) * PS * HD;

    float4 q4[NVL];
    {
        const device QT* pq = q + (ulong(z * T + r) * H + h) * HD;
        for (uint i = 0; i < NVL; ++i) {
            const uint e = 4 * (jl + NL * i);
            q4[i] = float4(float(pq[e]), float(pq[e + 1]), float(pq[e + 2]), float(pq[e + 3])) * par[0];
        }
    }
    // number of pool entries visible to this row: (i + 1) * RATIO <= pr + 1
    const int npool = (P > 0 && RATIO > 0) ? min(P, max(0, (pr + 1) / RATIO)) : 0;
    const int n = WT + npool;

    float m = -INFINITY, l = 0.0f;
    float4 acc[NVL];
    for (uint i = 0; i < NVL; ++i) acc[i] = float4(0.0f);

    for (int j0 = 0; j0 < n; j0 += 2 * int(NSG)) {
        const int j = j0 + int(sg) * 2 + int(g);
        const device KT* kp = nullptr;
        if (j < WT) {
            const int kq = kpos[j];
            if (kq >= 0 && kq <= pr && (pr - kq) < WIN) kp = keys + ulong(j) * HD;
        } else if (j < n) {
            kp = pool + ulong(j - WT) * HD;
        }
        float4 kv[NVL];
        float part = 0.0f;
        for (uint i = 0; i < NVL; ++i) kv[i] = float4(0.0f);
        if (kp != nullptr) {
            for (uint i = 0; i < NVL; ++i) {
                kv[i] = float4(*((const device vec<KT, 4>*)(kp) + (jl + NL * i)));
                part += dot(kv[i], q4[i]);
            }
        }
""" + V.LANE_DOT + r"""        const float s = (kp != nullptr) ? part : -INFINITY;
""" + MSL.SOFTMAX_STEP + r"""
    }

    {
""" + MSL.LANE_MERGE + r"""
    }

""" + V.group_store("HD") + r"""
    for (uint idx = tid; idx < HD / 4; idx += NSG * 32) {
        float Mx = -INFINITY;
        for (uint s = 0; s < NSG; ++s) Mx = max(Mx, tm[s]);
        float den = 0.0f;
        if (HASSINK) { Mx = max(Mx, sinks[h]); den = exp(sinks[h] - Mx); }
""" + textwrap.indent(V.GROUP_SUM.replace("ta[s][tid]", "ta[s][idx]") + V.NORMALIZE, "    ") + r"""        device OT* po = out + (ulong(z * T + r) * H + h) * HD + 4 * idx;
        """ + V.STORE4 + r"""    }
"""


def enabled() -> bool:
    return ENABLE and mx.default_device() == mx.gpu


def supported(q3, keys, pool) -> bool:
    """q3 [T, H, hd], keys [WT, hd], pool [P, hd] or None"""
    if not enabled() or q3.ndim != 3 or keys.ndim != 2:
        return False
    T, _, hd = q3.shape
    if not 1 <= T <= MAX_ROWS or hd % 64 or hd > 1024 or keys.shape[1] != hd:
        return False
    if pool is not None and pool.shape[0] and (pool.ndim != 2 or pool.shape[1] != hd or pool.dtype != keys.dtype):
        return False
    return q3.dtype in DT and keys.dtype in DT


def attend(q3, keys, kpos, pos, pool, sinks, *, window: int, ratio: int, scale: float, out_dtype=mx.float32):
    """-> o [T, H, hd] (out_dtype). keys [WT, hd] = ring + the new rows, kpos [WT] int32 (-1 = empty), pos [T] int32, pool [P, hd] (finished compressed entries) or None."""
    P = int(pool.shape[0]) if pool is not None else 0
    return _launch(q3[None], keys[None], kpos[None], pos[None], pool[None] if P else None, [P], sinks, window, ratio, scale, out_dtype)[0]


def attend_lanes(q3, keys, kpos, pos, pools, sinks, *, window: int, ratio: int, scale: float, out_dtype=mx.float32):
    """N lanes, ONE launch (batched decode). q3 [N, T, H, hd], keys [N, WT, hd], kpos [N, WT], pos [N, T], pools = list of N [P_i, hd] (P_i may differ) or None. -> [N, T, H, hd]"""
    Ps = [int(p.shape[0]) if p is not None else 0 for p in pools] if pools is not None else [0] * q3.shape[0]
    Pm = max(Ps)
    pool = mx.stack([p if p.shape[0] == Pm else mx.concatenate([p, mx.zeros((Pm - p.shape[0], p.shape[1]), p.dtype)], 0) for p in pools]) if Pm else None
    return _launch(q3, keys, kpos, pos, pool, Ps, sinks, window, ratio, scale, out_dtype)


def _launch(q3, keys, kpos, pos, pool, Ps, sinks, window, ratio, scale, out_dtype):
    N, T, H, hd = q3.shape
    WT = keys.shape[1]
    hs = sinks is not None
    PS = pool.shape[1] if pool is not None else 0
    if pool is None:
        pool = keys[:, :1]
    kern = KN._kern(None, f"kyojin_swa_dec_{DT[q3.dtype]}_{DT[keys.dtype]}_{DT[out_dtype]}_{int(hs)}", "q keys kpos pos pool sinks par ip", "out", _SRC, "")
    par = mx.array([scale], dtype=mx.float32)      # fresh small arrays each call: safe under mx.compile, no per-position pipeline (WT / P / window / ratio are runtime inputs)
    ip = mx.array([WT, PS, int(window), int(ratio)] + list(Ps), dtype=mx.int32)
    sk = sinks.astype(mx.float32) if hs else mx.zeros((1,), mx.float32)
    return kern(inputs=[q3, keys, kpos, pos, pool, sk, par, ip],
                template=[("QT", q3.dtype), ("KT", keys.dtype), ("OT", out_dtype), ("HD", hd), ("H", H), ("NSG", NSG), ("HASSINK", hs)],
                grid=(H * NSG * 32, T, N), threadgroup=(NSG * 32, 1, 1), output_shapes=[(N, T, H, hd)], output_dtypes=[out_dtype])[0]
