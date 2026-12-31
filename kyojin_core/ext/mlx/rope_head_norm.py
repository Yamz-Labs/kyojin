# SPDX-License-Identifier: MIT
"""Fused per-head RMSNorm (weightless, optional) + interleaved partial/full RoPE in ONE Metal launch.

Replaces the 12-launch pure-mx chain (astype fp32 -> rms_norm -> slice lead/tail -> strided 0::2/1::2 ->
cos/sin gather -> rotate -> stack -> reshape -> concat -> astype x.dtype), which moved ~7.5 GB per 8K call
on ERNIE (H=64, hd=512). Single read + single write in native dtype (~1.07 GB -> 7-14x faster, ~600 ms saved
per 8K prefill chunk and ~100+ decode launches eliminated per step).
"""
from __future__ import annotations

import mlx.core as mx
from . import msl as MSL
from . import kernels as KN

_UNDERSCORE = str.maketrans(".-+", "___")       # repr(float) -> kernel name

_ROPE_ROT = r"""                float cv = cos_t[ulong(pt) * rpairs + j];
                float sv = sin_t[ulong(pt) * rpairs + j];
                if (INV != 0) sv = -sv;
                float ra = a * cv - b * sv;
                float rb = a * sv + b * cv;
                a = ra;
                b = rb;
            }"""


_SRC = r"""
    const uint row = threadgroup_position_in_grid.x;
    const uint t = row / uint(NH);
    const uint lid = thread_position_in_threadgroup.x;
    const uint tg = threads_per_threadgroup.x;
    const uint pairs = uint(HD) >> 1;
    const uint rope_start = uint(HD - RD) >> 1;
    const uint rpairs = uint(RD) >> 1;
    auto xr = x + ulong(row) * uint(HD);
    device T* o = out + ulong(row) * uint(HD);

    if (HD <= 512) {
        float a = 0.0f;
        float b = 0.0f;
        if (lid < pairs) {
            a = float(xr[2 * lid]);
            b = float(xr[2 * lid + 1]);
        }
        if (NORM != 0) {
            threadgroup float local_sums[32];
            threadgroup float local_inv[1];
            const uint sgi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float acc = simd_sum(a * a + b * b);
""" + MSL.tg_rms(12, "HD") + r"""
            a *= local_inv[0];
            b *= local_inv[0];
        }
        if (lid < pairs) {
            if (RD > 0 && lid >= rope_start) {
                int pt = pos[t];
                if (pt < 0) pt = 0;
                if (pt >= PCAP) pt = PCAP - 1;
                uint j = lid - rope_start;
""" + _ROPE_ROT + r"""
            o[2 * lid] = static_cast<T>(a);
            o[2 * lid + 1] = static_cast<T>(b);
        }
    } else {
        float inv = 1.0f;
        if (NORM != 0) {
            threadgroup float local_sums[32];
            threadgroup float local_inv[1];
            const uint sgi = simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            float acc = 0.0f;
            for (uint p = lid; p < pairs; p += tg) {
                float a = float(xr[2 * p]);
                float b = float(xr[2 * p + 1]);
                acc += a * a + b * b;
            }
            acc = simd_sum(acc);
""" + MSL.tg_rms(12, "HD") + r"""
            inv = local_inv[0];
        }
        int pt = pos[t];
        if (pt < 0) pt = 0;
        if (pt >= PCAP) pt = PCAP - 1;
        for (uint p = lid; p < pairs; p += tg) {
            float a = float(xr[2 * p]) * inv;
            float b = float(xr[2 * p + 1]) * inv;
            if (RD > 0 && p >= rope_start) {
                uint j = p - rope_start;
""" + _ROPE_ROT + r"""
            o[2 * p] = static_cast<T>(a);
            o[2 * p + 1] = static_cast<T>(b);
        }
    }
"""


def rope_head_norm_fused(
    x: mx.array,
    pos: mx.array,
    cos_t: mx.array,
    sin_t: mx.array,
    *,
    n_head: int,
    head_dim: int,
    rope_dim: int,
    eps: float = 1e-6,
    norm: bool = False,
    inverse: bool = False,
) -> mx.array:
    """Fused per-head optional weightless RMSNorm + interleaved trailing RoPE. x [T, n_head * head_dim] -> same shape/dtype."""
    import numpy as np
    T = int(x.shape[0])
    e = float(np.float32(eps))
    key = repr(e)
    k = KN._kern(key, "kyojin_rope_head_norm_" + key.translate(_UNDERSCORE), "x pos cos_t sin_t", "out", lambda: _SRC.replace("EPS", f"{e!r}f"), "")
    pairs = head_dim // 2
    tg = min(256, max(32, 32 * ((pairs + 31) // 32)))
    p32 = pos if pos.dtype == mx.int32 else pos.astype(mx.int32)
    return k(
        inputs=[x, p32, cos_t, sin_t],
        template=[
            ("T", x.dtype),
            ("NH", int(n_head)),
            ("HD", int(head_dim)),
            ("RD", int(rope_dim)),
            ("PCAP", int(cos_t.shape[0])),
            ("NORM", 1 if norm else 0),
            ("INV", 1 if inverse else 0),
        ],
        grid=(T * int(n_head) * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]
