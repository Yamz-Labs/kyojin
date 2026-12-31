# SPDX-License-Identifier: MIT
"""RMSNorm of a half-precision stream with a wider weight (bf16 / fp32) in ONE Metal launch.

`mx.fast.rms_norm(x fp16, w bf16).astype(fp16)` promotes x to fp32, runs RMSNorm in fp32, then casts back to fp16:
3 dependent dispatches and 4x DRAM traffic on prefill. This kernel reads half input and native bf16/fp32 weight,
accumulates sum-of-squares in fp32 with precise::rsqrt, and rounds the output to fp16 once (<= 1 ULP vs stock,
1.7-2.4x faster at decode T=1, 4.5-5.4x faster at prefill T=8192).
"""
from __future__ import annotations

import mlx.core as mx
from . import msl as MSL
from . import kernels as KN

_UNDERSCORE = str.maketrans(".-+", "___")       # repr(float) -> kernel name

_SRC = r"""
    constexpr uint NR = 4;
    const uint row = threadgroup_position_in_grid.x;
    const uint lid = thread_position_in_threadgroup.x;
    const uint tg = threads_per_threadgroup.x;
    const uint sgi = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    threadgroup float local_inv[1];
    threadgroup float local_sums[32];
    auto xr = x + ulong(row) * D;
    float acc = 0.0f;
    for (uint base = lid * NR; base < uint(D); base += tg * NR) {
        if (base + NR <= uint(D)) {
            for (uint i = 0; i < NR; ++i) { float xi = float(xr[base + i]); acc += xi * xi; }
        } else {
            for (uint i = 0; i < NR; ++i) { if (base + i < uint(D)) { float xi = float(xr[base + i]); acc += xi * xi; } }
        }
    }
    acc = simd_sum(acc);
""" + MSL.tg_rms(4, "D") + r"""
    device T* o = out + ulong(row) * D;
    for (uint base = lid * NR; base < uint(D); base += tg * NR) {
        if (base + NR <= uint(D)) {
            for (uint i = 0; i < NR; ++i) { o[base + i] = static_cast<T>(float(w[base + i]) * (float(xr[base + i]) * local_inv[0])); }
        } else {
            for (uint i = 0; i < NR; ++i) { if (base + i < uint(D)) { o[base + i] = static_cast<T>(float(w[base + i]) * (float(xr[base + i]) * local_inv[0])); } }
        }
    }
"""
_OK_W = (mx.bfloat16, mx.float32)


def usable(x: mx.array, w: mx.array) -> bool:
    """True when x is fp16, w is 1-D bf16/fp32 matching x's last dim, and x is non-empty on GPU."""
    return (x.dtype == mx.float16 and w.dtype in _OK_W and w.ndim == 1
            and x.ndim >= 1 and w.shape[0] == x.shape[-1] and x.size > 0 and mx.default_device().type == mx.gpu)


def rms_norm_cast(x: mx.array, w: mx.array, eps: float) -> mx.array:
    """x [..., D] fp16, w [D] bf16 / fp32 -> fp16, matching `mx.fast.rms_norm(x, w, eps).astype(mx.float16)` in 1 launch."""
    import numpy as np
    d = int(x.shape[-1])
    rows = int(x.size // d)
    e = float(np.float32(eps))
    key = repr(e)
    k = KN._kern(key, "kyojin_rms_cast_" + key.translate(_UNDERSCORE), "x w", "out", lambda: _SRC.replace("EPS", f"{e!r}f"), "")
    tg = min(1024, 32 * (((d + 3) // 4 + 31) // 32))
    return k(
        inputs=[x, w],
        template=[("T", mx.float16), ("WT", w.dtype), ("D", d)],
        grid=(rows * tg, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[mx.float16],
    )[0]
