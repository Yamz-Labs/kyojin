# SPDX-License-Identifier: MIT
"""FP4 (E2M1) rows with a block scale in one launch: the rounded values, their 4-bit codes and their one-byte scales, the bits of weights/fake_quant.py and of
fp4pack's array chains (tests/mlx/test_fp4_blocks.py)."""
from __future__ import annotations

import mlx.core as mx

from . import kernels as KN

# one thread per block of BLOCK values
_SRC = """
    const uint b = thread_position_in_grid.x;
    const device T* p = x + ulong(b) * BLOCK;
    float amax = E4M3 ? 6.0f * 0x1p-9f : 6.0f * 0x1p-126f;
    for (uint j = 0; j < uint(BLOCK); ++j) amax = max(amax, abs(float(p[j])));
    float scale;
    if (E4M3) {                                                // nearest e4m3, ties to even, the largest finite value at the top
        const float a = amax / 6.0f;
        const uint u = as_type<uint>(a);
        uint s = a < 0x1p-6f ? uint(rint(a * 512.0f)) : ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);
        s = min(s, 0x7eu);
        scales[b] = uchar(s);
        const uint e = s >> 3, m = s & 7u;
        scale = e == 0u ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    } else {                                                   // the power of two at or above amax / 6
        const uint u = as_type<uint>(amax * (1.0f / 6.0f));
        const uint e = (u >> 23) + ((u & 0x7fffffu) != 0u ? 1u : 0u);
        scales[b] = uchar(e);
        scale = as_type<float>(e << 23);
    }
    const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint low = 0u;
    for (uint j = 0; j < uint(BLOCK); ++j) {
        const float v = clamp(float(p[j]) / scale, -6.0f, 6.0f), m = abs(v);
        const uint i = uint(m > 0.25f) + uint(m > 1.25f) + uint(m > 2.5f) + uint(m > 5.0f) + uint(m >= 0.75f) + uint(m >= 1.75f) + uint(m >= 3.5f);
        const bool neg = v < 0.0f;
        const T r = T(lut[i] * scale);
        y[ulong(b) * BLOCK + j] = neg ? -r : r;
        const uint c = i | (neg ? 8u : 0u);
        if (j & 1u) codes[(ulong(b) * BLOCK + j) / 2] = uchar(low | (c << 4)); else low = c;
    }
"""


# vectorized path for BLOCK in (16, 32): TPB = BLOCK / 4 threads per block (4 elems/thread), packed_vec<T, 4> loads/stores, simd reduction, exact / scale
_VEC4_SRC = """
    const uint g = thread_position_in_grid.x;
    constexpr uint TPB = BLOCK / 4u;
    const uint lane = g & (TPB - 1u);
    const uint b = g / TPB;
    const device T* p = x + ulong(b) * BLOCK + lane * 4u;
    const float4 f0 = float4(*(const device packed_vec<T, 4>*)(p));
    float amax = E4M3 ? 6.0f * 0x1p-9f : 6.0f * 0x1p-126f;
    amax = max(amax, max(max(abs(f0.x), abs(f0.y)), max(abs(f0.z), abs(f0.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1u));
    amax = max(amax, simd_shuffle_xor(amax, 2u));
    if (TPB >= 8u) amax = max(amax, simd_shuffle_xor(amax, 4u));
    float scale;
    if (E4M3) {                                                // nearest e4m3, ties to even, the largest finite value at the top
        const float a = amax / 6.0f;
        const uint u = as_type<uint>(a);
        uint s = a < 0x1p-6f ? uint(rint(a * 512.0f)) : ((u + 0x7ffffu + ((u >> 20) & 1u)) >> 20) - (120u << 3);
        s = min(s, 0x7eu);
        if (lane == 0u) scales[b] = uchar(s);
        const uint e = s >> 3, m = s & 7u;
        scale = e == 0u ? float(m) * 0x1p-9f : as_type<float>(((e + 120u) << 23) | (m << 20));
    } else {                                                   // the power of two at or above amax / 6
        const uint u = as_type<uint>(amax * (1.0f / 6.0f));
        const uint e = (u >> 23) + ((u & 0x7fffffu) != 0u ? 1u : 0u);
        if (lane == 0u) scales[b] = uchar(e);
        scale = as_type<float>(e << 23);
    }
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    vec<T, 4> rv;
    uint pk = 0u;
    const float vals[4] = {f0.x, f0.y, f0.z, f0.w};
    for (uint k = 0u; k < 4u; ++k) {
        const float v = clamp(vals[k] / scale, -6.0f, 6.0f), m = abs(v);
        const uint i = uint(m > 0.25f) + uint(m > 1.25f) + uint(m > 2.5f) + uint(m > 5.0f) + uint(m >= 0.75f) + uint(m >= 1.75f) + uint(m >= 3.5f);
        const bool neg = v < 0.0f;
        const T r = T(lut[i] * scale);
        rv[k] = neg ? -r : r;
        pk |= (i | (neg ? 8u : 0u)) << (4u * k);
    }
    *(device packed_vec<T, 4>*)(y + ulong(b) * BLOCK + lane * 4u) = packed_vec<T, 4>(rv);
    *((device ushort*)(codes + ulong(b) * (BLOCK / 2)) + lane) = ushort(pk);
"""


def fp4_rows(x, block: int, e4m3: bool):
    """x [.., D] fp16 / bf16 / fp32 -> (rounded x, codes uint8 [.., D / 2], scales uint8 [.., D / block]); None off the GPU (the array chains take it)"""
    D = x.shape[-1]
    if mx.default_device() != mx.gpu or not x.size or D % block or x.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return None
    lead = x.shape[:-1]
    if block in (16, 32):
        total = x.size // 4
        tg = min(256, max(32, ((total + 31) // 32) * 32))
        return tuple(KN._kern("fp4_blocks_v4", name="kyojin_fp4_blocks_v4", input_names=["x"], output_names=["y", "codes", "scales"], source=_VEC4_SRC)(
            inputs=[x], template=[("T", x.dtype), ("BLOCK", block), ("E4M3", bool(e4m3))], grid=(total, 1, 1), threadgroup=(tg, 1, 1),
            output_shapes=[x.shape, (*lead, D // 2), (*lead, D // block)], output_dtypes=[x.dtype, mx.uint8, mx.uint8]))
    return tuple(KN._kern("fp4_blocks", name="kyojin_fp4_blocks", input_names=["x"], output_names=["y", "codes", "scales"], source=_SRC)(
        inputs=[x], template=[("T", x.dtype), ("BLOCK", block), ("E4M3", bool(e4m3))], grid=(x.size // block, 1, 1), threadgroup=(32, 1, 1),
        output_shapes=[x.shape, (*lead, D // 2), (*lead, D // block)], output_dtypes=[x.dtype, mx.uint8, mx.uint8]))
