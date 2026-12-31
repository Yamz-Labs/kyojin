# SPDX-License-Identifier: MIT
"""pfnomirror: prompt attention over a pool view that asks for its codes (`forced_packed`) decodes the gathered rows from the fp4 codes in the
same copy (HEAD), so no dense pool mirror is built. Same rows, same bits as `fp4pack.unpack`."""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.weights.formats import E2M1

from . import kernels as KN

HITS = {"layers": 0, "views": 0, "attention": 0, "mirror_dropped": 0, "drop_bytes": 0, "skip": 0, "dense_fallback": 0}

# The decode of one code byte group: the 16 fp4 magnitudes as the exact fp32 literals `fp4pack._LUT` holds, the e4m3 scale as `mx.from_fp8(..., float32)`
# (sign 1, exp 4 bias 7, mantissa 3; exp 0 is the subnormal 2^-6 * m / 8). Both are powers of two / m/8 * 2^k, so `half(val * scale)` is the one fp32
# multiply and one rounding `unpack` performs.
_LUT = tuple(float(v) for v in E2M1)     # weights/formats.E2M1
_LIT = ", ".join(repr(float(v)) + "f" for v in _LUT)

HEAD = """
constant float PNM_LUT[8] = {@LUT@};
inline float pnm_e4m3(uint b) {                             // the fp32 value `mx.from_fp8(b, float32)` gives (pool scales, block 16)
    const float m = float(b & 7u) * 0.125f;
    const uint e = (b >> 3) & 15u;
    const float v = e == 0u ? m * 0.015625f : (1.0f + m) * metal::exp2(float(int(e) - 7));
    return (b & 128u) ? -v : v;
}
// 4 dims [o, o + 4) of a packed row (o within one 16-value scale block: 2 code bytes) -> the 4 halves `unpack` writes; `sc` is the block scale,
// decoded by the caller (K1 reads it once per 64-dim step for each of its four rows).
inline uint2 pnm_row4s(const device uchar* codes, uint row, uint o, uint D, float sc) {
    const ushort w = *(const device ushort*)(codes + ulong(row) * (D / 2) + (o >> 1));
    half h[4];
    for (uint i = 0; i < 4; ++i) { const uint c = (w >> (4 * i)) & 15u; const float mag = PNM_LUT[c & 7u]; h[i] = static_cast<half>(((c & 8u) ? -mag : mag) * sc); }
    return *reinterpret_cast<thread uint2*>(h);
}
// 8 dims [o, o + 8), o a multiple of 8 (one 16-value scale block, 4 code bytes + 1 scale byte) -> the 8 halves `unpack` writes.
inline uint4 pnm_row8(const device uchar* codes, const device uchar* scales, ulong row, uint o, uint D) {
    const uint w = *(const device uint*)(codes + row * (D / 2) + (o >> 1));
    const float sc = pnm_e4m3(uint(scales[row * (D / 16) + (o >> 4)]));
    half h[8];
    for (uint i = 0; i < 8; ++i) { const uint c = (w >> (4 * i)) & 15u; const float mag = PNM_LUT[c & 7u]; h[i] = static_cast<half>(((c & 8u) ? -mag : mag) * sc); }
    return *reinterpret_cast<thread uint4*>(h);
}
""".replace("@LUT@", _LIT)


# The decoded table is allocated in steps of ROWS_STEP rows: the layers of a prompt have pools of several lengths, and one size lets the allocator hand
# the same buffers on. With the exact length of each, the served decode after long prompts lost 4 % on DS4.1 (256 GB Mac near its memory limit).
ROWS_STEP = 8192


def dense_rows(codes: mx.array, scales: mx.array, n: int) -> mx.array:
    """the first n packed rows -> fp16 [>= n, D] (rows past n are not written), one launch, the bits of the decode-in-copy (`pnm_row8`). For a call that reads each row many times:
    one decode a row instead of one a gather. Transient: it lives as long as the launches that read it."""
    D = int(codes.shape[-1]) * 2
    kern = KN._kern(("pnm_dense",), "kyojin_pnm_dense", "codes scales params", "out",
                    "const uint r = thread_position_in_grid.y, o = thread_position_in_grid.x * 8u;\n"
                    "*((device uint4*)(out + ulong(r) * params[0] + o)) = pnm_row8(codes, scales, r, o, params[0]);", HEAD)
    return kern(inputs=[codes, scales, mx.array([D, 0, 0, 0], dtype=mx.uint32)], grid=(D // 8, n, 1), threadgroup=(min(D // 8, 256), 1, 1),
                output_shapes=[(-(-n // ROWS_STEP) * ROWS_STEP, D)], output_dtypes=[mx.float16])[0]


def is_packed(pool) -> bool:
    """`pool` is a `fp4pool.PackedView` of a pool layer (block 16 / e4m3 codes): a reader can decode its rows instead of holding a dense copy."""
    return (hasattr(pool, "codes") and hasattr(pool, "scales") and getattr(pool, "block", 0) == 16
            and bool(getattr(pool, "e4m3", False)) and pool.dtype == mx.float16 and int(pool.D) % 128 == 0)


def pool_codes(pool):
    """(codes [cap, D / 2] uint8, scales [cap, D / 16] uint8, n) of a packed pool, or None (view not forced packed, dense pool, another codec)."""
    if not getattr(pool, "forced_packed", False) or not is_packed(pool):
        return None
    return pool.codes.squeeze(0), pool.scales.squeeze(0), int(pool.n)
