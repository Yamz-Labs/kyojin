// SPDX-License-Identifier: MIT
// Shared quantized-KV format constants, bit-plane unpack, codebook LUT, H32 Walsh-Hadamard rotation,
// and wave32 shuffle helpers shared by CUDA (cu/qdec.cu, cu/qdec_rows.cu via cu/qdec_common.cuh) and
// ROCm HIP (qdec.hip). Arch-specific matrix-unit and async-copy inner loops stay in their own files.
#ifndef KYOJIN_QDEC_FORMAT_CUH
#define KYOJIN_QDEC_FORMAT_CUH

typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
typedef _Float16 half_t;
typedef _Float16 v2h __attribute__((ext_vector_type(2)));
#endif

// ---- Quantized-KV format constants
#define QDEC_GROUP_DIM 32
#define QDEC_H32_DIM 32
#define QDEC_H32_ELEMS (QDEC_H32_DIM * QDEC_H32_DIM)
#define QDEC_LOG2E 1.4426950408889634f
#define QDEC_LN2 0.6931471805599453f
#define QDEC_FP16_MAGIC 0x6400u        // fp16 1024.0: OR-ing a raw integer < 1024 gives exact 1024 + raw
#define QDEC_FP16_MAGIC2 0x64006400u   // fp16x2 {1024.0, 1024.0}
#define QDEC_FP16_HALF2 0x38003800u    // fp16x2 {0.5, 0.5}
#define QDEC_FP16_ONE2 0x3C003C00u     // fp16x2 {1.0, 1.0}
#define QDEC_DUP16 0x10001u

#ifndef LOG2E
#define LOG2E QDEC_LOG2E
#endif
#ifndef MAGIC
#define MAGIC QDEC_FP16_MAGIC2
#endif
#ifndef KEY_LO
#define KEY_LO 0                       // KVWIN: tokens below KEY_LO are not attended (the fp16 ring serves the sinks)
#endif
#ifndef TQ
#define TQ 0                           // TurboQuant cache (cache/tq.py): codebook LUT dequant, ONE fp16 scale per head vector
#endif
#ifndef TQ_NOLUT
#define TQ_NOLUT 0                     // timing-only experiment: uniform grid instead of the codebook
#endif
#ifndef INFINITY
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define INFINITY (__builtin_huge_valf())
#else
#define INFINITY __int_as_float(0x7f800000)
#endif
#endif

// ---- Shared cache-layout geometry derived from compile-time -D macros
#if defined(HD)
#ifndef G
#define G (HD / QDEC_GROUP_DIM)
#endif
#ifndef QSTR
#define QSTR (HD + 8)
#endif
#endif
#if defined(NQH) && defined(NKV)
#ifndef GROUP
#define GROUP (NQH / NKV)
#endif
#endif
#if defined(NKV) && defined(HD)
#ifndef GPT
#define GPT (NKV * HD / QDEC_GROUP_DIM)
#endif
#endif
#if defined(HD) && defined(KB)
#ifndef KCHW
#define KCHW (G * KB)
#endif
#endif
#if defined(HD) && defined(VB)
#ifndef VCHW
#define VCHW (G * VB)
#endif
#endif
#if defined(NW)
#ifndef NTHREADS
#define NTHREADS (NW * 32)
#endif
#endif

// ---- Arch-dispatched fp16x2 / scalar fp16 / exp2 / wave32 shuffle primitives
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
__device__ __forceinline__ u32 hsub2(u32 a, u32 b)
{
    return __builtin_bit_cast(u32, __builtin_bit_cast(v2h, a) - __builtin_bit_cast(v2h, b));
}
__device__ __forceinline__ u32 hmul2(u32 a, u32 b)
{
    return __builtin_bit_cast(u32, __builtin_bit_cast(v2h, a) * __builtin_bit_cast(v2h, b));
}
__device__ __forceinline__ u32 hfma2(u32 a, u32 b, u32 c)
{
    return __builtin_bit_cast(u32, __builtin_elementwise_fma(
        __builtin_bit_cast(v2h, a), __builtin_bit_cast(v2h, b), __builtin_bit_cast(v2h, c)));
}
__device__ __forceinline__ float h2f(u16 h) { return (float) __builtin_bit_cast(half_t, h); }
__device__ __forceinline__ float qdec_exp2f(float x) { return __builtin_amdgcn_exp2f(x); }
__device__ __forceinline__ float qdec_shfl_xor_f32(float v, int mask) { return __shfl_xor(v, mask); }
__device__ __forceinline__ u32 qdec_shfl_xor_u32(u32 v, int mask) { return __shfl_xor(v, mask); }
__device__ __forceinline__ float qdec_shfl_f32(float v, int src_lane) { return __shfl(v, src_lane); }
#else
__device__ __forceinline__ u32 hsub2(u32 a, u32 b) { u32 d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ u32 hfma2(u32 a, u32 b, u32 c) { u32 d; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ float h2f(u16 h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ float qdec_exp2f(float x) { return exp2f(x); }
__device__ __forceinline__ float qdec_shfl_xor_f32(float v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }
__device__ __forceinline__ u32 qdec_shfl_xor_u32(u32 v, int mask) { return __shfl_xor_sync(0xffffffffu, v, mask); }
__device__ __forceinline__ float qdec_shfl_f32(float v, int src_lane) { return __shfl_sync(0xffffffffu, v, src_lane); }
#endif

// ---- Quantization grid constants & scale helpers
// exact fp16x2 power of two: {2^e, 2^e}
__device__ __forceinline__ u32 pow2h2(int e) { return (u32)((15 + e) << 10) * QDEC_DUP16; }

// inverse of the grid step as fp16 bits (2^-(B-1)), duplicated in both halves
template<int B> __device__ __forceinline__ u32 inv2() { return (u32)((15 - (B - 1)) << 10) * QDEC_DUP16; }

// fp16x2 {1024 + 2^(B-1), 1024 + 2^(B-1)} for magic-mantissa centering
template<int B> __device__ __forceinline__ u32 c2() { return (u32)(QDEC_FP16_MAGIC | (1 << (B - 1))) * QDEC_DUP16; }

// fp16x2 {-2^(B-1), -2^(B-1)} for additive plane accumulation
template<int B> __device__ __forceinline__ u32 negbias2() { return (u32)(0x8000u | ((15 + B - 1) << 10)) * QDEC_DUP16; }

// half2(scale_a, scale_b) -> half2 of grid-step scales
template<int B> __device__ __forceinline__ u32 scale2(u16 a, u16 b) { return hmul2((u32)a | ((u32)b << 16), inv2<B>()); }
// half2(scale, scale) -> half2 of grid-step scales
template<int B> __device__ __forceinline__ u32 scale2(u16 a) { return hmul2((u32)a * QDEC_DUP16, inv2<B>()); }

// ---- Bit-plane layout & unpack helpers (32-dim group, planes ordered MSB -> LSB: 8-, 4-, 2-, 1-bit)
template<int B> __device__ __forceinline__ constexpr int plane_off8() { return 0; }
template<int B> __device__ __forceinline__ constexpr int plane_off4() { return (B & 8) ? 8 : 0; }
template<int B> __device__ __forceinline__ constexpr int plane_off2() { return plane_off4<B>() + ((B & 4) ? 4 : 0); }
template<int B> __device__ __forceinline__ constexpr int plane_off1() { return plane_off2<B>() + ((B & 2) ? 2 : 0); }

// Two adjacent raw values (positions p, p+1, p even) from arbitrary plane word offsets -> packed in the two 16-bit halves
template<int B> __device__ __forceinline__ u32 raw_pair_at(const u32* base, int p, int o8, int o4, int o2, int o1)
{
    u32 raw = 0; bool first = true;
    if (B & 8) { u32 v = (base[o8 + (p >> 2)] >> ((p & 3) << 3)) & 0xFFFFu; raw = (v & 0xFFu) | ((v & 0xFF00u) << 8); first = false; }
    if (B & 4) { u32 v = (base[o4 + (p >> 3)] >> ((p & 7) << 2)) & 0xFFu; u32 x = (v & 0xFu) | ((v & 0xF0u) << 12); raw = first ? x : ((raw << 4) | x); first = false; }
    if (B & 2) { u32 v = (base[o2 + (p >> 4)] >> ((p & 15) << 1)) & 0xFu; u32 x = (v & 3u) | ((v & 12u) << 14); raw = first ? x : ((raw << 2) | x); first = false; }
    if (B & 1) { u32 v = (base[o1 + (p >> 5)] >> (p & 31)) & 3u; u32 x = (v & 1u) | ((v & 2u) << 15); raw = first ? x : ((raw << 1) | x); }
    return raw;
}

// Two adjacent raw values (positions p, p+1, p even) of a contiguous 32-dim group -> packed in the two 16-bit halves
template<int B> __device__ __forceinline__ u32 raw_pair(const u32* base, int p)
{
    return raw_pair_at<B>(base, p, plane_off8<B>(), plane_off4<B>(), plane_off2<B>(), plane_off1<B>());
}

// Same as raw_pair_at, with the fp16 1024.0 magic bits OR'd into both halves (fp16 pair {1024 + raw0, 1024 + raw1})
template<int B> __device__ __forceinline__ u32 raw_pair_m(const u32* base, int p, int o8, int o4, int o2, int o1)
{
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (B == 8) {                  // one v_perm: [b0, 0x64, b1, 0x64]
        u32 w = base[o8 + (p >> 2)];
        return (p & 2) ? __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u)
                       : __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u);
    }
#endif
    return raw_pair_at<B>(base, p, o8, o4, o2, o1) | QDEC_FP16_MAGIC2;
}
template<int B> __device__ __forceinline__ u32 raw_pair_m(const u32* base, int p)
{
    return raw_pair_m<B>(base, p, plane_off8<B>(), plane_off4<B>(), plane_off2<B>(), plane_off1<B>());
}

// One raw value at position p of a contiguous 32-dim group
template<int B> __device__ __forceinline__ u32 raw_one(const u32* base, int p)
{
    u32 raw = 0; bool first = true;
    if (B & 8) { raw = (base[plane_off8<B>() + (p >> 2)] >> ((p & 3) << 3)) & 0xFFu; first = false; }
    if (B & 4) { u32 x = (base[plane_off4<B>() + (p >> 3)] >> ((p & 7) << 2)) & 0xFu; raw = first ? x : ((raw << 4) | x); first = false; }
    if (B & 2) { u32 x = (base[plane_off2<B>() + (p >> 4)] >> ((p & 15) << 1)) & 3u; raw = first ? x : ((raw << 2) | x); first = false; }
    if (B & 1) { u32 x = (base[plane_off1<B>() + (p >> 5)] >> (p & 31)) & 1u; raw = first ? x : ((raw << 1) | x); }
    return raw;
}

// ---- Uniform dequantization & TurboQuant codebook helpers
// fp16 pair (1024 + raw) + half2 grid-step scale -> half2 values (raw - (2^(B-1) - 0.5)) * scale, one rounding (s2h = s2 * 0.5)
template<int B> __device__ __forceinline__ u32 dequant2(u32 raw_m, u32 s2, u32 s2h)
{
    return hfma2(hsub2(raw_m, c2<B>()), s2, s2h);
}
// packed raw halves + half2 grid-step scale -> half2 values (raw - (2^(B-1) - 0.5)) * scale, one rounding
template<int B> __device__ __forceinline__ u32 dequant2(u32 raw2, u32 s2)
{
    return dequant2<B>(raw2 | QDEC_FP16_MAGIC2, s2, hmul2(s2, QDEC_FP16_HALF2));
}

// TurboQuant pair-table index & pack helpers: index = raw(lo half) | (raw(hi half) << B)
template<int B> __device__ __forceinline__ u32 qdec_tq_pair_idx(u32 raw2)
{
    constexpr u32 mask = (1u << B) - 1u;
    return (raw2 & mask) | ((raw2 >> (16 - B)) & (mask << B));
}
template<int B> __device__ __forceinline__ u32 qdec_tq_pair_pack(const u16* cb, int i)
{
    return (u32)cb[i & ((1 << B) - 1)] | ((u32)cb[i >> B] << 16);
}
template<int B> __device__ __forceinline__ u32 qdec_tq_lut_pair(u32 raw2, const u32* cb_pairs)
{
    return cb_pairs[qdec_tq_pair_idx<B>(raw2)];
}

// TurboQuant scalar-table dequant: fp16 pair (1024 + raw) -> half2 (codebook[raw] * scale)
template<int B> __device__ __forceinline__ u32 dequant2_tq(u32 raw_m, u32 s2, const u16* cb)
{
#if TQ_NOLUT
    return hmul2(hsub2(raw_m, c2<B>()), s2);
#else
    u32 lo = cb[raw_m & 0x3FFu], hi = cb[(raw_m >> 16) & 0x3FFu];
    return hmul2(lo | (hi << 16), s2);
#endif
}

// ---- H32 32x32 Walsh-Hadamard rotation helpers
__device__ __forceinline__ void qdec_h32_load(float* hs, const u16* h32, int tid, int stride)
{
    for (int i = tid; i < QDEC_H32_ELEMS; i += stride) hs[i] = h2f(h32[i]);
}
__device__ __forceinline__ float qdec_h32_dot_u16(const u16* x, const float* hs, int col)
{
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < QDEC_H32_DIM; k++) acc += h2f(x[k]) * hs[k * QDEC_H32_DIM + col];
    return acc;
}
__device__ __forceinline__ float qdec_h32_dot_f32(const float* x, const float* hs, int col)
{
    float acc = 0.f;
    #pragma unroll
    for (int k = 0; k < QDEC_H32_DIM; k++) acc += x[k] * hs[k * QDEC_H32_DIM + col];
    return acc;
}

#endif // KYOJIN_QDEC_FORMAT_CUH
