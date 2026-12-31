#pragma once
#if defined(USE_ROCM)
#include "../compat_rocm.cuh"
#endif

// This used to force integer MAD on sm_86 via inline asm, which outperformed the IMUL emitted by older
// nvcc versions on the RTX 3090. As of CUDA 13.2 the workaround has inverted: the plain multiply is ~4%
// faster end-to-end at m=1. Kept as a hook (CUDA-only; the inline PTX does not compile under hipcc)
// in case it regresses again.
template <uint32_t w>
__device__ __forceinline__
uint32_t mul_const_u32(uint32_t x)
{
    #if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860)
        uint32_t r;
        asm volatile (
            "{ .reg .u32 z,t;"
            "  mov.u32 t, %laneid;"   // runtime SR
            "  sub.u32 z, t, t;"      // z = 0 but data-dependent
            "  mad.lo.u32 %0, %1, %2, z;"
            "}"
            : "=r"(r)
            : "r"(x), "n"(w));
        return r;
    #else
        return x * w;
    #endif
}

// Decode two mul1 (cb 2) codebook entries from precomputed products x0 = idx0 * 0x83DCD12D,
// x1 = idx1 * 0x83DCD12D
__device__ inline half2 decode_mul1_product_2(uint32_t x0, uint32_t x1)
{
    const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
    // uint32_t sum0;
    // uint32_t sum1;
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum0) : "r"(x0), "r"(0), "r"(acc) : );
    // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum1) : "r"(x1), "r"(0), "r"(acc) : );
    uint32_t sum0 = __dp4a(x0, 0x01010101u, acc);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, acc);
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));  //  0.00677 = 1/147.7
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));  // -10.39 = (-1024.0 - 510.0) * k_inv_h
    half_uint16 h0((uint16_t) sum0);
    half_uint16 h1((uint16_t) sum1);
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
}

// gfx1201: V_SAD_U8(p, 0, 0x6400) == byte_sum(p) + 0x6400 bit-exactly (gfx1201 lacks
// V_DOT4; the dp4a byte-sum is emulated with ~5 VALU ops per state, the SAD form is one
// instruction and the decode chain is instruction-issue-bound). Same contract as
// decode_mul1_product_2; see the 2026-09-10 campaign (exl3-decode attribution, §13).
// gfx11.5 (gfx1150/1151/1152) shares the V_SAD_U8 encoding and additionally has V_DOT4_U32_U8;
// both are one VALU op against six for the polyfilled dp4a byte sum. Enabled on gfx11.5 too.
// EXL3_MUL1_DECODE_DOT4 (build-time) selects the dot4 form there.
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define EXL3_CB_HAVE_SAD 1
__device__ inline uint32_t exl3_sad_u8_(uint32_t p, uint32_t addend)
{
    uint32_t u;
    asm("v_sad_u8 %0, %1, %2, %3" : "=v"(u) : "v"(p), "n"(0), "n"(addend));
    return u;
}

__device__ inline half2 decode_mul1_product_2_sad(uint32_t x0, uint32_t x1)
{
#if (defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)) && defined(EXL3_MUL1_DECODE_DOT4)
    const uint32_t sum1 = __builtin_amdgcn_udot4(x1, 0x01010101u, 0x6400u, false);
    const uint32_t sum0 = __builtin_amdgcn_udot4(x0, 0x01010101u, 0x6400u, false);
    const uint32_t packed = (sum1 << 16) + sum0;   // u + 1024 <= 2029: no 16-bit carry
#elif defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    // v_sad_hi_u8 D = (SAD(S0, S1) << 16) + S2 does the pair pack: low half = 0x6400 + u0 (no carry, u0 <= 1020),
    // high half = 0x6400 + u1. Same bits as the three-op form, one VALU op fewer per two weights.
    uint32_t packed;
    asm("v_sad_hi_u8 %0, %1, 0, %2" : "=v"(packed) : "v"(x1), "v"(exl3_sad_u8_(x0, 0x64006400u)));
#else
    const uint32_t sum1 = exl3_sad_u8_(x1, 0x6400u);
    const uint32_t sum0 = exl3_sad_u8_(x0, 0x6400u);
    const uint32_t packed = (sum1 << 16) + sum0;
#endif
    half2 k_inv_h2 = __half2half2(__ushort_as_half(0x1eee));
    half2 k_bias_h2 = __half2half2(__ushort_as_half(0xc931));
    half_uint16 h0((uint16_t) packed);
    half_uint16 h1((uint16_t)(packed >> 16));
    return __hfma2(__halves2half2(h0.as_half, h1.as_half), k_inv_h2, k_bias_h2);
}
#endif

// PTX lop3 LUT 0x6a with operands (a, b, c) implements c ^ (a & b).
// Keep this expression portable instead of relying on inline PTX.
__device__ __forceinline__ uint32_t lop3_0x6a(uint32_t a, uint32_t b, uint32_t c)
{
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__)
    // CUDA: one explicit lop3, as upstream exllamav3 1.6.0 issues it (EXL3_CB_LOP3, MIT); A/B against the C form
    uint32_t r;
    asm ("lop3.b32 %0, %1, %2, %3, 0x6a;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    return c ^ (a & b);
#endif
}

// Ditto mcg (cb 1)
__device__ inline half2 decode_mcg_product_2(uint32_t x0, uint32_t x1)
{
    x0 = lop3_0x6a(x0, 0x8fff8fffu, 0x3b603b60u);
    x1 = lop3_0x6a(x1, 0x8fff8fffu, 0x3b603b60u);
    half2_uint32 xu0(x0);
    half2_uint32 xu1(x1);
    half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
    half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
    return __hadd2(d0, d1);
}

template <int cb>
__device__ inline half decode_3inst(uint32_t x)
{
    if constexpr (cb == 0)
    {
        x *= 89226354u;
        x += 64248484u;
        x = lop3_0x6a(x, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 1)
    {
        x *= 0xCBAC1FEDu;
        // x = mul_const_u32<0xCBAC1FEDu>(x);

        x = lop3_0x6a(x, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu(x);
        return __hadd(__low2half(xu.as_half2), __high2half(xu.as_half2));
    }
    if constexpr (cb == 2)
    {
        x *= 0x83DCD12Du;
        const uint32_t acc = 0x6400u;  // 0x6400 -> 1024.0 ..  0x67FF -> 2047.0
        // Byte sum via dp4a, bit-identical to the previous vabsdiff4(x, 0, acc) but native on Blackwell
        // where vabsdiff4 is emulated. dp4a also wins om Ampere now, possibly after compiler changes, and ties on Ada
        // uint32_t sum;
        // asm ("vabsdiff4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(sum) : "r"(x), "r"(0), "r"(acc) : );
        uint32_t sum = __dp4a(x, 0x01010101u, acc);
        const __half k_inv_h = __ushort_as_half(0x1eee);  //  0.00677 = 1/147.7
        const __half k_bias_h = __ushort_as_half(0xc931);  // -10.39 = (-1024.0 - 510.0) * k_inv_h
        half_uint16 h((uint16_t) sum);
        return __hfma(h.as_half, k_inv_h, k_bias_h);
    }
}

template <int cb>
__device__ inline half2 decode_3inst_2(uint32_t x0, uint32_t x1)
{
    if constexpr (cb == 0)
    {
        x0 *= 89226354u;
        x1 *= 89226354u;
        x0 += 64248484u;
        x1 += 64248484u;
        x0 = lop3_0x6a(x0, 0x8fff8fffu, 0x3b603b60u);
        x1 = lop3_0x6a(x1, 0x8fff8fffu, 0x3b603b60u);
        half2_uint32 xu0(x0);
        half2_uint32 xu1(x1);
        half2 d0 = __lows2half2(xu0.as_half2, xu1.as_half2);
        half2 d1 = __highs2half2(xu0.as_half2, xu1.as_half2);
        return __hadd2(d0, d1);
    }
    if constexpr (cb == 1)
    {
        // x0 = mul_const_u32<0xCBAC1FEDu>(x0);
        // x1 = mul_const_u32<0xCBAC1FEDu>(x1);
        x0 *= 0xCBAC1FEDu;
        x1 *= 0xCBAC1FEDu;
        return decode_mcg_product_2(x0, x1);
    }
    if constexpr (cb == 2)
    {
        x0 *= 0x83DCD12Du;
        x1 *= 0x83DCD12Du;
#if defined(EXL3_CB_HAVE_SAD)
        return decode_mul1_product_2_sad(x0, x1);
#else
        return decode_mul1_product_2(x0, x1);
#endif
    }
}

// x * C mod 2^32 for x < 2^16. gfx115x: v_mul_lo_u32 is quarter rate; the identity
// x * C = x * C_lo16 + ((x * C_hi16) << 16) mod 2^32 (C_lo16 = C & 0xffff, C_hi16 = C >> 16) gives the same bits from
// full-rate ops only. Written in asm so LLVM cannot fold the split back into one quarter-rate v_mul_lo_u32
// (exl3_moe_prefill.cu): v_mul_u32_u24 takes the low 24 bits of x and C_lo16 (both < 2^24), then v_mad_u16 with
// op_sel [0,0,1,1] adds x * C_hi16 into the high half and keeps the low half.
template <uint32_t C>
__device__ __forceinline__ uint32_t mul_const_w16(uint32_t x)
{
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
    uint32_t d;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(d) : "v"(x), "s"(C & 0xffffu));
    asm("v_mad_u16 %0, %1, %2, %0 op_sel:[0,0,1,1]" : "+v"(d) : "v"(x), "s"(C >> 16));
    return d;
#else
    return x * C;
#endif
}

// decode_3inst_2 for 16-bit trellis words (every exl3_dq.cuh caller extracts 16-bit windows): same bits
template <int cb>
__device__ __forceinline__ half2 decode_3inst_2_w16(uint32_t x0, uint32_t x1)
{
    if constexpr (cb == 1)
        return decode_mcg_product_2(mul_const_w16<0xCBAC1FEDu>(x0), mul_const_w16<0xCBAC1FEDu>(x1));
#if defined(EXL3_CB_HAVE_SAD)
    else if constexpr (cb == 2)
        return decode_mul1_product_2_sad(mul_const_w16<0x83DCD12Du>(x0), mul_const_w16<0x83DCD12Du>(x1));
#endif
    else
        return decode_3inst_2<cb>(x0, x1);
}

template <int cb>
__device__ inline float decode_3inst_f(uint64_t x)
{
    return __half2float(decode_3inst<cb>(x));
}

template <int cb>
__device__ inline float decode_3inst_f_diff(uint64_t x, float d)
{
    return __half2float(decode_3inst<cb>(x)) - d;
}

// "2MAD" procedural codebook, much more overhead than 3INST, slightly better distribution at 2bpw
// Not used currently

//__device__ inline half decode_2mad(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    half y = __hmul(__int2half_rn(c), __float2half_rn(0.008415));
//    return y;
//}
//
//__device__ inline float decode_2mad_f(uint64_t x)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = __int2float_rn(c) * 0.008415f;
//    return y;
//}
//
//__device__ inline float decode_2mad_f_diff(uint64_t x, float d)
//{
//    x = x * 264435761u + 1013904223u;
//    x = ((x * 1664525u) >> 32) + x;
//    int32_t c = (int32_t) __dp4a((uint32_t) x, 0x01010101u, 0xFFFFFE02u);
//    float y = fma(__int2float_rn(c), 0.008415f, -d);
//    return y;
//}
