// SPDX-License-Identifier: MIT
// Eight 16-bit trellis states -> four packed fp16 weight pairs in one block of interleaved full-rate instructions (AMDGPU), for the decode launches
// (exl3_dec_impl.cuh) and the tiles of the prompt launches (exl3_dq.cuh).
#pragma once
#include <cstdint>
#include "../port.cuh"

namespace exl3dec {

// Decode constants, per codebook (CB 2 = mul1, CB 1 = mcg). EXL3_DEC_SCONST 1: materialized once
// into SGPRs through opaque s_mov so every use is an 8-byte VOP3 with an SGPR operand instead of
// carrying a 32-bit literal (the fully unrolled tile decode is instruction-cache bound on gfx1151,
// bytes matter). The mcg codebook's decode yields the final fp16 weight directly, so its affine
// fold (kinv2/kbias2, applied in pair_dot/block_reduce) is the identity.
#if !defined(EXL3_DEC_SCONST) && defined(USE_ROCM)
#define EXL3_DEC_SCONST 1
#elif !defined(EXL3_DEC_SCONST)
#define EXL3_DEC_SCONST 0   // CUDA: the s_mov asm is AMDGPU only
#endif
// Four pairs at once (quad_decode), every codebook but the one whose affine map is applied a value (CB 2)
#if !defined(EXL3_DEC_QUAD) && defined(USE_ROCM)
#define EXL3_DEC_QUAD 1
#elif !defined(EXL3_DEC_QUAD)
#define EXL3_DEC_QUAD 0   // the block is AMDGPU asm
#endif
struct DecConst
{
    uint32_t mul, sadacc, kinv2, kbias2, mulhi;
};

template <int CB = 2>
__device__ __forceinline__ DecConst dec_const()
{
    DecConst c;
#if EXL3_DEC_SCONST
    if constexpr (CB >= 2)
    {
        asm volatile("s_mov_b32 %0, 0x83dcd12d" : "=s"(c.mul));
        asm volatile("s_mov_b32 %0, 0x64006400" : "=s"(c.sadacc));
        asm volatile("s_mov_b32 %0, 0x1eee1eee" : "=s"(c.kinv2));
        asm volatile("s_mov_b32 %0, 0xc931c931" : "=s"(c.kbias2));
        if constexpr (EXL3_DEC_QUAD && CB != 2) asm volatile("s_mov_b32 %0, 0x83dc0000" : "=s"(c.mulhi));
    }
    else
    {
        if constexpr (CB == 0)
        {
            asm volatile("s_mov_b32 %0, 89226354" : "=s"(c.mul));
            asm volatile("s_mov_b32 %0, 64248484" : "=s"(c.sadacc));  // 3inst: additive term of the state hash
        }
        else
        {
            asm volatile("s_mov_b32 %0, 0xcbac1fed" : "=s"(c.mul));
            c.sadacc = 0;
        }
#if EXL3_DEC_QUAD
        if constexpr (CB == 0) asm volatile("s_mov_b32 %0, 0x05510000" : "=s"(c.mulhi));    // the high half of the multiplier
        else asm volatile("s_mov_b32 %0, 0xcbac0000" : "=s"(c.mulhi));
        asm volatile("s_mov_b32 %0, 0x8fff8fff" : "=s"(c.kinv2));   // no affine map to hold: the mask and the pattern of the pair
        asm volatile("s_mov_b32 %0, 0x3b603b60" : "=s"(c.kbias2));
#else
        asm volatile("s_mov_b32 %0, 0x3c003c00" : "=s"(c.kinv2));   // fp16 1.0 pair
        asm volatile("s_mov_b32 %0, 0x00000000" : "=s"(c.kbias2));  // fp16 0.0 pair
#endif
    }
#else
    if constexpr (CB >= 2)
    {
        c.mul = 0x83DCD12Du; c.sadacc = 0x64006400u; c.kinv2 = 0x1eee1eeeu; c.kbias2 = 0xc931c931u;
    }
    else if constexpr (CB == 0)
    {
        c.mul = 89226354u; c.sadacc = 64248484u; c.kinv2 = 0x3c003c00u; c.kbias2 = 0u;   // 3inst (codebook.cuh decode_3inst<0>)
    }
    else
    {
        c.mul = 0xCBAC1FEDu; c.sadacc = 0u; c.kinv2 = 0x3c003c00u; c.kbias2 = 0u;
    }
#endif
    return c;
}

// Four weight pairs decoded at once: eight 16-bit states w[i] (upper halves ignored) -> four packed fp16 pairs, the values of mul1_pair / mcg_pair. A dependent
// chain stalls the SIMD even with every wave slot taken (two interleaved chains run at 0.6 of the rate, gfx11.5), so eight are interleaved. The product is
// w * C + A = w.lo * C.lo + ((w.lo * C.hi + A.hi) << 16 | A.lo), full-rate operations where v_mul_lo_u32 costs 3.7. One volatile block, as at mul1_pair
#if EXL3_DEC_QUAD
template <int CB>
__device__ __forceinline__ void quad_decode(uint32_t* w, uint32_t* h, const DecConst& c)
{
    uint32_t a[8];
    if constexpr (CB >= 2)
        asm volatile(
        "v_pk_mul_lo_u16 %4, %12, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %5, %13, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %6, %14, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %7, %15, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %8, %16, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %9, %17, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %10, %18, %20 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %11, %19, %20 op_sel_hi:[0,1]\n\t"
        "v_mad_u32_u16 %4, %12, %21, %4\n\t"
        "v_mad_u32_u16 %5, %13, %21, %5\n\t"
        "v_mad_u32_u16 %6, %14, %21, %6\n\t"
        "v_mad_u32_u16 %7, %15, %21, %7\n\t"
        "v_mad_u32_u16 %8, %16, %21, %8\n\t"
        "v_mad_u32_u16 %9, %17, %21, %9\n\t"
        "v_mad_u32_u16 %10, %18, %21, %10\n\t"
        "v_mad_u32_u16 %11, %19, %21, %11\n\t"
        "v_sad_u8 %4, %4, 0, %22\n\t"
        "v_sad_u8 %6, %6, 0, %22\n\t"
        "v_sad_u8 %8, %8, 0, %22\n\t"
        "v_sad_u8 %10, %10, 0, %22\n\t"
        "v_sad_hi_u8 %0, %5, 0, %4\n\t"
        "v_sad_hi_u8 %1, %7, 0, %6\n\t"
        "v_sad_hi_u8 %2, %9, 0, %8\n\t"
        "v_sad_hi_u8 %3, %11, 0, %10\n\t"
        : "=&v"(h[0]), "=&v"(h[1]), "=&v"(h[2]), "=&v"(h[3]), "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&v"(a[4]), "=&v"(a[5]), "=&v"(a[6]), "=&v"(a[7])
        : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]), "s"(c.mulhi), "s"(c.mul), "s"(c.sadacc));
    else
        asm volatile(
        "v_pk_mad_u16 %4, %12, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %5, %13, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %6, %14, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %7, %15, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %8, %16, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %9, %17, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %10, %18, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_pk_mad_u16 %11, %19, %20, %22 op_sel:[0,0,0] op_sel_hi:[0,1,1]\n\t"
        "v_mad_u32_u16 %4, %12, %21, %4\n\t"
        "v_mad_u32_u16 %5, %13, %21, %5\n\t"
        "v_mad_u32_u16 %6, %14, %21, %6\n\t"
        "v_mad_u32_u16 %7, %15, %21, %7\n\t"
        "v_mad_u32_u16 %8, %16, %21, %8\n\t"
        "v_mad_u32_u16 %9, %17, %21, %9\n\t"
        "v_mad_u32_u16 %10, %18, %21, %10\n\t"
        "v_mad_u32_u16 %11, %19, %21, %11\n\t"
        "v_and_b32 %4, %23, %4\n\t"
        "v_and_b32 %5, %23, %5\n\t"
        "v_and_b32 %6, %23, %6\n\t"
        "v_and_b32 %7, %23, %7\n\t"
        "v_and_b32 %8, %23, %8\n\t"
        "v_and_b32 %9, %23, %9\n\t"
        "v_and_b32 %10, %23, %10\n\t"
        "v_and_b32 %11, %23, %11\n\t"
        "v_xor_b32 %4, %24, %4\n\t"
        "v_xor_b32 %5, %24, %5\n\t"
        "v_xor_b32 %6, %24, %6\n\t"
        "v_xor_b32 %7, %24, %7\n\t"
        "v_xor_b32 %8, %24, %8\n\t"
        "v_xor_b32 %9, %24, %9\n\t"
        "v_xor_b32 %10, %24, %10\n\t"
        "v_xor_b32 %11, %24, %11\n\t"
        "v_add_f16_e64 %0.l, %4.l, %4.h\n\t"
        "v_add_f16_e64 %1.l, %6.l, %6.h\n\t"
        "v_add_f16_e64 %2.l, %8.l, %8.h\n\t"
        "v_add_f16_e64 %3.l, %10.l, %10.h\n\t"
        "v_add_f16_e64 %0.h, %5.l, %5.h\n\t"
        "v_add_f16_e64 %1.h, %7.l, %7.h\n\t"
        "v_add_f16_e64 %2.h, %9.l, %9.h\n\t"
        "v_add_f16_e64 %3.h, %11.l, %11.h\n\t"
        : "=&v"(h[0]), "=&v"(h[1]), "=&v"(h[2]), "=&v"(h[3]), "=&v"(a[0]), "=&v"(a[1]), "=&v"(a[2]), "=&v"(a[3]), "=&v"(a[4]), "=&v"(a[5]), "=&v"(a[6]), "=&v"(a[7])
        : "v"(w[0]), "v"(w[1]), "v"(w[2]), "v"(w[3]), "v"(w[4]), "v"(w[5]), "v"(w[6]), "v"(w[7]), "s"(c.mulhi), "s"(c.mul), "s"(c.sadacc), "s"(c.kinv2), "s"(c.kbias2));
}
#endif

} // namespace exl3dec
