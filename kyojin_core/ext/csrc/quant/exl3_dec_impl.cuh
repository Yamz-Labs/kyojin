// SPDX-License-Identifier: MIT
#pragma once

// Shared device helpers, argument structs, dispatch macros, and __global__ template kernels for
// exl3_dec. Included by quant/exl3_dec.cu and quant/comp_units/exl3_dec_*.cu so the ~600 fully
// unrolled template instantiations compile in parallel across 9 translation units.

#if defined(USE_ROCM) || defined(EXL3_PORT_DEC)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <c10/util/Exception.h>
#include <type_traits>
#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cstring>
#include "../util.cuh"
#include "../port.cuh"
#include "../expert_groups.cuh"
#include "exl3_quad.cuh"
#include "sat_half.cuh"

// QWG_ABLATE=1 compiles runtime ablation arms into the dense gemv (env EXL3_QWG_DABL; timing only, garbage results by design):
// bit 1 = no trellis decode (loads kept alive by an xor), bit 2 = no DRAM stream (every k-tile read is k-row 0..ktw-1), bit 4 = no epilogue
#if !defined(QWG_ABLATE)
#define QWG_ABLATE 0
#endif

namespace exl3dec {

#if defined(USE_ROCM)
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
#else
typedef __half2 f16x2;
typedef uint4 u32x4;
#endif

constexpr int WPB = 8;              // waves per block
constexpr int THREADS = WPB * 32;
constexpr int STRIP = 512;          // output columns per block: 32 lanes x 16
constexpr float HAD_SCALE = 0.088388347648f;
constexpr int RED_STRIDE = 17;      // floats per lane row in the LDS reduction (16 + pad)
constexpr int KTW_MAX = 32;         // k-tiles per wave
constexpr int KTB_MAX = WPB * KTW_MAX;
// EXL3_DEC_RED2 1: two-stage block reduction through half the LDS (waves 4-7 store, waves 0-3
// add in place), so more blocks fit per WGP
#if !defined(EXL3_DEC_RED2)
#define EXL3_DEC_RED2 1
#endif
constexpr int RED_WAVES = EXL3_DEC_RED2 ? WPB / 2 : WPB;
#if !defined(EXL3_DEC_LDS_PAD)
#define EXL3_DEC_LDS_PAD 0
#endif
constexpr int SMEM_FLOATS = ((KTB_MAX * 16 / 2 > RED_WAVES * 32 * RED_STRIDE) ? KTB_MAX * 16 / 2 : RED_WAVES * 32 * RED_STRIDE) + EXL3_DEC_LDS_PAD;

template <int KB2>
struct Fmt
{
    static constexpr int KA = KB2 / 2;
    static constexpr int HALF = KB2 & 1;
    static constexpr int BPB = 16 * KA + 8 * HALF;
    static constexpr int L = 16 * BPB;
    static constexpr int WORDS = L / 32;
    static constexpr int VEC = WORDS / 4;
    static constexpr int send(int p)
    {
        return (p >> 4) * BPB + ((p & 15) + 1) * KA + (HALF ? ((p & 15) + 1) / 2 : 0);
    }
    static constexpr int wstart(int p) { return ((send(p) - 16) % L + L) % L; }
};

template <int I, int N, typename F>
__device__ __forceinline__ void static_for(F&& f)
{
    if constexpr (I < N)
    {
        f(std::integral_constant<int, I>{});
        static_for<I + 1, N>(f);
    }
}

// Raw 16-bit window of ring position P in the low half of the result; the upper half is garbage
// unless MASK (the product variants that read only 16 bits do not need the mask).
template <int KB2, int P, bool MASK>
__device__ __forceinline__ uint32_t window(const uint32_t* w)
{
    constexpr int s = Fmt<KB2>::wstart(P);
    constexpr int i = s >> 5;
    constexpr int o = s & 31;
    constexpr int W = Fmt<KB2>::WORDS;
    if constexpr (o <= 16)
        return PORT_UBFE16(w[i], 16 - o);
    else if constexpr (MASK)
        return PORT_ALIGNBIT(w[i], w[(i + 1) % W], 48 - o) & 0xffffu;
    else
        return PORT_ALIGNBIT(w[i], w[(i + 1) % W], 48 - o);
}

// Product variants for p = (x & 0xffff) * 0x83DCD12D mod 2^32:
//   0: v_mul_lo_u32 on the masked window
//   1: two v_mul_u32_u24 + shift-add on the masked window
//   2: v_pk_mul_lo_u16 (x.lo * 0x83DC into the high half) + v_mad_u32_u16 (x.lo * 0xD12D + that);
//      both read only the low 16 bits of x, so the window needs no mask
#if !defined(EXL3_DEC_PROD)
#define EXL3_DEC_PROD 0
#endif
constexpr bool PROD_MASK = EXL3_DEC_PROD != 2;
#if !defined(EXL3_DEC_SB)
#define EXL3_DEC_SB 4
#endif

__device__ __forceinline__ uint32_t mul1_prod(uint32_t x, const DecConst& c)
{
#if EXL3_DEC_PROD == 0
    return x * c.mul;
#elif EXL3_DEC_PROD == 1
    return __umul24(x, 0xDCD12Du) + (__umul24(x, 0x83u) << 24);
#else
    uint32_t hi, p;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(hi) : "v"(x), "s"(0x83DC0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(x), "s"(0xD12Du), "v"(hi));
    return p;
#endif
}

// Two windows -> packed fp16 pair {0x6400 + bytesum(w0 * C), 0x6400 + bytesum(w1 * C)}, C = 0x83DCD12D.
// One volatile asm block: keeps the products next to their consumers (as separate non-volatile
// statements the scheduler hoisted hundreds of products ahead and spilled), two independent
// chains interleaved. Only the low 16 bits of w0/w1 are read.
__device__ __forceinline__ uint32_t mul1_pair(uint32_t w0, uint32_t w1, const DecConst& c)
{
#if EXL3_DEC_PROD == 2
    uint32_t h0, h1, r;
    asm volatile(
        "v_pk_mul_lo_u16 %1, %3, %5 op_sel_hi:[0,1]\n\t"
        "v_pk_mul_lo_u16 %2, %4, %5 op_sel_hi:[0,1]\n\t"
        "v_mad_u32_u16 %1, %3, %6, %1\n\t"
        "v_mad_u32_u16 %2, %4, %6, %2\n\t"
        "v_sad_u8 %1, %1, 0, %7\n\t"
        "v_sad_hi_u8 %0, %2, 0, %1"
        : "=v"(r), "=&v"(h0), "=&v"(h1)
        : "v"(w0), "v"(w1), "s"(0x83DC0000u), "s"(0xD12Du), "s"(0x64006400u));
    return r;
#else
    const uint32_t p0 = mul1_prod(w0, c);
    const uint32_t p1 = mul1_prod(w1, c);
    const uint32_t s0 = PORT_SAD_U8(p0, c.sadacc);
    return PORT_SAD_HI_U8(p1, s0);
#endif
}

// MCG codebook (cb 1): the same 3-instruction construction as codebook.cuh decode_mcg_product_2 /
// decode_3inst<1>. One 16-bit state -> p = state * 0xCBAC1FED, then the lop3 (0x3b603b60 ^
// (p & 0x8fff8fff)) whose two fp16 halves sum to the weight. Unlike mul1 there is no byte-sum and
// no affine map: the fp16 sum IS the value, so the pair comes out directly (identity fold).
template <int CB>
__device__ __forceinline__ uint32_t mcg_fold(uint32_t w, const DecConst& c)
{
    if constexpr (CB == 0) return 0x3b603b60u ^ ((w * c.mul + c.sadacc) & 0x8fff8fffu);   // 3inst: + 64248484 (decode_3inst<0>)
    else return 0x3b603b60u ^ ((w * c.mul) & 0x8fff8fffu);
}

template <int CB>
__device__ __forceinline__ uint32_t mcg_pair(uint32_t w0, uint32_t w1, const DecConst& c)
{
    const uint32_t x0 = mcg_fold<CB>(w0, c);
    const uint32_t x1 = mcg_fold<CB>(w1, c);
    const half h0 = __hadd(__builtin_bit_cast(half, (unsigned short) (x0 & 0xffffu)),
                           __builtin_bit_cast(half, (unsigned short) (x0 >> 16)));
    const half h1 = __hadd(__builtin_bit_cast(half, (unsigned short) (x1 & 0xffffu)),
                           __builtin_bit_cast(half, (unsigned short) (x1 >> 16)));
    return (uint32_t) __builtin_bit_cast(unsigned short, h0) |
           ((uint32_t) __builtin_bit_cast(unsigned short, h1) << 16);
}

template <int CB>
__device__ __forceinline__ uint32_t pair_decode(uint32_t w0, uint32_t w1, const DecConst& c)
{
    if constexpr (CB >= 2) return mul1_pair(w0, w1, c);
    else return mcg_pair<CB>(w0, w1, c);
}

// EXL3_DEC_EXACT 1: each codebook value is rounded to fp16 exactly as the reference decode does
// (v = fma_f16(h, KINV, KBIAS), one v_pk_fma_f16 per pair) and dotted directly. 0: the affine map
// is folded into the block sums (one op per pair cheaper, but the unrounded values differ from
// the real weights by 2.1e-4 rms relative).
#if !defined(EXL3_DEC_EXACT)
#define EXL3_DEC_EXACT 1
#endif
// Codebook template ids: 1 = mcg, 2 = mul1, 3 = mul1 with the affine map folded into the block sums
// regardless of EXL3_DEC_EXACT (runtime knob EXL3_DEC_MOE_FOLD, routed MoE only, r37: one
// v_pk_fma_f16 per pair less: GLM MoE 309.7 -> 293.1 us/call, decode 49.74 -> 48.90 ms/tok). Default 1 since r39:
// not bitwise (rel-L2 6.2e-4 per call) and flips greedy ids, but the decode teacher-forced NLL is
// at the noise floor (-0.015 +- 0.068 %, 8 x 1024 tok @4K). EXL3_DEC_MOE_FOLD=0 restores the exact path.
template <int CB> constexpr bool dec_exact() { return CB == 3 || (EXL3_DEC_QUAD && CB < 2) ? false : (bool) EXL3_DEC_EXACT; }

// Which (K, codebook) pairs get the fully unrolled decode. ROCm: all. CUDA: cicc needs minutes and GBs per pair, so an
// EXL3_PORT_DEC build compiles the masks below (bit kb2 / bit cb; default K3 and K4, mul1) and traps on the others
#if defined(USE_ROCM)
template <int KB2, int CB> constexpr bool dec_built() { return true; }
#else
#if !defined(EXL3_PORT_DEC_KB2_MASK)
#define EXL3_PORT_DEC_KB2_MASK ((1 << 6) | (1 << 8))
#endif
#if !defined(EXL3_PORT_DEC_CB_MASK)
#define EXL3_PORT_DEC_CB_MASK ((1 << 2) | (1 << 0))
#endif
template <int KB2, int CB> constexpr bool dec_built() { return ((EXL3_PORT_DEC_KB2_MASK >> KB2) & 1) && ((EXL3_PORT_DEC_CB_MASK >> CB) & 1); }
#endif

#if EXL3_DEC_QUAD
// Pairs M .. M + 3 of a tile applied to RM rows: the products and the order of the sums of pair_dot. SX: the x words are in scalar registers
template <int KB2, int M, int CB, int RM, bool SX = false>
__device__ __forceinline__ void quad_dot(const uint32_t* w, const f16x2 (*xp)[8], float (*acc)[16], const DecConst& c)
{
    uint32_t s[8] = {window<KB2, 2 * M, false>(w), window<KB2, 2 * M + 1, false>(w), window<KB2, 2 * M + 2, false>(w), window<KB2, 2 * M + 3, false>(w),
                     window<KB2, 2 * M + 4, false>(w), window<KB2, 2 * M + 5, false>(w), window<KB2, 2 * M + 6, false>(w), window<KB2, 2 * M + 7, false>(w)};
    uint32_t h[4];
    quad_decode<CB>(s, h, c);
    constexpr int q = (M >> 2) & 3, col = M >> 4;
    #pragma unroll
    for (int j = 0; j < RM; ++j)
        if constexpr (SX)
            asm volatile("v_dot2acc_f32_f16 %0, %6, %2\n\tv_dot2acc_f32_f16 %1, %6, %4\n\tv_dot2acc_f32_f16 %0, %7, %3\n\tv_dot2acc_f32_f16 %1, %7, %5"
                         : "+&v"(acc[j][col]), "+&v"(acc[j][col + 8]) : "v"(h[0]), "v"(h[1]), "v"(h[2]), "v"(h[3]), "s"(xp[j][q]), "s"(xp[j][q + 4]));
        else
        asm volatile("v_dot2acc_f32_f16 %0, %2, %6\n\tv_dot2acc_f32_f16 %1, %4, %6\n\tv_dot2acc_f32_f16 %0, %3, %7\n\tv_dot2acc_f32_f16 %1, %5, %7"
                     : "+&v"(acc[j][col]), "+&v"(acc[j][col + 8]) : "v"(h[0]), "v"(h[1]), "v"(h[2]), "v"(h[3]), "v"(xp[j][q]), "v"(xp[j][q + 4]));
    if constexpr (M + 4 < 128) quad_dot<KB2, M + 4, CB, RM, SX>(w, xp, acc, c);
}
#endif

template <int KB2, int M, int CB = 2>
__device__ __forceinline__ void pair_dot(const uint32_t* w, const f16x2* xp, float* acc, const DecConst& c)
{
    // mul1: lo = 0x6400 + bytesum(p0), hi = 0x6400 + bytesum(p1): two fp16 values in [1024, 2044],
    // the affine map to the real weights is folded into the block sums (see block_reduce).
    // mcg: the folded pair already is the fp16 weight pair (identity affine map).
    // PROD_MASK only matters for the mul1 product variants that read the low 16 bits; mcg
    // multiplies the full 32-bit window, so it always needs the masked form.
    constexpr bool MASK = (CB >= 2) ? PROD_MASK : true;
    const uint32_t h2 = pair_decode<CB>(window<KB2, 2 * M, MASK>(w), window<KB2, 2 * M + 1, MASK>(w), c);
    f16x2 h = PORT_AS_F16X2(h2);
    if constexpr (dec_exact<CB>())
        h = PORT_HFMA2(h, PORT_AS_F16X2(c.kinv2), PORT_AS_F16X2(c.kbias2));
    constexpr int t = M >> 2;
    constexpr int jj = M & 3;
    constexpr int q = (t & 3) + ((jj & 1) ? 4 : 0);
    constexpr int col = (t >> 2) + ((jj & 2) ? 8 : 0);
    acc[col] = PORT_FDOT2_F32(h, xp[q], acc[col]);
    // Scheduling fence every SB pairs: left free, the scheduler hoists the window/product work of a
    // whole tile ahead of the dot products and spills (hundreds of VGPRs)
    if constexpr ((M % EXL3_DEC_SB) == EXL3_DEC_SB - 1) PORT_SCHED_BARRIER();
    if constexpr (M + 1 < 128) pair_dot<KB2, M + 1, CB>(w, xp, acc, c);
}


// Decode one tile (all 256 weights) and accumulate x . h into acc[16] (one per tile column), with
// h = fp16(1024 + bytesum) the codebook value before its affine map: the map
// v = h * KINV + KBIAS is applied once per block on the sums (see block_reduce), so the exact
// (unrounded) codebook value is used instead of its fp16 rounding.
template <int KB2, int CB = 2>
__device__ __forceinline__ void tile_dot(const uint32_t* w, const f16x2* xp, float* acc, const DecConst& c)
{
#if defined(EXL3_DEC_NODECODE)
    // Bandwidth probe (wrong results): consume every word, no decode
    uint32_t t = 0;
    #pragma unroll
    for (int i = 0; i < Fmt<KB2>::WORDS; ++i) t ^= w[i];
    acc[0] += (float) (t & 0xff) * (float) xp[0][0];
#else
#if EXL3_DEC_QUAD
    if constexpr (CB != 2) { quad_dot<KB2, 0, CB, 1>(w, reinterpret_cast<const f16x2 (*)[8]>(xp), reinterpret_cast<float (*)[16]>(acc), c); return; }
#endif
    if constexpr (dec_built<KB2, CB>()) pair_dot<KB2, 0, CB>(w, xp, acc, c);
    else PORT_TRAP();
#endif
}

// (EXL3_GEMV_R_DEC1): R-row twin of pair_dot/tile_dot. Each weight pair is decoded ONCE
// and applied to every row (tile_dot per row re-decodes the whole tile per row, which made each
// extra verify row cost ~7 % of the dense gemv time in pure ALU). Per row, the fdot2 operands, the
// accumulator and the order of accumulation are exactly tile_dot's, so the output is bit-identical.
// Rows >= nrows (RM padding) are computed on whatever LDS holds and never stored.
template <int KB2, int M, int CB, int RM>
__device__ __forceinline__ void pair_dot_r(const uint32_t* w, const f16x2 (*xp)[8], float (*acc)[16], const DecConst& c)
{
    constexpr bool MASK = (CB >= 2) ? PROD_MASK : true;
    const uint32_t h2 = pair_decode<CB>(window<KB2, 2 * M, MASK>(w), window<KB2, 2 * M + 1, MASK>(w), c);
    f16x2 h = PORT_AS_F16X2(h2);
    if constexpr (dec_exact<CB>())
        h = PORT_HFMA2(h, PORT_AS_F16X2(c.kinv2), PORT_AS_F16X2(c.kbias2));
    constexpr int t = M >> 2;
    constexpr int jj = M & 3;
    constexpr int q = (t & 3) + ((jj & 1) ? 4 : 0);
    constexpr int col = (t >> 2) + ((jj & 2) ? 8 : 0);
    #pragma unroll
    for (int j = 0; j < RM; ++j)
        acc[j][col] = PORT_FDOT2_F32(h, xp[j][q], acc[j][col]);
    if constexpr ((M % EXL3_DEC_SB) == EXL3_DEC_SB - 1) PORT_SCHED_BARRIER();
    if constexpr (M + 1 < 128) pair_dot_r<KB2, M + 1, CB, RM>(w, xp, acc, c);
}

template <int KB2, int CB, int RM, bool SX = false>
__device__ __forceinline__ void tile_dot_r(const uint32_t* w, const f16x2 (*xp)[8], float (*acc)[16], const DecConst& c)
{
#if EXL3_DEC_QUAD
    if constexpr (CB != 2) { quad_dot<KB2, 0, CB, RM, SX>(w, xp, acc, c); return; }
#endif
    if constexpr (dec_built<KB2, CB>()) pair_dot_r<KB2, 0, CB, RM>(w, xp, acc, c);
    else PORT_TRAP();
}

// fp16 codebook constants (codebook.cuh decode_3inst<2>)
__device__ __forceinline__ float cb_kinv() { return PORT_F16_BITS_TO_F32(0x1eee); }
__device__ __forceinline__ float cb_kbias() { return PORT_F16_BITS_TO_F32(0xc931); }

// The mcg decode is its own affine map (identity), so EXL3_DEC_EXACT 0 (affine folded into the
// block sums) and 1 (folded per value) coincide there.
template <int CB> __device__ __forceinline__ float cb_kinv_of() { return CB >= 2 ? cb_kinv() : 1.0f; }
template <int CB> __device__ __forceinline__ float cb_kbias_of() { return CB >= 2 ? cb_kbias() : 0.0f; }

template <int KB2>
__device__ __forceinline__ void load_tile(const u32x4* p, u32x4* r)
{
#if defined(EXL3_DEC_NODECODE_CONTIG)
    // Bandwidth probe: the wave's 32 tiles read as VEC fully contiguous 512-byte rows
    const int ln = threadIdx.x & 31;
    const u32x4* base = p - ln * Fmt<KB2>::VEC;
    #pragma unroll
    for (int v = 0; v < Fmt<KB2>::VEC; ++v) r[v] = PORT_LD_STREAM(base + v * 32 + ln);
#else
    #pragma unroll
    for (int v = 0; v < Fmt<KB2>::VEC; ++v) r[v] = PORT_LD_STREAM(p + v);
#endif
}

// Tile-register ring depth: RING tiles in flight per lane (RING - 1 tiles of decode hide each load).
// Measured on gfx1151 (test_dec.py --bench): the unrolled tile decode is ~10 KB of code, and two
// copies in the loop (ring 2) thrash the instruction cache: ring 1 is 10 % faster on the MoE
// (K2/K2.5) and on K4, ring 3-4 are 25-40 % slower. K5/K6 tiles keep ring 2 (head: 1.5 % better).
#if !defined(EXL3_DEC_RING_SMALL)
#define EXL3_DEC_RING_SMALL 1
#endif
#if !defined(EXL3_DEC_RING_BIG)
#define EXL3_DEC_RING_BIG 2
#endif
// EXL3_DEC_PF 1: ring-1 lanes prefetch one tile ahead (see lane_gemv). Bit-identical.
#if !defined(EXL3_DEC_PF)
#define EXL3_DEC_PF 0
#endif
template <int KB2> constexpr int ring_of() { return Fmt<KB2>::WORDS <= 32 ? EXL3_DEC_RING_SMALL : EXL3_DEC_RING_BIG; }

// Accumulate x[kt0 .. kt0 + n) . W[.., nt] for one lane (n % RING == 0), tile words streamed
// through a RING-deep register ring. xs: LDS input (fp16) for this wave's k range, 16 per k-tile.
template <int KB2, int CB = 2, int RING_ = 0, bool NODEC = false>
__device__ __forceinline__ void lane_gemv(const u32x4* tiles, size_t tstride, const half* xs, int n, float* acc)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    constexpr int RING = RING_ ? RING_ : ring_of<KB2>();
    const DecConst dc = dec_const<CB>();
#if EXL3_DEC_PF
    // Ring-1 with one tile of prefetch and a single copy of the unrolled decode: tile i+1's load is
    // issued before tile i's decode (ring 2 overlaps the same way but duplicates the decode code).
    if constexpr (RING == 1)
    {
        u32x4 nxt[VEC], cur[VEC];
        if (n > 0) load_tile<KB2>(tiles, nxt);
        for (int i = 0; i < n; ++i)
        {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) cur[v] = nxt[v];
            if (i + 1 < n) load_tile<KB2>(tiles + (i + 1) * tstride, nxt);
            f16x2 xp[8];
            const f16x2* xq = reinterpret_cast<const f16x2*>(xs + i * 16);
            #pragma unroll
            for (int q = 0; q < 8; ++q) xp[q] = xq[q];
            tile_dot<KB2, CB>(reinterpret_cast<const uint32_t*>(cur), xp, acc, dc);
            PORT_SCHED_BARRIER();
        }
        return;
    }
#endif
    u32x4 buf[RING][VEC];
    #pragma unroll
    for (int r = 0; r < RING; ++r) if (r < n) load_tile<KB2>(tiles + r * tstride, buf[r]);
    for (int i0 = 0; i0 < n; i0 += RING)
    {
        #pragma unroll
        for (int r = 0; r < RING; ++r)
        {
            const int i = i0 + r;
            if (i >= n) break;
            f16x2 xp[8];
            const f16x2* xq = reinterpret_cast<const f16x2*>(xs + i * 16);
            #pragma unroll
            for (int q = 0; q < 8; ++q) xp[q] = xq[q];
            if constexpr (NODEC) { uint32_t xx = 0; for (int v = 0; v < VEC; ++v) xx ^= buf[r][v].x ^ buf[r][v].y ^ buf[r][v].z ^ buf[r][v].w; acc[0] += __uint_as_float(xx & 0x3fffffff); }
            else tile_dot<KB2, CB>(reinterpret_cast<const uint32_t*>(buf[r]), xp, acc, dc);
            if (i + RING < n) load_tile<KB2>(tiles + (i + RING) * tstride, buf[r]);
            PORT_SCHED_BARRIER();   // keep the scheduler from interleaving tiles (VGPR blowup)
        }
    }
}

// R-row variant: each tile is loaded once (identical RING pipeline to lane_gemv), then
// applied to `nrows` independent input rows in the exact same per-row tile_dot/pair_dot arithmetic
// lane_gemv would run for a batch-1 call on that row -- so row j of acc is bit-identical to what a
// batch-1 lane_gemv(..., xs_rows[j], n, acc_row_j) call would produce. xp is scoped inside the row
// loop (not hoisted per-row), so only one row's 8 xp registers are live at a time; acc[MOE_R_MAX][16]
// (only the first `nrows` rows used) is the only cost that scales with rows.
// RM: compile-time row bound. The row loop used to run to the runtime nrows, which
// indexes acc[j] dynamically and pushes the whole accumulator array to scratch memory; unrolled to
// RM with a uniform `j < nrows` guard, acc stays in VGPRs. Arithmetic per row is unchanged.
// RING_ (default ring_of<KB2>) only sets how many tiles are in flight; the per-tile arithmetic and
// its order are the same for any ring depth, so it never changes the result.
template <int KB2, int CB, int RM, int RING_ = 0>
__device__ __forceinline__ void lane_gemv_r(const u32x4* tiles, size_t tstride, const half* const* xs_rows, int nrows, int n, float acc[][16])
{
    constexpr int VEC = Fmt<KB2>::VEC;
    constexpr int RING = RING_ > 0 ? RING_ : ring_of<KB2>();
    u32x4 buf[RING][VEC];
    const DecConst dc = dec_const<CB>();
    #pragma unroll
    for (int r = 0; r < RING; ++r) if (r < n) load_tile<KB2>(tiles + r * tstride, buf[r]);
    for (int i0 = 0; i0 < n; i0 += RING)
    {
        #pragma unroll
        for (int r = 0; r < RING; ++r)
        {
            const int i = i0 + r;
            if (i >= n) break;
            #pragma unroll
            for (int j = 0; j < RM; ++j)
            {
                if (j >= nrows) break;
                f16x2 xp[8];
                const f16x2* xq = reinterpret_cast<const f16x2*>(xs_rows[j] + i * 16);
                #pragma unroll
                for (int q = 0; q < 8; ++q) xp[q] = xq[q];
                tile_dot<KB2, CB>(reinterpret_cast<const uint32_t*>(buf[r]), xp, acc[j], dc);
            }
            if (i + RING < n) load_tile<KB2>(tiles + (i + RING) * tstride, buf[r]);
            PORT_SCHED_BARRIER();
        }
    }
}

// lane_gemv_r with the decode shared across rows (pair_dot_r). Same ring, same loads.
template <int KB2, int CB, int RM, int RING_ = 0>
__device__ __forceinline__ void lane_gemv_r1(const u32x4* tiles, size_t tstride, const half* const* xs_rows, int n, float acc[][16])
{
    constexpr int VEC = Fmt<KB2>::VEC;
    constexpr int RING = RING_ > 0 ? RING_ : ring_of<KB2>();
    u32x4 buf[RING][VEC];
    const DecConst dc = dec_const<CB>();
    #pragma unroll
    for (int r = 0; r < RING; ++r) if (r < n) load_tile<KB2>(tiles + r * tstride, buf[r]);
    for (int i0 = 0; i0 < n; i0 += RING)
    {
        #pragma unroll
        for (int r = 0; r < RING; ++r)
        {
            const int i = i0 + r;
            if (i >= n) break;
            f16x2 xp[RM][8];
            #pragma unroll
            for (int j = 0; j < RM; ++j)
            {
                const f16x2* xq = reinterpret_cast<const f16x2*>(xs_rows[j] + i * 16);
                #pragma unroll
                for (int q = 0; q < 8; ++q) xp[j][q] = xq[q];
            }
            tile_dot_r<KB2, CB, RM>(reinterpret_cast<const uint32_t*>(buf[r]), xp, acc, dc);
            if (i + RING < n) load_tile<KB2>(tiles + (i + RING) * tstride, buf[r]);
            PORT_SCHED_BARRIER();
        }
    }
}

// lane_gemv_r1 with the x words held in SGPRs (EXL3_GEMV_R_WIDE8, the 7..8 row single-pass form). The tile's x words are the same for every
// lane of a wave (xs_rows[j] + i * 16 is wave-uniform), so they are read from LDS once per tile and moved to scalar registers with
// readfirstlane: RM x 8 words stay out of the VGPR file, which RM 8 needs (128 accumulators + tile words + RM x 8 x words spilled to
// scratch as VGPRs). Same fdot2 operands, same accumulation order as lane_gemv_r1, so the output is bit-identical.
template <int KB2, int CB, int RM, int RING_ = 0>
__device__ __forceinline__ void lane_gemv_r2(const u32x4* tiles, size_t tstride, const half* const* xs_rows, int n, float acc[][16])
{
    constexpr int VEC = Fmt<KB2>::VEC;
    constexpr int RING = RING_ > 0 ? RING_ : ring_of<KB2>();
    u32x4 buf[RING][VEC];
    const DecConst dc = dec_const<CB>();
    #pragma unroll
    for (int r = 0; r < RING; ++r) if (r < n) load_tile<KB2>(tiles + r * tstride, buf[r]);
    for (int i0 = 0; i0 < n; i0 += RING)
    {
        #pragma unroll
        for (int r = 0; r < RING; ++r)
        {
            const int i = i0 + r;
            if (i >= n) break;
            f16x2 xp[RM][8];
            #pragma unroll
            for (int j = 0; j < RM; ++j)
            {
                const uint32_t* xq = reinterpret_cast<const uint32_t*>(xs_rows[j] + i * 16);
                #pragma unroll
                for (int q = 0; q < 8; ++q) xp[j][q] = PORT_AS_F16X2(PORT_READFIRSTLANE(xq[q]));
            }
            tile_dot_r<KB2, CB, RM, true>(reinterpret_cast<const uint32_t*>(buf[r]), xp, acc, dc);
            if (i + RING < n) load_tile<KB2>(tiles + (i + RING) * tstride, buf[r]);
            PORT_SCHED_BARRIER();
        }
    }
}

// The routed experts' form: the rows of a block are known at run time, each count has its own unrolled loop
template <int KB2, int CB, int RM>
__device__ __forceinline__ void lane_gemv_n(const u32x4* tiles, size_t tstride, const half* const* xs_rows, int nrows, int n, float acc[][16])
{
    if constexpr (RM > 4) if (nrows > 4) return lane_gemv_r2<KB2, CB, RM, 1>(tiles, tstride, xs_rows, n, acc);     // one tile in flight: registers
    if constexpr (RM > 2) if (nrows > 2) return lane_gemv_r1<KB2, CB, 4>(tiles, tstride, xs_rows, n, acc);
    if constexpr (RM > 1) if (nrows > 1) return lane_gemv_r1<KB2, CB, 2>(tiles, tstride, xs_rows, n, acc);
    lane_gemv_r1<KB2, CB, 1>(tiles, tstride, xs_rows, n, acc);
}

// In-place normalised... (unscaled) 128-point Walsh-Hadamard over a wave: lane holds elements
// 4 * lane + i, i = 0..3.
__device__ __forceinline__ void fwht128(float* v, int lane)
{
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2; v[1] = a1 + a3; v[3] = a1 - a3;
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float o = PORT_SHFL_XOR(v[i], m);
            v[i] = (lane & m) ? (o - v[i]) : (v[i] + o);
        }
    }
}

__device__ __forceinline__ float wave_sum(float v)
{
    #pragma unroll
    for (int m = 1; m < 32; m <<= 1) v += PORT_SHFL_XOR(v, m);
    return v;
}

// Prologue: xs[0 .. n) = fp16(H128(x[k0 ..] * suh[k0 ..]) * scale), n a multiple of 128, one
// 128-chunk per wave per step; suh == nullptr: plain copy (input already rotated). xsum[c] = sum
// of the stored fp16 values of chunk c.
// x_gstride > 0: input chunk g (inputs 128g .. 128g + 127) sits at x + g * x_gstride (e.g. the
// first 128 of every 192-wide head), otherwise x is contiguous.
// One 128-element chunk of the rotated input (wave-wide: lane owns 4 elements): suh sign, 128-point Hadamard, fp16 store at dst, chunk sum into *xsum_slot.
__device__ __forceinline__ void prologue_chunk(const half* x, const half* suh, int k, int kx, half* dst, float* xsum_slot, int lane)
{
    const uint2 xr = *reinterpret_cast<const uint2*>(x + kx);
    const half* xh = reinterpret_cast<const half*>(&xr);
    half o[4];
#if defined(EXL3_DEC_DEBUG)
    if (false)
#else
    if (suh)
#endif
    {
        const uint2 sr = *reinterpret_cast<const uint2*>(suh + k);
        const half* sh = reinterpret_cast<const half*>(&sr);
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __half2float(xh[i]) * __half2float(sh[i]);
        fwht128(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = sat_half(v[i] * HAD_SCALE);
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = xh[i];
    }
    *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<uint2*>(o);
    float t = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) t += __half2float(o[i]);
    t = wave_sum(t);
    if (lane == 0) *xsum_slot = t;
}

__device__ __forceinline__ void prologue_x(const half* x, const half* suh, int k0, int n, half* xs, float* xsum, int wave, int lane, int x_gstride = 0)
{
    for (int c = wave; c < n / 128; c += WPB)
    {
        const int k = k0 + c * 128 + lane * 4;
        const int kx = x_gstride ? (k0 / 128 + c) * x_gstride + lane * 4 : k;
        prologue_chunk(x, suh, k, kx, xs + c * 128, xsum + c, lane);
    }
}

// Phase `ph` of a block whose waves each own ktw / 8 chunks of the rotated input (ktw a multiple of 16): stages 2 chunks per wave
// (16 tiles of every wave) into xs, chunk c = 2 * wave + m, so a row needs 16 x 128 halves of LDS whatever ktw is. xsum keeps the
// block-wide chunk index, so the sum over the block's ktw chunks is the one prologue_x produces.
__device__ __forceinline__ void prologue_x_phase(const half* x, const half* suh, int k0, int ktw, int ph, half* xs, float* xsum, int wave, int lane)
{
    for (int c = wave; c < 16; c += WPB)
    {
        const int cg = (c >> 1) * (ktw >> 3) + ph * 2 + (c & 1);
        const int k = k0 + cg * 128 + lane * 4;
        prologue_chunk(x, suh, k, k, xs + c * 128, xsum + cg, lane);
    }
}

// Block reduction over the WPB waves' k slices. Result: z[512] floats in LDS (column within strip).
template <int CB = 2>
__device__ __forceinline__ void block_reduce(const float* acc, float* red, float* z, float xsum, int wave, int lane, int tid)
{
    __syncthreads();   // red aliases the input staging
#if EXL3_DEC_RED2
    float* r = red + (wave & (RED_WAVES - 1)) * (32 * RED_STRIDE) + lane * RED_STRIDE;
    if (wave >= RED_WAVES)
    {
        #pragma unroll
        for (int c = 0; c < 16; ++c) r[c] = acc[c];
    }
    __syncthreads();
    if (wave < RED_WAVES)
    {
        #pragma unroll
        for (int c = 0; c < 16; ++c) r[c] += acc[c];
    }
#else
    float* r = red + wave * (32 * RED_STRIDE) + lane * RED_STRIDE;
    #pragma unroll
    for (int c = 0; c < 16; ++c) r[c] = acc[c];
#endif
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < STRIP / THREADS; ++j)
    {
        const int col = tid + j * THREADS;
        const int idx = (col >> 4) * RED_STRIDE + (col & 15);
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < RED_WAVES; ++w) s += red[w * (32 * RED_STRIDE) + idx];
        if constexpr (dec_exact<CB>()) z[col] = s;
        else z[col] = s * cb_kinv_of<CB>() + xsum * cb_kbias_of<CB>();
    }
    __syncthreads();
}

// Cross-block arrival only (the caller has already stored its partials): fence, count, and return
// true in the last arriving block (which then resets the counter for the next launch).
__device__ __forceinline__ bool arrive_count(int* counter, int target, int tid)
{
    __threadfence();
    __syncthreads();
    __shared__ int s_last;
    if (tid == 0)
    {
        const int old = atomicAdd(counter, 1);
        s_last = (old == target - 1);
        if (s_last) atomicExch(counter, 0);   // no other block touches it again in this launch
    }
    __syncthreads();
    if (!s_last) return false;
    __threadfence();
    return true;
}

// Cross-block k reduction: store this block's z to scratch, count arrivals; returns true in the
// last arriving block (for this counter), which then holds nothing yet (caller sums partials).
__device__ __forceinline__ bool arrive(const float* z, float* part, int ncols, int* counter, int target, int tid)
{
    for (int col = tid; col < ncols; col += THREADS) part[col] = z[col];
    return arrive_count(counter, target, tid);
}

// Ragged k split: the k extent is G groups of 8 tiles (128 inputs); block kb of kbs takes groups
// [kb * G / kbs, (kb + 1) * G / kbs), i.e. ktw = group count tiles per wave (1 .. KTW_MAX).
__device__ __forceinline__ void k_split(int G, int kb, int kbs, int& k0, int& ktw)
{
    const int g0 = kb * G / kbs;
    const int g1 = (kb + 1) * G / kbs;
    k0 = g0 * 128;
    ktw = g1 - g0;
}

__device__ __forceinline__ float ld_coherent(const float* p)
{
    return PORT_LD_COHERENT(p);
}

// sum_b p[b * stride], b = 0..n-1, added in index order (bitwise the plain `for b: s += ld_coherent(..)` loop), with the loads of 8 partials
// in flight at once: the plain loop waits for each load before issuing the next, so the last block of a split-K launch paid n L2 round trips
__device__ __forceinline__ float sum_coherent(const float* p, size_t stride, int n)
{
    float s = 0.0f;
    int b = 0;
    for (; b + 8 <= n; b += 8)
    {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = ld_coherent(p + (size_t) (b + j) * stride);
        #pragma unroll
        for (int j = 0; j < 8; ++j) s += v[j];
    }
    for (; b < n; ++b) s += ld_coherent(p + (size_t) b * stride);
    return s;
}
// the same for 4 adjacent columns (4 independent sums, each in index order)
__device__ __forceinline__ void sum_coherent4(const float* p, size_t stride, int n, float (&t)[4])
{
    #pragma unroll
    for (int i = 0; i < 4; ++i) t[i] = 0.0f;
    int b = 0;
    for (; b + 4 <= n; b += 4)
    {
        float v[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[j][i] = ld_coherent(p + (size_t) (b + j) * stride + i);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) t[i] += v[j][i];
    }
    for (; b < n; ++b)
        #pragma unroll
        for (int i = 0; i < 4; ++i) t[i] += ld_coherent(p + (size_t) b * stride + i);
}

// ------------------------------------------------------------------------------------------------
// Dense GEMV, up to 4 matrices sharing x (and K bits), one launch.

struct Job
{
    const u32x4* trellis;
    const half* suh;
    const half* svh;
    void* out;
    int N;          // output columns
    int out_fp32;
    int strips;
    int block_base; // first block of this job
    int part_base;  // float offset into scratch
    int ctr_base;   // int offset into counters
    int x_off;      // half offset of this job's input inside x (0: all jobs share x[0..K))
};

constexpr int MAXJ = 8;   // matrices per dense GEMV launch

struct Jobs
{
    Job j[MAXJ];
    int count;
    int K;
    int kbs;        // k blocks
    int x_gstride;  // strided input (see prologue_x), 0: contiguous
    // Epilogue of a single fp16-output matrix (nullptr = off, the kernel then stores the plain GEMV): out = [sigmoid(epi_gate[0]) *] y [+ epi_add[col]]
    // with y the fp16 GEMV result, exactly the unfused sequence gate (fp32 sigmoid, product rounded to fp16) then add<Half> (fp32 add rounded to fp16).
    const half* epi_gate;
    const half* epi_add;
#if QWG_ABLATE
    int abl;
#endif
};

// sigmoid as the unfused gate kernel (_sig_gate_row_k, Triton) computes it, bit for bit: 1 / (1 + exp2(-g * log2e)) in fp32. expf differs from it in the last
// fp32 bit for ~9 % of the fp16 logits, which flips a final fp16 rounding now and then.
__device__ __forceinline__ float epi_sigmoid(float g) { return 1.0f / (1.0f + exp2f(-g * 1.44269504f)); }


// Dense decode GEMV: ONE tile in flight per lane for every K. Graph-timed on the real dense shapes (q35, fn, ernie, glm, 27B, lfm)
// a second tile in flight (ring_of<KB2>() = 2 for WORDS > 32) only costs registers and decode code: K8 -6..-23 %, K5/K6 -3..-10 %,
// K3/K4 (already ring 1) unchanged; ring 4 +50..70 %. The ring depth never changes the per-tile arithmetic, so results are bit-identical.
// The MoE kernels keep ring_of<KB2>().
template <int KB2, int CB = 2>
__global__ __launch_bounds__(THREADS)
void gemv_kernel(const half* __restrict__ x, Jobs jobs, float* scratch, int* counters)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    __shared__ __attribute__((aligned(16))) float smem[SMEM_FLOATS];
    half* xs = reinterpret_cast<half*>(smem);   // prologue + main loop
    float* red = smem;                          // block reduction (after a barrier)
    __shared__ float s_xsum[KTB_MAX * 16 / 128];
    __shared__ float z[STRIP];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    int ji = 0;
    #pragma unroll
    for (int i = 1; i < MAXJ; ++i) if (i < jobs.count && (int) blockIdx.x >= jobs.j[i].block_base) ji = i;
    const Job& job = jobs.j[ji];
    const int local = blockIdx.x - job.block_base;
    const int strip = local / jobs.kbs;
    const int kb = local % jobs.kbs;
    const int NT = job.N / 16;
    int k0, ktw;
    k_split(jobs.K / 128, kb, jobs.kbs, k0, ktw);

    // Input rotation for this block's ktw * 128 input values
    prologue_x(x + job.x_off, job.suh, k0, ktw * 128, xs, s_xsum, wave, lane, jobs.x_gstride);
    __syncthreads();
    float xsum = 0.0f;
    for (int c = 0; c < ktw; ++c) xsum += s_xsum[c];

    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
    const int nt = strip * 32 + lane;
    if (nt < NT)
    {
#ifdef USE_ROCM
        constexpr int DENSE_RING = 1;
#else
        constexpr int DENSE_RING = ring_of<KB2>();
#endif
#if QWG_ABLATE
        const int kt0 = (jobs.abl & 2) ? 0 : k0 / 16 + wave * ktw;
        const u32x4* tiles = job.trellis + ((size_t) kt0 * NT + nt) * VEC;
        if (jobs.abl & 1) lane_gemv<KB2, CB, 0, true>(tiles, (size_t) NT * VEC, xs + wave * ktw * 16, ktw, acc);
        else              lane_gemv<KB2, CB, DENSE_RING>(tiles, (size_t) NT * VEC, xs + wave * ktw * 16, ktw, acc);
#else
        const int kt0 = k0 / 16 + wave * ktw;
        const u32x4* tiles = job.trellis + ((size_t) kt0 * NT + nt) * VEC;
        lane_gemv<KB2, CB, DENSE_RING>(tiles, (size_t) NT * VEC, xs + wave * ktw * 16, ktw, acc);
#endif
    }
#if QWG_ABLATE
    if (jobs.abl & 4) { if (acc[0] == 1.2345f) *reinterpret_cast<float*>(job.out) = acc[1]; return; }
#endif
    block_reduce<CB>(acc, red, z, xsum, wave, lane, tid);

    const int col0 = strip * STRIP;
    const int ncols = min(STRIP, job.N - col0);
    if (jobs.kbs > 1)
    {
        float* part = scratch + job.part_base + (size_t) kb * job.N + col0;
        if (!arrive(z, part, ncols, counters + job.ctr_base + strip, jobs.kbs, tid)) return;
        for (int col = tid; col < ncols; col += THREADS)
        {
            z[col] = sum_coherent(scratch + job.part_base + col0 + col, job.N, jobs.kbs);
        }
        __syncthreads();
    }

    // Output rotation and store
    if (wave < 4 && wave * 128 < ncols)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = z[wave * 128 + lane * 4 + i];
        const int col = col0 + wave * 128 + lane * 4;
#if !defined(EXL3_DEC_DEBUG)
        fwht128(v, lane);
        const uint2 sr = *reinterpret_cast<const uint2*>(job.svh + col);
        const half* sh = reinterpret_cast<const half*>(&sr);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= HAD_SCALE * __half2float(sh[i]);
#endif
        if (job.out_fp32)
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(job.out) + col) = make_float4(v[0], v[1], v[2], v[3]);
        else
        {
            half o[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = sat_half(v[i]);
            if (jobs.epi_gate)
            {
                const float sg = epi_sigmoid(__half2float(*jobs.epi_gate));
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = __float2half_rn(__half2float(o[i]) * sg);
            }
            if (jobs.epi_add)
            {
                const uint2 rr = *reinterpret_cast<const uint2*>(jobs.epi_add + col);
                const half* r = reinterpret_cast<const half*>(&rr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = sat_half(__half2float(o[i]) + __half2float(r[i]));
            }
            *reinterpret_cast<uint2*>(reinterpret_cast<half*>(job.out) + col) = *reinterpret_cast<uint2*>(o);
        }
    }
}

// ------------------------------------------------------------------------------------------------
// Routed MoE, 1 token. Kernel A: gate and up GEMVs of every selected expert, epilogue fuses the
// output rotations, silu(g) * u and the down projection's input rotation. Kernel B: down GEMVs,
// epilogue fuses the output rotation, routing weight and the sum over experts.
//
// Clamped SwiGLU (GLM-5.3-Flash `swiglu_limit`, act_limit > 0): silu(gate) is clamped to +limit
// and the up operand to +/-limit, exactly as activation_kernels.cuh's ACT_SILU branch does for
// the reference ext.silu_mul path. act_limit == 0 takes the unclamped expression, bit-identical
// to the pre-act_limit kernels.
__device__ __forceinline__ half swiglu_act(float gf, half uh, float act_limit)
{
    const half s = sat_half(gf / (1.0f + __expf(-gf)));
    if (act_limit == 0.0f) return sat_half(__half2float(s) * __half2float(uh));      // the exact product rounded once, as __hmul; never inf
    const half lim = __float2half_rn(act_limit);
    const half u = __hmin(__hmax(uh, __float2half_rn(-act_limit)), lim);
    return sat_half(__half2float(__hmin(s, lim)) * __half2float(u));
}

// SiTU (ERNIE): beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb)), fp32 math on the fp16-rounded gate / up, one rounding to fp16 (same as the
// reference: fp32 situ, then .to(fp16) before the down projection). act_beta == 0 keeps swiglu_act (bit-identical to the pre-SiTU kernels).
__device__ __forceinline__ half moe_act(float gf, half uh, float act_limit, float act_beta, float act_lb)
{
    if (act_beta == 0.0f) return swiglu_act(gf, uh, act_limit);
    float u = __half2float(uh);
    if (act_lb > 0.0f) u = act_lb * tanhf(u / act_lb);
    const float a = act_beta * tanhf(gf / act_beta) * (1.0f / (1.0f + expf(-gf)));
    return sat_half(a * u);
}

// non-gated expert (2 matrices): relu(c tanh(u / c))^2, c = 0 = plain squared ReLU
__device__ __forceinline__ half moe_relu2(half uh, float c)
{
    const float u = __half2float(uh);
    const float r = fmaxf(c > 0.0f ? c * tanhf(u / c) : u, 0.0f);
    return sat_half(r * r);
}

struct MoeArgs
{
    // variable intermediate width: I_e of every expert (nullptr = I for all); I stays the widest = the row stride of act / scratch
    const int* i_of = nullptr;
    int gated = 1;      // 0: 2-matrix experts; the gate tables alias the up ones, act_limit is the tanh clamp
    const int64_t* sel;
    const half* wts;
    const int64_t* gt; const int64_t* gs; const int64_t* gv;
    const int64_t* ut; const int64_t* us; const int64_t* uv;
    const int64_t* dt; const int64_t* ds; const int64_t* dv;
    half* act;          // [topk, I]
    float* out;         // [H]
    float* scratch;
    int* counters;
    int H, I, topk, experts;
    int accumulate;     // out += routed sum (out holds the residual) instead of out = sum
    float act_limit; float act_beta; float act_lb;    // swiglu_limit (0 = unclamped)
    // Shared expert folded in as an extra slot (decB8, EXL3_DEC_SHARED_FOLD; kernels with KB2S > 0
    // only): gate / up / down trellis, suh, svh. Weight 1, its own K and codebook. grid.y slot 0
    // is the shared expert (heaviest blocks dispatch first); its act/scratch/counter index is topk.
    const void* sht[3];
    const half* shs[3];
    const half* shv[3];
};

constexpr int CTR_A = 0;        // counters [topk * strips_I]
constexpr int CTR_B = 1024;     // counters [strips_H]
constexpr int CTR_GEMV = 2048;  // dense GEMV counters

template <int KB2, int CB = 2, int KB2S = 0, int CBS = 2, int RS = 0>
__global__ __launch_bounds__(THREADS)
void moe_gu_kernel(const half* __restrict__ x, MoeArgs a, int kbs)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    __shared__ __attribute__((aligned(16))) float smem[SMEM_FLOATS];
    half* xs = reinterpret_cast<half*>(smem);   // prologue + main loop
    float* red = smem;                          // block reduction (after a barrier)
    __shared__ float s_xsum[KTB_MAX * 16 / 128];
    __shared__ float z[2 * STRIP];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int strip = blockIdx.x / kbs;
    const int kb = blockIdx.x % kbs;
    const bool sh = KB2S > 0 && blockIdx.y == 0;
    const int slot = KB2S > 0 ? (sh ? a.topk : (int) blockIdx.y - 1) : (int) blockIdx.y;
    const int proj = blockIdx.z;
    const int strips = (a.I + STRIP - 1) / STRIP;
    const int64_t e = sh ? 0 : a.sel[slot];
    const bool valid = sh || (e >= 0 && e < a.experts);
    const int Ie = a.i_of && valid && !sh ? a.i_of[e] : a.I;
    if (strip * STRIP >= Ie) return;            // past this expert's width: no block of the strip runs, its counter stays untouched
    const int NT = Ie / 16;

    const u32x4* trellis = sh ? reinterpret_cast<const u32x4*>(a.sht[proj]) :
        valid ? reinterpret_cast<const u32x4*>((proj ? a.ut : a.gt)[e]) : nullptr;
    const half* suh = sh ? a.shs[proj] :
        valid ? reinterpret_cast<const half*>((proj ? a.us : a.gs)[e]) : nullptr;

    int k0, ktw;
    k_split(a.H / 128, kb, kbs, k0, ktw);
    prologue_x(x, suh, k0, ktw * 128, xs, s_xsum, wave, lane);
    __syncthreads();
    float xsum = 0.0f;
    for (int c = 0; c < ktw; ++c) xsum += s_xsum[c];

    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
    if constexpr (KB2S > 0)
    {
        if (sh)
        {
            constexpr int VS = Fmt<KB2S>::VEC;
            const int nt = strip * 32 + lane;
            const int kt0 = k0 / 16 + wave * ktw;
            if (nt < NT)
            {
                const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VS;
                lane_gemv<KB2S, CBS, RS>(tiles, (size_t) NT * VS, xs + wave * ktw * 16, ktw, acc);
            }
            block_reduce<CBS>(acc, red, z, xsum, wave, lane, tid);
        }
    }
    if (!sh)
    {
        if (valid)
        {
            const int nt = strip * 32 + lane;
            const int kt0 = k0 / 16 + wave * ktw;
            if (nt < NT)
            {
                const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VEC;
                lane_gemv<KB2, CB>(tiles, (size_t) NT * VEC, xs + wave * ktw * 16, ktw, acc);
            }
        }
        block_reduce<CB>(acc, red, z, xsum, wave, lane, tid);
    }

    const int col0 = strip * STRIP;
    const int rem_cols = min(STRIP, Ie - col0);
    float* part_base = a.scratch;
    float* part = part_base + ((size_t) (slot * 2 + proj) * kbs + kb) * a.I + col0;
    if (!arrive(z, part, rem_cols, a.counters + CTR_A + slot * strips + strip, (a.gated ? 2 : 1) * kbs, tid)) return;
    for (int col = tid; col < (a.gated ? 2 : 1) * STRIP; col += THREADS)
    {
        const int p = col / STRIP;
        const int c = col % STRIP;
        z[col] = (c < rem_cols) ? sum_coherent(part_base + (size_t) (slot * 2 + p) * kbs * a.I + col0 + c, a.I, kbs) : 0.0f;
    }
    __syncthreads();

    if (wave < 4)
    {
        const int col = col0 + wave * 128 + lane * 4;
        if (col < Ie)
        {
            float g[4], u[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                g[i] = z[wave * 128 + lane * 4 + i];
                u[i] = z[(a.gated ? STRIP : 0) + wave * 128 + lane * 4 + i];
            }
            fwht128(g, lane);
            fwht128(u, lane);
            float v[4];
            if (valid)
            {
                const half* gsv = (sh ? a.shv[0] : reinterpret_cast<const half*>(a.gv[e])) + col;
                const half* usv = (sh ? a.shv[1] : reinterpret_cast<const half*>(a.uv[e])) + col;
                const half* dsu = (sh ? a.shs[2] : reinterpret_cast<const half*>(a.ds[e])) + col;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const half gh = sat_half(g[i] * HAD_SCALE * __half2float(gsv[i]));
                    const half uh = sat_half(u[i] * HAD_SCALE * __half2float(usv[i]));
                    const float gf = __half2float(gh);
                    const half ah = a.gated ? moe_act(gf, uh, a.act_limit, a.act_beta, a.act_lb) : moe_relu2(uh, a.act_limit);
                    v[i] = __half2float(ah) * __half2float(dsu[i]);
                }
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = 0.0f;
            }
            fwht128(v, lane);
            half o[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = sat_half(v[i] * HAD_SCALE);
            *reinterpret_cast<uint2*>(a.act + (size_t) slot * a.I + col) = *reinterpret_cast<uint2*>(o);
        }
    }
}

template <int KB2, int CB = 2, int KB2S = 0, int CBS = 2, int RS = 0>
__global__ __launch_bounds__(THREADS)
void moe_down_kernel(MoeArgs a, int kbs)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    __shared__ __attribute__((aligned(16))) float smem[SMEM_FLOATS];
    half* xs = reinterpret_cast<half*>(smem);   // prologue + main loop
    float* red = smem;                          // block reduction (after a barrier)
    __shared__ float s_xsum[KTB_MAX * 16 / 128];
    __shared__ float z[STRIP];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int strip = blockIdx.x / kbs;
    const int kb = blockIdx.x % kbs;
    const bool sh = KB2S > 0 && blockIdx.y == 0;
    const int slot = KB2S > 0 ? (sh ? a.topk : (int) blockIdx.y - 1) : (int) blockIdx.y;
    const int64_t e = sh ? 0 : a.sel[slot];
    const bool valid = sh || (e >= 0 && e < a.experts);
    const int NT = a.H / 16;

    int k0, ktw;
    const int Ie = a.i_of && valid && !sh ? a.i_of[e] : a.I;
    k_split(Ie / 128, kb, kbs, k0, ktw);        // a narrow expert: some parts are empty (ktw 0) and only report in
    prologue_x(a.act + (size_t) slot * a.I, nullptr, k0, ktw * 128, xs, s_xsum, wave, lane);
    __syncthreads();
    float xsum = 0.0f;
    for (int c = 0; c < ktw; ++c) xsum += s_xsum[c];

    float acc[16];
    #pragma unroll
    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
    if constexpr (KB2S > 0)
    {
        if (sh)
        {
            constexpr int VS = Fmt<KB2S>::VEC;
            const u32x4* trellis = reinterpret_cast<const u32x4*>(a.sht[2]);
            const int nt = strip * 32 + lane;
            const int kt0 = k0 / 16 + wave * ktw;
            const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VS;
            lane_gemv<KB2S, CBS, RS>(tiles, (size_t) NT * VS, xs + wave * ktw * 16, ktw, acc);
            block_reduce<CBS>(acc, red, z, xsum, wave, lane, tid);
        }
    }
    if (!sh)
    {
        if (valid)
        {
            const u32x4* trellis = reinterpret_cast<const u32x4*>(a.dt[e]);
            const int nt = strip * 32 + lane;
            const int kt0 = k0 / 16 + wave * ktw;
            const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VEC;
            if (ktw > 0) lane_gemv<KB2, CB>(tiles, (size_t) NT * VEC, xs + wave * ktw * 16, ktw, acc);
        }
        block_reduce<CB>(acc, red, z, xsum, wave, lane, tid);
    }

    const int col0 = strip * STRIP;
    float* part_base = a.scratch;
    float* part = part_base + ((size_t) slot * kbs + kb) * a.H + col0;
    if (!arrive(z, part, STRIP, a.counters + CTR_B + strip, (a.topk + (KB2S > 0 ? 1 : 0)) * kbs, tid)) return;

    if (wave < 4)
    {
        const int col = col0 + wave * 128 + lane * 4;
        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        // Folded shared expert: routed sum, then the shared expert, then the residual (the
        // unfolded order: routed out, += shared, residual add after the MLP)
        if (KB2S == 0 && a.accumulate)
        {
            const float4 r = *reinterpret_cast<const float4*>(a.out + col);
            sum[0] = r.x; sum[1] = r.y; sum[2] = r.z; sum[3] = r.w;
        }
        for (int s = 0; s < a.topk; ++s)
        {
            const int64_t es = a.sel[s];
            if (es < 0 || es >= a.experts) continue;
            float v[4];
            sum_coherent4(part_base + (size_t) s * kbs * a.H + col, a.H, kbs, v);
            fwht128(v, lane);
            const half* sv = reinterpret_cast<const half*>(a.dv[es]) + col;
            const float w = __half2float(a.wts[s]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] += v[i] * HAD_SCALE * __half2float(sv[i]) * w;
        }
        if constexpr (KB2S > 0)
        {
            float v[4];
            sum_coherent4(part_base + (size_t) a.topk * kbs * a.H + col, a.H, kbs, v);
            fwht128(v, lane);
            const half* sv = a.shv[2] + col;
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum[i] += v[i] * HAD_SCALE * __half2float(sv[i]);
            if (a.accumulate)
            {
                const float4 r = *reinterpret_cast<const float4*>(a.out + col);
                sum[0] += r.x; sum[1] += r.y; sum[2] += r.z; sum[3] += r.w;
            }
        }
        *reinterpret_cast<float4*>(a.out + col) = make_float4(sum[0], sum[1], sum[2], sum[3]);
    }
}


// ------------------------------------------------------------------------------------------------
// R-row union MoE: up to GROUPS_MAX_SLOTS (row, expert) slots share one launch. Each *unique*
// expert across the R rows' top-k selections is decoded exactly once (grid.y = group
// index u, not row) and its lane_gemv accumulation is run once per row assigned to it, in the
// exact per-lane arithmetic order (tile_dot/pair_dot, same acc[16] sequence) a batch-1
// exl3_dec_moe call would use for that row -- so weight bytes read scale with the union size, not
// R * topk, while each row's result is bit-identical to a fresh batch-1 call. The down-projection
// combine (topk-weighted sum, sequential in the row's own k order) cannot happen inside the
// per-unique-expert block (its topk siblings may be handled by other blocks finishing at
// different times), so it is split into a 3rd, trivial kernel: moe_down_kernel_r writes each
// (row, k) assignment's rotated-and-scaled partial to down_part[row, k, :], and
// moe_combine_kernel_r sums, per row, over k = 0 .. topk-1 in that exact order (same
// left-to-right ((v * HAD_SCALE) * sv) * w grouping as the batch-1 epilogue), reproducing its
// rounding.
//
// The groups are built on the device (expert_groups.cuh, slot = row * topk + k): an expert with more than RM rows has several groups. A slot of weight 0 (an
// expert of another K group of the layer) joins none.

struct MoeArgsR
{
    const int* i_of = nullptr;   // as MoeArgs
    int gated = 1;
    const int* plan;         // the groups of slots (expert_groups.cuh), RM slots a group
    const int64_t* sel;      // [R * topk] original per-row selected experts (for down_svh lookup)
    const half* wts;         // [R * topk]
    const int64_t* gt; const int64_t* gs; const int64_t* gv;
    const int64_t* ut; const int64_t* us; const int64_t* uv;
    const int64_t* dt; const int64_t* ds; const int64_t* dv;
    const half* x;            // [R, H]
    half* act;                // [R * topk, I]
    float* down_part;         // [R * topk, H]
    float* out;                // [R, H]
    float* scratch;
    int* counters;
    int H, I, topk, experts, R;
    int accumulate;
    float act_limit; float act_beta; float act_lb;    // swiglu_limit (0 = unclamped), see swiglu_act
};

constexpr int MOE_R_MAX = 8;        // rows a block holds
constexpr int MOE_R_KTW_MAX = 16;   // max ktw for the R-row MoE kernels (gu:8, down:16 typical)
constexpr int MOE_R_CHUNKS = 64;                       // rows x 128-value chunks of k a block of the routed experts stages
constexpr int MOE_R_ROWS = EXL3_DEC_QUAD ? 8 : 4;      // rows of an expert in one block: 8 need the x words in scalar registers beside [8][16] accumulators
constexpr int CTR_RA = 0;           // [R * topk * strips_I], then the counters of down

template <int KB2, int CB, int RM>
__global__ __launch_bounds__(THREADS)
void moe_gu_kernel_r(MoeArgsR a, int kbs)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    // Size staging to max(row payload, block-reduction scratch). The old fixed RM=8 payload
    // cost 37.9 KB/block even for R=1; the reduction still needs SMEM_FLOATS.
    constexpr int CHUNKS = RM * MOE_R_KTW_MAX < MOE_R_CHUNKS ? RM * MOE_R_KTW_MAX : MOE_R_CHUNKS;
    constexpr int R_SMEM_FLOATS = CHUNKS * 128 / 2 > SMEM_FLOATS ? CHUNKS * 128 / 2 : SMEM_FLOATS;
    __shared__ __attribute__((aligned(16))) float smem[R_SMEM_FLOATS];
    half* xs = reinterpret_cast<half*>(smem);
    float* red = smem;
    __shared__ float s_xsum[RM][MOE_R_KTW_MAX];
    __shared__ float z[2 * STRIP];
    __shared__ int s_assign[RM];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int strip = blockIdx.x / kbs;
    const int kb = blockIdx.x % kbs;
    const int u = blockIdx.y;
    const int proj = blockIdx.z;
    const int strips = (a.I + STRIP - 1) / STRIP;
    if (u >= a.plan[0]) return;                 // grid.y = the most groups there can be
    const int* group = a.plan + GROUPS_HEAD + u * (RM + 2);
    const int e = group[0], n = group[1];
    const int Ie = a.i_of ? a.i_of[e] : a.I;
    if (strip * STRIP >= Ie) return;
    const int NT = Ie / 16;

    if (tid < n) s_assign[tid] = group[2 + tid];
    __syncthreads();

    const u32x4* trellis = reinterpret_cast<const u32x4*>((proj ? a.ut : a.gt)[e]);
    const half* suh = reinterpret_cast<const half*>((proj ? a.us : a.gs)[e]);

    int k0, ktw;
    k_split(a.H / 128, kb, kbs, k0, ktw);
    for (int j = 0; j < n; ++j)
    {
        const int row = s_assign[j] / a.topk;
        prologue_x(a.x + (size_t) row * a.H, suh, k0, ktw * 128, xs + j * (ktw * 128), s_xsum[j], wave, lane);
    }
    __syncthreads();

    const int col0 = strip * STRIP;
    const int rem_cols = min(STRIP, Ie - col0);
    float acc[RM][16];
    #pragma unroll
    for (int j = 0; j < RM; ++j)
        #pragma unroll
        for (int c = 0; c < 16; ++c) acc[j][c] = 0.0f;

    {
        const int nt = strip * 32 + lane;
        const int kt0 = k0 / 16 + wave * ktw;
        if (nt < NT)
        {
            const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VEC;
            const half* xs_rows[RM];
            #pragma unroll
            for (int j = 0; j < RM; ++j) xs_rows[j] = xs + j * (ktw * 128) + wave * ktw * 16;
            lane_gemv_n<KB2, CB, RM>(tiles, (size_t) NT * VEC, xs_rows, n, ktw, acc);
        }
    }

    #pragma unroll
    for (int j = 0; j < RM; ++j)
    {
        if (j >= n) break;
        float xsum = 0.0f;
        for (int c = 0; c < ktw; ++c) xsum += s_xsum[j][c];
        block_reduce<CB>(acc[j], red, z, xsum, wave, lane, tid);
        const int slot = s_assign[j];
        float* part_base = a.scratch;
        float* part = part_base + ((size_t) (slot * 2 + proj) * kbs + kb) * a.I + col0;
        const bool last = arrive(z, part, rem_cols, a.counters + CTR_RA + slot * strips + strip, (a.gated ? 2 : 1) * kbs, tid);
        __syncthreads();
        if (!last) continue;
        for (int col = tid; col < (a.gated ? 2 : 1) * STRIP; col += THREADS)
        {
            const int p = col / STRIP;
            const int c = col % STRIP;
            z[col] = (c < rem_cols) ? sum_coherent(part_base + (size_t) (slot * 2 + p) * kbs * a.I + col0 + c, a.I, kbs) : 0.0f;
        }
        __syncthreads();
        if (wave < 4)
        {
            const int col = col0 + wave * 128 + lane * 4;
            if (col < Ie)
            {
                float g[4], uu[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) { g[i] = z[wave * 128 + lane * 4 + i]; uu[i] = z[(a.gated ? STRIP : 0) + wave * 128 + lane * 4 + i]; }
                fwht128(g, lane);
                fwht128(uu, lane);
                float v[4];
                const half* gsv = reinterpret_cast<const half*>(a.gv[e]) + col;
                const half* usv = reinterpret_cast<const half*>(a.uv[e]) + col;
                const half* dsu = reinterpret_cast<const half*>(a.ds[e]) + col;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const half gh = sat_half(g[i] * HAD_SCALE * __half2float(gsv[i]));
                    const half uh = sat_half(uu[i] * HAD_SCALE * __half2float(usv[i]));
                    const float gf = __half2float(gh);
                    const half ah = a.gated ? moe_act(gf, uh, a.act_limit, a.act_beta, a.act_lb) : moe_relu2(uh, a.act_limit);
                    v[i] = __half2float(ah) * __half2float(dsu[i]);
                }
                fwht128(v, lane);
                half o[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) o[i] = sat_half(v[i] * HAD_SCALE);
                *reinterpret_cast<uint2*>(a.act + (size_t) slot * a.I + col) = *reinterpret_cast<uint2*>(o);
            }
        }
        __syncthreads();
    }
}

template <int KB2, int CB, int RM>
__global__ __launch_bounds__(THREADS)
void moe_down_kernel_r(MoeArgsR a, int kbs, int ctr_b_off)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    // Match the compile-time row bound while retaining reduction scratch.
    constexpr int CHUNKS = RM * MOE_R_KTW_MAX < MOE_R_CHUNKS ? RM * MOE_R_KTW_MAX : MOE_R_CHUNKS;
    constexpr int R_SMEM_FLOATS = CHUNKS * 128 / 2 > SMEM_FLOATS ? CHUNKS * 128 / 2 : SMEM_FLOATS;
    __shared__ __attribute__((aligned(16))) float smem[R_SMEM_FLOATS];
    half* xs = reinterpret_cast<half*>(smem);
    float* red = smem;
    __shared__ float s_xsum[RM][MOE_R_KTW_MAX];
    __shared__ float z[STRIP];
    __shared__ int s_assign[RM];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int strip = blockIdx.x / kbs;
    const int kb = blockIdx.x % kbs;
    const int u = blockIdx.y;
    if (u >= a.plan[0]) return;                 // grid.y = the most groups there can be
    const int* group = a.plan + GROUPS_HEAD + u * (RM + 2);
    const int e = group[0], n = group[1];
    const int NT = a.H / 16;

    if (tid < n) s_assign[tid] = group[2 + tid];
    __syncthreads();

    int k0, ktw;
    const int Ie = a.i_of ? a.i_of[e] : a.I;
    k_split(Ie / 128, kb, kbs, k0, ktw);
    for (int j = 0; j < n; ++j)
        prologue_x(a.act + (size_t) s_assign[j] * a.I, nullptr, k0, ktw * 128, xs + j * (ktw * 128), s_xsum[j], wave, lane);
    __syncthreads();

    const int col0 = strip * STRIP;
    float acc[RM][16];
    #pragma unroll
    for (int j = 0; j < RM; ++j)
        #pragma unroll
        for (int c = 0; c < 16; ++c) acc[j][c] = 0.0f;

    {
        const u32x4* trellis = reinterpret_cast<const u32x4*>(a.dt[e]);
        const int nt = strip * 32 + lane;
        const int kt0 = k0 / 16 + wave * ktw;
        const u32x4* tiles = trellis + ((size_t) kt0 * NT + nt) * VEC;
        const half* xs_rows[RM];
        #pragma unroll
        for (int j = 0; j < RM; ++j) xs_rows[j] = xs + j * (ktw * 128) + wave * ktw * 16;
        if (ktw > 0) lane_gemv_n<KB2, CB, RM>(tiles, (size_t) NT * VEC, xs_rows, n, ktw, acc);
    }

    #pragma unroll
    for (int j = 0; j < RM; ++j)
    {
        if (j >= n) break;
        float xsum = 0.0f;
        for (int c = 0; c < ktw; ++c) xsum += s_xsum[j][c];
        block_reduce<CB>(acc[j], red, z, xsum, wave, lane, tid);
        const int slot = s_assign[j];
        float* part_base = a.scratch;
        float* part = part_base + (size_t) slot * kbs * a.H + (size_t) kb * a.H + col0;
        const bool last = arrive(z, part, STRIP, a.counters + ctr_b_off + slot * (a.H / STRIP) + strip, kbs, tid);
        __syncthreads();
        if (!last) continue;
        if (wave < 4)
        {
            const int col = col0 + wave * 128 + lane * 4;
            float v[4];
            sum_coherent4(part_base + (size_t) slot * kbs * a.H + col, a.H, kbs, v);
            fwht128(v, lane);
            const half* sv = reinterpret_cast<const half*>(a.dv[e]) + col;
            float o[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = v[i] * HAD_SCALE * __half2float(sv[i]);
            *reinterpret_cast<float4*>(a.down_part + (size_t) slot * a.H + col) = make_float4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------------
// R-row dense GEMV: each weight tile is decoded once (identical RING pipeline to
// batch-1's gemv_kernel) and applied to up to `rpb` rows via lane_gemv_r, in the exact per-row
// arithmetic order (tile_dot/pair_dot/block_reduce/arrive) a batch-1 exl3_dec_gemv call would
// use for that row -- so row j's output is bit-identical to a fresh batch-1 call, PROVIDED ktw
// and kbs are the ones batch-1 would pick for the same (K, N, matrix-group): pick_ktw/kbs_of are
// called with the identical arguments dec_gemv_impl uses, not a separate R-row formula (same
// lesson as exl3_dec_moe_union's pick_ktw alignment).
//
// LDS holds `rpb` rows' rotated input at once, `rpb * ktw <= MOE_R_MAX * MOE_R_KTW_MAX` (the same
// 32KB budget the MoE R-row kernels use) -- for shapes where batch-1's own ktw choice already
// fits MOE_R_KTW_MAX (most dense projections here), rpb = R, one block covers every row. For a
// shape wide enough that pick_ktw picks a larger ktw (e.g. lm_head), rpb shrinks below R and the
// host launches grid.y > 1 row-chunks instead -- ktw/kbs stay exactly what batch-1 would pick
// either way, only the row-parallelism per block changes, so bit-exactness doesn't depend on rpb.
struct JobR
{
    const u32x4* trellis;
    const half* suh;
    const half* svh;
    void* out;          // [R, N], row-major, row stride N
    int N;
    int out_fp32;
    int strips;
    int block_base;
    int part_base;      // scratch float offset for row 0 (row stride: kbs * N)
    int ctr_base;        // counters int offset for row 0 (row stride: strips)
};

struct JobsR
{
    JobR j[4];
    int count;
    int K;
    int kbs;
    int R;
    int rpb;             // rows per block (chunk size); grid.y = ceil(R / rpb)
    int swap;            // 1: grid = (row chunks, blocks), so the chunks of one weight block run side by side and share its reads
    int x_row_pitch;      // half-elements between consecutive rows of x (K for contiguous x)
    int arr1;            // 1: one cross-block arrival per block for all its rows (see gemv_kernel_r), else one per row
};

// Output rotation (Hadamard + svh scale) and store of one row's reduced strip from the LDS z (waves 0-3).
__device__ __forceinline__ void rotate_store_row(const float* z, const JobR& job, int col0, int ncols, int row, int wave, int lane)
{
    if (wave >= 4 || wave * 128 >= ncols) return;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = z[wave * 128 + lane * 4 + i];
    const int col = col0 + wave * 128 + lane * 4;
#if !defined(EXL3_DEC_DEBUG)
    fwht128(v, lane);
    const uint2 sr = *reinterpret_cast<const uint2*>(job.svh + col);
    const half* sh = reinterpret_cast<const half*>(&sr);
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= HAD_SCALE * __half2float(sh[i]);
#endif
    if (job.out_fp32)
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(job.out) + (size_t) row * job.N + col) =
            make_float4(v[0], v[1], v[2], v[3]);
    else
    {
        half o[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = sat_half(v[i]);
        *reinterpret_cast<uint2*>(reinterpret_cast<half*>(job.out) + (size_t) row * job.N + col) =
            *reinterpret_cast<uint2*>(o);
    }
}

constexpr int GEMV_R_ROW_BUDGET = MOE_R_MAX * MOE_R_KTW_MAX;   // 128: max rpb * ktw
// Rows per exl3_dec_gemv_r call. One block still holds at most MOE_R_MAX rows (LDS staging, accumulators); rows beyond that run as
// further grid.y row chunks of the same launch. Every row keeps batch-1's ktw / kbs / reduction order, so the bits of a row do not
// depend on how many rows the call carries (checked by tools/decode/gemv_r_probe.py and gemv_r_rows_bench.py).
constexpr int GEMV_R_MAX_ROWS = 32;
// Tile ring depth for gemv_kernel_r. 0 (default) = batch-1's ring at RM 1, else 1: the 2-deep ring of
// the > 4 bpw formats (80 VGPRs of tile words) plus RM x 16 accumulators spilled 125 VGPRs at
// KB2 10 RM 2 (GLM lm_head, R 2 ran 5.0 ms vs 3.6 ms for two batch-1 launches). Result-neutral.
#if !defined(EXL3_GEMV_R_RING)
#define EXL3_GEMV_R_RING 0
#endif
template <int KB2, int RM> constexpr int gemv_r_ring() { return EXL3_GEMV_R_RING > 0 ? EXL3_GEMV_R_RING : RM == 1 ? ring_of<KB2>() : 1; }

template <int KB2, int CB, int RM, int MODE = 0>
__global__ __launch_bounds__(THREADS)
void gemv_kernel_r(const half* __restrict__ x, JobsR jobs, float* scratch, int* counters)
{
    constexpr int VEC = Fmt<KB2>::VEC;
    __shared__ __attribute__((aligned(16))) float smem[MOE_R_MAX * MOE_R_KTW_MAX * 128 / 2];
    half* xs = reinterpret_cast<half*>(smem);
    float* red = smem;
    __shared__ float s_xsum[MOE_R_MAX][KTW_MAX];
    __shared__ float z[STRIP];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int bid = jobs.swap ? (int) blockIdx.y : (int) blockIdx.x;
    const int chunk = jobs.swap ? (int) blockIdx.x : (int) blockIdx.y;
    int ji = 0;
    #pragma unroll
    for (int i = 1; i < 4; ++i) if (i < jobs.count && bid >= jobs.j[i].block_base) ji = i;
    const JobR& job = jobs.j[ji];
    const int local = bid - job.block_base;
    const int strip = local / jobs.kbs;
    const int kb = local % jobs.kbs;
    const int NT = job.N / 16;

    const int row0 = chunk * jobs.rpb;
    const int nrows = min(jobs.rpb, jobs.R - row0);

    int k0, ktw;
    k_split(jobs.K / 128, kb, jobs.kbs, k0, ktw);

    // MODE 2: ktw > 16 stages the input in phases of 16 tiles per wave (the 8-row LDS budget), the wave's tile order is unchanged
    const int ktp = (MODE == 2 && ktw > 16) ? 16 : ktw;
    const int nph = ktw / ktp;
    if (nph == 1)
    {
        for (int j = 0; j < nrows; ++j)
        {
            const int row = row0 + j;
            prologue_x(x + (size_t) row * jobs.x_row_pitch, job.suh, k0, ktw * 128,
                       xs + j * (ktw * 128), s_xsum[j], wave, lane);
        }
        __syncthreads();
    }

    float acc[RM][16];
    #pragma unroll
    for (int j = 0; j < RM; ++j)
        #pragma unroll
        for (int c = 0; c < 16; ++c) acc[j][c] = 0.0f;

    const int nt = strip * 32 + lane;
    if constexpr (MODE == 2)
    {
        if (nph > 1)
        {
            const int kt0 = k0 / 16 + wave * ktw;
            const u32x4* tiles = job.trellis + ((size_t) kt0 * NT + nt) * VEC;
            const half* xs_rows[RM];
            #pragma unroll
            for (int j = 0; j < RM; ++j) xs_rows[j] = xs + min(j, nrows - 1) * (16 * 128) + wave * 16 * 16;
            for (int ph = 0; ph < nph; ++ph)
            {
                if (ph > 0) __syncthreads();      // every wave is done with the previous phase's x
                for (int j = 0; j < nrows; ++j)
                    prologue_x_phase(x + (size_t) (row0 + j) * jobs.x_row_pitch, job.suh, k0, ktw, ph, xs + j * (16 * 128), s_xsum[j], wave, lane);
                __syncthreads();
                if (nt < NT)
                    lane_gemv_r2<KB2, CB, RM, gemv_r_ring<KB2, RM>()>(tiles + (size_t) ph * 16 * NT * VEC, (size_t) NT * VEC, xs_rows, 16, acc);
            }
        }
    }
    if (nph == 1 && nt < NT)
    {
        const int kt0 = k0 / 16 + wave * ktw;
        const u32x4* tiles = job.trellis + ((size_t) kt0 * NT + nt) * VEC;
        const half* xs_rows[RM];
        #pragma unroll
        for (int j = 0; j < RM; ++j) xs_rows[j] = xs + (MODE ? min(j, nrows - 1) : j) * (ktw * 128) + wave * ktw * 16;
        if constexpr (MODE == 2 && RM > 1)
            lane_gemv_r2<KB2, CB, RM, gemv_r_ring<KB2, RM>()>(tiles, (size_t) NT * VEC, xs_rows, ktw, acc);
        else if constexpr (MODE == 1 && RM > 1)
            lane_gemv_r1<KB2, CB, RM, gemv_r_ring<KB2, RM>()>(tiles, (size_t) NT * VEC, xs_rows, ktw, acc);
        else
            lane_gemv_r<KB2, CB, RM, gemv_r_ring<KB2, RM>()>(tiles, (size_t) NT * VEC, xs_rows, nrows, ktw, acc);
    }

    const int col0 = strip * STRIP;
    const int ncols = min(STRIP, job.N - col0);
    if (jobs.arr1 && jobs.kbs > 1)
    {
        // One arrival for every row this block carries: rows differ only in their partial buffers,
        // so a single fence + atomic (target kbs) replaces one serialized arrival per row. Per-row
        // reduction order (kb index order) and rotation are unchanged.
        // The slot is the counter of this block's OWN row chunk (row0), never a fixed row 0: with
        // grid.y = nch row chunks the chunks run concurrently and each must open its own barrier
        // after its kbs blocks arrived. Sharing one slot across chunks made the target reach early
        // and reduced a partially written partial buffer (Qwen27 HIP 7-8 row verify: 3/3 distinct
        // logits md5 per arm, 2026-10-28).
        #pragma unroll
        for (int j = 0; j < RM; ++j)
        {
            if (j >= nrows) break;
            float xsum = 0.0f;
            for (int c = 0; c < ktw; ++c) xsum += s_xsum[j][c];
            block_reduce<CB>(acc[j], red, z, xsum, wave, lane, tid);
            float* part = scratch + job.part_base + (size_t) (row0 + j) * jobs.kbs * job.N + (size_t) kb * job.N + col0;
            for (int col = tid; col < ncols; col += THREADS) part[col] = z[col];
        }
        if (!arrive_count(counters + job.ctr_base + row0 * job.strips + strip, jobs.kbs, tid)) return;
        #pragma unroll
        for (int j = 0; j < RM; ++j)
        {
            if (j >= nrows) break;
            const int row = row0 + j;
            const float* p = scratch + job.part_base + (size_t) row * jobs.kbs * job.N + col0;
            for (int col = tid; col < ncols; col += THREADS) z[col] = sum_coherent(p + col, job.N, jobs.kbs);
            __syncthreads();
            rotate_store_row(z, job, col0, ncols, row, wave, lane);
            __syncthreads();
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < RM; ++j)
    {
        if (j >= nrows) break;
        const int row = row0 + j;
        float xsum = 0.0f;
        for (int c = 0; c < ktw; ++c) xsum += s_xsum[j][c];
        block_reduce<CB>(acc[j], red, z, xsum, wave, lane, tid);

        bool last = true;
        if (jobs.kbs > 1)
        {
            float* part = scratch + job.part_base + (size_t) row * jobs.kbs * job.N + (size_t) kb * job.N + col0;
            last = arrive(z, part, ncols, counters + job.ctr_base + row * job.strips + strip, jobs.kbs, tid);
            __syncthreads();
            if (!last) continue;
            for (int col = tid; col < ncols; col += THREADS)
            {
                z[col] = sum_coherent(scratch + job.part_base + (size_t) row * jobs.kbs * job.N + col0 + col, job.N, jobs.kbs);
            }
            __syncthreads();
        }

        rotate_store_row(z, job, col0, ncols, row, wave, lane);
        if (jobs.kbs > 1) __syncthreads();
    }
}

#define EXL3_DEC_DISPATCH_KB2(kb2, ...)                                             \
    switch (kb2)                                                                     \
    {                                                                                \
        case 4:  { constexpr int KB2 = 4;  __VA_ARGS__; } break;                     \
        case 3:  { constexpr int KB2 = 3;  __VA_ARGS__; } break;                     \
        case 5:  { constexpr int KB2 = 5;  __VA_ARGS__; } break;                     \
        case 6:  { constexpr int KB2 = 6;  __VA_ARGS__; } break;                     \
        case 7:  { constexpr int KB2 = 7;  __VA_ARGS__; } break;                     \
        case 8:  { constexpr int KB2 = 8;  __VA_ARGS__; } break;                     \
        case 10: { constexpr int KB2 = 10; __VA_ARGS__; } break;                     \
        case 12: { constexpr int KB2 = 12; __VA_ARGS__; } break;                     \
        case 14: { constexpr int KB2 = 14; __VA_ARGS__; } break;                     \
        default: TORCH_CHECK(false, "exl3_dec: unsupported K*2 ", kb2);              \
    }

// Codebook dispatch (0 = 3inst, 1 = mcg, 2 = mul1, 3 = mul1 folded), same shape as EXL3_DEC_DISPATCH_KB2.
#define EXL3_DEC_DISPATCH_CB(cb, ...)                                               \
    switch (cb)                                                                      \
    {                                                                                \
        case 0:  { constexpr int CB = 0; __VA_ARGS__; } break;                       \
        case 1:  { constexpr int CB = 1; __VA_ARGS__; } break;                       \
        case 2:  { constexpr int CB = 2; __VA_ARGS__; } break;                       \
        case 3:  { constexpr int CB = 3; __VA_ARGS__; } break;                       \
        default: TORCH_CHECK(false, "exl3_dec: unsupported codebook ", cb);          \
    }

template <int CB, int RM>
inline void launch_moe_gu_r(int kb2, const MoeArgsR& a, int kbs_h, cudaStream_t stream)
{
    dim3 grid(((a.I + STRIP - 1) / STRIP) * kbs_h, a.R * a.topk, a.gated ? 2 : 1);
    switch (kb2)
    {
        case 4:  moe_gu_kernel_r<4, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 3:  moe_gu_kernel_r<3, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 5:  moe_gu_kernel_r<5, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 6:  moe_gu_kernel_r<6, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 7:  moe_gu_kernel_r<7, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 8:  moe_gu_kernel_r<8, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 10: moe_gu_kernel_r<10, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        case 12: moe_gu_kernel_r<12, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_h); break;
        default: TORCH_CHECK(false, "exl3_dec_moe_union: unsupported K*2 ", kb2);
    }
}

template <int CB, int RM>
inline void launch_moe_down_r(int kb2, const MoeArgsR& a, int kbs_i, int ctr_b_off, cudaStream_t stream)
{
    dim3 grid((a.H / STRIP) * kbs_i, a.R * a.topk, 1);
    switch (kb2)
    {
        case 4:  moe_down_kernel_r<4, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 3:  moe_down_kernel_r<3, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 5:  moe_down_kernel_r<5, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 6:  moe_down_kernel_r<6, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 7:  moe_down_kernel_r<7, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 8:  moe_down_kernel_r<8, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 10: moe_down_kernel_r<10, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        case 12: moe_down_kernel_r<12, CB, RM><<<grid, THREADS, 0, stream>>>(a, kbs_i, ctr_b_off); break;
        default: TORCH_CHECK(false, "exl3_dec_moe_union: unsupported K*2 ", kb2);
    }
}

#define EXL3_DEC_DISPATCH_RM(rows, ...)                                              \
    if ((rows) <= 1)      { constexpr int RM = 1; __VA_ARGS__; }                     \
    else if ((rows) <= 2) { constexpr int RM = 2; __VA_ARGS__; }                     \
    else if ((rows) <= 4) { constexpr int RM = 4; __VA_ARGS__; }                     \
    else                  { constexpr int RM = 8; __VA_ARGS__; }

} // namespace exl3dec

#endif
