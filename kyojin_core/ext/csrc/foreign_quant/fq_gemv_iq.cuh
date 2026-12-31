// SPDX-License-Identifier: MIT
// Unified CUDA/HIP q8_1-activation integer-dp4a dot products for GGUF IQ-quants
// (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ2_XXS, IQ4_NL) and Q2_K.
// Portable single-source: no inline PTX, no wave-size assumptions, 2-byte-alignment
// safe loads (blocks of 18/56/66/74/82/84/98/110 bytes), reusing fq_dp4a, fq_vcmpne4,
// fq_unpack_ksigns, fq_iq4xs_lut4, and fq_ld32_a2 from fq_gemv.cuh.
#pragma once

#include <cuda_fp16.h>
#include "fq_gemv.cuh"
#include "fq_tables_iq.cuh"

namespace {

// Block geometries (matching kyojin_core/weights/ggml.py and llama.cpp ggml-common.h).
#define FQ_Q2_K_GROUP     256
#define FQ_Q2_K_BYTES     84
#define FQ_IQ2_XS_GROUP   256
#define FQ_IQ2_XS_BYTES   74
#define FQ_IQ2_S_GROUP    256
#define FQ_IQ2_S_BYTES    82
#define FQ_IQ3_XXS_GROUP  256
#define FQ_IQ3_XXS_BYTES  98
#define FQ_IQ3_S_GROUP    256
#define FQ_IQ3_S_BYTES    110
#define FQ_IQ1_M_GROUP    256
#define FQ_IQ1_M_BYTES    56
#define FQ_IQ4_NL_GROUP   32
#define FQ_IQ4_NL_BYTES   18

// Branchless two's-complement per-byte sign apply for non-zero positive magnitudes
// (all IQ2/IQ3 grid magnitudes are strictly > 0 and <= 62, so no cross-byte borrow).
__device__ __forceinline__ uint32_t fq_apply_signs4(uint32_t g, uint32_t sv)
{
    return (g ^ sv) + (sv & 0x01010101u);
}

// Expand 8 raw sign bits (bit j -> byte j) into two 4-byte 0x00/0xFF sign masks.
__device__ __forceinline__ void fq_raw_signs_to_sv(uint8_t sg, uint32_t& sv0, uint32_t& sv1)
{
    uint32_t s4 = (uint32_t)sg * 0x01010101u;
    sv0 = fq_vcmpne4(s4 & 0x08040201u);
    sv1 = fq_vcmpne4(s4 & 0x80402010u);
}

// Expand 7-bit ksigns index (IQ2_XXS / IQ2_XS / IQ3_XXS) into two 4-byte 0x00/0xFF sign masks.
__device__ __forceinline__ void fq_ksigns_to_sv(uint8_t sidx, uint32_t& sv0, uint32_t& sv1)
{
    uint32_t s4 = fq_unpack_ksigns(sidx);
    sv0 = fq_vcmpne4(s4 & 0x08040201u);
    sv1 = fq_vcmpne4(s4 & 0x80402010u);
}

// ---- Q2_K: 84 B / 256 weights (scales[16] @0, qs[64] @16, d @80, dmin @82) ----
// Work item = 64 elements: (block b, 128-half nh, 16-elem offset l0). Loads 16 qs bytes ONCE
// across the 4 two-bit planes jj = 0..3 (same layout optimization as fq_dot_q3_k_q8_mt).
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_q2_k_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                  const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                  int K, int tid, int nthreads, float* acc)
{
    const int nunit = K / 64;
    for (int c = tid; c < nunit; c += nthreads)
    {
        const int b = c >> 2;
        const int nh = (c >> 1) & 1;
        const int l0 = (c & 1) * 16;
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_Q2_K_BYTES;
            __half dmh[2];
            memcpy(dmh, blk + 80, 4);
            const float dj = __half2float(dmh[0]);
            const float dmj = __half2float(dmh[1]);
            uint32_t qs_w[4];
            #pragma unroll
            for (int k = 0; k < 4; k++)
                qs_w[k] = fq_ld32_a2(blk + 16 + 32 * nh + l0 + 4 * k);
            #pragma unroll
            for (int jj = 0; jj < 4; jj++)
            {
                const int s = nh * 8 + jj * 2 + (l0 >> 4);
                const uint8_t scb = blk[s];
                const int sc_val = (int)(scb & 0xFu);
                const int m_val = (int)(scb >> 4);
                uint32_t w4[4];
                #pragma unroll
                for (int k = 0; k < 4; k++)
                    w4[k] = (qs_w[k] >> (2 * jj)) & 0x03030303u;
                const int ab = b * 8 + nh * 4 + jj;
                #pragma unroll
                for (int r = 0; r < MT; r++)
                {
                    const uint8_t* aqb_blk = aqb + (int64_t)r * qb_stride + (size_t)ab * FQ_Q8_1_BYTES;
                    __half dah;
                    memcpy(&dah, aqb_blk, 2);
                    const float d8 = __half2float(dah);
                    int dot1 = 0, dot2 = 0;
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                    {
                        int32_t u;
                        memcpy(&u, aqb_blk + 4 + l0 + 4 * k, 4);
                        dot1 = fq_dp4a((int32_t)w4[k], u, dot1);
                        dot2 = fq_dp4a(0x01010101, u, dot2);
                    }
                    float td = __fmul_rn(__fmul_rn(dj, d8), (float)(dot1 * sc_val));
                    float tm = __fmul_rn(__fmul_rn(dmj, d8), (float)(dot2 * m_val));
                    acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fsub_rn(td, tm));
                }
            }
        }
    }
}

__device__ float fq_dot_q2_k_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_q2_k_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ2_XS: 74 B / 256 weights (d @0, qs[32] u16 @2, scales[8] @66) ----
// Work item = 32 elements (1 sub-block ib in 0..7).
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq2_xs_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                    const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                    int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    const uint2* grid2 = reinterpret_cast<const uint2*>(FQ_IQ2XS_GRID);
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dw[NR];
        int ls0[NR], ls1[NR];
        uint32_t w[NR][8];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ2_XS_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            const uint8_t scb = blk[66 + ib];
            ls0[j] = 2 * (int)(scb & 0xFu) + 1;
            ls1[j] = 2 * (int)(scb >> 4) + 1;
            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * ib);
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint16_t v = q16[l];
                const uint2 gp = grid2[v & 511u];
                uint32_t sv0, sv1;
                fq_ksigns_to_sv((uint8_t)(v >> 9), sv0, sv1);
                w[j][2 * l]     = fq_apply_signs4(gp.x, sv0);
                w[j][2 * l + 1] = fq_apply_signs4(gp.y, sv1);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            #pragma unroll
            for (int k = 0; k < 8; k++)
                u[k] = aq32[k];
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int k = 0; k < 4; k++)
                {
                    sumi0 = fq_dp4a((int32_t)w[j][k], u[k], sumi0);
                    sumi1 = fq_dp4a((int32_t)w[j][k + 4], u[k + 4], sumi1);
                }
                float sf = __fmul_rn(0.125f, (float)(sumi0 * ls0[j] + sumi1 * ls1[j]));
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), sf));
            }
        }
    }
}

__device__ float fq_dot_iq2_xs_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                  int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq2_xs_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ2_S: 82 B / 256 weights (d @0, qs[32] @2, signs[32] @34, qh[8] @66, scales[8] @74) ----
// Work item = 32 elements (1 sub-block ib in 0..7).
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq2_s_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                   const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                   int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    const uint2* grid2 = reinterpret_cast<const uint2*>(FQ_IQ2S_GRID);
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dw[NR];
        int ls0[NR], ls1[NR];
        uint32_t w[NR][8];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ2_S_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            const uint8_t scb = blk[74 + ib];
            ls0[j] = 2 * (int)(scb & 0xFu) + 1;
            ls1[j] = 2 * (int)(scb >> 4) + 1;
            const uint32_t qh = (uint32_t)blk[66 + ib];
            const uint32_t qs4 = fq_ld32_a2(blk + 2 + 4 * ib);
            const uint32_t sg4 = fq_ld32_a2(blk + 34 + 4 * ib);
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u);
                const uint2 gp = grid2[gi];
                uint32_t sv0, sv1;
                fq_raw_signs_to_sv((uint8_t)((sg4 >> (8 * l)) & 0xFFu), sv0, sv1);
                w[j][2 * l]     = fq_apply_signs4(gp.x, sv0);
                w[j][2 * l + 1] = fq_apply_signs4(gp.y, sv1);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            #pragma unroll
            for (int k = 0; k < 8; k++)
                u[k] = aq32[k];
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi0 = 0, sumi1 = 0;
                #pragma unroll
                for (int k = 0; k < 4; k++)
                {
                    sumi0 = fq_dp4a((int32_t)w[j][k], u[k], sumi0);
                    sumi1 = fq_dp4a((int32_t)w[j][k + 4], u[k + 4], sumi1);
                }
                float sf = __fmul_rn(0.125f, (float)(sumi0 * ls0[j] + sumi1 * ls1[j]));
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), sf));
            }
        }
    }
}

__device__ float fq_dot_iq2_s_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                 int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq2_s_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ3_XXS: 98 B / 256 weights (d @0, qs[64] @2, scales_and_signs[8] u32 @66) ----
// Work item = 32 elements (1 sub-block ib in 0..7).
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq3_xxs_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                     const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                     int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dw[NR];
        int ls[NR];
        uint32_t w[NR][8];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ3_XXS_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            const uint32_t sas = fq_ld32_a2(blk + 66 + 4 * ib);
            ls[j] = (int)((sas >> 27) | 1u);   // 2*(sas>>28) + 1; (0.5 + (sas>>28))*0.5 == ls * 0.25
            const uint32_t q0 = fq_ld32_a2(blk + 2 + 8 * ib);
            const uint32_t q1 = fq_ld32_a2(blk + 2 + 8 * ib + 4);
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint32_t qw = (l < 2) ? q0 : q1;
                const int sh = 16 * (l & 1);
                const uint32_t g0 = FQ_IQ3XXS_GRID[(qw >> sh) & 0xFFu];
                const uint32_t g1 = FQ_IQ3XXS_GRID[(qw >> (sh + 8)) & 0xFFu];
                uint32_t sv0, sv1;
                fq_ksigns_to_sv((uint8_t)((sas >> (7 * l)) & 127u), sv0, sv1);
                w[j][2 * l]     = fq_apply_signs4(g0, sv0);
                w[j][2 * l + 1] = fq_apply_signs4(g1, sv1);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            #pragma unroll
            for (int k = 0; k < 8; k++)
                u[k] = aq32[k];
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++)
                    sumi = fq_dp4a((int32_t)w[j][k], u[k], sumi);
                float sf = __fmul_rn(0.25f, (float)(sumi * ls[j]));
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), sf));
            }
        }
    }
}

__device__ float fq_dot_iq3_xxs_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                   int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq3_xxs_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ3_S: 110 B / 256 weights (d @0, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106) ----
// Work item = 32 elements (1 sub-block ib in 0..7).
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq3_s_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                   const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                   int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dw[NR];
        int ls[NR];
        uint32_t w[NR][8];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ3_S_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            const uint8_t scb = blk[106 + (ib >> 1)];
            ls[j] = 1 + 2 * (int)((ib & 1) ? (scb >> 4) : (scb & 0xFu));
            const uint32_t qh = (uint32_t)blk[66 + ib];
            const uint32_t q0 = fq_ld32_a2(blk + 2 + 8 * ib);
            const uint32_t q1 = fq_ld32_a2(blk + 2 + 8 * ib + 4);
            const uint32_t sg4 = fq_ld32_a2(blk + 74 + 4 * ib);
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint32_t qw = (l < 2) ? q0 : q1;
                const int sh = 16 * (l & 1);
                const uint32_t i1 = ((qw >> sh) & 0xFFu) | ((qh << (8 - 2 * l)) & 256u);
                const uint32_t i2 = ((qw >> (sh + 8)) & 0xFFu) | ((qh << (7 - 2 * l)) & 256u);
                const uint32_t g0 = FQ_IQ3S_GRID[i1];
                const uint32_t g1 = FQ_IQ3S_GRID[i2];
                uint32_t sv0, sv1;
                fq_raw_signs_to_sv((uint8_t)((sg4 >> (8 * l)) & 0xFFu), sv0, sv1);
                w[j][2 * l]     = fq_apply_signs4(g0, sv0);
                w[j][2 * l + 1] = fq_apply_signs4(g1, sv1);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            #pragma unroll
            for (int k = 0; k < 8; k++)
                u[k] = aq32[k];
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++)
                    sumi = fq_dp4a((int32_t)w[j][k], u[k], sumi);
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), (float)(sumi * ls[j])));
            }
        }
    }
}

__device__ float fq_dot_iq3_s_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                 int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq3_s_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ1_M: 56 B / 256 weights (qs[32] @0, qh[16] @32, scales[8] (4 u16) @48) ----
// Work item = 32 elements (1 sub-block ib in 0..7).
// Exact integer dot: 8 * (sum_k g_k * a_k + delta * sum_k a_k) = 8 * dot_w +/- sum_a, scaled by 0.125f.
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq1_m_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                   const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                   int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    const uint2* grid2 = reinterpret_cast<const uint2*>(FQ_IQ1M_GRID);
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dm[NR];
        int ls0[NR], ls1[NR];
        uint32_t w[NR][8];
        uint8_t dneg[NR];   // bit l = 1 iff delta_l == -0.125f
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ1_M_BYTES;
            const uint16_t* sc = reinterpret_cast<const uint16_t*>(blk + 48);
            const uint16_t sc0 = sc[0], sc1 = sc[1], sc2 = sc[2], sc3 = sc[3];
            const uint16_t u16_d = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            dm[j] = __half2float(__ushort_as_half(u16_d));
            const uint16_t scb = sc[ib >> 1];
            const int lsh = 6 * (ib & 1);
            ls0[j] = 2 * (int)((scb >> lsh) & 7u) + 1;
            ls1[j] = 2 * (int)((scb >> (lsh + 3)) & 7u) + 1;
            const uint32_t qs4 = fq_ld32_a2(blk + 4 * ib);
            const uint8_t h0 = blk[32 + 2 * ib];
            const uint8_t h1 = blk[32 + 2 * ib + 1];
            uint8_t dn = 0;
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint32_t hb = (l < 2) ? (uint32_t)h0 : (uint32_t)h1;
                const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((hb << ((l & 1) ? 4 : 8)) & 0x700u);
                const uint2 gp = grid2[gi];
                w[j][2 * l]     = gp.x;
                w[j][2 * l + 1] = gp.y;
                if (hb & ((l & 1) ? 0x80u : 0x08u))
                    dn |= (uint8_t)(1u << l);
            }
            dneg[j] = dn;
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            int sa[4];
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                u[2 * l]     = aq32[2 * l];
                u[2 * l + 1] = aq32[2 * l + 1];
                int s = fq_dp4a(0x01010101, u[2 * l], 0);
                sa[l] = fq_dp4a(0x01010101, u[2 * l + 1], s);
            }
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int s0 = 0, s1 = 0;
                const uint8_t dn = dneg[j];
                #pragma unroll
                for (int l = 0; l < 4; l++)
                {
                    int dw_l = fq_dp4a((int32_t)w[j][2 * l], u[2 * l], 0);
                    dw_l = fq_dp4a((int32_t)w[j][2 * l + 1], u[2 * l + 1], dw_l);
                    int v = dw_l * 8 + ((dn & (1u << l)) ? -sa[l] : sa[l]);
                    if (l < 2) s0 += v; else s1 += v;
                }
                float sf = __fmul_rn(0.125f, (float)(s0 * ls0[j] + s1 * ls1[j]));
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dm[j], da), sf));
            }
        }
    }
}

__device__ float fq_dot_iq1_m_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                 int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq1_m_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ2_XXS (MT x NR form for MoE + large-K dense): 66 B / 256 weights ----
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq2_xxs_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                     const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                     int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    const uint2* grid2 = reinterpret_cast<const uint2*>(FQ_IQ2XXS_GRID);
    for (int c = tid; c < nchunks; c += nthreads)
    {
        const int b = c >> 3;
        const int ib = c & 7;
        float dw[NR];
        int ls[NR];
        uint32_t w[NR][8];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)b * FQ_IQ2_XXS_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            const uint32_t a0 = fq_ld32_a2(blk + 2 + 8 * ib);
            const uint32_t a1 = fq_ld32_a2(blk + 2 + 8 * ib + 4);
            ls[j] = (int)((a1 >> 27) | 1u);
            #pragma unroll
            for (int l = 0; l < 4; l++)
            {
                const uint2 gp = grid2[(a0 >> (8 * l)) & 0xFFu];
                uint32_t sv0, sv1;
                fq_ksigns_to_sv((uint8_t)((a1 >> (7 * l)) & 127u), sv0, sv1);
                w[j][2 * l]     = fq_apply_signs4(gp.x, sv0);
                w[j][2 * l + 1] = fq_apply_signs4(gp.y, sv1);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u[8];
            #pragma unroll
            for (int k = 0; k < 8; k++)
                u[k] = aq32[k];
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi = 0;
                #pragma unroll
                for (int k = 0; k < 8; k++)
                    sumi = fq_dp4a((int32_t)w[j][k], u[k], sumi);
                float sf = __fmul_rn(0.125f, (float)(sumi * ls[j]));
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), sf));
            }
        }
    }
}

__device__ float fq_dot_iq2_xxs_q8_mt1(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                       int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq2_xxs_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

// ---- IQ4_NL: 18 B / 32 weights (d @0, qs[16] @2; K multiple of 32) ----
// Work item = 32 elements (1 block). Uses FQ_KVALUES_IQ4NL via fq_iq4xs_lut4.
template <int MT, int NR>
__device__ __forceinline__ void fq_dot_iq4_nl_q8_mt(const uint8_t* __restrict__ wr, int64_t wstride, int nv,
                                                    const uint8_t* __restrict__ aqb, int64_t qb_stride,
                                                    int K, int tid, int nthreads, float* acc)
{
    const int nchunks = K / 32;
    for (int c = tid; c < nchunks; c += nthreads)
    {
        float dw[NR];
        uint32_t vx[NR][4], vy[NR][4];
        #pragma unroll
        for (int j = 0; j < NR; j++)
        {
            const uint8_t* blk = wr + (int64_t)(j < nv ? j : nv - 1) * wstride + (size_t)c * FQ_IQ4_NL_BYTES;
            __half dwh;
            memcpy(&dwh, blk, 2);
            dw[j] = __half2float(dwh);
            #pragma unroll
            for (int q = 0; q < 4; q++)
            {
                const uint32_t aux = fq_ld32_a2(blk + 2 + 4 * q);
                vx[j][q] = fq_iq4xs_lut4(aux & 0x0F0F0F0Fu);
                vy[j][q] = fq_iq4xs_lut4((aux >> 4) & 0x0F0F0F0Fu);
            }
        }
        #pragma unroll
        for (int r = 0; r < MT; r++)
        {
            const uint8_t* aqbb = aqb + (int64_t)r * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            __half dah;
            memcpy(&dah, aqbb, 2);
            const float da = __half2float(dah);
            const int32_t* aq32 = reinterpret_cast<const int32_t*>(aqbb + 4);
            int32_t u0[4], u1[4];
            #pragma unroll
            for (int q = 0; q < 4; q++)
            {
                u0[q] = aq32[q];
                u1[q] = aq32[q + 4];
            }
            #pragma unroll
            for (int j = 0; j < NR; j++)
            {
                int sumi = 0;
                #pragma unroll
                for (int q = 0; q < 4; q++)
                {
                    sumi = fq_dp4a((int32_t)vx[j][q], u0[q], sumi);
                    sumi = fq_dp4a((int32_t)vy[j][q], u1[q], sumi);
                }
                acc[j * MT + r] = __fadd_rn(acc[j * MT + r], __fmul_rn(__fmul_rn(dw[j], da), (float)sumi));
            }
        }
    }
}

__device__ float fq_dot_iq4_nl_q8(const uint8_t* __restrict__ wr, const uint8_t* __restrict__ aqb,
                                  int K, int tid, int nthreads)
{
    float acc[1] = {0.0f};
    fq_dot_iq4_nl_q8_mt<1, 1>(wr, 0, 1, aqb, 0, K, tid, nthreads, acc);
    return acc[0];
}

}  // namespace
