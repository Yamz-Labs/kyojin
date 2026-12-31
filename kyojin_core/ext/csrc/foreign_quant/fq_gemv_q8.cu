// q8_1-activation decode kernels for foreign-quant weights (Bolt phase 2):
// port of the llama.cpp mmvq design. Activations are quantized ONCE per
// row to q8_1 blocks (fq_quant_q8_1_kernel, same arithmetic as ggml's
// quantize_q8_1) into a caller-cached global scratch, then row-per-block
// dot kernels run INTEGER dp4a dots (fq_dot_iq2_xxs_q8 in fq_gemv.cuh).
//
// Same portability contract as fq_gemv.cu (no PTX, no warp shuffles,
// shared-memory reduction, __fmul_rn/__fadd_rn + fq_dp4a only).
#include <cuda_fp16.h>
#include <map>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>
#include "../util.h"
#include "../port.cuh"
#include "fq_gemv.cuh"
#include "fq_api.h"

namespace {

// Quantize M rows (x: [M, K] half/float) to q8_1 blocks in qb ([M][nb32]
// blocks of 36B). Grid: M*nb32 blocks x 32 threads; block (m, b) owns
// 32-block b of row m. Each thread independently recomputes the block
// amax over all 32 elements (redundant but L1-served and sync-free),
// then writes its own qs byte; thread 0 additionally stores (d, sum).
// No shared memory, no __syncthreads, no cross-thread state at all.
// Matches ggml quantize_q8_1: d = amax/127, q = round-half-away(xi/d).
template <typename IN>
__global__ void fq_quant_q8_1_kernel(const IN* __restrict__ x, uint8_t* __restrict__ qb,
                                     int M, int K)
{
    int blk = blockIdx.x;
    int nb32 = K / FQ_Q8_1_GROUP;
    int m = blk / nb32;
    int b = blk % nb32;
    int tid = threadIdx.x;
    if (m >= M)
        return;
    const IN* xr = x + (int64_t)m * K + (int64_t)b * 32;
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++)
    {
        float vi;
        if constexpr (std::is_same<IN, __half>::value)
            vi = __half2float(xr[i]);
        else
            vi = xr[i];
        amax = fmaxf(amax, fabsf(vi));
    }
    float d = amax / 127.0f;
    float v;
    if constexpr (std::is_same<IN, __half>::value)
        v = __half2float(xr[tid]);
    else
        v = xr[tid];
    int q = (amax == 0.0f) ? 0 : (int)roundf(v / d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    uint8_t* qbblk = qb + ((int64_t)m * nb32 + b) * FQ_Q8_1_BYTES;
    qbblk[4 + tid] = (uint8_t)(int8_t)q;
    if (tid == 0)
    {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; i++)
        {
            if constexpr (std::is_same<IN, __half>::value)
                sum += __half2float(xr[i]);
            else
                sum += xr[i];
        }
        // NOTE: store dh/sh with single u16 stores, NOT memcpy. The
        // memcpy byte-split pattern (shr + 2x st.global.u8) loses the low
        // byte with this toolchain (observed constant 0x1E65 stored as
        // 0x1E00); single st.global.u16 is exact. qbblk is 2B-aligned
        // (torch base alignment, b*36 even).
        __half dh = __float2half_rn(d);
        __half sh = __float2half_rn(sum);
        uint16_t dhb, shb;
        memcpy(&dhb, &dh, 2);
        memcpy(&shb, &sh, 2);
        reinterpret_cast<uint16_t*>(qbblk)[0] = dhb;
        reinterpret_cast<uint16_t*>(qbblk)[1] = shb;
    }
}

// Row-per-block IQ2_XXS q8 dot: block bidx computes output row n of x-row
// m against the packed IQ2_XXS matrix. NT = blockDim.x threads take
// 32-elem chunks round-robin; partials reduce sequentially (portable).
// V2 (default, BOLT_FQ_Q8V2=1): the v2 dot needs no prologue tables at
// all (const grid, inline signs, direct headers), so shmem is just the
// reduction row; V2=false keeps the v1 staged path for same-binary A/B.
template <typename OUT, bool V2>
__global__ void fq_gemv_q8_iq2_kernel(const uint8_t* __restrict__ aqb,
                                      const uint8_t* __restrict__ packed,
                                      OUT* __restrict__ out,
                                      int M, int N, int K, int64_t packed_stride,
                                      int64_t qb_stride)
{
    int bidx = blockIdx.x;
    int m = bidx / N;
    int n = bidx % N;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    int nb = K / FQ_IQ2_XXS_GROUP;

    extern __shared__ uint8_t sh[];
    float* red;
    uint32_t* hdrs = nullptr;
    uint32_t* signs32 = nullptr;
    __shared__ fq_tables_sh tab;
    const uint8_t* grid8 = nullptr;
    if constexpr (!V2)
    {
        // Layout: hdrs (nb*16 u32), signs32 (256 u32), red (nt floats).
        hdrs = reinterpret_cast<uint32_t*>(sh);
        signs32 = hdrs + (size_t)nb * 16;
        red = reinterpret_cast<float*>(signs32 + 256);
        fq_tables_load(&tab, 0, 1);
        if (n < N)
            fq_stage_iq2_hdrs_row(packed, packed_stride, hdrs, nb, n, N);
        // Barrier BEFORE signs32_build consumes the staged tab: the staging
        // above is cooperative (different threads write different entries) and
        // the build reads other threads' entries. (The kernel's later
        // __syncthreads only covers the dot; without this one the build races
        // staging and signs come out zero/garbage nondeterministically.)
        __syncthreads();
        fq_signs32_build(&tab, signs32);
        __syncthreads();
        grid8 = reinterpret_cast<const uint8_t*>(tab.grid);
    }
    else
    {
        red = reinterpret_cast<float*>(sh);
    }
    float acc = 0.0f;
    if (n < N)
    {
        if constexpr (V2)
            acc = fq_dot_iq2_xxs_q8v2(packed + (int64_t)n * packed_stride,
                                      aqb + (int64_t)m * qb_stride, K, tid, nt);
        else
            acc = fq_dot_iq2_xxs_q8(packed + (int64_t)n * packed_stride, hdrs, grid8,
                                    signs32, aqb + (int64_t)m * qb_stride, K, tid, nt);
    }
    red[tid] = acc;
    __syncthreads();
    if (n < N && tid == 0)
    {
        float s = 0.0f;
        for (int l = 0; l < nt; l++)
            s = __fadd_rn(s, red[l]);
        if constexpr (std::is_same<OUT, __half>::value)
            out[(int64_t)m * N + n] = __float2half_rn(s);
        else
            out[(int64_t)m * N + n] = s;
    }
}

// NVFP4 x q8_1 multi-row dot, NC activation rows (1 <= NC <= 16): ONE block per weight row n, nt = fq_q8_nt(K) threads take the
// 32-element chunks round-robin (the same chunk mapping, per-thread chunk order and partial reduction order as the one-row dot
// fq_dot_nvfp4_q8 above). The weight row's packed bytes and scales are expanded ONCE per chunk and reused for all NC activation
// rows, so a pass of M rows costs the memory traffic of ONE row (the former M * N grid ran one block per (row, weight row) and
// read the weights M times: a verify of 2..8 rows cost 2..8 plain steps, which made speculation lose). Per row the arithmetic is
// unchanged: every output row is bit-identical for any NC, any M, any N (one kernel for decode, verify rows and batches).
template <typename OUT, int NC>
__global__ void fq_gemv_q8_nvfp4_kernel(const uint8_t* __restrict__ aqb,
                                        const uint8_t* __restrict__ packed,
                                        const uint8_t* __restrict__ scales,
                                        float global,
                                        OUT* __restrict__ out,
                                        int N, int K, int64_t packed_stride,
                                        int64_t scales_stride, int64_t qb_stride)
{
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int nchunks = K / 32;

    extern __shared__ uint8_t sh[];
    // Layout: e2m1db (128 int8), red (NC * nt floats, row m at [m * nt ..]).
    int8_t* e2m1db = reinterpret_cast<int8_t*>(sh);
    float* red = reinterpret_cast<float*>(e2m1db + 128);

    // the expansion below is only read by the portable fallback arm (CUDA / ROCm expand weights in registers)
#if !(defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__))
    fq_e2m1db_build(e2m1db);
    __syncthreads();
#else
    (void)e2m1db;
#endif
    float acc[NC];
    #pragma unroll
    for (int m = 0; m < NC; m++)
        acc[m] = 0.0f;
    if (n < N)
    {
        const uint8_t* pr = packed + (int64_t)n * packed_stride;
        const uint8_t* sr = scales + (int64_t)n * scales_stride;
        for (int c = tid; c < nchunks; c += nt)
        {
            const uint8_t* prc = pr + (size_t)c * 16;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const uint4 q4 = *reinterpret_cast<const uint4*>(prc);     // one 16 B load per 32-element chunk (K % 32 == 0: rows are 16 B aligned)
            const uint16_t s2 = *reinterpret_cast<const uint16_t*>(sr + c * 2);   // both group scales in one load (K / 16 even)
#endif
            for (int g = 0; g < 2; g++)
            {
                int32_t w0, w1, w2, w3;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                uint32_t q4a = g ? q4.z : q4.x;
                uint32_t q4b = g ? q4.w : q4.y;
                int2 e01 = fq_e2m1_expand_8(q4a);
                int2 e23 = fq_e2m1_expand_8(q4b);
                w0 = e01.x; w1 = e01.y; w2 = e23.x; w3 = e23.y;
#else
                uint32_t b[16];
                #pragma unroll
                for (int j = 0; j < 16; j++)
                {
                    uint8_t pbyte = prc[g * 8 + (j >> 1)];
                    uint8_t nib = (j & 1) ? (pbyte >> 4) & 0xF : pbyte & 0xF;
                    b[j] = (uint32_t)(uint8_t)e2m1db[((uint32_t)nib << 3) | (uint32_t)(j & 7)];
                }
                w0 = (int32_t)(b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24));
                w1 = (int32_t)(b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24));
                w2 = (int32_t)(b[8] | (b[9] << 8) | (b[10] << 16) | (b[11] << 24));
                w3 = (int32_t)(b[12] | (b[13] << 8) | (b[14] << 16) | (b[15] << 24));
#endif
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                const float sc = __fmul_rn(__uint_as_float(FQ_E4M3_BITS[g ? (s2 >> 8) : (s2 & 0xFF)]), 0.5f);
#else
                const float sc = __fmul_rn(__uint_as_float(FQ_E4M3_BITS[sr[c * 2 + g]]), 0.5f);
#endif
                #pragma unroll
                for (int m = 0; m < NC; m++)
                {
                    const uint8_t* ab = aqb + (int64_t)m * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
                    __half dah;
                    memcpy(&dah, ab, 2);
                    float d = __fmul_rn(sc, __half2float(dah));
                    const int8_t* aq = reinterpret_cast<const int8_t*>(ab + 4);
                    int32_t u0, u1, u2, u3;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                    const int32_t* aq32 = reinterpret_cast<const int32_t*>(aq + g * 16);
                    u0 = aq32[0]; u1 = aq32[1]; u2 = aq32[2]; u3 = aq32[3];
#else
                    memcpy(&u0, aq + g * 16, 4);
                    memcpy(&u1, aq + g * 16 + 4, 4);
                    memcpy(&u2, aq + g * 16 + 8, 4);
                    memcpy(&u3, aq + g * 16 + 12, 4);
#endif
                    int sumi = 0;
                    sumi = fq_dp4a(w0, u0, sumi);
                    sumi = fq_dp4a(w1, u1, sumi);
                    sumi = fq_dp4a(w2, u2, sumi);
                    sumi = fq_dp4a(w3, u3, sumi);
                    acc[m] = __fadd_rn(acc[m], __fmul_rn(d, (float)sumi));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < NC; m++)
        red[m * nt + tid] = __fmul_rn(acc[m], global);               // the row-uniform `global` once per thread partial (as fq_dot_nvfp4_q8)
    __syncthreads();
    if (tid < NC)
    {
        float s = 0.0f;
        for (int l = 0; l < nt; l++)
            s = __fadd_rn(s, red[tid * nt + l]);
        if constexpr (std::is_same<OUT, __half>::value)
            out[(int64_t)tid * N + n] = __float2half_rn(s);
        else
            out[(int64_t)tid * N + n] = s;
    }
}

// ue4m3 (E4M3FN byte) x 0.5 as fp32 from its bits: exact dyadic, equal to __uint_as_float(FQ_E4M3_BITS[b]) * 0.5 but for the NaN codes 127 / 255 (never
// stored). One product covers the subnormal codes where fp32 subnormals are kept; nvcc builds flush them (--use_fast_math): integers there.
__device__ __forceinline__ float fq_ue4m3_half(uint8_t b)
{
    const uint32_t u = (uint32_t)b;
    const uint32_t sgn = (u >> 7) << 31;
#if defined(__HIPCC__)
    return __fmul_rn(__uint_as_float(sgn | ((u & 0x7Fu) << 20)), 0x1p119f);
#else
    const uint32_t e = (u >> 3) & 0xFu, m = u & 7u;
    if (e == 0)
    {
        if (m == 0)
            return __uint_as_float(sgn);
        const uint32_t k = 31u - (uint32_t)__clz(m);            // subnormal m * 2^-9, halved: m * 2^-10
        return __uint_as_float(sgn | ((117u + k) << 23) | ((m << (23u - k)) & 0x7FFFFFu));
    }
    return __uint_as_float(sgn | ((e + 119u) << 23) | (m << 20));
#endif
}

// NVFP4 x q8_1, NC activation rows x R weight rows per block (decode / verify: NC = M, 1 <= NC <= 4): the block's activation chunks are read ONCE for R
// weight rows (one row per block re-read them for every weight row: 23 GB of L2 reads per step of a 30B model on gfx1151), the R weight reads are issued
// first and together, and NC * R threads reduce the NC * R output rows in parallel. Per (m, n) the arithmetic is the one of the NC-row kernel
// fq_gemv_q8_nvfp4_kernel<OUT, NC>, chunk for chunk and add for add: a row of this kernel is bit-identical to the NC-row kernel's row.
template <typename OUT, int NC, int R>
__global__ void __launch_bounds__(256) fq_gemv_q8_nvfp4_r_kernel(const uint8_t* __restrict__ aqb,
                                                                 const uint8_t* __restrict__ packed,
                                                                 const uint8_t* __restrict__ scales,
                                                                 float global,
                                                                 OUT* __restrict__ out,
                                                                 int N, int K, int64_t packed_stride,
                                                                 int64_t scales_stride, int64_t qb_stride)
{
    const int n0 = (int)blockIdx.x * R;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int nchunks = K / 32;
    extern __shared__ float red[];
    float acc[NC][R];
    #pragma unroll
    for (int m = 0; m < NC; m++)
        #pragma unroll
        for (int r = 0; r < R; r++)
            acc[m][r] = 0.0f;
    for (int c = tid; c < nchunks; c += nt)
    {
        uint4 q4[R];
        uint16_t s2[R];
        int32_t u[NC][9];                                             // word 0: fp16 d in its low half, words 1..8: the 32 int8
        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            const int n = (n0 + r < N) ? (n0 + r) : (N - 1);
            q4[r] = *reinterpret_cast<const uint4*>(packed + (int64_t)n * packed_stride + (size_t)c * 16);
            s2[r] = *reinterpret_cast<const uint16_t*>(scales + (int64_t)n * scales_stride + c * 2);
        }
        #pragma unroll
        for (int m = 0; m < NC; m++)
            #pragma unroll
            for (int i = 0; i < 9; i++)
                u[m][i] = reinterpret_cast<const int32_t*>(aqb + (int64_t)m * qb_stride + (size_t)c * FQ_Q8_1_BYTES)[i];
        #pragma unroll
        for (int r = 0; r < R; r++)
            #pragma unroll
            for (int g = 0; g < 2; g++)
            {
                const int2 e01 = fq_e2m1_expand_8(g ? q4[r].z : q4[r].x);
                const int2 e23 = fq_e2m1_expand_8(g ? q4[r].w : q4[r].y);
                const float sc = fq_ue4m3_half(g ? (s2[r] >> 8) : (s2[r] & 0xFF));
                #pragma unroll
                for (int m = 0; m < NC; m++)
                {
                    const uint16_t db = (uint16_t)u[m][0];
                    __half dah;
                    memcpy(&dah, &db, 2);
                    int sumi = fq_dp4a(e01.x, u[m][g * 4 + 1], 0);
                    sumi = fq_dp4a(e01.y, u[m][g * 4 + 2], sumi);
                    sumi = fq_dp4a(e23.x, u[m][g * 4 + 3], sumi);
                    sumi = fq_dp4a(e23.y, u[m][g * 4 + 4], sumi);
                    acc[m][r] = __fadd_rn(acc[m][r], __fmul_rn(__fmul_rn(sc, __half2float(dah)), (float)sumi));
                }
            }
    }
    #pragma unroll
    for (int m = 0; m < NC; m++)
        #pragma unroll
        for (int r = 0; r < R; r++)
            red[(m * R + r) * nt + tid] = __fmul_rn(acc[m][r], global);
    __syncthreads();
    const int m = tid / R, r = tid % R;
    if (m < NC && n0 + r < N)
    {
        float s = 0.0f;
        for (int l = 0; l < nt && l < nchunks; l++)                   // the lanes that held a chunk
            s = __fadd_rn(s, red[tid * nt + l]);
        if constexpr (std::is_same<OUT, __half>::value)
            out[(int64_t)m * N + n0 + r] = __float2half_rn(s);
        else
            out[(int64_t)m * N + n0 + r] = s;
    }
}

// Q8_0 x q8_1 dot, NC activation rows (1 <= NC <= 8): the llama.cpp mmvq layout (ggml-cuda/mmvq.cu mul_mat_vec_q, VDR 2, MIT ggml-org).
// One 128-thread block per weight row; 4 threads share each 34-byte block (8 weight bytes = 2 dp4a each), so one warp load covers
// 8 consecutive blocks (coalesced) and the 4 warps stream 32 blocks per iteration. Each weight word is loaded once for the NC rows.
// Per row: thread partials in block order, warp xor-tree, the 4 warp sums added in warp order -> every row is bit-identical for any NC
// and any N (one kernel for decode, verify rows and batches). Faster than the former warp-per-row (4row / 4row_mt) kernels on every
// RTX 3090 decode shape (1.3 % at 8576 x 2304 .. 9.7 % at 384 x 2304, quant + GEMV, CUDA graph).
template <typename OUT, int NC>
__global__ void __launch_bounds__(128) fq_gemv_q8_q8_vq_kernel(const uint8_t* __restrict__ aqb,
                                                               const uint8_t* __restrict__ packed,
                                                               OUT* __restrict__ out,
                                                               int N, int K, int64_t packed_stride,
                                                               int64_t qb_stride)
{
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int q = tid & 3;
    const int nb = K / 32;
    const uint8_t* wr = packed + (int64_t)n * packed_stride;
    float acc[NC];
    #pragma unroll
    for (int m = 0; m < NC; m++)
        acc[m] = 0.0f;
    for (int c = tid >> 2; c < nb; c += 32)
    {
        const uint8_t* blk = wr + (size_t)c * FQ_Q8_0_BYTES;
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(blk + 2 + 8 * q);
        const int32_t w0 = (int32_t)(w16[0] | ((uint32_t)w16[1] << 16));
        const int32_t w1 = (int32_t)(w16[2] | ((uint32_t)w16[3] << 16));
        const float dw = __half2float(*reinterpret_cast<const __half*>(blk));
        #pragma unroll
        for (int m = 0; m < NC; m++)
        {
            const uint8_t* ab = aqb + (int64_t)m * qb_stride + (size_t)c * FQ_Q8_1_BYTES;
            const int32_t* a32 = reinterpret_cast<const int32_t*>(ab + 4 + 8 * q);
            const int sumi = fq_dp4a(w1, a32[1], fq_dp4a(w0, a32[0], 0));
            acc[m] = __fadd_rn(acc[m], __fmul_rn(__fmul_rn(dw, __half2float(*reinterpret_cast<const __half*>(ab))), (float)sumi));
        }
    }
    __shared__ float red[4][NC];
    #pragma unroll
    for (int m = 0; m < NC; m++)
    {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            v = __fadd_rn(v, PORT_SHFL_XOR(v, o));
        if ((tid & 31) == 0)
            red[tid >> 5][m] = v;
    }
    __syncthreads();
    if (tid < NC)
    {
        const float s = __fadd_rn(__fadd_rn(__fadd_rn(red[0][tid], red[1][tid]), red[2][tid]), red[3][tid]);
        if constexpr (std::is_same<OUT, __half>::value)
            out[(int64_t)tid * N + n] = __float2half_rn(s);
        else
            out[(int64_t)tid * N + n] = s;
    }
}

#if !defined(__HIPCC__)
// Tensor-core Q8_0 x q8_1 multi-row dot (CUDA sm_80+ only, 2 <= M <= 16): mma.m16n8k32 s8 gives the exact int32 dot of one 32-chunk for 16 weight
// rows x 8 activation rows; the chunk result is scaled (dw * da) and added in fp32 in chunk order per warp, the 8 K-split warps are summed in a fixed
// order (deterministic, not bit-identical to the dp4a kernel: different fp32 add tree). The dp4a kernel needs 8*M dp4a + 16 u16 loads per weight block per
// lane and is issue/latency-bound at M >= 4 (8 rows: 3.4x the single-row time); here each weight block is loaded once per warp (8 u16) for all rows.
#ifndef FQ_MMA_KW
#define FQ_MMA_KW 8
#endif
template <typename OUT, int NT>
__global__ void __launch_bounds__(32 * FQ_MMA_KW) fq_gemv_q8_q8_mma_kernel(const uint8_t* __restrict__ aqb,
                                                                const uint8_t* __restrict__ packed,
                                                                OUT* __restrict__ out,
                                                                int M, int N, int K, int64_t packed_stride,
                                                                int64_t qb_stride)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const uint8_t* ab[NT];
    const uint8_t* ca0[NT];
    const uint8_t* ca1[NT];
    #pragma unroll
    for (int j = 0; j < NT; j++)
    {
        ab[j] = aqb + (int64_t)min(j * 8 + g, M - 1) * qb_stride;
        ca0[j] = aqb + (int64_t)min(j * 8 + 2 * t, M - 1) * qb_stride;
        ca1[j] = aqb + (int64_t)min(j * 8 + 2 * t + 1, M - 1) * qb_stride;
    }
    float acc[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            acc[j][i] = 0.0f;
    // K=64 unit (2 Q8_0 blocks = 68 B per row, 4-byte aligned when the row stride is): the 16 weight rows of the unit are loaded fully coalesced as
    // u32 (9 per lane, prefetched one unit ahead), parked in a per-warp smem tile [16][34 u16] (odd 17-word row stride: conflict-free), and the
    // mma fragments read u16 pairs from it.
    __shared__ uint16_t sw[FQ_MMA_KW][16][34];
    const int npairs = K / 64;
    const uint8_t* rowp[9];
    int rown[9];
    #pragma unroll
    for (int i = 0; i < 9; i++)
    {
        int f = lane + 32 * i;
        int row = f / 17;
        rown[i] = f < 272 ? f - row * 17 : -1;
        rowp[i] = packed + (int64_t)min(n0 + row, N - 1) * packed_stride + 4 * rown[i];
    }
    uint32_t pre[9];
    if (warp < npairs)
    {
        #pragma unroll
        for (int i = 0; i < 9; i++)
            pre[i] = rown[i] >= 0 ? *reinterpret_cast<const uint32_t*>(rowp[i] + (size_t)warp * 68) : 0u;
    }
    for (int pr = warp; pr < npairs; pr += FQ_MMA_KW)
    {
        __syncwarp();
        {
            uint32_t* swu = reinterpret_cast<uint32_t*>(&sw[warp][0][0]);
            #pragma unroll
            for (int i = 0; i < 9; i++)
                if (rown[i] >= 0)
                    swu[(lane + 32 * i)] = pre[i];
        }
        __syncwarp();
        if (pr + FQ_MMA_KW < npairs)
        {
            #pragma unroll
            for (int i = 0; i < 9; i++)
                pre[i] = rown[i] >= 0 ? *reinterpret_cast<const uint32_t*>(rowp[i] + (size_t)(pr + FQ_MMA_KW) * 68) : 0u;
        }
        #pragma unroll
        for (int e = 0; e < 2; e++)
        {
            const int c = pr * 2 + e;
            const uint16_t* p0 = &sw[warp][g][e * 17 + 1];
            const uint16_t* p1 = &sw[warp][g + 8][e * 17 + 1];
            uint32_t a0 = p0[2 * t] | ((uint32_t)p0[2 * t + 1] << 16);
            uint32_t a2 = p0[8 + 2 * t] | ((uint32_t)p0[9 + 2 * t] << 16);
            uint32_t a1 = p1[2 * t] | ((uint32_t)p1[2 * t + 1] << 16);
            uint32_t a3 = p1[8 + 2 * t] | ((uint32_t)p1[9 + 2 * t] << 16);
            const float dw0 = __half2float(__ushort_as_half(p0[-1])), dw1 = __half2float(__ushort_as_half(p1[-1]));
            #pragma unroll
            for (int j = 0; j < NT; j++)
            {
                const uint8_t* a = ab[j] + (size_t)c * FQ_Q8_1_BYTES + 4;
                uint32_t bb0 = *reinterpret_cast<const uint32_t*>(a + 4 * t);
                uint32_t bb1 = *reinterpret_cast<const uint32_t*>(a + 16 + 4 * t);
                __half e0, e1;
                memcpy(&e0, ca0[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                memcpy(&e1, ca1[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                int d0, d1, d2, d3;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                             : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bb0), "r"(bb1), "r"(0));
                const float da0 = __half2float(e0), da1 = __half2float(e1);
                acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(__fmul_rn(dw0, da0), (float)d0));
                acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(__fmul_rn(dw0, da1), (float)d1));
                acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(__fmul_rn(dw1, da0), (float)d2));
                acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(__fmul_rn(dw1, da1), (float)d3));
            }
        }
    }
    __shared__ float red[FQ_MMA_KW][NT * 4][32];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            red[warp][j * 4 + i][lane] = acc[j][i];
    __syncthreads();
    for (int idx = tid; idx < NT * 4 * 32; idx += 32 * FQ_MMA_KW)
    {
        const int ji = idx >> 5, l = idx & 31;
        float s = red[0][ji][l];
        #pragma unroll
        for (int w = 1; w < FQ_MMA_KW; w++)
            s = __fadd_rn(s, red[w][ji][l]);
        const int j = ji >> 2, i = ji & 3;
        const int row = n0 + (l >> 2) + (i >> 1) * 8;
        const int col = j * 8 + 2 * (l & 3) + (i & 1);
        if (row < N && col < M)
        {
            if constexpr (std::is_same<OUT, __half>::value)
                out[(int64_t)col * N + row] = __float2half_rn(s);
            else
                out[(int64_t)col * N + row] = s;
        }
    }
#endif
}

// Tensor-core NVFP4 x q8_1 multi-row dot (CUDA sm_80+ only, mma_min..16 rows): mma.m16n8k32 s8 runs ONE 16-element NVFP4 group per
// instruction (the doubled-E2M1 weight int8 in the low k half, the high half zero; the exact int32 group dot is scaled by the group's
// ue4m3 x 0.5 x activation d and added in fp32 in chunk order). Tile: 16 weight rows x up to 16 activation rows (NT tiles of 8);
// FQ_MMA_KW warps split the K units of 4 chunks (128 elements): each warp stages 64 packed bytes + 8 scale bytes per weight row in its
// own shared tile (coalesced u32 loads, one weight read for all rows). Per output row the result is deterministic and independent of the
// other rows / M / N (fixed warp order tree; not bit-identical to the dp4a kernel: different fp32 add order).
template <typename OUT, int NT>
__global__ void __launch_bounds__(32 * FQ_MMA_KW) fq_gemv_q8_nvfp4_mma_kernel(const uint8_t* __restrict__ aqb,
                                                                const uint8_t* __restrict__ packed,
                                                                const uint8_t* __restrict__ scales,
                                                                float global,
                                                                OUT* __restrict__ out,
                                                                int M, int N, int K, int64_t packed_stride,
                                                                int64_t scales_stride, int64_t qb_stride)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blockIdx.x * 16;
    const int nu = K / 128;
    const uint8_t* ab[NT];
    const uint8_t* ca0[NT];
    const uint8_t* ca1[NT];
    #pragma unroll
    for (int j = 0; j < NT; j++)
    {
        ab[j] = aqb + (int64_t)min(j * 8 + g, M - 1) * qb_stride;
        ca0[j] = aqb + (int64_t)min(j * 8 + 2 * t, M - 1) * qb_stride;
        ca1[j] = aqb + (int64_t)min(j * 8 + 2 * t + 1, M - 1) * qb_stride;
    }
    float acc[NT][4];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            acc[j][i] = 0.0f;
    __shared__ uint32_t sp32[FQ_MMA_KW][16][17];              // 64 packed bytes (16 u32) per row + 1 pad word
    __shared__ float sf[FQ_MMA_KW][16][8];                    // 8 group scales (ue4m3 x 0.5) per row
    const int wd = lane & 15;                                 // u32 word within the 64-byte unit
    const int rh = lane >> 4;                                 // 2 weight rows per staging iteration
    int rsrc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        rsrc[i] = min(n0 + 2 * i + rh, N - 1);
    const int srow = min(n0 + (lane >> 1), N - 1);
    for (int pr = warp; pr < nu; pr += FQ_MMA_KW)
    {
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(packed + (int64_t)rsrc[i] * packed_stride + (int64_t)pr * 64 + 4 * wd);
            sp32[warp][2 * i + rh][wd] = v;
        }
        {
            const uint32_t sv = *reinterpret_cast<const uint32_t*>(scales + (int64_t)srow * scales_stride + (int64_t)pr * 8 + 4 * (lane & 1));
            #pragma unroll
            for (int b = 0; b < 4; b++)
                sf[warp][lane >> 1][4 * (lane & 1) + b] = fq_ue4m3_half((uint8_t)(sv >> (8 * b)));
        }
        __syncwarp();
        #pragma unroll
        for (int e = 0; e < 4; e++)
        {
            const int c = pr * 4 + e;
            #pragma unroll
            for (int gg = 0; gg < 2; gg++)
            {
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&sp32[warp][g][0]);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&sp32[warp][g + 8][0]);
                const int u16i = e * 8 + gg * 4 + t;          // 4 consecutive nibbles (2 packed bytes) of the group
                const int a0 = fq_e2m1_expand_8((uint32_t)p0[u16i]).x;
                const int a1 = fq_e2m1_expand_8((uint32_t)p1[u16i]).x;
                const float dw0 = sf[warp][g][e * 2 + gg], dw1 = sf[warp][g + 8][e * 2 + gg];
                #pragma unroll
                for (int j = 0; j < NT; j++)
                {
                    const uint8_t* a = ab[j] + (size_t)c * FQ_Q8_1_BYTES + 4 + gg * 16 + 4 * t;
                    const uint32_t bb0 = *reinterpret_cast<const uint32_t*>(a);
                    __half e0, e1;
                    memcpy(&e0, ca0[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    memcpy(&e1, ca1[j] + (size_t)c * FQ_Q8_1_BYTES, 2);
                    int d0, d1, d2, d3;
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                                 : "r"(a0), "r"(a1), "r"(0), "r"(0), "r"(bb0), "r"(0), "r"(0));
                    const float da0 = __half2float(e0), da1 = __half2float(e1);
                    acc[j][0] = __fadd_rn(acc[j][0], __fmul_rn(__fmul_rn(dw0, da0), (float)d0));
                    acc[j][1] = __fadd_rn(acc[j][1], __fmul_rn(__fmul_rn(dw0, da1), (float)d1));
                    acc[j][2] = __fadd_rn(acc[j][2], __fmul_rn(__fmul_rn(dw1, da0), (float)d2));
                    acc[j][3] = __fadd_rn(acc[j][3], __fmul_rn(__fmul_rn(dw1, da1), (float)d3));
                }
            }
        }
        __syncwarp();
    }
    __shared__ float red[FQ_MMA_KW][NT * 4][32];
    #pragma unroll
    for (int j = 0; j < NT; j++)
        #pragma unroll
        for (int i = 0; i < 4; i++)
            red[warp][j * 4 + i][lane] = __fmul_rn(acc[j][i], global);
    __syncthreads();
    for (int idx = tid; idx < NT * 4 * 32; idx += 32 * FQ_MMA_KW)
    {
        const int ji = idx >> 5, l = idx & 31;
        float s = red[0][ji][l];
        #pragma unroll
        for (int w = 1; w < FQ_MMA_KW; w++)
            s = __fadd_rn(s, red[w][ji][l]);
        const int j = ji >> 2, i = ji & 3;
        const int row = n0 + (l >> 2) + (i >> 1) * 8;
        const int col = j * 8 + 2 * (l & 3) + (i & 1);
        if (row < N && col < M)
        {
            if constexpr (std::is_same<OUT, __half>::value)
                out[(int64_t)col * N + row] = __float2half_rn(s);
            else
                out[(int64_t)col * N + row] = s;
        }
    }
#endif
}
#endif

// Cached global q8_1 scratch: [M][nb32(K)] 36B blocks. One buffer serves
// all layers of a decode step (single stream: no two dots live at once;
// allocated on first use = outside CUDA-graph capture, like act_cache).
torch::Tensor fq_q8_scratch_cached(int dev, int M, int K)
{
    static thread_local std::map<std::tuple<int, int, int>, torch::Tensor> cache;
    auto key = std::make_tuple(dev, M, K);
    auto it = cache.find(key);
    if (it != cache.end())
        return it->second;
    auto opts = torch::dtype(torch::kUInt8).device(torch::Device(torch::kCUDA, dev));
    torch::Tensor t = torch::empty({M, (K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES}, opts);
    cache[key] = t;
    return t;
}

}  // namespace

torch::Tensor fq_q8_scratch(int dev, int M, int K)
{
    return fq_q8_scratch_cached(dev, M, K);
}

void fq_quant_q8_1_rows(torch::Tensor x, torch::Tensor qb)
{
    TORCH_CHECK(x.is_cuda() && qb.is_cuda(), "tensors must be CUDA");    TORCH_CHECK(x.is_contiguous() && qb.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kHalf || x.dtype() == torch::kFloat, "x must be half or float");
    TORCH_CHECK_DIM(x, 2);
    TORCH_CHECK_DIM(qb, 2);
    int M = (int)x.size(0), K = (int)x.size(1);
    TORCH_CHECK(K % FQ_Q8_1_GROUP == 0, "K must be a multiple of 32");
    TORCH_CHECK((int)qb.size(0) == M &&
                (int)qb.size(1) == (K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES,
                "qb must be [M, nb32*36]");
    at::cuda::CUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int nb32 = K / FQ_Q8_1_GROUP;
    auto launch = [&](auto* xp)
    {
        fq_quant_q8_1_kernel<<<M * nb32, 32, 0, stream>>>(
            xp, qb.data_ptr<uint8_t>(), M, K);
    };
    if (x.dtype() == torch::kHalf)
        launch(reinterpret_cast<const __half*>(x.data_ptr<at::Half>()));
    else
        launch(x.data_ptr<float>());
}

// Shared row-per-block q8 launch sizing: threads take 32-elem chunks
// round-robin (same as the IQ2 kernel).
static inline int fq_q8_nt(int K)
{
    int nchunks = K / 32;
    return nchunks >= 256 ? 256 : ((nchunks + 31) / 32) * 32;
}

// q8_1-activation NVFP4 decode GEMV. x is quantized by the caller into
// qb (fq_quant_q8_1_rows); out is half or float [M, N].
void fq_gemv_nvfp4_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor scales,
                      double global_scale, torch::Tensor out)
{
    TORCH_CHECK(qb.is_cuda() && packed.is_cuda() && scales.is_cuda() && out.is_cuda(),
                "tensors must be CUDA");
    TORCH_CHECK(qb.is_contiguous() && packed.is_contiguous() && scales.is_contiguous() &&
                out.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(out.dtype() == torch::kHalf || out.dtype() == torch::kFloat,
                "out must be half or float");
    TORCH_CHECK_DIM(qb, 2);
    TORCH_CHECK_DIM(packed, 2);
    TORCH_CHECK_DIM(scales, 2);
    TORCH_CHECK_DIM(out, 2);
    int M = (int)qb.size(0);
    int N = (int)packed.size(0);
    TORCH_CHECK((int)out.size(0) == M, "out rows must match qb rows");
    TORCH_CHECK((int)out.size(1) == N, "out cols must match N");
    int K = (int)qb.size(1) / FQ_Q8_1_BYTES * FQ_Q8_1_GROUP;
    TORCH_CHECK(K % 32 == 0, "K must be a multiple of 32");
    TORCH_CHECK((int)packed.size(1) == K / 2, "packed width must be K/2");
    TORCH_CHECK((int)scales.size(1) == K / 16, "scales width must be K/16");
    int64_t pstride = (int64_t)(K / 2);
    int64_t sstride = (int64_t)(K / 16);
    int64_t qb_stride = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    TORCH_CHECK(M >= 1 && M <= 16, "multi-row NVFP4 GEMV covers M = 1..16");
    int nt = fq_q8_nt(K);
    at::cuda::CUDAGuard guard(qb.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto launch = [&](auto* op)
    {
        using OT = std::decay_t<decltype(*op)>;
        const uint8_t* aq = qb.data_ptr<uint8_t>();
        const uint8_t* pk = packed.data_ptr<uint8_t>();
        const uint8_t* sc = scales.data_ptr<uint8_t>();
        const float gl = (float)global_scale;
#if !defined(__HIPCC__)
        static const bool use_mma = at::cuda::getCurrentDeviceProperties()->major >= 8;
        constexpr int mma_min = 2;
        if (use_mma && M >= mma_min && M <= 16 && (K % 128) == 0 && (pstride & 3) == 0 && (sstride & 3) == 0 &&
            ((uintptr_t)pk & 3) == 0 && ((uintptr_t)sc & 3) == 0)
        {
            int n_blks = (N + 15) >> 4;
            if (M <= 8)
                fq_gemv_q8_nvfp4_mma_kernel<OT, 1><<<n_blks, 32 * FQ_MMA_KW, 0, stream>>>(aq, pk, sc, gl, op, M, N, K, pstride, sstride, qb_stride);
            else
                fq_gemv_q8_nvfp4_mma_kernel<OT, 2><<<n_blks, 32 * FQ_MMA_KW, 0, stream>>>(aq, pk, sc, gl, op, M, N, K, pstride, sstride, qb_stride);
            return;
        }
#endif
        if (M >= 1 && M <= 4)                                         // decode / verify: R weight rows per block, NC activation rows (one activation read for R rows)
        {
#if defined(__HIPCC__)
            constexpr int rsel = 4;                                   // ROCm: R=4 best of 4/8/16 (gfx1151 202048 239 GB/s)
#else
            constexpr int rsel = 0;                                   // CUDA: no gain at R=4 (RTX 3090 gate, bit-equal)
#endif
            if (rsel >= 2 && N >= 2)
            {
                const int rt = std::max(nt, 224);                     // short rows: more lanes than chunks, same sums (gfx1151 6656 x 4096: 105 -> 80 us)
#define FQ_NV4_R_CASE(NC_, R_) case NC_ * 100 + R_: fq_gemv_q8_nvfp4_r_kernel<OT, NC_, R_><<<(N + R_ - 1) / R_, rt, (size_t)NC_ * R_ * rt * sizeof(float), stream>>>(aq, pk, sc, gl, op, N, K, pstride, sstride, qb_stride); return;
#define FQ_NV4_R_ROW(NC_) switch (rsel) { default: FQ_NV4_R_CASE(NC_, 4) }
                switch (M)
                {
                    case 1: FQ_NV4_R_ROW(1)
                    case 2: FQ_NV4_R_ROW(2)
                    case 3: FQ_NV4_R_ROW(3)
                    default: FQ_NV4_R_ROW(4)
                }
#undef FQ_NV4_R_ROW
#undef FQ_NV4_R_CASE
            }
        }
#define FQ_NV_VQ_CASE(T_) case T_: fq_gemv_q8_nvfp4_kernel<OT, T_><<<N, nt, 128 + (size_t)T_ * nt * sizeof(float), stream>>>(aq, pk, sc, gl, op, N, K, pstride, sstride, qb_stride); break;
        switch (M)
        {
            FQ_NV_VQ_CASE(1) FQ_NV_VQ_CASE(2) FQ_NV_VQ_CASE(3) FQ_NV_VQ_CASE(4)
            FQ_NV_VQ_CASE(5) FQ_NV_VQ_CASE(6) FQ_NV_VQ_CASE(7) FQ_NV_VQ_CASE(8)
            FQ_NV_VQ_CASE(9) FQ_NV_VQ_CASE(10) FQ_NV_VQ_CASE(11) FQ_NV_VQ_CASE(12)
            FQ_NV_VQ_CASE(13) FQ_NV_VQ_CASE(14) FQ_NV_VQ_CASE(15) FQ_NV_VQ_CASE(16)
        }
#undef FQ_NV_VQ_CASE
    };
    if (out.dtype() == torch::kHalf)
        launch(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else
        launch(out.data_ptr<float>());
}

// q8_1-activation Q8_0 decode GEMV. Same contract as above.
void fq_gemv_q8_0_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    TORCH_CHECK(qb.is_cuda() && packed.is_cuda() && out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(qb.is_contiguous() && packed.is_contiguous() && out.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(out.dtype() == torch::kHalf || out.dtype() == torch::kFloat,
                "out must be half or float");
    TORCH_CHECK_DIM(qb, 2);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DIM(out, 2);
    int M = (int)qb.size(0);
    int N = (int)packed.size(0);
    TORCH_CHECK((int)out.size(0) == M, "out rows must match qb rows");
    TORCH_CHECK((int)out.size(1) == N, "out cols must match N");
    TORCH_CHECK_SIZE(packed, 2, FQ_Q8_0_BYTES);
    int nb = (int)packed.size(1);
    int K = nb * FQ_Q8_0_GROUP;
    TORCH_CHECK((int)qb.size(1) == (K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES, "qb width must match K");
    int64_t pstride = (int64_t)nb * FQ_Q8_0_BYTES;
    int64_t qb_stride = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    at::cuda::CUDAGuard guard(qb.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto launch = [&](auto* op)
    {
        using OT = std::decay_t<decltype(*op)>;
#if !defined(__HIPCC__)
        static const bool use_mma = at::cuda::getCurrentDeviceProperties()->major >= 8;
        constexpr int mma_min = 5;
        if (use_mma && M >= mma_min && M <= 16 && (nb & 1) == 0 && (pstride & 3) == 0 && ((uintptr_t)packed.data_ptr<uint8_t>() & 3) == 0)
        {
            int n_blks = (N + 15) >> 4;
            const uint8_t* aq = qb.data_ptr<uint8_t>();
            const uint8_t* pk = packed.data_ptr<uint8_t>();
            if (M <= 8)
                fq_gemv_q8_q8_mma_kernel<OT, 1><<<n_blks, 32 * FQ_MMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
            else
                fq_gemv_q8_q8_mma_kernel<OT, 2><<<n_blks, 32 * FQ_MMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
            return;
        }
#endif
        const uint8_t* aq = qb.data_ptr<uint8_t>();
        const uint8_t* pk = packed.data_ptr<uint8_t>();
        for (int m0 = 0; m0 < M; m0 += 8)                    // rows past 8 (no tensor-core path): further launches of 8, each row unchanged
        {
            const int mc = std::min(8, M - m0);
            const uint8_t* aqm = aq + (int64_t)m0 * qb_stride;
            OT* om = op + (int64_t)m0 * N;
#define FQ_Q8_VQ_CASE(T_) case T_: fq_gemv_q8_q8_vq_kernel<OT, T_><<<N, 128, 0, stream>>>(aqm, pk, om, N, K, pstride, qb_stride); break;
            switch (mc)
            {
                FQ_Q8_VQ_CASE(1) FQ_Q8_VQ_CASE(2) FQ_Q8_VQ_CASE(3) FQ_Q8_VQ_CASE(4)
                FQ_Q8_VQ_CASE(5) FQ_Q8_VQ_CASE(6) FQ_Q8_VQ_CASE(7) FQ_Q8_VQ_CASE(8)
            }
#undef FQ_Q8_VQ_CASE
        }
    };
    if (out.dtype() == torch::kHalf)
        launch(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else
        launch(out.data_ptr<float>());
}

// q8_1-activation IQ2_XXS decode GEMV. x is quantized by the caller into
// qb (fq_quant_q8_1_rows); out is half or float [M, N].
void fq_gemv_iq2_xxs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    TORCH_CHECK(qb.is_cuda() && packed.is_cuda() && out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(qb.is_contiguous() && packed.is_contiguous() && out.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(out.dtype() == torch::kHalf || out.dtype() == torch::kFloat,
                "out must be half or float");
    TORCH_CHECK_DIM(qb, 2);
    TORCH_CHECK_DIM(packed, 3);
    TORCH_CHECK_DIM(out, 2);
    int M = (int)qb.size(0);
    int N = (int)packed.size(0);
    TORCH_CHECK((int)out.size(0) == M, "out rows must match qb rows");
    TORCH_CHECK((int)out.size(1) == N, "out cols must match N");
    TORCH_CHECK_SIZE(packed, 2, FQ_IQ2_XXS_BYTES);
    int nb = (int)packed.size(1);
    int K = nb * FQ_IQ2_XXS_GROUP;
    TORCH_CHECK((int)qb.size(1) == (K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES, "qb width must match K");
    int64_t pstride = (int64_t)nb * FQ_IQ2_XXS_BYTES;
    int64_t qb_stride = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    int nchunks = K / 32;
    int nt = fq_q8_nt_iq2(K);
    bool v2 = fq_use_q8v2() || K > 8192;
    size_t shmem = v2 ? (size_t)nt * sizeof(float)
                      : (size_t)nb * 16 * sizeof(uint32_t) + 256 * sizeof(uint32_t) +
                        (size_t)nt * sizeof(float);
    at::cuda::CUDAGuard guard(qb.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto launch = [&](auto* op)
    {
        if (v2)
            fq_gemv_q8_iq2_kernel<std::decay_t<decltype(*op)>, true> <<<M * N, nt, shmem, stream>>>(
                qb.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(),
                op, M, N, K, pstride, qb_stride);
        else
            fq_gemv_q8_iq2_kernel<std::decay_t<decltype(*op)>, false> <<<M * N, nt, shmem, stream>>>(
                qb.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(),
                op, M, N, K, pstride, qb_stride);
    };
    if (out.dtype() == torch::kHalf)
        launch(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else
        launch(out.data_ptr<float>());
}
