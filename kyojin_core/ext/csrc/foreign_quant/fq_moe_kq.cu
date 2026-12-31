// Grouped decode MoE with q8_1 activations for K-quant/IQ4_XS experts
// same (slot, tile) grid as fq_moe_q8.cu (one 256-thread
// block per (slot s, 8-row tile t), gate+up + down + fold launches) but the
// KQ/IQ4_XS integer-dp4a dots (fq_dot_*_q8 in fq_gemv.cuh) and a SwiGLU
// epilogue (MiniCPM MoE is SwiGLU, unlike Bolt's gateless latent MoE).
// h [1, K] is quantized once; the [S, I] act scratch is quantized per slot
// row for the down dots. FMT selects the dot (0 = Q4_K, 1 = Q5_K,
// 2 = Q6_K, 3 = IQ4_XS). Portable (no PTX/shuffles).
#include <cuda_fp16.h>
#include <cstdlib>
#include <map>
#include <type_traits>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../port.cuh"
#include "fq_gemv.cuh"
#include "fq_gemv_iq.cuh"
#include "fq_api.h"

namespace {

// the expert hidden is stored saturated: an overflowing product is +-65504, never inf
__device__ __forceinline__ float fq_sat16(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }

// Up+gate kernel: block (s, t) computes up to 8 gate rows and 8 up rows of
// expert sel[s] against the pre-quantized h (aqb, one row), SwiGLU epilogue
// (silu(gate) * up, torch half path) into act[s]. Lane mapping: group grp
// owns output n; lane l takes sub-chunks round-robin (the dot's (lane, 32)
// split), 32 partials reduce in shared.
template <int FMT>
__device__ __forceinline__ float fq_dot_fmt_q8(const uint8_t* r, const uint8_t* aq, int K, int lane)
{
    if constexpr (FMT == 0) return fq_dot_q4_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 1) return fq_dot_q5_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 2) return fq_dot_q6_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 3) return fq_dot_iq4_xs_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 4) return fq_dot_q3_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 5) return fq_dot_q2_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 6) return fq_dot_iq2_xs_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 7) return fq_dot_iq2_s_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 8) return fq_dot_iq3_xxs_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 9) return fq_dot_iq3_s_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 10) return fq_dot_iq1_m_q8(r, aq, K, lane, FQ_GEMV_LANES);
    else if constexpr (FMT == 11) return fq_dot_iq2_xxs_q8_mt1(r, aq, K, lane, FQ_GEMV_LANES);
    else return fq_dot_iq4_nl_q8(r, aq, K, lane, FQ_GEMV_LANES);
}

__device__ __forceinline__ float fq_dot_fmt_q8_rt(int fmt, const uint8_t* r, const uint8_t* aq, int K, int lane)
{
    switch (fmt)
    {
        case 0:  return fq_dot_q4_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 1:  return fq_dot_q5_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 2:  return fq_dot_q6_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 3:  return fq_dot_iq4_xs_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 4:  return fq_dot_q3_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 5:  return fq_dot_q2_k_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 6:  return fq_dot_iq2_xs_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 7:  return fq_dot_iq2_s_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 8:  return fq_dot_iq3_xxs_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 9:  return fq_dot_iq3_s_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 10: return fq_dot_iq1_m_q8(r, aq, K, lane, FQ_GEMV_LANES);
        case 11: return fq_dot_iq2_xxs_q8_mt1(r, aq, K, lane, FQ_GEMV_LANES);
        default: return fq_dot_iq4_nl_q8(r, aq, K, lane, FQ_GEMV_LANES);
    }
}

// Runtime-format fallback kernels for heterogeneous mixed-quant (FG != FU) combinations without F^3 template explosion.
__global__ void fq_moe_kq_upgate_rt_kernel(int fg, int fu,
                                           const uint8_t* __restrict__ aqb,
                                           const int64_t* __restrict__ sel,
                                           const uint8_t* const* __restrict__ gate_bases,
                                           const uint8_t* const* __restrict__ up_bases,
                                           int64_t gate_stride,
                                           int64_t up_stride,
                                           int64_t qb_stride,
                                           __half* __restrict__ act,
                                           int S, int I, int K, int E, int ntiles_u, int topk,
                                           float clamp_lim)
{
    int b = blockIdx.x;
    int s = b / ntiles_u;
    int t = b % ntiles_u;
    int grp = threadIdx.x / FQ_GEMV_LANES;
    int lane = threadIdx.x % FQ_GEMV_LANES;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    int n = t * FQ_GEMV_OUT_PER_BLOCK + grp;
    const uint8_t* aq = aqb + (int64_t)(s / topk) * qb_stride;
    extern __shared__ float red[];
    float g = 0.0f, u = 0.0f;
    if (n < I)
    {
        g = fq_dot_fmt_q8_rt(fg, gate_bases[e] + (int64_t)n * gate_stride, aq, K, lane);
        u = fq_dot_fmt_q8_rt(fu, up_bases[e] + (int64_t)n * up_stride, aq, K, lane);
    }
    red[2 * threadIdx.x] = g;
    red[2 * threadIdx.x + 1] = u;
    __syncthreads();
    if (n < I && lane == 0)
    {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; l++)
        {
            sg = __fadd_rn(sg, red[(grp * 32 + l) * 2]);
            su = __fadd_rn(su, red[(grp * 32 + l) * 2 + 1]);
        }
        float gh = __half2float(__float2half_rn(fq_sat16(sg)));
        float uh = __half2float(__float2half_rn(fq_sat16(su)));
        if (clamp_lim > 0.0f)
        {
            if (gh > clamp_lim) gh = clamp_lim;
            if (uh > clamp_lim) uh = clamp_lim;
            else if (uh < -clamp_lim) uh = -clamp_lim;
        }
        float sig = 1.0f / (1.0f + expf(-gh));
        act[(int64_t)s * I + n] = __float2half_rn(fq_sat16(sig * gh * uh));
    }
}

__global__ void fq_moe_kq_down_rt_kernel(int fd,
                                         const uint8_t* __restrict__ aqb,
                                         int64_t qb_stride,
                                         const int64_t* __restrict__ sel,
                                         const uint8_t* __restrict__ const* down_bases,
                                         int64_t down_stride,
                                         float* __restrict__ partial,
                                         int S, int I, int K, int E, int ntiles_d)
{
    int b = blockIdx.x;
    int s = b / ntiles_d;
    int t = b % ntiles_d;
    int grp = threadIdx.x / FQ_GEMV_LANES;
    int lane = threadIdx.x % FQ_GEMV_LANES;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    int n = t * FQ_GEMV_OUT_PER_BLOCK + grp;
    extern __shared__ float red[];
    float p = 0.0f;
    if (n < K)
        p = fq_dot_fmt_q8_rt(fd, down_bases[e] + (int64_t)n * down_stride, aqb + (int64_t)s * qb_stride, I, lane);
    red[threadIdx.x] = p;
    __syncthreads();
    if (n < K && lane == 0)
    {
        float sp = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; l++)
            sp = __fadd_rn(sp, red[grp * 32 + l]);
        partial[(int64_t)s * K + n] = sp;
    }
}

// FG / FU: gate and up may be stored in different formats (Q3_K_M: gate Q3_K, up Q4_K).
template <int FG, int FU>
__global__ void fq_moe_kq_upgate_kernel(const uint8_t* __restrict__ aqb,
                                        const int64_t* __restrict__ sel,
                                        const uint8_t* const* __restrict__ gate_bases,
                                        const uint8_t* const* __restrict__ up_bases,
                                        int64_t gate_stride,
                                        int64_t up_stride,
                                        int64_t qb_stride,
                                        __half* __restrict__ act,
                                        int S, int I, int K, int E, int ntiles_u, int topk,
                                        float clamp_lim)
{
    int b = blockIdx.x;
    int s = b / ntiles_u;
    int t = b % ntiles_u;
    int grp = threadIdx.x / FQ_GEMV_LANES;
    int lane = threadIdx.x % FQ_GEMV_LANES;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    int n = t * FQ_GEMV_OUT_PER_BLOCK + grp;
    const uint8_t* aq = aqb + (int64_t)(s / topk) * qb_stride;   // assignment s = row * topk + j reads h row s / topk

    extern __shared__ float red[];

    float g = 0.0f, u = 0.0f;
    if (n < I)
    {
        const uint8_t* gr = gate_bases[e] + (int64_t)n * gate_stride;
        const uint8_t* ur = up_bases[e] + (int64_t)n * up_stride;
        g = fq_dot_fmt_q8<FG>(gr, aq, K, lane);
        u = fq_dot_fmt_q8<FU>(ur, aq, K, lane);
    }
    // Two reductions in one shared row: red[2*tid] = g, red[2*tid+1] = u.
    red[2 * threadIdx.x] = g;
    red[2 * threadIdx.x + 1] = u;
    __syncthreads();
    if (n < I && lane == 0)
    {
        float sg = 0.0f, su = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; l++)
        {
            sg = __fadd_rn(sg, red[(grp * 32 + l) * 2]);
            su = __fadd_rn(su, red[(grp * 32 + l) * 2 + 1]);
        }
        // Torch half path: g/u round to half (Linear out_dtype = half),
        // optional swiglu_clamp (min(g, lim), clamp(u, -lim, lim)), silu in float, product back to half.
        float gh = __half2float(__float2half_rn(fq_sat16(sg)));
        float uh = __half2float(__float2half_rn(fq_sat16(su)));
        if (clamp_lim > 0.0f)
        {
            if (gh > clamp_lim) gh = clamp_lim;
            if (uh > clamp_lim) uh = clamp_lim;
            else if (uh < -clamp_lim) uh = -clamp_lim;
        }
        float sig = 1.0f / (1.0f + expf(-gh));
        act[(int64_t)s * I + n] = __float2half_rn(fq_sat16(sig * gh * uh));
    }
}

// Down kernel: block (s, t) dots down[sel[s]] rows against the
// pre-quantized act row s into partial[s]. Same lane split as above.
template <int FMT>
__global__ void fq_moe_kq_down_kernel(const uint8_t* __restrict__ aqb,
                                      int64_t qb_stride,
                                      const int64_t* __restrict__ sel,
                                      const uint8_t* __restrict__ const* down_bases,
                                      int64_t down_stride,
                                      float* __restrict__ partial,
                                      int S, int I, int K, int E, int ntiles_d)
{
    int b = blockIdx.x;
    int s = b / ntiles_d;
    int t = b % ntiles_d;
    int grp = threadIdx.x / FQ_GEMV_LANES;
    int lane = threadIdx.x % FQ_GEMV_LANES;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    int n = t * FQ_GEMV_OUT_PER_BLOCK + grp;

    extern __shared__ float red[];

    float p = 0.0f;
    if (n < K)
    {
        const uint8_t* dr = down_bases[e] + (int64_t)n * down_stride;
        const uint8_t* aq = aqb + (int64_t)s * qb_stride;
        if constexpr (FMT == 0)
            p = fq_dot_q4_k_q8(dr, aq, I, lane, FQ_GEMV_LANES);
        else if constexpr (FMT == 1)
            p = fq_dot_q5_k_q8(dr, aq, I, lane, FQ_GEMV_LANES);
        else if constexpr (FMT == 2)
            p = fq_dot_q6_k_q8(dr, aq, I, lane, FQ_GEMV_LANES);
        else if constexpr (FMT == 3)
            p = fq_dot_iq4_xs_q8(dr, aq, I, lane, FQ_GEMV_LANES);
        else
            p = fq_dot_q3_k_q8(dr, aq, I, lane, FQ_GEMV_LANES);
    }
    red[threadIdx.x] = p;
    __syncthreads();
    if (n < K && lane == 0)
    {
        float sp = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; l++)
            sp = __fadd_rn(sp, red[grp * 32 + l]);
        partial[(int64_t)s * K + n] = sp;
    }
}


// ---- Multi-row form (decode): one block per (slot, NR output rows), the K-quant multi-row dots (fq_dot_*_q8_mt<1, NR>, the Q3_K one reads each
// weight byte once as 64-element work items) with a warp-shuffle block reduction. The row-per-8-lane-group grid above reads 16 elements per lane
// step with a 32-term serial smem sum per row; a Hy4-size expert row is only 3 sub-chunks per lane, so that tail and the per-row launch were the cost.
template <int R>
__device__ __forceinline__ void fq_moe_reduce_partials(float (&acc)[R], float* red, int tid, int nt)
{
    const int nw = nt >> 5;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int r = 0; r < R; r++)
    {
        float v = acc[r];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            v += PORT_SHFL_XOR(v, o);
        if (lane == 0)
            red[r * nw + warp] = v;
    }
}

template <int FMT, int NR>
__device__ __forceinline__ void fq_moe_dot_mt1(const uint8_t* wr, int64_t stride, int nv, const uint8_t* aq, int K, int tid, int nt, float (&acc)[NR])
{
    if constexpr (FMT == 0)
        fq_dot_q4_k_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 1)
        fq_dot_q5_k_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 2)
        fq_dot_q6_k_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 3)
        fq_dot_iq4_xs_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 4)
        fq_dot_q3_k_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 5)
        fq_dot_q2_k_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 6)
        fq_dot_iq2_xs_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 7)
        fq_dot_iq2_s_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 8)
        fq_dot_iq3_xxs_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 9)
        fq_dot_iq3_s_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 10)
        fq_dot_iq1_m_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else if constexpr (FMT == 11)
        fq_dot_iq2_xxs_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
    else
        fq_dot_iq4_nl_q8_mt<1, NR>(wr, stride, nv, aq, 0, K, tid, nt, acc);
}

template <int FMT, int NR>
__global__ void fq_moe_kq_upgate_mr_kernel(const uint8_t* __restrict__ aqb, const int64_t* __restrict__ sel,
                                           const uint8_t* const* __restrict__ gate_bases, const uint8_t* const* __restrict__ up_bases,
                                           int64_t gate_stride, int64_t up_stride, int64_t qb_stride, __half* __restrict__ act,
                                           int S, int I, int K, int E, int ntiles_u, int topk, float clamp_lim)
{
    const int s = blockIdx.x / ntiles_u;
    const int n0 = (blockIdx.x % ntiles_u) * NR;
    const int nv = I - n0 < NR ? I - n0 : NR;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    const uint8_t* aq = aqb + (int64_t)(s / topk) * qb_stride;
    extern __shared__ float red[];
    float ag[NR], au[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++)
    {
        ag[r] = 0.0f;
        au[r] = 0.0f;
    }
    fq_moe_dot_mt1<FMT, NR>(gate_bases[e] + (int64_t)n0 * gate_stride, gate_stride, nv, aq, K, tid, nt, ag);
    fq_moe_dot_mt1<FMT, NR>(up_bases[e] + (int64_t)n0 * up_stride, up_stride, nv, aq, K, tid, nt, au);
    const int nw = nt >> 5;
    fq_moe_reduce_partials<NR>(ag, red, tid, nt);
    fq_moe_reduce_partials<NR>(au, red + NR * nw, tid, nt);
    __syncthreads();
    if (tid < nv)
    {
        float sg = red[tid * nw], su = red[(NR + tid) * nw];
        for (int l = 1; l < nw; l++)
        {
            sg = __fadd_rn(sg, red[tid * nw + l]);
            su = __fadd_rn(su, red[(NR + tid) * nw + l]);
        }
        float gh = __half2float(__float2half_rn(fq_sat16(sg)));
        float uh = __half2float(__float2half_rn(fq_sat16(su)));
        if (clamp_lim > 0.0f)
        {
            if (gh > clamp_lim) gh = clamp_lim;
            if (uh > clamp_lim) uh = clamp_lim;
            else if (uh < -clamp_lim) uh = -clamp_lim;
        }
        float sig = 1.0f / (1.0f + expf(-gh));
        act[(int64_t)s * I + n0 + tid] = __float2half_rn(fq_sat16(sig * gh * uh));
    }
}

template <int FMT, int NR>
__global__ void fq_moe_kq_down_mr_kernel(const uint8_t* __restrict__ aqb, int64_t qb_stride, const int64_t* __restrict__ sel,
                                         const uint8_t* __restrict__ const* down_bases, int64_t down_stride, float* __restrict__ partial,
                                         int S, int I, int K, int E, int ntiles_d)
{
    const int s = blockIdx.x / ntiles_d;
    const int n0 = (blockIdx.x % ntiles_d) * NR;
    const int nv = K - n0 < NR ? K - n0 : NR;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    int64_t e = sel[s];
    e = (e < 0 || e >= E) ? 0 : e;
    extern __shared__ float red[];
    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; r++)
        acc[r] = 0.0f;
    fq_moe_dot_mt1<FMT, NR>(down_bases[e] + (int64_t)n0 * down_stride, down_stride, nv, aqb + (int64_t)s * qb_stride, I, tid, nt, acc);
    const int nw = nt >> 5;
    fq_moe_reduce_partials<NR>(acc, red, tid, nt);
    __syncthreads();
    if (tid < nv)
    {
        float sp = red[tid * nw];
        for (int l = 1; l < nw; l++)
            sp = __fadd_rn(sp, red[tid * nw + l]);
        partial[(int64_t)s * K + n0 + tid] = sp;
    }
}

static inline int fq_moe_mr_nt(int K, int fmt)
{
    const int sub = (fmt == 4 || fmt == 5) ? 64 : (fmt >= 6 ? 32 : 16);
    const int nunit = K / sub;
    return nunit >= 256 ? 256 : ((nunit + 31) / 32) * 32;
}

// 4 output rows per block of the multi-row MoE kernels. 3090 (Hy4 shape, 1/2/4 rows, us): Q3_K+Q4_K NR 4 56/98/185, NR 8 60/105/186; Q4_K NR 4 67/119/247, NR 8 70/121/217;
// 8-lane-group kernels 107/203/394, 84/155/294. gfx1151: Q4_K NR 4 174/321/610 vs NR 8 188/357/678 vs 170/321/617; Q3_K+Q4_K NR 4 162/294/558, NR 8 199/349/664
}  // namespace

// Weighted fold (same as fq_moe_q8.cu's): out[k] = sum_s w[s]*partial[s,k].
__global__ void fq_moe_kq_combine_kernel(const float* __restrict__ partial,
                                         const __half* __restrict__ wts,
                                         float* __restrict__ out, int S, int K)
{
    // blockIdx.y = row r: its S = topk assignments are partial[r*S .. r*S+S), weights wts[r*S ..)
    partial += (int64_t)blockIdx.y * S * K;
    wts += (int64_t)blockIdx.y * S;
    out += (int64_t)blockIdx.y * K;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < K; k += gridDim.x * blockDim.x)
    {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 32; s++)
        {
            if (s < S)
                acc = __fadd_rn(acc, __fmul_rn(partial[(int64_t)s * K + k],
                                              __half2float(wts[s])));
        }
    out[k] = acc;
    }
}

template <int FMT_G, int FMT_U, int FMT_D>
static void fq_moe_kq_grouped_launch3(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                                     torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                                     torch::Tensor down_ptrs,
                                     int64_t gate_stride, int64_t up_stride,
                                     int64_t down_stride, int64_t block_bytes,  // block_bytes = down's format
                                     torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    int K = (int)h.size(1);
    int R = (int)h.size(0);
    int S = (int)sel.numel();   // R rows x topk picks, assignment s = row * topk + j
    int topk = S / R;
    TORCH_CHECK(S % R == 0 && R >= 1 && topk <= 32, "fq_moe_kq: sel must be R x topk with topk <= 32");
    TORCH_CHECK_DTYPE(h, kHalf);
    int E = (int)up_ptrs.numel();
    // I from the down row stride (down rows are I-wide, like Bolt's
    // derivation from down_stride).
    int I = (int)(down_stride / block_bytes) * FQ_Q4_K_GROUP;
    at::cuda::CUDAGuard guard(h.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    int ntiles_u = (I + FQ_GEMV_OUT_PER_BLOCK - 1) / FQ_GEMV_OUT_PER_BLOCK;
    int ntiles_d = (K + FQ_GEMV_OUT_PER_BLOCK - 1) / FQ_GEMV_OUT_PER_BLOCK;
    torch::Tensor qb_h = fq_q8_scratch(h.get_device(), R, K);
    fq_quant_q8_1_rows(h, qb_h);
    int64_t qb_stride_h = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    static thread_local std::map<std::tuple<int, int, int>, torch::Tensor> act_cache;
    auto key = std::make_tuple((int)h.get_device(), S, I);
    auto it = act_cache.find(key);
    torch::Tensor act;
    if (it != act_cache.end())
        act = it->second;
    else
    {
        act = torch::empty({S, I}, torch::dtype(torch::kHalf).device(h.device()));
        act_cache[key] = act;
    }
    // IQ4_XS stays on the 8-lane-group kernels: its multi-row dot runs 31% of the 256 GB/s floor on gfx1151 (R=1..4) vs 56-57% there
    if (FMT_G == FMT_U && FMT_G != 3 && FMT_D != 3 && K % 256 == 0 && I % 256 == 0)
    {
        {
            constexpr int NR = 4;
            const int ntu = (I + NR - 1) / NR, ntd = (K + NR - 1) / NR;
            const int ntA = fq_moe_mr_nt(K, FMT_G), ntB = fq_moe_mr_nt(I, FMT_D);
            fq_moe_kq_upgate_mr_kernel<FMT_G, NR><<<S * ntu, ntA, (size_t)2 * NR * (ntA >> 5) * sizeof(float), stream>>>(
                qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(),
                reinterpret_cast<const uint8_t* const*>(gate_ptrs.data_ptr<int64_t>()),
                reinterpret_cast<const uint8_t* const*>(up_ptrs.data_ptr<int64_t>()),
                gate_stride, up_stride, qb_stride_h, reinterpret_cast<__half*>(act.data_ptr<at::Half>()), S, I, K, E, ntu, topk, clamp_lim);
            torch::Tensor qb_a = fq_q8_scratch(h.get_device(), S, I);
            fq_quant_q8_1_rows(act, qb_a);
            fq_moe_kq_down_mr_kernel<FMT_D, NR><<<S * ntd, ntB, (size_t)NR * (ntB >> 5) * sizeof(float), stream>>>(
                qb_a.data_ptr<uint8_t>(), (int64_t)(I / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES, sel.data_ptr<int64_t>(),
                reinterpret_cast<const uint8_t* const*>(down_ptrs.data_ptr<int64_t>()), down_stride, partial.data_ptr<float>(), S, I, K, E, ntd);
        }
    }
    else
    {
    // Up+gate: 2 floats per thread in shared (g and u side by side).
        size_t shmem_u = (size_t)FQ_GEMV_THREADS * 2 * sizeof(float);
        fq_moe_kq_upgate_kernel<FMT_G, FMT_U><<<S * ntiles_u, FQ_GEMV_THREADS, shmem_u, stream>>>(
            qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(),
            reinterpret_cast<const uint8_t* const*>(gate_ptrs.data_ptr<int64_t>()),
            reinterpret_cast<const uint8_t* const*>(up_ptrs.data_ptr<int64_t>()),
            gate_stride, up_stride, qb_stride_h,
            reinterpret_cast<__half*>(act.data_ptr<at::Half>()),
            S, I, K, E, ntiles_u, topk, clamp_lim);
        torch::Tensor qb_act = fq_q8_scratch(h.get_device(), S, I);
        fq_quant_q8_1_rows(act, qb_act);
        int64_t qb_stride_a = (int64_t)(I / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
        size_t shmem_d = (size_t)FQ_GEMV_THREADS * sizeof(float);
        fq_moe_kq_down_kernel<FMT_D><<<S * ntiles_d, FQ_GEMV_THREADS, shmem_d, stream>>>(
            qb_act.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(),
            reinterpret_cast<const uint8_t* const*>(down_ptrs.data_ptr<int64_t>()),
            down_stride, partial.data_ptr<float>(), S, I, K, E, ntiles_d);
}
    int nblocks = (K + 255) / 256;
    fq_moe_kq_combine_kernel<<<dim3(nblocks, R), 256, 0, stream>>>(
        partial.data_ptr<float>(),
        reinterpret_cast<const __half*>(wts.data_ptr<at::Half>()),
        out.data_ptr<float>(), topk, K);
}

template <int FMT_UG, int FMT_D>
static void fq_moe_kq_grouped_launch(torch::Tensor h, torch::Tensor sel, torch::Tensor wts, torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                                     torch::Tensor down_ptrs, int64_t gate_stride, int64_t up_stride, int64_t down_stride, int64_t block_bytes,
                                     torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch3<FMT_UG, FMT_UG, FMT_D>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, block_bytes, partial, out, clamp_lim);
}

void fq_moe_q4k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch<0, 0>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs,
                                gate_stride, up_stride, down_stride,
                                FQ_Q4_K_BYTES, partial, out, clamp_lim);
}

void fq_moe_q5k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch<1, 1>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs,
                                gate_stride, up_stride, down_stride,
                                FQ_Q5_K_BYTES, partial, out, clamp_lim);
}

void fq_moe_q6k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch<2, 2>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs,
                                gate_stride, up_stride, down_stride,
                                FQ_Q6_K_BYTES, partial, out, clamp_lim);
}

void fq_moe_iq4xs_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                             torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                             torch::Tensor down_ptrs,
                             int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                             torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch<3, 3>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs,
                                gate_stride, up_stride, down_stride,
                                FQ_IQ4_XS_BYTES, partial, out, clamp_lim);
}

void fq_moe_q3k_grouped_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                           torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                           torch::Tensor down_ptrs,
                           int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                           torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    fq_moe_kq_grouped_launch<4, 4>(h, sel, wts, gate_ptrs, up_ptrs, down_ptrs,
                                gate_stride, up_stride, down_stride,
                                FQ_Q3_K_BYTES, partial, out, clamp_lim);
}

static const int64_t kFmtBytes[13] = {
    FQ_Q4_K_BYTES, FQ_Q5_K_BYTES, FQ_Q6_K_BYTES, FQ_IQ4_XS_BYTES, FQ_Q3_K_BYTES,
    FQ_Q2_K_BYTES, FQ_IQ2_XS_BYTES, FQ_IQ2_S_BYTES, FQ_IQ3_XXS_BYTES, FQ_IQ3_S_BYTES,
    FQ_IQ1_M_BYTES, FQ_IQ2_XXS_BYTES, FQ_IQ4_NL_BYTES,
};
static const int64_t kFmtGroup[13] = {
    256, 256, 256, 256, 256,
    256, 256, 256, 256, 256,
    256, 256, 32,
};

// Decoupled O(F) launcher for all 13 K/IQ formats (0..12): uses fast NR=4 multi-row kernels
// whenever gate/up match (linear switch on fg) and for down (linear switch on fd), falling back
// to the single runtime-format kernel for heterogeneous gate != up pairs (zero F^3 instantiation).
static void fq_moe_kq_launch_any(int fg, int fu, int fd,
                                 torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                                 torch::Tensor gate_ptrs, torch::Tensor up_ptrs, torch::Tensor down_ptrs,
                                 int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                                 torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    TORCH_CHECK(fg >= 0 && fg < 13 && fu >= 0 && fu < 13 && fd >= 0 && fd < 13, "fq_moe_kq: bad format id");
    int K = (int)h.size(1);
    int R = (int)h.size(0);
    int S = (int)sel.numel();
    int topk = S / R;
    TORCH_CHECK(S % R == 0 && R >= 1 && topk <= 32, "fq_moe_kq: sel must be R x topk with topk <= 32");
    TORCH_CHECK_DTYPE(h, kHalf);
    int E = (int)up_ptrs.numel();
    int I = (int)(down_stride / kFmtBytes[fd]) * (int)kFmtGroup[fd];
    at::cuda::CUDAGuard guard(h.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    torch::Tensor qb_h = fq_q8_scratch(h.get_device(), R, K);
    fq_quant_q8_1_rows(h, qb_h);
    int64_t qb_stride_h = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    static thread_local std::map<std::tuple<int, int, int>, torch::Tensor> act_cache;
    auto key = std::make_tuple((int)h.get_device(), S, I);
    auto it = act_cache.find(key);
    torch::Tensor act;
    if (it != act_cache.end())
        act = it->second;
    else
    {
        act = torch::empty({S, I}, torch::dtype(torch::kHalf).device(h.device()));
        act_cache[key] = act;
    }

    const auto* gp = reinterpret_cast<const uint8_t* const*>(gate_ptrs.data_ptr<int64_t>());
    const auto* up = reinterpret_cast<const uint8_t* const*>(up_ptrs.data_ptr<int64_t>());
    const auto* dp = reinterpret_cast<const uint8_t* const*>(down_ptrs.data_ptr<int64_t>());
    __half* act_p = reinterpret_cast<__half*>(act.data_ptr<at::Half>());

    if (fg == fu && fg != 3 && (K % kFmtGroup[fg]) == 0)
    {
        const int ntu = (I + 3) / 4;
        const int ntA = fq_moe_mr_nt(K, fg);
        const size_t shA = (size_t)2 * 4 * (ntA >> 5) * sizeof(float);
        switch (fg)
        {
            case 0:  { fq_moe_kq_upgate_mr_kernel<0,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 1:  { fq_moe_kq_upgate_mr_kernel<1,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 2:  { fq_moe_kq_upgate_mr_kernel<2,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 4:  { fq_moe_kq_upgate_mr_kernel<4,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 5:  { fq_moe_kq_upgate_mr_kernel<5,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 6:  { fq_moe_kq_upgate_mr_kernel<6,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 7:  { fq_moe_kq_upgate_mr_kernel<7,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 8:  { fq_moe_kq_upgate_mr_kernel<8,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 9:  { fq_moe_kq_upgate_mr_kernel<9,  4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 10: { fq_moe_kq_upgate_mr_kernel<10, 4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            case 11: { fq_moe_kq_upgate_mr_kernel<11, 4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
            default: { fq_moe_kq_upgate_mr_kernel<12, 4><<<S * ntu, ntA, shA, stream>>>(qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up, gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntu, topk, clamp_lim); } break;
        }
    }
    else
    {
        int ntiles_u = (I + FQ_GEMV_OUT_PER_BLOCK - 1) / FQ_GEMV_OUT_PER_BLOCK;
        size_t shmem_u = (size_t)FQ_GEMV_THREADS * 2 * sizeof(float);
        fq_moe_kq_upgate_rt_kernel<<<S * ntiles_u, FQ_GEMV_THREADS, shmem_u, stream>>>(
            fg, fu, qb_h.data_ptr<uint8_t>(), sel.data_ptr<int64_t>(), gp, up,
            gate_stride, up_stride, qb_stride_h, act_p, S, I, K, E, ntiles_u, topk, clamp_lim);
    }

    torch::Tensor qb_a = fq_q8_scratch(h.get_device(), S, I);
    fq_quant_q8_1_rows(act, qb_a);
    int64_t qb_stride_a = (int64_t)(I / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;

    if (fd != 3 && (I % kFmtGroup[fd]) == 0)
    {
        const int ntd = (K + 3) / 4;
        const int ntB = fq_moe_mr_nt(I, fd);
        const size_t shB = (size_t)4 * (ntB >> 5) * sizeof(float);
        switch (fd)
        {
            case 0:  { fq_moe_kq_down_mr_kernel<0,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 1:  { fq_moe_kq_down_mr_kernel<1,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 2:  { fq_moe_kq_down_mr_kernel<2,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 4:  { fq_moe_kq_down_mr_kernel<4,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 5:  { fq_moe_kq_down_mr_kernel<5,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 6:  { fq_moe_kq_down_mr_kernel<6,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 7:  { fq_moe_kq_down_mr_kernel<7,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 8:  { fq_moe_kq_down_mr_kernel<8,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 9:  { fq_moe_kq_down_mr_kernel<9,  4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 10: { fq_moe_kq_down_mr_kernel<10, 4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            case 11: { fq_moe_kq_down_mr_kernel<11, 4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
            default: { fq_moe_kq_down_mr_kernel<12, 4><<<S * ntd, ntB, shB, stream>>>(qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(), dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntd); } break;
        }
    }
    else
    {
        int ntiles_d = (K + FQ_GEMV_OUT_PER_BLOCK - 1) / FQ_GEMV_OUT_PER_BLOCK;
        size_t shmem_d = (size_t)FQ_GEMV_THREADS * sizeof(float);
        fq_moe_kq_down_rt_kernel<<<S * ntiles_d, FQ_GEMV_THREADS, shmem_d, stream>>>(
            fd, qb_a.data_ptr<uint8_t>(), qb_stride_a, sel.data_ptr<int64_t>(),
            dp, down_stride, partial.data_ptr<float>(), S, I, K, E, ntiles_d);
    }

    int nblocks = (K + 255) / 256;
    fq_moe_kq_combine_kernel<<<dim3(nblocks, R), 256, 0, stream>>>(
        partial.data_ptr<float>(),
        reinterpret_cast<const __half*>(wts.data_ptr<at::Half>()),
        out.data_ptr<float>(), topk, K);
}

template <int FU>
static void fq_moe_kq_dispatch_d(int fd, torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                                 torch::Tensor gp, torch::Tensor up, torch::Tensor dp,
                                 int64_t gs, int64_t us, int64_t ds, torch::Tensor partial,
                                 torch::Tensor out, float clamp_lim)
{
    switch (fd)
    {
        case 0: fq_moe_kq_grouped_launch<FU, 0>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[0], partial, out, clamp_lim); break;
        case 1: fq_moe_kq_grouped_launch<FU, 1>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[1], partial, out, clamp_lim); break;
        case 2: fq_moe_kq_grouped_launch<FU, 2>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[2], partial, out, clamp_lim); break;
        case 3: fq_moe_kq_grouped_launch<FU, 3>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[3], partial, out, clamp_lim); break;
        case 4: fq_moe_kq_grouped_launch<FU, 4>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[4], partial, out, clamp_lim); break;
        default: TORCH_CHECK(false, "fq_moe_kq: bad down format ", fd);
    }
}

template <int FG, int FU>
static void fq_moe_kq_dispatch_d2(int fd, torch::Tensor h, torch::Tensor sel, torch::Tensor wts, torch::Tensor gp, torch::Tensor up, torch::Tensor dp,
                                  int64_t gs, int64_t us, int64_t ds, torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    switch (fd)
    {
        case 0: fq_moe_kq_grouped_launch3<FG, FU, 0>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[0], partial, out, clamp_lim); break;
        case 1: fq_moe_kq_grouped_launch3<FG, FU, 1>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[1], partial, out, clamp_lim); break;
        case 2: fq_moe_kq_grouped_launch3<FG, FU, 2>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[2], partial, out, clamp_lim); break;
        case 3: fq_moe_kq_grouped_launch3<FG, FU, 3>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[3], partial, out, clamp_lim); break;
        case 4: fq_moe_kq_grouped_launch3<FG, FU, 4>(h, sel, wts, gp, up, dp, gs, us, ds, kFmtBytes[4], partial, out, clamp_lim); break;
        default: TORCH_CHECK(false, "fq_moe_kq: bad down format ", fd);
    }
}

template <int FG>
static void fq_moe_kq_dispatch_u(int fu, int fd, torch::Tensor h, torch::Tensor sel, torch::Tensor wts, torch::Tensor gp, torch::Tensor up, torch::Tensor dp,
                                 int64_t gs, int64_t us, int64_t ds, torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    switch (fu)
    {
        case 0: fq_moe_kq_dispatch_d2<FG, 0>(fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 1: fq_moe_kq_dispatch_d2<FG, 1>(fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 2: fq_moe_kq_dispatch_d2<FG, 2>(fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 3: fq_moe_kq_dispatch_d2<FG, 3>(fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 4: fq_moe_kq_dispatch_d2<FG, 4>(fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        default: TORCH_CHECK(false, "fq_moe_kq: bad up format ", fu);
    }
}

static void fq_moe_kq_dispatch_gu(int fg, int fu, int fd, torch::Tensor h, torch::Tensor sel, torch::Tensor wts, torch::Tensor gp, torch::Tensor up, torch::Tensor dp,
                                  int64_t gs, int64_t us, int64_t ds, torch::Tensor partial, torch::Tensor out, float clamp_lim)
{
    switch (fg)
    {
        case 0: fq_moe_kq_dispatch_u<0>(fu, fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 1: fq_moe_kq_dispatch_u<1>(fu, fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 2: fq_moe_kq_dispatch_u<2>(fu, fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 3: fq_moe_kq_dispatch_u<3>(fu, fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        case 4: fq_moe_kq_dispatch_u<4>(fu, fd, h, sel, wts, gp, up, dp, gs, us, ds, partial, out, clamp_lim); break;
        default: TORCH_CHECK(false, "fq_moe_kq: bad gate format ", fg);
    }
}

// Mixed per-projection formats (unsloth UD / GSQ-RCO):
// 0 q4_k, 1 q5_k, 2 q6_k, 3 iq4_xs, 4 q3_k, 5 q2_k, 6 iq2_xs, 7 iq2_s, 8 iq3_xxs, 9 iq3_s, 10 iq1_m, 11 iq2_xxs, 12 iq4_nl.
void fq_moe_kq_grouped_mixed_q8(torch::Tensor h, torch::Tensor sel, torch::Tensor wts,
                                torch::Tensor gate_ptrs, torch::Tensor up_ptrs,
                                torch::Tensor down_ptrs,
                                int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                                int64_t fmt_ug, int64_t fmt_down,
                                torch::Tensor partial, torch::Tensor out, float clamp_lim, int64_t fmt_up)
{
    int64_t fu = (fmt_up >= 0) ? fmt_up : fmt_ug;
    if (fmt_ug >= 5 || fu >= 5 || fmt_down >= 5)
    {
        fq_moe_kq_launch_any((int)fmt_ug, (int)fu, (int)fmt_down, h, sel, wts,
                             gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride,
                             partial, out, clamp_lim);
        return;
    }
    if (fmt_up >= 0 && fmt_up != fmt_ug)
    {
        fq_moe_kq_dispatch_gu(fmt_ug, fmt_up, fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim);
        return;
    }
    switch (fmt_ug)
    {
        case 0: fq_moe_kq_dispatch_d<0>((int)fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim); break;
        case 1: fq_moe_kq_dispatch_d<1>((int)fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim); break;
        case 2: fq_moe_kq_dispatch_d<2>((int)fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim); break;
        case 3: fq_moe_kq_dispatch_d<3>((int)fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim); break;
        case 4: fq_moe_kq_dispatch_d<4>((int)fmt_down, h, sel, wts, gate_ptrs, up_ptrs, down_ptrs, gate_stride, up_stride, down_stride, partial, out, clamp_lim); break;
        default: TORCH_CHECK(false, "fq_moe_kq: bad gate/up format ", fmt_ug);
    }
}
