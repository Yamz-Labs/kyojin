// SPDX-License-Identifier: MIT
// Unified CUDA/HIP q8_1-activation decode GEMV kernels for GGUF IQ-quants
// (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M, IQ4_NL) and Q2_K.
// Multi-row / multi-token (MT = 1..8, NR = 1..4) sharing every weight read across
// tokens and every activation load across output rows; warp-shuffle reduction via
// PORT_SHFL_XOR (portable CUDA/HIP, zero PTX).
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../port.cuh"
#include "fq_gemv_iq.cuh"
#include "fq_api.h"

namespace {

template <int R>
__device__ __forceinline__ void fq_iq_reduce_partials(float (&acc)[R], float* red, int tid, int nt)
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

template <int FMT, int MT, int NR>
__device__ __forceinline__ void fq_iq_dot_dispatch(const uint8_t* wr, int64_t wstride, int nv,
                                                   const uint8_t* aqb, int64_t qb_stride,
                                                   int K, int tid, int nt, float* acc)
{
    if constexpr (FMT == 5)       fq_dot_q2_k_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 6)  fq_dot_iq2_xs_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 7)  fq_dot_iq2_s_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 8)  fq_dot_iq3_xxs_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 9)  fq_dot_iq3_s_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 10) fq_dot_iq1_m_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
    else                          fq_dot_iq4_nl_q8_mt<MT, NR>(wr, wstride, nv, aqb, qb_stride, K, tid, nt, acc);
}

template <typename OUT, int FMT, int MT, int NR>
__global__ void fq_gemv_iq_mt_kernel(const uint8_t* __restrict__ aqb,
                                     const uint8_t* __restrict__ packed,
                                     OUT* __restrict__ out,
                                     int N, int K, int64_t packed_stride,
                                     int64_t qb_stride)
{
    int n0 = blockIdx.x * NR;
    int nv = N - n0 < NR ? N - n0 : NR;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    extern __shared__ float red[];

    float acc[NR * MT];
    #pragma unroll
    for (int r = 0; r < NR * MT; r++)
        acc[r] = 0.0f;

    fq_iq_dot_dispatch<FMT, MT, NR>(packed + (int64_t)n0 * packed_stride, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    fq_iq_reduce_partials<NR * MT>(acc, red, tid, nt);
    __syncthreads();

    const int nw = nt >> 5;
    for (int q = tid; q < NR * MT; q += nt)
    {
        if (q / MT >= nv)
            continue;
        const float* rr = red + q * nw;
        float s = rr[0];
        for (int l = 1; l < nw; l++)
            s = __fadd_rn(s, rr[l]);
        const int64_t o = (int64_t)(q % MT) * N + n0 + q / MT;
        if constexpr (std::is_same<OUT, __half>::value)
            out[o] = __float2half_rn(s);
        else
            out[o] = s;
    }
}

static inline int fq_iq_nt(int K, int sub)
{
    int nsub = K / sub;
    return nsub >= 256 ? 256 : ((nsub + 31) / 32) * 32;
}

template <int FMT, int SUB, int64_t GRP, int64_t BB>
static void fq_gemv_iq_launch(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    TORCH_CHECK(qb.is_cuda() && packed.is_cuda() && out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(qb.is_contiguous() && packed.is_contiguous() && out.is_contiguous(), "tensors must be contiguous");
    TORCH_CHECK(out.dtype() == torch::kHalf || out.dtype() == torch::kFloat, "out must be half or float");
    TORCH_CHECK_DIM(qb, 2);
    TORCH_CHECK(packed.dim() == 2 || packed.dim() == 3, "packed must be 2D or 3D");
    TORCH_CHECK_DIM(out, 2);
    int M = (int)qb.size(0);
    int N = (int)packed.size(0);
    TORCH_CHECK((int)out.size(0) == M && (int)out.size(1) == N, "out shape mismatch");
    if (M == 0 || N == 0) return;
    TORCH_CHECK(qb.size(1) % FQ_Q8_1_BYTES == 0, "qb width must be a multiple of FQ_Q8_1_BYTES");
    int K = (int)(qb.size(1) / FQ_Q8_1_BYTES) * FQ_Q8_1_GROUP;
    TORCH_CHECK(K > 0 && K % GRP == 0 && K % SUB == 0, "K alignment mismatch");
    int64_t pstride = (int64_t)(K / GRP) * BB;
    if (packed.dim() == 3) {
        TORCH_CHECK(packed.size(1) * packed.size(2) == pstride, "packed width mismatch");
    } else {
        TORCH_CHECK(packed.size(1) == pstride, "packed width mismatch");
    }
    int64_t qb_stride = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    int nt = fq_iq_nt(K, SUB);
    at::cuda::CUDAGuard guard(qb.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    // Chunk M in slices of <= 8 rows so M=1..16 all use the weight-sharing multi-token path
    // with bounded register pressure (NR=4 for M<=2, NR=2 for M=3..4, NR=1 for M=5..8).
    auto run_typed = [&](auto* op)
    {
        using OT = std::decay_t<decltype(*op)>;
        const uint8_t* aq_base = qb.data_ptr<uint8_t>();
        const uint8_t* pk = packed.data_ptr<uint8_t>();
        for (int m0 = 0; m0 < M; m0 += 8)
        {
            int mc = (M - m0 < 8) ? (M - m0) : 8;
            const uint8_t* aq = aq_base + (int64_t)m0 * qb_stride;
            OT* om = op + (int64_t)m0 * N;
#define FQ_IQ_LAUNCH(T_, R_) do { \
    size_t sh = (size_t)(R_) * (T_) * (nt >> 5) * sizeof(float); \
    fq_gemv_iq_mt_kernel<OT, FMT, T_, R_><<<(N + (R_) - 1) / (R_), nt, sh, stream>>>(aq, pk, om, N, K, pstride, qb_stride); \
} while (0)
            switch (mc)
            {
                case 1: FQ_IQ_LAUNCH(1, 4); break;
                case 2: FQ_IQ_LAUNCH(2, 4); break;
                case 3: FQ_IQ_LAUNCH(3, 2); break;
                case 4: FQ_IQ_LAUNCH(4, 2); break;
                case 5: FQ_IQ_LAUNCH(5, 1); break;
                case 6: FQ_IQ_LAUNCH(6, 1); break;
                case 7: FQ_IQ_LAUNCH(7, 1); break;
                case 8: FQ_IQ_LAUNCH(8, 1); break;
            }
#undef FQ_IQ_LAUNCH
        }
    };
    if (out.dtype() == torch::kHalf)
        run_typed(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else
        run_typed(out.data_ptr<float>());
}

}  // namespace

void fq_gemv_q2_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)    { fq_gemv_iq_launch<5,  64, FQ_Q2_K_GROUP,    FQ_Q2_K_BYTES>(qb, packed, out); }
void fq_gemv_iq2_xs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)  { fq_gemv_iq_launch<6,  32, FQ_IQ2_XS_GROUP,  FQ_IQ2_XS_BYTES>(qb, packed, out); }
void fq_gemv_iq2_s_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)   { fq_gemv_iq_launch<7,  32, FQ_IQ2_S_GROUP,   FQ_IQ2_S_BYTES>(qb, packed, out); }
void fq_gemv_iq3_xxs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out) { fq_gemv_iq_launch<8,  32, FQ_IQ3_XXS_GROUP, FQ_IQ3_XXS_BYTES>(qb, packed, out); }
void fq_gemv_iq3_s_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)   { fq_gemv_iq_launch<9,  32, FQ_IQ3_S_GROUP,   FQ_IQ3_S_BYTES>(qb, packed, out); }
void fq_gemv_iq1_m_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)   { fq_gemv_iq_launch<10, 32, FQ_IQ1_M_GROUP,   FQ_IQ1_M_BYTES>(qb, packed, out); }
void fq_gemv_iq4_nl_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)  { fq_gemv_iq_launch<12, 32, FQ_IQ4_NL_GROUP,  FQ_IQ4_NL_BYTES>(qb, packed, out); }
