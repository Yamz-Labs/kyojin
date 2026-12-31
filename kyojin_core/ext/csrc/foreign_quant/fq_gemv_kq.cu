// q8_1-activation decode kernels for K-quant + IQ4_XS weights (1 row, and 2..8 rows sharing every weight read)
// port of the llama.cpp mmvq vmmq arms (ggml/src/ggml-cuda/vecdotq.cuh).
// Activations are quantized ONCE per row to q8_1 blocks by the shared
// fq_quant_q8_1_rows (fq_gemv_q8.cu) into the caller-cached global scratch,
// then row-per-block dots (fq_dot_q4_k_q8 / fq_dot_q5_k_q8 / fq_dot_q6_k_q8 /
// fq_dot_iq4_xs_q8 in fq_gemv.cuh) run INTEGER dp4a dots.
//
// Same portability contract as fq_gemv_q8.cu (no PTX; the block reduction uses PORT_SHFL_XOR + shared memory,
//  fq_dp4a + fq_vsub4 builtins with scalar
// fallbacks off-CUDA).
#include <cstdlib>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../port.cuh"
#include "fq_gemv.cuh"
#include "fq_gemv_kq_mma.cuh"
#include "fq_gemv_kq_mma2.cuh"
#include "fq_api.h"

namespace {

constexpr int FQ_KQ_Q4_ONE = 5;       // FMT of Q4_K rows in the one-scale form (q4_rows.cuh); every launch rule is FMT 0's

// Block reduction of R per-thread partials: butterfly shuffle inside each 32-lane warp, then the nt/32 warp sums add in warp order
// (deterministic; the same tree in the 1-row and the multi-token kernel, so a row stays bit-identical between them).
// Replaces a 256-step serial smem chain by one thread (the whole tail of a one-row-per-block grid at decode shapes).
// red needs R * nt/32 floats; the caller syncs after this and reads red[r * (nt/32) + w].
template <int R>
__device__ __forceinline__ void fq_reduce_partials(float (&acc)[R], float* red, int tid, int nt)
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


// Row-per-block KQ q8 dot: block bidx computes output row n of x-row m
// against the packed K-quant matrix. Threads take sub-chunks round-robin;
// partials reduce sequentially (portable, same grid as the IQ2/NVFP4/Q8 row
// kernels in fq_gemv_q8.cu). FMT selects the dot (0 = Q4_K, 1 = Q5_K,
// 2 = Q6_K, 3 = IQ4_XS).
template <typename OUT, int FMT>
__global__ void fq_gemv_kq_kernel(const uint8_t* __restrict__ aqb,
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

    extern __shared__ float red[];

    float acc = 0.0f;
    if (n < N)
    {
        const uint8_t* wr = packed + (int64_t)n * packed_stride;
        const uint8_t* aq = aqb + (int64_t)m * qb_stride;
        if constexpr (FMT == 0)
            acc = fq_dot_q4_k_q8(wr, aq, K, tid, nt);
        else if constexpr (FMT == FQ_KQ_Q4_ONE)
            acc = fq_dot_q4_k_q8<true>(wr, aq, K, tid, nt);
        else if constexpr (FMT == 1)
            acc = fq_dot_q5_k_q8(wr, aq, K, tid, nt);
        else if constexpr (FMT == 2)
            acc = fq_dot_q6_k_q8(wr, aq, K, tid, nt);
        else if constexpr (FMT == 3)
            acc = fq_dot_iq4_xs_q8(wr, aq, K, tid, nt);
        else
            acc = fq_dot_q3_k_q8(wr, aq, K, tid, nt);
    }
    float accv[1] = {acc};
    fq_reduce_partials<1>(accv, red, tid, nt);
    __syncthreads();
    if (n < N && tid == 0)
    {
        const int nw = nt >> 5;
        float s = red[0];
        for (int l = 1; l < nw; l++)
            s = __fadd_rn(s, red[l]);
        if constexpr (std::is_same<OUT, __half>::value)
            out[(int64_t)m * N + n] = __float2half_rn(s);
        else
            out[(int64_t)m * N + n] = s;
    }
}

// Multi-token form (2 <= M <= 8: spec verify rows, short batches): one block per NR output rows for ALL M tokens, so each packed
// weight block is read and decoded once instead of once per token (the M * N grid above re-streams the matrix M times) and each
// activation word is loaded once per NR output rows. Same thread split, per-thread accumulation order and sequential reduction per
// (output, token) as fq_gemv_kq_kernel, so every output is bit-identical to it; (output j, token r) is reduced by thread j * MT + r.
// red holds NR * MT * nthreads/32 floats (one partial per warp).
template <typename OUT, int FMT, int MT, int NR>
__global__ void fq_gemv_kq_mt_kernel(const uint8_t* __restrict__ aqb,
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
    const uint8_t* wr = packed + (int64_t)n0 * packed_stride;
    if constexpr (FMT == 0)
        fq_dot_q4_k_q8_mt<MT, NR>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == FQ_KQ_Q4_ONE)
        fq_dot_q4_k_q8_mt<MT, NR, true>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 1)
        fq_dot_q5_k_q8_mt<MT, NR>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 2)
        fq_dot_q6_k_q8_mt<MT, NR>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    else if constexpr (FMT == 3)
        fq_dot_iq4_xs_q8_mt<MT, NR>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    else
        fq_dot_q3_k_q8_mt<MT, NR>(wr, packed_stride, nv, aqb, qb_stride, K, tid, nt, acc);
    fq_reduce_partials<NR * MT>(acc, red, tid, nt);
    __syncthreads();
    for (int q = tid; q < NR * MT; q += nt)               // NR * MT outputs can exceed the thread count (K = 1024: 32 threads, NR 8 x M 5)
    {
        if (q / MT >= nv)
            continue;
        const int nw = nt >> 5;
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

}  // namespace

// one token of every K-quant goes through the multi-row kernel (4 / 8 output rows per block: the one-row grid launches N blocks of ~64-256
// threads and idles the SMs on decode shapes). ROCm: only Q3_K
static inline bool fq_kq_mt1_enabled(int fmt)
{
#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
    return true;
#else
    // gfx1151 M=1 multi-row vs 1-row grid (us, 4096x12288 / 12288x4096 / 4096x28672): IQ4_XS 233 / 164 / 394 -> 157 / 149 / 374 (on by default);
    // Q4_K 167 / 137 / 397 -> 182 / 142 / 428, Q5_K 195 / 160 / 451 -> 199 / 161 / 559 (slower), Q6_K equal -> stay off
    return fmt == 3;
#endif
}

// output rows per block of the multi-token kernel (1, 2 or 4). gfx1151, 12288x4096 / 4096x4096, per call (NR 1 / 2 / 4):
//   2..3 tokens: 4 rows (Q3_K 2 tok 0.295 / 0.195 / 0.177 ms, Q4_K 3 tok 0.386 / 0.266 / 0.236) except IQ4_XS (2 tok 0.218 / 0.194 / 0.271)
//   4..8 tokens: 2 rows (Q4_K 8 tok 0.626 / 0.561 / 0.724, IQ4_XS 0.419 / 0.399 / 0.516; Q6_K / Q3_K within 10% of NR 1)
static inline int fq_kq_mt_nr(int fmt, int M)
{
#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
    // CUDA (sm_86, RTX 3090, 4096x12288 / 12288x4096 / 4096x28672 Q3_K, 1 / 2 / 4 tokens, 64-element work items): NR 4 -> 8 takes M=1 from
    // 34 -> 31 / 38 -> 36 / 74 -> 64 us (82 / 71 / 92% of 857 GB/s) and M=2 61 -> 38 us; before the 64-element dot + multi-row M=1 route: 97 us (26%)
    // Q4_K / Q5_K / Q6_K / IQ4_XS 4096x12288 + 12288x4096, 1 / 2 / 4 tokens, NR 4 (us, was 1-row grid / NR 4 / NR 2): Q4_K 46 / 67 / 105 (70 / 153 / 136),
    // Q5_K 55 / 83 / 124 (75 / 184 / 149), Q6_K 57 / 71 / 128 (81 / 80 / 161), IQ4_XS 50 / 68 / 82 (60 / 76 / 110); NR 8 and NR 2 were slower or equal
    if (fmt == 4)
        return 8;
    return 4;
#else
    // gfx1151 (Q3_K 4096x12288 / 12288x4096, 64-element dot, per call): 1 token NR 4 111/112 us (NR 8: 109), 2 tokens NR 4 127/130 (NR 1 144/146),
    // 4 tokens NR 1 201/203 (NR 2 224/240, NR 4 258/272), 8 tokens NR 1 316/363 (NR 2 957/1063: register spill); the pre-64-element kernel: 185/129, 294/199, 543/335
    if (fmt == 4)
        return M <= 2 ? 4 : 1;
#endif
    return (M <= 3 && fmt != 3) ? 4 : 2;
}

// Shared row-per-block q8 launch sizing: threads take sub-chunks
// round-robin (same as fq_q8_nt in fq_gemv_q8.cu, generalized).
static inline int fq_kq_nt(int K, int sub)
{
    int nsub = K / sub;
    return nsub >= 256 ? 256 : ((nsub + 31) / 32) * 32;
}

template <int FMT, int SUB>
static void fq_gemv_kq_launch(torch::Tensor qb, torch::Tensor packed, torch::Tensor out,
                              int64_t block_bytes)
{
    TORCH_CHECK(qb.is_cuda() && packed.is_cuda() && out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(qb.is_contiguous() && packed.is_contiguous() && out.is_contiguous(),
                "tensors must be contiguous");
    TORCH_CHECK(out.dtype() == torch::kHalf || out.dtype() == torch::kFloat,
                "out must be half or float");
    TORCH_CHECK_DIM(qb, 2);
    TORCH_CHECK_DIM(packed, 2);
    TORCH_CHECK_DIM(out, 2);
    int M = (int)qb.size(0);
    int N = (int)packed.size(0);
    TORCH_CHECK((int)out.size(0) == M, "out rows must match qb rows");
    TORCH_CHECK((int)out.size(1) == N, "out cols must match N");
    int K = (int)qb.size(1) / FQ_Q8_1_BYTES * FQ_Q8_1_GROUP;
    TORCH_CHECK(K % SUB == 0, "K must be a multiple of the dot sub-chunk");
    constexpr int RULE = FMT == FQ_KQ_Q4_ONE ? 0 : FMT;
    int64_t pstride = FMT == FQ_KQ_Q4_ONE ? q4_one_stride(K) : (int64_t)(K / FQ_Q4_K_GROUP) * block_bytes;
    TORCH_CHECK(packed.size(1) == pstride, "packed width must match K");
    int64_t qb_stride = (int64_t)(K / FQ_Q8_1_GROUP) * FQ_Q8_1_BYTES;
    int nt = fq_kq_nt(K, SUB);
    size_t shmem = (size_t)nt * sizeof(float);
    at::cuda::CUDAGuard guard(qb.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    // Q4_K / Q5_K at 2 tokens: no multi-token variant beats the per-token grid on gfx1151 (12288x4096 Q4_K: 0.320 vs 0.316..0.321 ms)
    const int mt_min = (RULE == 4 || fq_kq_mt1_enabled(RULE)) ? 1 : ((RULE == 0 || RULE == 1) ? 3 : 2);
    const bool mt = M >= mt_min && M <= 8;
    auto launch = [&](auto* op)
    {
        using OT = std::decay_t<decltype(*op)>;
#if !defined(USE_ROCM) && !defined(__HIP_PLATFORM_AMD__)
        if constexpr (RULE <= 4)
        {
            static const bool use_mma = at::cuda::getCurrentDeviceProperties()->major >= 8;
            constexpr int mma_min = 4;
            // RTX 3090 Q4_K (us, dp4a -> mma): 4096x12288 M4 100 -> 64, M8 173 -> 70, M16 1087 -> 88; 12288x4096 M4 82 -> 92 (slower, so M=4 needs K <= 8192), M8 143 -> 95
            // RTX 3090 (us, dp4a -> mma): Q5_K wins from M4 (4096x12288 M8 189 -> 66); Q6_K/IQ4_XS lose at M4-8 (115 -> 270 / 70 -> 112) and win from M9 (756 -> 93 / 569 -> 95)
            constexpr int AL = RULE <= 1 ? 15 : (RULE == 3 ? 7 : 1);   // Q3_K blocks are 110 B: 2-byte alignment only      // weight row / base alignment the kernel's loads need (Q6_K blocks are 210 B)
            if (use_mma && M >= mma_min && M <= 16 && (RULE == 1 || RULE == 4 || (RULE == 0 ? (M >= 5 || K <= 8192) : M >= 9)) && K % 256 == 0 && (pstride & AL) == 0 && ((uintptr_t)packed.data_ptr<uint8_t>() & AL) == 0)
            {
                const int n_blks = (N + 15) >> 4;
                const uint8_t* aq = qb.data_ptr<uint8_t>();
                const uint8_t* pk = packed.data_ptr<uint8_t>();
                if constexpr (RULE == 0)
                {
                    if (M <= 8)
                        fq_gemv_q4k_mma_kernel<OT, 1, FMT != 0><<<n_blks, 32 * FQ_KQMMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
                    else
                        fq_gemv_q4k_mma_kernel<OT, 2, FMT != 0, 2><<<(n_blks + 1) >> 1, 32 * FQ_KQMMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
                }
                else
                {
                    if (M <= 8)
                        fq_gemv_kq_mma2_kernel<OT, FMT, 1><<<n_blks, 32 * FQ_KQMMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
                    else
                        fq_gemv_kq_mma2_kernel<OT, FMT, 2><<<n_blks, 32 * FQ_KQMMA_KW, 0, stream>>>(aq, pk, op, M, N, K, pstride, qb_stride);
                }
                return;
            }
        }
#endif
        if (mt)
        {
            const uint8_t* aq = qb.data_ptr<uint8_t>();
            const uint8_t* pk = packed.data_ptr<uint8_t>();
            const int nr = fq_kq_mt_nr(RULE, M);
            const size_t sh_mt = (size_t)nr * M * (nt >> 5) * sizeof(float);      // one partial per warp (fq_reduce_partials)
#define FQ_KQ_MT_CASE(T_, R_) case T_: fq_gemv_kq_mt_kernel<OT, FMT, T_, R_><<<(N + R_ - 1) / R_, nt, sh_mt, stream>>>(aq, pk, op, N, K, pstride, qb_stride); break;
#define FQ_KQ_MT_SWITCH(R_) switch (M) { FQ_KQ_MT_CASE(1, R_) FQ_KQ_MT_CASE(2, R_) FQ_KQ_MT_CASE(3, R_) FQ_KQ_MT_CASE(4, R_) FQ_KQ_MT_CASE(5, R_) \
                                         FQ_KQ_MT_CASE(6, R_) FQ_KQ_MT_CASE(7, R_) FQ_KQ_MT_CASE(8, R_) }
            if (nr == 8) { FQ_KQ_MT_SWITCH(8) }
            else if (nr == 4) { FQ_KQ_MT_SWITCH(4) }
            else if (nr == 2) { FQ_KQ_MT_SWITCH(2) }
            else { FQ_KQ_MT_SWITCH(1) }
#undef FQ_KQ_MT_SWITCH
#undef FQ_KQ_MT_CASE
            return;
        }
        fq_gemv_kq_kernel<OT, FMT> <<<M * N, nt, shmem, stream>>>(
            qb.data_ptr<uint8_t>(), packed.data_ptr<uint8_t>(),
            op, M, N, K, pstride, qb_stride);
    };
    if (out.dtype() == torch::kHalf)
        launch(reinterpret_cast<__half*>(out.data_ptr<at::Half>()));
    else
        launch(out.data_ptr<float>());
}

void fq_gemv_q4_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    // the width tells the stored form apart (K >= 512); [M, K / 32 * 36] activations
    const int K = (int)qb.size(1) / FQ_Q8_1_BYTES * FQ_Q8_1_GROUP;
    if (K >= 512 && K % FQ_Q4_K_GROUP == 0 && packed.size(1) == q4_one_stride(K))
        return fq_gemv_kq_launch<FQ_KQ_Q4_ONE, 16>(qb, packed, out, 0);
    fq_gemv_kq_launch<0, 16>(qb, packed, out, FQ_Q4_K_BYTES);
}

void fq_gemv_q5_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    fq_gemv_kq_launch<1, 16>(qb, packed, out, FQ_Q5_K_BYTES);
}

void fq_gemv_q6_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    fq_gemv_kq_launch<2, 8>(qb, packed, out, FQ_Q6_K_BYTES);
}

void fq_gemv_iq4_xs_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    fq_gemv_kq_launch<3, 32>(qb, packed, out, FQ_IQ4_XS_BYTES);
}

void fq_gemv_q3_k_q8(torch::Tensor qb, torch::Tensor packed, torch::Tensor out)
{
    fq_gemv_kq_launch<4, 64>(qb, packed, out, FQ_Q3_K_BYTES);
}
