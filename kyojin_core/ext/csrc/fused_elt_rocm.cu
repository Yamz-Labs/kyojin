#if defined(USE_ROCM)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <cstdint>
#include <cstdlib>

#include "fused_elt.cuh"
#include "util.h"
#include "util.cuh"

// Native 16-byte vector: a HIP uint4 array (struct with union) is left in scratch; this one stays in VGPRs.
typedef unsigned int lr_u32x4 __attribute__((ext_vector_type(4)));
#define HC_SHFL_DOWN(x, m) __shfl_down((x), (m))
#define HC_SHFL_XOR(x, m) __shfl_xor((x), (m))
#define HC_STREAM_T hipStream_t
#define HC_CURRENT_STREAM(i) c10::hip::getCurrentHIPStream(i).stream()
#define HC_PEEK_ERROR() hipPeekAtLastError()
#define HC_WIDE_HC_OK(HC) true
#include "hc_mix_core.cuh"   // bf16 hc_gated_mix_dec, shared with hc_mix_cuda.cu

// int8 variants of the wide hc kernels (V1 gr_mix_q8 idea: the hyper-connection mixers are ~22% of decode weight bytes; int8 halves them).
// dq = [R + HC, K] int8 (down rows then inject rows), uq = [HC*D, R] int8, fp32 accumulate. Scales: per row (dsc [R + HC], usc [HC*D], applied once per
// result) or per group (GS: dsc [R + HC, K / HCQ_GD] over HCQ_GD consecutive k, usc [HC*D, R / HCQ_GU] over HCQ_GU consecutive ranks, applied to each
// lane's 16-wide partial sum; V1 EXL3_GR_GS=1 layout, 2-3x lower weight error at +~3% bytes). HCQ_GD / HCQ_GU: fused_elt.cuh.
__device__ __forceinline__ float q8b(uint32_t w, int b) { return (float) (int) (int8_t) ((w >> (8 * b)) & 0xffu); }

// silu(v) in the stream's rounding (0 fp32, 1 bf16, 2 fp16), kept in fp32: what the up product reads
__device__ __forceinline__ float hcq_act(float v, int ot)
{
    v = fe_silu(v);
    return ot == 1 ? __uint_as_float(((uint32_t) fe_bf16_rn(v)) << 16) : ot == 2 ? __half2float(__float2half_rn(v)) : v;
}

template <int MAX_T, bool GS, int ROWS>
__global__ __launch_bounds__(HW_THREADS)
void hc_down_inj_q8_kernel
(
    const float* __restrict__ nf, const int8_t* __restrict__ dq, const float* __restrict__ dsc,
    float* __restrict__ act, float* __restrict__ inj_out,
    const int T, const int K, const int R, const int HC, const float inv_hc, const bool has_inj, const int ot
)
{
    __shared__ float red[HW_WAVES][ROWS][MAX_T];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = R + (has_inj ? HC : 0);
    const int r0 = blockIdx.x * ROWS;
    const int8_t* wr[ROWS];
    const float* sr[ROWS];
    #pragma unroll
    for (int j = 0; j < ROWS; ++j)
    {
        int row = r0 + j; if (row >= total) row = total - 1;
        wr[j] = dq + (size_t) row * K;
        sr[j] = dsc + (GS ? (size_t) row * (K / HCQ_GD) : (size_t) row);
    }
    float acc[ROWS][MAX_T];
    #pragma unroll
    for (int j = 0; j < ROWS; ++j)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[j][t] = 0.0f;

    #pragma unroll 2
    for (int k = wave * 512 + lane * 16; k < K; k += HW_WAVES * 512)
    {
        lr_u32x4 wv[ROWS];
        float gs[ROWS];
        #pragma unroll
        for (int j = 0; j < ROWS; ++j)
        {
            wv[j] = *((const lr_u32x4*) (wr[j] + k));
            gs[j] = GS ? sr[j][k / HCQ_GD] : 1.0f;         // the lane's 16 k sit in one group (HCQ_GD % 16 == 0, k % 16 == 0)
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                const float4* xp = (const float4*) (nf + (size_t) t * K + k);
                const float4 x[4] = { xp[0], xp[1], xp[2], xp[3] };
                #pragma unroll
                for (int j = 0; j < ROWS; ++j)
                {
                    float a = GS ? 0.0f : acc[j][t];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q)
                    {
                        a = fmaf(q8b(wv[j][q], 0), x[q].x, a); a = fmaf(q8b(wv[j][q], 1), x[q].y, a);
                        a = fmaf(q8b(wv[j][q], 2), x[q].z, a); a = fmaf(q8b(wv[j][q], 3), x[q].w, a);
                    }
                    acc[j][t] = GS ? fmaf(a, gs[j], acc[j][t]) : a;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < ROWS; ++j)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            float sv = acc[j][t];
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) sv += __shfl_down(sv, m);
            if (lane == 0) red[wave][j][t] = sv;
        }
    __syncthreads();
    if (threadIdx.x < ROWS * MAX_T)
    {
        const int j = threadIdx.x / MAX_T, t = threadIdx.x % MAX_T;
        const int row = r0 + j;
        if (t < T && row < total)
        {
            float sv = 0.0f;
            #pragma unroll
            for (int w = 0; w < HW_WAVES; ++w) sv += red[w][j][t];
            if (!GS) sv *= dsc[row];
            if (row < R) act[(size_t) t * R + row] = hcq_act(sv * inv_hc, ot);
            else         inj_out[(size_t) t * HC + (row - R)] = 2.0f * fe_sigmoid(sv * inv_hc);
        }
    }
}

// HC == 4, R % 64 == 0, D even: one wave = two output channels, 4 lanes (16 int8 each) per (channel, stream) row. A weight is decoded once for the M rows, and
// a lane finishes only its own rows: the sums over the 4 lanes scatter them (same tree as a sum in every lane, a quarter of the sigmoids). T <= M rows.
// gfx1151, K 8192, R 256, weights cold, us, 1 / 2 / 3 / 4 / 6 / 8 rows: 14.6 / 16.4 / 17.9 / 19.1 / 28.3 / 34.4 -> 14.1 / 14.2 / 14.4 / 14.8 / 21.5 / 24.4
#define HCQ_UP_WAVES 8
template <int M, int OUT_T, bool GS>
__global__ __launch_bounds__(HCQ_UP_WAVES * 32)
void hc_up_mix_q8_kernel(const float* __restrict__ act, const int8_t* __restrict__ uq, const float* __restrict__ usc, const float* __restrict__ n32, void* __restrict__ mixed,
              const int T, const int D, const int R, const float inv_hc)
{
    #pragma clang fp contract(off)      // sigmoid * n32 joins a shuffled sum: fused, its last bit would hang on the lane
    constexpr int P = (M + 3) & ~3, OWN = P / 4;
    __shared__ float4 mvs[M][128];
    for (int idx = threadIdx.x; idx < T * R / 4; idx += HCQ_UP_WAVES * 32) mvs[idx / (R / 4)][idx % (R / 4)] = ((const float4*) act)[idx];
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, sub = lane & 3, h = g & 3, d = (blockIdx.x * HCQ_UP_WAVES + wave) * 2 + (g >> 2);
    const bool ok = d < D;
    const int dl = ok ? d : D - 1;
    const int8_t* wr = uq + (size_t) (h * D + dl) * R;
    const float* sg = usc + (size_t) (h * D + dl) * (R / HCQ_GU);
    float dot[P];
    #pragma unroll
    for (int t = 0; t < P; ++t) dot[t] = 0.0f;
    for (int r = sub * 16; r < R; r += 64)
    {
        const lr_u32x4 wv = *((const lr_u32x4*) (wr + r));
        const float gsc = GS ? sg[r / HCQ_GU] : 1.0f;
        float a[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) a[t] = GS ? 0.0f : dot[t];
        #pragma unroll
        for (int q = 0; q < 4; ++q)
        {
            const float w0 = q8b(wv[q], 0), w1 = q8b(wv[q], 1), w2 = q8b(wv[q], 2), w3 = q8b(wv[q], 3);
            #pragma unroll
            for (int t = 0; t < M; ++t)
            {
                const float4 m = mvs[t][r / 4 + q];
                a[t] = fmaf(w3, m.w, fmaf(w2, m.z, fmaf(w1, m.y, fmaf(w0, m.x, a[t]))));
            }
        }
        #pragma unroll
        for (int t = 0; t < M; ++t) dot[t] = GS ? fmaf(a[t], gsc, dot[t]) : a[t];
    }
    const float sc = GS ? 1.0f : usc[h * D + dl];
    #pragma unroll
    for (int o = 0; o < OWN; ++o)
    {
        const float *c = dot + 4 * o;
        const bool hi = sub & 2, odd = sub & 1;
        const float u0 = (hi ? c[2] : c[0]) + __shfl_xor(hi ? c[0] : c[2], 2), u1 = (hi ? c[3] : c[1]) + __shfl_xor(hi ? c[1] : c[3], 2);
        const float sv = (odd ? u1 : u0) + __shfl_xor(odd ? u0 : u1, 1);
        const int t = 4 * o + sub;
        float v = fe_sigmoid(sv * sc) * n32[((size_t) min(t, T - 1) * 4 + h) * D + dl];
        v += __shfl_xor(v, 4); v += __shfl_xor(v, 8);
        if (ok && h == 0 && t < T)
        {
            v *= inv_hc;
            const size_t oi = (size_t) t * D + d;
            if      (OUT_T == 0) ((float*) mixed)[oi] = v;
            else if (OUT_T == 1) ((uint16_t*) mixed)[oi] = fe_bf16_rn(v);
            else                 ((half*) mixed)[oi] = __float2half_rn(v);
        }
    }
}

static void hc_gated_mix_dec_q8_impl
(
    const at::Tensor& n32, const at::Tensor& dq, const at::Tensor& dsc, const at::Tensor& uq, const at::Tensor& usc,
    at::Tensor& act, at::Tensor& mixed, at::Tensor& inj_out, bool has_inj, int down_rows
)
{
    const at::Device device = n32.device();
    c10::cuda::OptionalCUDAGuard device_guard(device);
    hipStream_t stream = c10::hip::getCurrentHIPStream(device.index()).stream();
    TORCH_CHECK_DTYPE(n32, kFloat);
    TORCH_CHECK_DTYPE(dq, kChar);
    TORCH_CHECK_DTYPE(uq, kChar);
    TORCH_CHECK_DTYPE(dsc, kFloat);
    TORCH_CHECK_DTYPE(usc, kFloat);
    const int T = (int) n32.size(0), HC = (int) n32.size(1), D = (int) n32.size(2), K = HC * D, R = (int) uq.size(1);
    TORCH_CHECK(T >= 1 && T <= 8 && HC == 4 && R % 64 == 0 && R <= 512 && K % 512 == 0 && D % 2 == 0, "hc_gated_mix_dec_q8: shape bounds");
    TORCH_CHECK(dq.size(1) == K && dq.size(0) >= R + (has_inj ? HC : 0), "hc_gated_mix_dec_q8: down shape");
    TORCH_CHECK(uq.size(0) == K && act.size(1) == R && mixed.size(1) == D, "hc_gated_mix_dec_q8: shape mismatch");
    TORCH_CHECK(((uintptr_t) dq.data_ptr()) % 16 == 0 && ((uintptr_t) uq.data_ptr()) % 16 == 0 && ((uintptr_t) n32.data_ptr()) % 16 == 0, "hc_gated_mix_dec_q8: alignment");
    const int total_down = R + (has_inj ? HC : 0);
    const bool gs = dsc.dim() == 2;
    TORCH_CHECK(gs == (usc.dim() == 2) && dsc.is_contiguous() && usc.is_contiguous(), "hc_gated_mix_dec_q8: scales both per row or both per group");
    if (gs)
    {
        TORCH_CHECK(K % HCQ_GD == 0 && R % HCQ_GU == 0 && dsc.size(0) >= total_down && dsc.size(1) == K / HCQ_GD && usc.size(0) == K && usc.size(1) == R / HCQ_GU,
                    "hc_gated_mix_dec_q8: group scale shapes");
    }
    else
    {
        TORCH_CHECK(dsc.dim() == 1 && dsc.size(0) >= total_down && usc.dim() == 1 && usc.size(0) == K, "hc_gated_mix_dec_q8: row scale shapes");
    }
    const float inv_hc = 1.0f / (float) HC;
    // rows per down block (per-row accumulation order is independent of it: bitwise): 2 doubles the blocks of a small GEMV
    // (e.g. total_down=260 -> 130 blocks vs 65-block 1.625-wave tail on 40-CU gfx1151); explicit 1/2/4 overrides.
    const int rows = down_rows == 1 || down_rows == 2 || down_rows == 4 ? down_rows : (total_down <= 320 ? 2 : 4);
    const int b_down = (total_down + rows - 1) / rows;
    const int b_up = (D / 2 + HCQ_UP_WAVES - 1) / HCQ_UP_WAVES;
    const int ot = mixed.dtype() == at::kFloat ? 0 : (mixed.dtype() == at::kBFloat16 ? 1 : 2);
    #define HCQ_UP(MT, OT, G) do { hc_up_mix_q8_kernel<MT, OT, G><<<b_up, HCQ_UP_WAVES * 32, 0, stream>>>( \
        (const float*) act.data_ptr(), (const int8_t*) uq.data_ptr(), (const float*) usc.data_ptr(), (const float*) n32.data_ptr(), \
        mixed.data_ptr(), T, D, R, inv_hc); } while (0)
    #define HCQ_DOWN(MT, G, RW) do { hc_down_inj_q8_kernel<MT, G, RW><<<b_down, HW_THREADS, 0, stream>>>( \
            (const float*) n32.data_ptr(), (const int8_t*) dq.data_ptr(), (const float*) dsc.data_ptr(), \
            (float*) act.data_ptr(), has_inj ? (float*) inj_out.data_ptr() : nullptr, T, K, R, HC, inv_hc, has_inj, ot); } while (0)
    #define HCQ_UPS(MT, G) do { if (ot == 0) HCQ_UP(MT, 0, G); else if (ot == 1) HCQ_UP(MT, 1, G); else HCQ_UP(MT, 2, G); } while (0)
    #define HCQ(G) do { \
        const int mt = T == 1 ? 1 : T <= 4 ? 4 : 8; \
        if      (rows == 1) { if (mt == 1) HCQ_DOWN(1, G, 1); else if (mt == 4) HCQ_DOWN(4, G, 1); else HCQ_DOWN(8, G, 1); } \
        else if (rows == 2) { if (mt == 1) HCQ_DOWN(1, G, 2); else if (mt == 4) HCQ_DOWN(4, G, 2); else HCQ_DOWN(8, G, 2); } \
        else                { if (mt == 1) HCQ_DOWN(1, G, 4); else if (mt == 4) HCQ_DOWN(4, G, 4); else HCQ_DOWN(8, G, 4); } \
        if (T == 1) HCQ_UPS(1, G); else if (T == 2) HCQ_UPS(2, G); else if (T == 3) HCQ_UPS(3, G); else if (T == 4) HCQ_UPS(4, G); \
        else if (T <= 6) HCQ_UPS(6, G); else HCQ_UPS(8, G); \
    } while (0)
    if (gs) HCQ(true); else HCQ(false);
    #undef HCQ
    #undef HCQ_UPS
    #undef HCQ_DOWN
    #undef HCQ_UP
    cuda_check(hipPeekAtLastError());
}

void hc_gated_mix_dec_q8
(
    const at::Tensor& n32, const at::Tensor& dq, const at::Tensor& dsc, const at::Tensor& uq, const at::Tensor& usc,
    at::Tensor& mix_raw, at::Tensor& mixed, at::Tensor& inj_out, bool has_inj
)
{
    hc_gated_mix_dec_q8_impl(n32, dq, dsc, uq, usc, mix_raw, mixed, inj_out, has_inj, 0);
}

// same op with the down-GEMV rows per block explicit (1 | 2 | 4), for the micro bench A/B only
void hc_gated_mix_dec_q8_rows
(
    const at::Tensor& n32, const at::Tensor& dq, const at::Tensor& dsc, const at::Tensor& uq, const at::Tensor& usc,
    at::Tensor& mix_raw, at::Tensor& mixed, at::Tensor& inj_out, bool has_inj, int64_t down_rows
)
{
    hc_gated_mix_dec_q8_impl(n32, dq, dsc, uq, usc, mix_raw, mixed, inj_out, has_inj, (int) down_rows);
}

#endif

