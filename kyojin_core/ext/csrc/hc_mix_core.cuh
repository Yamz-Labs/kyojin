#pragma once
// Single source of the 16-bit gated hyper-connection decode/verify kernels (T = 1..8), shared by fused_elt_rocm.cu (HIP) and hc_mix_cuda.cu (CUDA).
// BACKEND-ONLY: shared by the CUDA and HIP TUs only (warp shuffles, 16-byte vector loads, decode kernels); no Metal twin, MLX fuses at graph level.
// The including TU defines, before this header: lr_u32x4 (16-byte vector, indexable), HC_SHFL_DOWN(x, m), HC_SHFL_XOR(x, m),
// HC_STREAM_T, HC_CURRENT_STREAM(dev_index), HC_PEEK_ERROR(), HC_WIDE_HC_OK(HC) (CUDA: full-mask shuffles need HC % 4 == 0).

namespace {

// Arithmetic mirrors the ATen kernels the fallback chains launch (no fast-math intrinsics):
//   sigmoid(x) = 1 / (1 + expf(-x)), silu(x) = x / (1 + expf(-x))

__device__ __forceinline__ float fe_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float fe_silu(float x) { return x / (1.0f + expf(-x)); }

// float -> bf16, round to nearest even (c10::BFloat16 semantics)
__device__ __forceinline__ uint16_t fe_bf16_rn(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

// the two 16-bit weights of a word, in fp32. WF: 0 bf16, 1 fp16
template <int WF> __device__ __forceinline__ float hc_lo(uint32_t u)
{
    if (WF == 0) return __uint_as_float((u & 0xffffu) << 16);
    const uint16_t b = (uint16_t) (u & 0xffffu);
    return __half2float(*reinterpret_cast<const half*>(&b));
}
template <int WF> __device__ __forceinline__ float hc_hi(uint32_t u)
{
    return WF == 0 ? __uint_as_float(u & 0xffff0000u) : hc_lo<WF>(u >> 16);
}

// ------------------------------------------------------------------------------------------------
// Qwen4Exp gated hyper-connection decode/verify (T = 1..8):
// Two vectorized 128-bit (8 x bf16 / fp16) wave32 kernels reading down/inject/up ONCE across all T rows.

#define HC_WPB 4
#define HC_THREADS (HC_WPB * 32)

template <int WF, int MAX_T>
__global__ __launch_bounds__(HC_THREADS)
void hc_down_inj_kernel
(
    const float* __restrict__ nf,        // [T, K] fp32
    const uint16_t* __restrict__ down,   // [R, K] bf16 / fp16
    const uint16_t* __restrict__ inject, // [HC, K] bf16 / fp16 (may be null)
    float* __restrict__ mix_raw,         // [T, R] fp32
    float* __restrict__ inj_out,         // [T, HC] fp32 (may be null)
    const int T,
    const int K,
    const int R,
    const int HC,
    const float inv_hc,
    const bool has_inj
)
{
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * HC_WPB + wave;
    const int total = R + (has_inj ? HC : 0);
    if (row >= total) return;

    const uint16_t* wr = (row < R) ? (down + (size_t) row * K) : (inject + (size_t) (row - R) * K);
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int k = lane * 8; k < K; k += 256)
    {
        const lr_u32x4 wv = *((const lr_u32x4*) (wr + k));
        const float w0 = hc_lo<WF>(wv[0]);
        const float w1 = hc_hi<WF>(wv[0]);
        const float w2 = hc_lo<WF>(wv[1]);
        const float w3 = hc_hi<WF>(wv[1]);
        const float w4 = hc_lo<WF>(wv[2]);
        const float w5 = hc_hi<WF>(wv[2]);
        const float w6 = hc_lo<WF>(wv[3]);
        const float w7 = hc_hi<WF>(wv[3]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                const float* xp = nf + (size_t) t * K + k;
                const float4 x0 = *((const float4*) xp);
                const float4 x1 = *((const float4*) (xp + 4));
                float a = acc[t];
                a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a); a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
                a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a); a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
                acc[t] = a;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t)
    {
        if (t < T)
        {
            float s = acc[t];
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) s += HC_SHFL_DOWN(s, m);
            if (lane == 0)
            {
                if (row < R) mix_raw[(size_t) t * R + row] = s;
                else         inj_out[(size_t) t * HC + (row - R)] = 2.0f * fe_sigmoid(s * inv_hc);
            }
        }
    }
}

template <int WF, int MAX_T, int OUT_T>
__global__ __launch_bounds__(HC_THREADS)
void hc_up_mix_kernel
(
    const float* __restrict__ mix_raw,  // [T, R] fp32
    const uint16_t* __restrict__ up,    // [HC*D, R] bf16 / fp16
    const float* __restrict__ n32,      // [T, HC, D] fp32
    void* __restrict__ mixed,           // [T, D] fp32/bf16/fp16
    const int T,
    const int D,
    const int R,
    const int HC,
    const float inv_hc
)
{
    __shared__ float mvs[MAX_T][512];
    const int total_m = T * R;
    for (int idx = threadIdx.x; idx < total_m; idx += HC_THREADS)
    {
        const int t = idx / R;
        const int r = idx % R;
        const float v = fe_silu(mix_raw[idx] * inv_hc);
        mvs[t][r] = (OUT_T == 1) ? __uint_as_float(((uint32_t) fe_bf16_rn(v)) << 16)
                  : (OUT_T == 2) ? __half2float(__float2half_rn(v))
                  : v;
    }
    __syncthreads();

    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d = blockIdx.x * HC_WPB + wave;
    if (d >= D) return;

    float out_acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out_acc[t] = 0.0f;

    for (int h = 0; h < HC; ++h)
    {
        const uint16_t* wr = up + (size_t) (h * D + d) * R;
        float dot[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) dot[t] = 0.0f;

        for (int r = lane * 8; r < R; r += 256)
        {
            const lr_u32x4 wv = *((const lr_u32x4*) (wr + r));
            const float w0 = hc_lo<WF>(wv[0]);
            const float w1 = hc_hi<WF>(wv[0]);
            const float w2 = hc_lo<WF>(wv[1]);
            const float w3 = hc_hi<WF>(wv[1]);
            const float w4 = hc_lo<WF>(wv[2]);
            const float w5 = hc_hi<WF>(wv[2]);
            const float w6 = hc_lo<WF>(wv[3]);
            const float w7 = hc_hi<WF>(wv[3]);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t)
            {
                if (t < T)
                {
                    float a = dot[t];
                    a = fmaf(w0, mvs[t][r + 0], a); a = fmaf(w1, mvs[t][r + 1], a);
                    a = fmaf(w2, mvs[t][r + 2], a); a = fmaf(w3, mvs[t][r + 3], a);
                    a = fmaf(w4, mvs[t][r + 4], a); a = fmaf(w5, mvs[t][r + 5], a);
                    a = fmaf(w6, mvs[t][r + 6], a); a = fmaf(w7, mvs[t][r + 7], a);
                    dot[t] = a;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                float s = dot[t];
                #pragma unroll
                for (int m = 16; m >= 1; m >>= 1) s += HC_SHFL_DOWN(s, m);
                if (lane == 0) out_acc[t] += fe_sigmoid(s) * n32[((size_t) t * HC + h) * D + d];
            }
        }
    }
    if (lane == 0)
    {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                const float v = out_acc[t] * inv_hc;
                const size_t oi = (size_t) t * D + d;
                if      (OUT_T == 0) ((float*) mixed)[oi] = v;
                else if (OUT_T == 1) ((uint16_t*) mixed)[oi] = fe_bf16_rn(v);
                else                 ((half*) mixed)[oi] = __float2half_rn(v);
            }
        }
    }
}

// Wide variants (same maths, same per-row fp32 order for every T): the 1-wave-per-row kernels above leave 80 blocks on the whole GPU and one weight
// load in flight per lane. hc_down_inj_wide: one block = HW_WAVES waves x HW_ROWS rows, the K range is split across the waves (interleaved 256-wide
// chunks), each wave keeps HW_ROWS independent weight loads in flight and reads the activation once for all of them, partials reduced in LDS in a
// fixed order. hc_up_mix_wide: one wave per output channel, 8 lanes per (stream) row (R % 64 == 0) -> all 32 lanes busy, 3 shuffle steps, streams
// summed across lane groups.
#define HW_WAVES 8
#define HW_ROWS 4
#define HW_THREADS (HW_WAVES * 32)

template <int WF, int MAX_T>
__global__ __launch_bounds__(HW_THREADS)
void hc_down_inj_wide_kernel
(
    const float* __restrict__ nf, const uint16_t* __restrict__ down, const uint16_t* __restrict__ inject,
    float* __restrict__ mix_raw, float* __restrict__ inj_out,
    const int T, const int K, const int R, const int HC, const float inv_hc, const bool has_inj
)
{
    __shared__ float red[HW_WAVES][HW_ROWS][MAX_T];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total = R + (has_inj ? HC : 0);
    const int r0 = blockIdx.x * HW_ROWS;
    const uint16_t* wr[HW_ROWS];
    #pragma unroll
    for (int j = 0; j < HW_ROWS; ++j)
    {
        int row = r0 + j; if (row >= total) row = total - 1;                  // clamped: its result is never stored
        wr[j] = (row < R) ? (down + (size_t) row * K) : (inject + (size_t) (row - R) * K);
    }
    float acc[HW_ROWS][MAX_T];
    #pragma unroll
    for (int j = 0; j < HW_ROWS; ++j)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[j][t] = 0.0f;

    #pragma unroll 2
    for (int k = wave * 256 + lane * 8; k < K; k += HW_WAVES * 256)
    {
        lr_u32x4 wv[HW_ROWS];
        #pragma unroll
        for (int j = 0; j < HW_ROWS; ++j) wv[j] = *((const lr_u32x4*) (wr[j] + k));
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                const float* xp = nf + (size_t) t * K + k;
                const float4 x0 = *((const float4*) xp);
                const float4 x1 = *((const float4*) (xp + 4));
                #pragma unroll
                for (int j = 0; j < HW_ROWS; ++j)
                {
                    float a = acc[j][t];
                    a = fmaf(hc_lo<WF>(wv[j][0]), x0.x, a); a = fmaf(hc_hi<WF>(wv[j][0]), x0.y, a);
                    a = fmaf(hc_lo<WF>(wv[j][1]), x0.z, a); a = fmaf(hc_hi<WF>(wv[j][1]), x0.w, a);
                    a = fmaf(hc_lo<WF>(wv[j][2]), x1.x, a); a = fmaf(hc_hi<WF>(wv[j][2]), x1.y, a);
                    a = fmaf(hc_lo<WF>(wv[j][3]), x1.z, a); a = fmaf(hc_hi<WF>(wv[j][3]), x1.w, a);
                    acc[j][t] = a;
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < HW_ROWS; ++j)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            float s = acc[j][t];
            #pragma unroll
            for (int m = 16; m >= 1; m >>= 1) s += HC_SHFL_DOWN(s, m);
            if (lane == 0) red[wave][j][t] = s;
        }
    __syncthreads();
    if (threadIdx.x < HW_ROWS * MAX_T)
    {
        const int j = threadIdx.x / MAX_T, t = threadIdx.x % MAX_T;
        const int row = r0 + j;
        if (t < T && row < total)
        {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < HW_WAVES; ++w) s += red[w][j][t];
            if (row < R) mix_raw[(size_t) t * R + row] = s;
            else         inj_out[(size_t) t * HC + (row - R)] = 2.0f * fe_sigmoid(s * inv_hc);
        }
    }
}

template <int WF, int MAX_T, int OUT_T>
__global__ __launch_bounds__(HC_THREADS)
void hc_up_mix_wide_kernel
(
    const float* __restrict__ mix_raw, const uint16_t* __restrict__ up, const float* __restrict__ n32, void* __restrict__ mixed,
    const int T, const int D, const int R, const int HC, const float inv_hc
)
{
    __shared__ float mvs[MAX_T][512];
    const int total_m = T * R;
    for (int idx = threadIdx.x; idx < total_m; idx += HC_THREADS)
    {
        const int t = idx / R, r = idx % R;
        const float v = fe_silu(mix_raw[idx] * inv_hc);
        mvs[t][r] = (OUT_T == 1) ? __uint_as_float(((uint32_t) fe_bf16_rn(v)) << 16) : (OUT_T == 2) ? __half2float(__float2half_rn(v)) : v;
    }
    __syncthreads();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blockIdx.x * HC_WPB + wave;
    if (d >= D) return;
    const int g = lane >> 3, sub = lane & 7;
    float out_acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) out_acc[t] = 0.0f;
    for (int h = g; h < HC; h += 4)
    {
        const uint16_t* wr = up + (size_t) (h * D + d) * R;
        float dot[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) dot[t] = 0.0f;
        for (int r = sub * 8; r < R; r += 64)
        {
            const lr_u32x4 wv = *((const lr_u32x4*) (wr + r));
            const float w0 = hc_lo<WF>(wv[0]), w1 = hc_hi<WF>(wv[0]);
            const float w2 = hc_lo<WF>(wv[1]), w3 = hc_hi<WF>(wv[1]);
            const float w4 = hc_lo<WF>(wv[2]), w5 = hc_hi<WF>(wv[2]);
            const float w6 = hc_lo<WF>(wv[3]), w7 = hc_hi<WF>(wv[3]);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t)
            {
                if (t < T)
                {
                    const float4 m0 = *((const float4*) &mvs[t][r]);
                    const float4 m1 = *((const float4*) &mvs[t][r + 4]);
                    float a = dot[t];
                    a = fmaf(w0, m0.x, a); a = fmaf(w1, m0.y, a); a = fmaf(w2, m0.z, a); a = fmaf(w3, m0.w, a);
                    a = fmaf(w4, m1.x, a); a = fmaf(w5, m1.y, a); a = fmaf(w6, m1.z, a); a = fmaf(w7, m1.w, a);
                    dot[t] = a;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                float s = dot[t];
                s += HC_SHFL_XOR(s, 4); s += HC_SHFL_XOR(s, 2); s += HC_SHFL_XOR(s, 1);
                out_acc[t] += fe_sigmoid(s) * n32[((size_t) t * HC + h) * D + d];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) { out_acc[t] += HC_SHFL_XOR(out_acc[t], 8); out_acc[t] += HC_SHFL_XOR(out_acc[t], 16); }
    if (lane == 0)
    {
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
        {
            if (t < T)
            {
                const float v = out_acc[t] * inv_hc;
                const size_t oi = (size_t) t * D + d;
                if      (OUT_T == 0) ((float*) mixed)[oi] = v;
                else if (OUT_T == 1) ((uint16_t*) mixed)[oi] = fe_bf16_rn(v);
                else                 ((half*) mixed)[oi] = __float2half_rn(v);
            }
        }
    }
}


}  // namespace

void hc_gated_mix_dec
(
    const at::Tensor& n32,
    const at::Tensor& down,
    const at::Tensor& up,
    const at::Tensor& inject,
    at::Tensor& mix_raw,
    at::Tensor& mixed,
    at::Tensor& inj_out,
    bool has_inj
)
{
    const at::Device device = n32.device();
    c10::cuda::OptionalCUDAGuard device_guard(device);
    HC_STREAM_T stream = HC_CURRENT_STREAM(device.index());

    TORCH_CHECK_DTYPE(n32, kFloat);
    TORCH_CHECK((down.dtype() == at::kBFloat16 || down.dtype() == at::kHalf) && up.dtype() == down.dtype(), "hc_gated_mix_dec: down and up in one 16-bit dtype");
    TORCH_CHECK_DTYPE(mix_raw, kFloat);
    TORCH_CHECK(mixed.dtype() == at::kFloat || mixed.dtype() == at::kBFloat16 || mixed.dtype() == at::kHalf,
                "hc_gated_mix_dec: mixed must be f32/bf16/f16");
    TORCH_CHECK(n32.dim() == 3 && n32.is_contiguous() && down.is_contiguous() && up.is_contiguous() &&
                mix_raw.is_contiguous() && mixed.is_contiguous(), "hc_gated_mix_dec: contiguous only");
    const int T = (int) n32.size(0);
    const int HC = (int) n32.size(1);
    const int D = (int) n32.size(2);
    const int K = HC * D;
    const int R = (int) down.size(0);
    TORCH_CHECK(T >= 1 && T <= 8 && HC >= 1 && HC <= 8 && R >= 8 && R <= 512 && (R % 8 == 0) && (K % 8 == 0),
                "hc_gated_mix_dec: shape bounds");
    TORCH_CHECK(down.size(1) == K && up.size(0) == K && up.size(1) == R &&
                mix_raw.size(0) == T && mix_raw.size(1) == R && mixed.size(0) == T && mixed.size(1) == D,
                "hc_gated_mix_dec: shape mismatch");
    TORCH_CHECK(((uintptr_t) down.data_ptr()) % 16 == 0 && ((uintptr_t) up.data_ptr()) % 16 == 0 &&
                ((uintptr_t) n32.data_ptr()) % 16 == 0, "hc_gated_mix_dec: 16-byte alignment");
    const uint16_t* inj_ptr = nullptr;
    float* injo_ptr = nullptr;
    if (has_inj)
    {
        TORCH_CHECK(inject.dtype() == down.dtype(), "hc_gated_mix_dec: inject dtype");
        TORCH_CHECK_DTYPE(inj_out, kFloat);
        TORCH_CHECK(inject.is_contiguous() && inj_out.is_contiguous() &&
                    inject.size(0) == HC && inject.size(1) == K && inj_out.size(0) == T && inj_out.size(1) == HC,
                    "hc_gated_mix_dec: inject shape mismatch");
        TORCH_CHECK(((uintptr_t) inject.data_ptr()) % 16 == 0, "hc_gated_mix_dec: inject 16-byte alignment");
        inj_ptr = (const uint16_t*) inject.data_ptr();
        injo_ptr = (float*) inj_out.data_ptr();
    }
    const float inv_hc = 1.0f / (float) HC;
    const int total_down = R + (has_inj ? HC : 0);
    const int b_down = (total_down + HC_WPB - 1) / HC_WPB;
    const int b_up = (D + HC_WPB - 1) / HC_WPB;
    const int ot = mixed.dtype() == at::kFloat ? 0 : (mixed.dtype() == at::kBFloat16 ? 1 : 2);

    const bool wide = (R % 64 == 0) && R <= 512 && HC <= 8 && HC_WIDE_HC_OK(HC);
    const int b_down_w = (total_down + HW_ROWS - 1) / HW_ROWS;
    #define HC_LAUNCH_UP(WF, MT, OT) do { if (wide) { hc_up_mix_wide_kernel<WF, MT, OT><<<b_up, HC_THREADS, 0, stream>>>( \
        (const float*) mix_raw.data_ptr(), (const uint16_t*) up.data_ptr(), (const float*) n32.data_ptr(), \
        mixed.data_ptr(), T, D, R, HC, inv_hc); } \
      else { hc_up_mix_kernel<WF, MT, OT><<<b_up, HC_THREADS, 0, stream>>>( \
        (const float*) mix_raw.data_ptr(), (const uint16_t*) up.data_ptr(), (const float*) n32.data_ptr(), \
        mixed.data_ptr(), T, D, R, HC, inv_hc); } } while (0)
    #define HC_LAUNCH(WF, MT) do { \
        if (wide) { hc_down_inj_wide_kernel<WF, MT><<<b_down_w, HW_THREADS, 0, stream>>>( \
            (const float*) n32.data_ptr(), (const uint16_t*) down.data_ptr(), inj_ptr, \
            (float*) mix_raw.data_ptr(), injo_ptr, T, K, R, HC, inv_hc, has_inj); } \
        else { hc_down_inj_kernel<WF, MT><<<b_down, HC_THREADS, 0, stream>>>( \
            (const float*) n32.data_ptr(), (const uint16_t*) down.data_ptr(), inj_ptr, \
            (float*) mix_raw.data_ptr(), injo_ptr, T, K, R, HC, inv_hc, has_inj); } \
        if      (ot == 0) HC_LAUNCH_UP(WF, MT, 0); \
        else if (ot == 1) HC_LAUNCH_UP(WF, MT, 1); \
        else              HC_LAUNCH_UP(WF, MT, 2); \
    } while (0)

    #define HC_LAUNCH_ROWS(WF) do { if (T == 1) HC_LAUNCH(WF, 1); else if (T <= 4) HC_LAUNCH(WF, 4); else HC_LAUNCH(WF, 8); } while (0)
    if (down.dtype() == at::kHalf) HC_LAUNCH_ROWS(1);
    else                           HC_LAUNCH_ROWS(0);

    #undef HC_LAUNCH_ROWS
    #undef HC_LAUNCH
    #undef HC_LAUNCH_UP
    cuda_check(HC_PEEK_ERROR());
}
