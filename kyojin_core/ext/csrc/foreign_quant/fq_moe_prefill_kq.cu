// Grouped K-quant routed-MoE prefill (Q4_K / Q5_K / Q3_K experts, SwiGLU): the packed expert weights are read straight from the
// slabs (no fp16 weight slab, no per-expert GEMM launch), each 256-block dequantised in registers once per (expert, column tile, row chunk)
// and multiplied against every routed row of that expert in the chunk. Accumulation fp32 end to end; the only rounding is the SwiGLU act
// stored fp16 (it is the down projection's input). Weights dequantise in fp32 exactly as gguf_torch.dequant / the ggml loops (no fp16 weights).
// For cards without a matrix unit and a few rows per expert; the others run prompt_rows.cu.
//
// Rows are expert-sorted on the device (order = argsort(sel)); offs [E + 1] = row offsets per expert (exclusive cumsum of the counts).
// grid (ceil(N / 32), E), 256 threads: thread (column c = tid / 8, sub-group s = tid % 8) owns 32 K-elements of every 256-block of its
// output row, so the 8 threads of a column read one block (144 / 176 / 110 B) together; x rows of the chunk sit in LDS as fp32 (stride 36
// per sub-group: conflict-free float4 broadcasts). An empty expert's blocks return at once. No host sync.
//   gate_up: act[r, n] = fp16( silu(g) * u ), g / u = x[r] . W[n] (optional swiglu clamp: min(g, lim), clamp(u, +-lim))
//   down:    ys[r, n] = act[r] . Wd[n]  (fp32, unweighted)
//   combine: out[t, n] = sum_j w[t, j] * ys[inv[t * topk + j], n]  (fixed order: deterministic)
// Portable CUDA/HIP: no PTX, no shuffles, no wave-size assumption.
#include <cstring>
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "fq_gemv.cuh"
#include "fq_api.h"

namespace {

constexpr int PF_NT = 32;                    // output columns per block
constexpr int PF_SG = 8;                     // 32-element sub-groups of a 256-block = threads per column
constexpr int PF_THREADS = PF_NT * PF_SG;    // 256
constexpr int PF_MR = 16;                    // rows per chunk (max)
constexpr int PF_XS = 36;                    // LDS floats per sub-group (32 + 4 pad)

// the expert hidden is stored saturated: an overflowing product is +-65504, never inf
__device__ __forceinline__ float fq_sat16(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }

template <int FMT> struct pf_fmt;
template <> struct pf_fmt<0> { static constexpr int bytes = FQ_Q4_K_BYTES; };
template <> struct pf_fmt<1> { static constexpr int bytes = FQ_Q5_K_BYTES; };
template <> struct pf_fmt<4> { static constexpr int bytes = FQ_Q3_K_BYTES; };

// the 32 fp32 weights of sub-group s (elements 32 s .. 32 s + 31) of one 256-block
template <int FMT>
__device__ __forceinline__ void pf_dq32(const uint8_t* __restrict__ blk, int s, float* __restrict__ w)
{
    if constexpr (FMT == 0 || FMT == 1)
    {
        __half dh, dmh;
        memcpy(&dh, blk, 2);
        memcpy(&dmh, blk + 2, 2);
        float d = __half2float(dh), dmin = __half2float(dmh);
        int c = s >> 1, hi = s & 1;
        uint8_t sc[2], m[2];
        fq_q4k_scales(blk + 4, c, sc, m);
        float d1 = __fmul_rn(d, (float)sc[hi]);
        float m1 = __fmul_rn(dmin, (float)m[hi]);
        const uint8_t* q = blk + (FMT == 0 ? 16 : 48) + 32 * c;
        #pragma unroll
        for (int l = 0; l < 32; l++)
        {
            int nib = hi ? (q[l] >> 4) : (q[l] & 0xF);
            if constexpr (FMT == 1)
                nib += ((blk[16 + l] >> s) & 1) << 4;
            w[l] = __fsub_rn(__fmul_rn(d1, (float)nib), m1);
        }
    }
    else
    {
        __half dh;
        memcpy(&dh, blk + 108, 2);
        float d = __half2float(dh);
        int nh = s >> 2, j = s & 3;
        float dl0 = __fmul_rn(d, (float)fq_q3k_scale(blk + 96, 2 * s));
        float dl1 = __fmul_rn(d, (float)fq_q3k_scale(blk + 96, 2 * s + 1));
        const uint8_t* q = blk + 32 + 32 * nh;
        #pragma unroll
        for (int l = 0; l < 32; l++)
        {
            int low = (q[l] >> (2 * j)) & 3;
            int bit = (blk[l] >> (4 * nh + j)) & 1;
            w[l] = __fmul_rn(l < 16 ? dl0 : dl1, (float)(low - (bit ? 0 : 4)));
        }
    }
}

// one row chunk of MR rows (MR = 4 / 8 / 16 by the chunk's size): NP = 2 (gate, up) or 1 (down) projections of column n
template <int FMT, int NP, int MR>
__device__ __forceinline__ void pf_chunk(const __half* __restrict__ x, int64_t r0, int mr, int K,
                                         const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1, bool ok, int s,
                                         float (&xsh)[PF_MR][PF_SG * PF_XS], float* __restrict__ acc)
{
    constexpr int BYTES = pf_fmt<FMT>::bytes;
    #pragma unroll
    for (int i = 0; i < NP * MR; i++)
        acc[i] = 0.0f;
    int kb = K / 256;
    for (int b = 0; b < kb; b++)
    {
        __syncthreads();
        for (int i = threadIdx.x; i < MR * 256; i += PF_THREADS)
        {
            int m = i >> 8, k = i & 255;
            xsh[m][(k >> 5) * PF_XS + (k & 31)] = m < mr ? __half2float(x[(r0 + m) * (int64_t)K + b * 256 + k]) : 0.0f;
        }
        __syncthreads();
        float wa[32], wb[32];
        if (ok)
        {
            pf_dq32<FMT>(w0 + (int64_t)b * BYTES, s, wa);
            if constexpr (NP == 2)
                pf_dq32<FMT>(w1 + (int64_t)b * BYTES, s, wb);
        }
        else
        {
            #pragma unroll
            for (int l = 0; l < 32; l++)
                wa[l] = wb[l] = 0.0f;
        }
        #pragma unroll
        for (int m = 0; m < MR; m++)
        {
            const float4* xr = reinterpret_cast<const float4*>(&xsh[m][s * PF_XS]);
            float pa = 0.0f, pb = 0.0f;
            #pragma unroll
            for (int q = 0; q < 8; q++)
            {
                float4 v = xr[q];
                pa = fmaf(wa[4 * q], v.x, pa); pa = fmaf(wa[4 * q + 1], v.y, pa);
                pa = fmaf(wa[4 * q + 2], v.z, pa); pa = fmaf(wa[4 * q + 3], v.w, pa);
                if constexpr (NP == 2)
                {
                    pb = fmaf(wb[4 * q], v.x, pb); pb = fmaf(wb[4 * q + 1], v.y, pb);
                    pb = fmaf(wb[4 * q + 2], v.z, pb); pb = fmaf(wb[4 * q + 3], v.w, pb);
                }
            }
            acc[m] += pa;
            if constexpr (NP == 2)
                acc[MR + m] += pb;
        }
    }
    __syncthreads();
}

// sum the 8 sub-group partials of column c through LDS (xsh reused: MR x 256 floats) -> thread (m, c) for m = tid / 32 .. step 8
template <int MR>
__device__ __forceinline__ void pf_reduce(const float* __restrict__ acc, float (&xsh)[PF_MR][PF_SG * PF_XS], float* __restrict__ out_mc)
{
    float* red = &xsh[0][0];                     // [MR][256] view, 16 KB fits in xsh
    #pragma unroll
    for (int m = 0; m < MR; m++)
        red[m * PF_THREADS + threadIdx.x] = acc[m];
    __syncthreads();
    // thread t -> (m = t / 32 + 8 i, c = t % 32): sums red[m][c * 8 + 0..7]
    #pragma unroll
    for (int i = 0; i < (MR + 7) / 8; i++)
    {
        int m = threadIdx.x / PF_NT + 8 * i;
        int c = threadIdx.x % PF_NT;
        float v = 0.0f;
        if (m < MR)
        {
            #pragma unroll
            for (int j = 0; j < PF_SG; j++)
                v = __fadd_rn(v, red[m * PF_THREADS + c * PF_SG + j]);
        }
        out_mc[i] = v;
    }
    __syncthreads();
}

template <int FMT, int MR>
__device__ __forceinline__ void pf_gate_up_chunk(const __half* __restrict__ x, int64_t r0, int mr, int K, int I, int n0,
                                                 const uint8_t* gr, const uint8_t* ur, bool ok, int s, float clamp_lim,
                                                 __half* __restrict__ act, float (&xsh)[PF_MR][PF_SG * PF_XS])
{
    float acc[2 * MR];
    pf_chunk<FMT, 2, MR>(x, r0, mr, K, gr, ur, ok, s, xsh, acc);
    float g[(MR + 7) / 8], u[(MR + 7) / 8];
    pf_reduce<MR>(acc, xsh, g);
    pf_reduce<MR>(acc + MR, xsh, u);
    #pragma unroll
    for (int i = 0; i < (MR + 7) / 8; i++)
    {
        int m = threadIdx.x / PF_NT + 8 * i;
        int n = n0 + threadIdx.x % PF_NT;
        if (m < mr && m < MR && n < I)
        {
            float gv = g[i], uv = u[i];
            if (clamp_lim > 0.0f)
            {
                gv = fminf(gv, clamp_lim);
                uv = fmaxf(fminf(uv, clamp_lim), -clamp_lim);
            }
            act[(r0 + m) * (int64_t)I + n] = __float2half_rn(fq_sat16(gv / (1.0f + expf(-gv)) * uv));
        }
    }
}

template <int FMT, int MR>
__device__ __forceinline__ void pf_down_chunk(const __half* __restrict__ a, int64_t r0, int mr, int I, int H, int n0,
                                              const uint8_t* dr, bool ok, int s, float* __restrict__ ys, float (&xsh)[PF_MR][PF_SG * PF_XS])
{
    float acc[MR];
    pf_chunk<FMT, 1, MR>(a, r0, mr, I, dr, nullptr, ok, s, xsh, acc);
    float y[(MR + 7) / 8];
    pf_reduce<MR>(acc, xsh, y);
    #pragma unroll
    for (int i = 0; i < (MR + 7) / 8; i++)
    {
        int m = threadIdx.x / PF_NT + 8 * i;
        int n = n0 + threadIdx.x % PF_NT;
        if (m < mr && m < MR && n < H)
            ys[(r0 + m) * (int64_t)H + n] = y[i];
    }
}

template <int FMT>
__global__ void __launch_bounds__(PF_THREADS) pf_gate_up_kernel(const __half* __restrict__ xs, const int64_t* __restrict__ offs,
                                                                const int64_t* __restrict__ gptr, const int64_t* __restrict__ uptr,
                                                                int64_t gstride, int64_t ustride, __half* __restrict__ act,
                                                                int I, int K, float clamp_lim)
{
    __shared__ __align__(16) float xsh[PF_MR][PF_SG * PF_XS];
    int e = blockIdx.y;
    int64_t lo = offs[e], hi = offs[e + 1];
    if (hi <= lo)
        return;
    int c = threadIdx.x / PF_SG, s = threadIdx.x % PF_SG;
    int n0 = blockIdx.x * PF_NT;
    int n = n0 + c;
    bool ok = n < I;
    const uint8_t* gr = reinterpret_cast<const uint8_t*>(gptr[e]) + (int64_t)(ok ? n : 0) * gstride;
    const uint8_t* ur = reinterpret_cast<const uint8_t*>(uptr[e]) + (int64_t)(ok ? n : 0) * ustride;
    for (int64_t r0 = lo; r0 < hi; r0 += PF_MR)
    {
        int mr = (int)min((int64_t)PF_MR, hi - r0);
        if (mr <= 4)
            pf_gate_up_chunk<FMT, 4>(xs, r0, mr, K, I, n0, gr, ur, ok, s, clamp_lim, act, xsh);
        else if (mr <= 8)
            pf_gate_up_chunk<FMT, 8>(xs, r0, mr, K, I, n0, gr, ur, ok, s, clamp_lim, act, xsh);
        else
            pf_gate_up_chunk<FMT, 16>(xs, r0, mr, K, I, n0, gr, ur, ok, s, clamp_lim, act, xsh);
    }
}

template <int FMT>
__global__ void __launch_bounds__(PF_THREADS) pf_down_kernel(const __half* __restrict__ act, const int64_t* __restrict__ offs,
                                                             const int64_t* __restrict__ dptr, int64_t dstride, float* __restrict__ ys,
                                                             int H, int I)
{
    __shared__ __align__(16) float xsh[PF_MR][PF_SG * PF_XS];
    int e = blockIdx.y;
    int64_t lo = offs[e], hi = offs[e + 1];
    if (hi <= lo)
        return;
    int c = threadIdx.x / PF_SG, s = threadIdx.x % PF_SG;
    int n0 = blockIdx.x * PF_NT;
    int n = n0 + c;
    bool ok = n < H;
    const uint8_t* dr = reinterpret_cast<const uint8_t*>(dptr[e]) + (int64_t)(ok ? n : 0) * dstride;
    for (int64_t r0 = lo; r0 < hi; r0 += PF_MR)
    {
        int mr = (int)min((int64_t)PF_MR, hi - r0);
        if (mr <= 4)
            pf_down_chunk<FMT, 4>(act, r0, mr, I, H, n0, dr, ok, s, ys, xsh);
        else if (mr <= 8)
            pf_down_chunk<FMT, 8>(act, r0, mr, I, H, n0, dr, ok, s, ys, xsh);
        else
            pf_down_chunk<FMT, 16>(act, r0, mr, I, H, n0, dr, ok, s, ys, xsh);
    }
}

__global__ void pf_combine_kernel(const float* __restrict__ ys, const int64_t* __restrict__ inv, const float* __restrict__ w,
                                  float* __restrict__ out, int H, int topk)
{
    int t = blockIdx.y;
    for (int n = blockIdx.x * blockDim.x + threadIdx.x; n < H; n += gridDim.x * blockDim.x)
    {
        float acc = 0.0f;
        for (int j = 0; j < topk; j++)
        {
            int64_t a = (int64_t)t * topk + j;
            acc = fmaf(w[a], ys[inv[a] * (int64_t)H + n], acc);
        }
        out[(int64_t)t * H + n] = acc;
    }
}

template <int FMT>
void pf_launch_gate_up(dim3 grid, cudaStream_t st, const torch::Tensor& xs, const torch::Tensor& offs, const torch::Tensor& gp,
                       const torch::Tensor& up, int64_t gs, int64_t us, torch::Tensor& act, int I, int K, float lim)
{
    pf_gate_up_kernel<FMT><<<grid, PF_THREADS, 0, st>>>(
        reinterpret_cast<const __half*>(xs.data_ptr<at::Half>()), offs.data_ptr<int64_t>(), gp.data_ptr<int64_t>(), up.data_ptr<int64_t>(),
        gs, us, reinterpret_cast<__half*>(act.data_ptr<at::Half>()), I, K, lim);
}

template <int FMT>
void pf_launch_down(dim3 grid, cudaStream_t st, const torch::Tensor& act, const torch::Tensor& offs, const torch::Tensor& dp, int64_t ds,
                    torch::Tensor& ys, int H, int I)
{
    pf_down_kernel<FMT><<<grid, PF_THREADS, 0, st>>>(
        reinterpret_cast<const __half*>(act.data_ptr<at::Half>()), offs.data_ptr<int64_t>(), dp.data_ptr<int64_t>(), ds,
        ys.data_ptr<float>(), H, I);
}

}  // namespace

bool fq_moe_prefill_kq_supported(int64_t fmt)
{
    return fmt == 0 || fmt == 1 || fmt == 4;
}

// xs [A, H] fp16 expert-sorted rows; offs [E + 1] int64; inv [A] int64 (sorted position of assignment a = t * topk + j); w [A] fp32;
// gate / up / down pointer tables [E] int64 (row strides in bytes); act [A, I] fp16 and ys [A, H] fp32 scratch; out [T, H] fp32.
void fq_moe_prefill_kq(torch::Tensor xs, torch::Tensor offs, torch::Tensor inv, torch::Tensor w,
                       torch::Tensor gate_ptrs, torch::Tensor up_ptrs, torch::Tensor down_ptrs,
                       int64_t gate_stride, int64_t up_stride, int64_t down_stride,
                       int64_t fmt_ug, int64_t fmt_down, int64_t inter,
                       torch::Tensor act, torch::Tensor ys, torch::Tensor out, double clamp_lim)
{
    TORCH_CHECK_DTYPE(xs, kHalf);
    TORCH_CHECK_DTYPE(act, kHalf);
    TORCH_CHECK_DTYPE(ys, kFloat);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK_DTYPE(w, kFloat);
    TORCH_CHECK_DTYPE(offs, kLong);
    TORCH_CHECK_DTYPE(inv, kLong);
    TORCH_CHECK_DTYPE(gate_ptrs, kLong);
    TORCH_CHECK_DTYPE(up_ptrs, kLong);
    TORCH_CHECK_DTYPE(down_ptrs, kLong);
    TORCH_CHECK(fq_moe_prefill_kq_supported(fmt_ug) && fq_moe_prefill_kq_supported(fmt_down), "fq_moe_prefill_kq: format not supported");
    TORCH_CHECK(xs.dim() == 2 && act.dim() == 2 && ys.dim() == 2 && out.dim() == 2, "fq_moe_prefill_kq: xs / act / ys / out must be 2-D");
    TORCH_CHECK(xs.is_contiguous() && offs.is_contiguous() && inv.is_contiguous() && w.is_contiguous() && gate_ptrs.is_contiguous() &&
                up_ptrs.is_contiguous() && down_ptrs.is_contiguous() && act.is_contiguous() && ys.is_contiguous() && out.is_contiguous(),
                "fq_moe_prefill_kq: tensors must be contiguous");
    int H = (int)xs.size(1);
    int I = (int)inter;
    int E = (int)gate_ptrs.numel();
    int T = (int)out.size(0);
    int A = (int)xs.size(0);
    TORCH_CHECK(T > 0 && E > 0 && H > 0 && I > 0, "fq_moe_prefill_kq: T, E, H and I must be positive");     // before A % T
    TORCH_CHECK(H % 256 == 0 && I % 256 == 0, "fq_moe_prefill_kq: widths must be multiples of 256");
    TORCH_CHECK(A % T == 0 && offs.numel() == E + 1 && inv.numel() == A && w.numel() == A, "fq_moe_prefill_kq: shapes");
    TORCH_CHECK(up_ptrs.numel() == E && down_ptrs.numel() == E, "fq_moe_prefill_kq: up / down pointer tables must have E entries");
    TORCH_CHECK(act.size(0) == A && act.size(1) == I && ys.size(0) == A && ys.size(1) == H && out.size(1) == H,
                "fq_moe_prefill_kq: act [A, I], ys [A, H], out [T, H]");
    at::cuda::CUDAGuard guard(xs.device());
    auto st = at::cuda::getCurrentCUDAStream().stream();
    float lim = (float)clamp_lim;
    dim3 gu((I + PF_NT - 1) / PF_NT, E);
    switch (fmt_ug)
    {
        case 0: pf_launch_gate_up<0>(gu, st, xs, offs, gate_ptrs, up_ptrs, gate_stride, up_stride, act, I, H, lim); break;
        case 1: pf_launch_gate_up<1>(gu, st, xs, offs, gate_ptrs, up_ptrs, gate_stride, up_stride, act, I, H, lim); break;
        default: pf_launch_gate_up<4>(gu, st, xs, offs, gate_ptrs, up_ptrs, gate_stride, up_stride, act, I, H, lim); break;
    }
    dim3 gd((H + PF_NT - 1) / PF_NT, E);
    switch (fmt_down)
    {
        case 0: pf_launch_down<0>(gd, st, act, offs, down_ptrs, down_stride, ys, H, I); break;
        case 1: pf_launch_down<1>(gd, st, act, offs, down_ptrs, down_stride, ys, H, I); break;
        default: pf_launch_down<4>(gd, st, act, offs, down_ptrs, down_stride, ys, H, I); break;
    }
    int topk = A / T;
    pf_combine_kernel<<<dim3((H + 255) / 256, T), 256, 0, st>>>(ys.data_ptr<float>(), inv.data_ptr<int64_t>(), w.data_ptr<float>(),
                                                              out.data_ptr<float>(), H, topk);
}
