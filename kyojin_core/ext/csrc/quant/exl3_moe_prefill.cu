// Grouped EXL3 MoE prefill (see exl3_moe_prefill.cuh): gfx11.5 WMMA on ROCm, mma.sync on CUDA.
//
// Pipeline per MoE layer (8 launches, independent of the expert count):
//   1. metadata: expert offsets, inverse order, compacted (expert, 64-row tile) list
//   2. gather + input Hadamard (gate suh, up suh) into expert-sorted rows
//   3. grouped GEMM gate+up: trellis tiles decoded inside the GEMM (ROCm: to LDS for v_wmma 16x16x16;
//      CUDA: straight into mma.sync m16n8k16 B fragments)
//   4. output Hadamard (svh) of gate and up, SiLU(g) * u, input Hadamard of down (suh)
//   5. grouped GEMM down (fp32 out)
//   6. output Hadamard of down (svh)
//   7. weighted per-token reduce over top-k (fixed slot order, deterministic)
// The per-row math of 2/4/6 matches LinearEXL3.reconstruct_hgemm (had_r_128 before/after the
// GEMM, fp16 intermediates); only the GEMM accumulation order differs.

#if defined(USE_ROCM)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_fp16.h>
#endif
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ops/empty.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"
#if defined(USE_ROCM)
#include "../hip/hip_mma.cuh"
#else
#include "../ptx.cuh"
#endif
#if defined(USE_ROCM)
#define EXL3_DQ_QUAD
#endif
#include "exl3_dq.cuh"
#include "exl3_moe_prefill.cuh"
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <type_traits>

// The pipeline (metadata, gather, act, reduce, host entries) is shared by both backends; only the grouped GEMM differs:
// gfx11.5 v_wmma (mpw / mpw2 below) on ROCm, mma.sync m16n8k16 with the trellis decoded straight into B fragments (mpc) on CUDA.
#if !defined(USE_ROCM)
typedef cudaStream_t hipStream_t;
#define hipPeekAtLastError cudaPeekAtLastError
#endif

__device__ __forceinline__ int mpw_shfl(int v, int k)
{
#if defined(USE_ROCM)
    return __shfl(v, k, 32);
#else
    return __shfl_sync(0xffffffffu, v, k, 32);
#endif
}

__device__ __forceinline__ float mpw_shfl(float v, int k)
{
#if defined(USE_ROCM)
    return __shfl(v, k, 32);
#else
    return __shfl_sync(0xffffffffu, v, k, 32);
#endif
}

namespace mpw
{
constexpr int MT = 128;                 // rows per tile (one expert per tile)
constexpr int NT = 128;                 // output columns per block
constexpr int KS = 2;                   // 16-wide k slices per main-loop iteration
constexpr int THREADS = 256;            // 8 waves: 2 (row groups, interleaved) x 4 (cols, 32 each)
constexpr int RG = MT / 32;             // 16-row groups per wave
constexpr int NTILES = NT / 16;
constexpr int A_STRIDE = KS * 16 + 8;   // halves per LDS A row (padded)
constexpr int TILE_SHIFT = 16;          // tile id = expert << 16 | m-tile
constexpr float HAD_SCALE = 0.088388347648f;
}

// ---------------------------------------------------------------------------------------------
// Metadata: exclusive scan of counts, inverse order, tile list

__global__ void mpw_metadata_kernel
(
    const int64_t* expert_count,
    const int64_t* order,
    int64_t* expert_offsets,
    int64_t* inverse_order,
    int* tiles,
    int* num_tiles_out,
    int experts,
    int assignments,
    int mt,
    const int* egroup = nullptr,    // mixed-K: only experts with egroup[e] == group get tiles
    int group = 0
)
{
    if (order)
    {
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x;
             idx < assignments; idx += blockDim.x * gridDim.x)
        {
            const int64_t original_slot = order[idx];
            if (original_slot >= 0 && original_slot < assignments)
                inverse_order[original_slot] = idx;
        }
    }
    if (blockIdx.x != 0) return;

    __shared__ int64_t warp_off[32];
    __shared__ int warp_chk[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    int64_t run_off = 0;
    int run_chk = 0;
    if (threadIdx.x == 0) expert_offsets[0] = 0;
    for (int base = 0; base < experts; base += blockDim.x)
    {
        const int e = base + threadIdx.x;
        const int64_t count = e < experts ? expert_count[e] : 0;
        const bool mine = !egroup || e >= experts || egroup[e] == group;
        const int nch = mine ? (int) ((count + mt - 1) / mt) : 0;
        int64_t so = count; int sc = nch;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1)
        {
            const int64_t to = __shfl_up_sync(0xffffffffu, so, o);
            const int tc = __shfl_up_sync(0xffffffffu, sc, o);
            if (lane >= o) { so += to; sc += tc; }
        }
        if (lane == 31) { warp_off[warp] = so; warp_chk[warp] = sc; }
        __syncthreads();
        int64_t wbase_o = run_off; int wbase_c = run_chk;
        for (int w = 0; w < warp; ++w) { wbase_o += warp_off[w]; wbase_c += warp_chk[w]; }
        const int64_t excl_o = wbase_o + so - count;
        const int excl_c = wbase_c + sc - nch;
        if (e < experts)
        {
            expert_offsets[e + 1] = excl_o + count;
            for (int c = 0; c < nch; ++c)
                tiles[excl_c + c] = (e << mpw::TILE_SHIFT) | c;
        }
        __syncthreads();
        for (int w = 0; w < nwarps; ++w) { run_off += warp_off[w]; run_chk += warp_chk[w]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) *num_tiles_out = run_chk;
}

// ---------------------------------------------------------------------------------------------
// Warp-level 128-wide Hadamard helpers with explicit scale pointers (scale already offset to the
// 128-block). Same arithmetic as had_hf_r_128_inner / had_ff_r_128_inner.

__device__ __forceinline__ void mpw_had_h(half4& v, const half* pre, const half* post, int t)
{
    if (pre)
    {
        half4 s = ((const half4*) pre)[t];
        v.x = __hmul2(v.x, s.x);
        v.y = __hmul2(v.y, s.y);
    }
    float v0 = __half2float(__low2half(v.x));
    float v1 = __half2float(__high2half(v.x));
    float v2 = __half2float(__low2half(v.y));
    float v3 = __half2float(__high2half(v.y));
    float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    shuffle_had_f4x32(h0, h1, h2, h3, t);
    const float r = mpw::HAD_SCALE;
    v.x = sat_half2(h0 * r, h1 * r);
    v.y = sat_half2(h2 * r, h3 * r);
    if (post)
    {
        half4 s = ((const half4*) post)[t];
        v.x = __hmul2(v.x, s.x);
        v.y = __hmul2(v.y, s.y);
    }
}

// Gather token rows into expert-sorted order and apply the input transform of gate and up.
// One wave per (projection, token row, 128-block): the A row is read ONCE and scattered to the
// row's top_k sorted slots (before, each (proj, slot, blk) wave re-read A -> top_k x redundant
// row reads). Per-element arithmetic is unchanged (same A bytes, same per-expert suh).
__global__ __launch_bounds__(256)
void mpw_gather_had_kernel
(
    const half* __restrict__ A,
    half* __restrict__ out,
    const int64_t* __restrict__ selected,
    const int64_t* __restrict__ inverse_order,
    const int64_t* __restrict__ suh_0,
    const int64_t* __restrict__ suh_1,
    int assignments,
    int top_k,
    int width,
    int projections,
    int lda,                             // A row pitch (elements, >= width)
    int a_rows                           // rows of A; token rows past it (aligned-layout padding) read as zero
)
{
    const int blocks = width / 128;
    const int rows = assignments / top_k;
    const int64_t job = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (int64_t) projections * rows * blocks) return;
    const int t = threadIdx.x & 31;
    const int blk = job % blocks;
    const int r = (job / blocks) % rows;
    const int proj = job / ((int64_t) rows * blocks);
    const half4 v0 = r < a_rows ? ((const half4*) (A + (int64_t) r * lda + blk * 128))[t]
                                : half4(__float2half2_rn(0.f), __float2half2_rn(0.f));
    for (int k = 0; k < top_k; ++k)
    {
        const int64_t orig = (int64_t) r * top_k + k;
        const int64_t slot = inverse_order[orig];
        const int64_t e = selected[orig];
        const half* suh = (const half*) (proj ? suh_1 : suh_0)[e];
        half4 v = v0;
        mpw_had_h(v, suh + blk * 128, nullptr, t);
        ((half4*) (out + ((int64_t) proj * assignments + slot) * width + blk * 128))[t] = v;
    }
}

// Output transform of gate and up, SiLU(g) * u, input transform of down. In place into the
// gate half of gu (rows 0..A-1). act_limit > 0 applies the GLM-5.3-Flash clamped SwiGLU,
// min(silu(g), L) * clamp(u, -L, L), bit-for-bit the expression exl3_dec.cu's swiglu_act()
// and activation_kernels.cuh's ACT_SILU use; act_limit == 0 keeps the unclamped form.
__global__ __launch_bounds__(256)
void mpw_act_kernel
(
    half* __restrict__ gu,
    const int64_t* __restrict__ selected,
    const int64_t* __restrict__ order,
    const int64_t* __restrict__ g_svh,
    const int64_t* __restrict__ u_svh,
    const int64_t* __restrict__ d_suh,
    int assignments,
    int width,
    float act_limit,
    float act_beta = 0.0f,
    float act_linear_beta = 0.0f,
    const int* __restrict__ i_of = nullptr,     // per-expert I_e; width stays the row stride
    int gated = 1                               // 0: 2-matrix experts, relu(c tanh(u / c))^2 on the up rows (c = act_limit, 0 = plain)
)
{
    const int blocks = width / 128;
    const int64_t job = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (int64_t) assignments * blocks) return;
    const int t = threadIdx.x & 31;
    const int blk = job % blocks;
    const int slot = job / blocks;
    const int64_t e = selected[order[slot]];
    if (i_of && blk * 128 >= i_of[e]) return;   // dead columns of a narrow expert: the down GEMM never reads them
    half* gp = gu + (int64_t) slot * width + blk * 128;
    if (!gated)                                 // up is projection 0: transform, activate, down input transform, in place
    {
        half4 v = ((half4*) gp)[t];
        mpw_had_h(v, nullptr, (const half*) u_svh[e] + blk * 128, t);
        auto sq = [act_limit] (half x) -> half
        {
            const float u = __half2float(x);
            const float r = fmaxf(act_limit > 0.0f ? act_limit * tanhf(u / act_limit) : u, 0.0f);
            return __float2half_rn(fminf(r * r, 65504.0f));
        };
        v.x = __halves2half2(sq(__low2half(v.x)), sq(__high2half(v.x)));
        v.y = __halves2half2(sq(__low2half(v.y)), sq(__high2half(v.y)));
        mpw_had_h(v, (const half*) d_suh[e] + blk * 128, nullptr, t);
        ((half4*) gp)[t] = v;
        return;
    }
    half* up = gu + ((int64_t) assignments + slot) * width + blk * 128;
    half4 g = ((half4*) gp)[t];
    half4 u = ((half4*) up)[t];
    mpw_had_h(g, nullptr, (const half*) g_svh[e] + blk * 128, t);
    mpw_had_h(u, nullptr, (const half*) u_svh[e] + blk * 128, t);
    half4 a;
    if (act_beta > 0.0f)
    {
        auto situ = [act_beta, act_linear_beta] (half gx, half ux) -> half
        {
            const float gf = __half2float(gx);
            float uf = __half2float(ux);
            const float sig = 1.0f / (1.0f + expf(-gf));
            const float act_v = act_beta * tanhf(gf / act_beta) * sig;
            if (act_linear_beta > 0.0f)
                uf = act_linear_beta * tanhf(uf / act_linear_beta);
            const float prod = fminf(fmaxf(act_v * uf, -65504.0f), 65504.0f);
            return __float2half_rn(prod);
        };
        a.x = __halves2half2(situ(__low2half(g.x), __low2half(u.x)), situ(__high2half(g.x), __high2half(u.x)));
        a.y = __halves2half2(situ(__low2half(g.y), __low2half(u.y)), situ(__high2half(g.y), __high2half(u.y)));
    }
    else
    {
        auto act = [] (half x) -> half
        {
            const float f = __half2float(x);
            return __float2half_rn(f / (1.0f + expf(-f)));
        };
        // Unclamped: exactly the half2 multiply the pre-act_limit kernel did. Clamped: the fp16
        // min/max order of activation_kernels.cuh's ACT_SILU / exl3_dec.cu's swiglu_act
        const bool clamp = act_limit != 0.0f;
        const half lim = __float2half_rn(act_limit);
        const half nlim = __float2half_rn(-act_limit);
        auto swiglu = [&] (half2 u2, half g0, half g1) -> half2
        {
            half s0 = act(g0), s1 = act(g1);
            if (clamp)
            {
                s0 = __hmin(s0, lim);
                s1 = __hmin(s1, lim);
                u2 = __halves2half2(
                    __hmin(__hmax(__low2half(u2), nlim), lim),
                    __hmin(__hmax(__high2half(u2), nlim), lim));
            }
            // __hmul2 saturated: the exact fp32 product of two halves rounded once, never inf
            auto mul = [] (half x, half y) -> half { return __float2half_rn(fminf(fmaxf(__half2float(x) * __half2float(y), -65504.0f), 65504.0f)); };
            return __halves2half2(mul(s0, __low2half(u2)), mul(s1, __high2half(u2)));
        };
        a.x = swiglu(u.x, __low2half(g.x), __high2half(g.x));
        a.y = swiglu(u.y, __low2half(g.y), __high2half(g.y));
    }
    mpw_had_h(a, (const half*) d_suh[e] + blk * 128, nullptr, t);
    ((half4*) gp)[t] = a;
}

// Down output transform fused into the reduce: output[token, blk] = sum_k w_k * (H128(d_k) * svh_e_k),
// d_k = fp32 down GEMM row of the token's k-th pick, w_k = fp32 routing weight: the weighted
// combine runs entirely in fp32. One wave per (token, 128-block), k ascending.
__global__ __launch_bounds__(256)
void mpw_reduce_had_kernel
(
    const float* __restrict__ sorted_rows,
    const int64_t* __restrict__ selected,
    const float* __restrict__ weights,
    const int64_t* __restrict__ inverse_order,
    const int64_t* __restrict__ svh_table,
    float* __restrict__ output,
    int rows,
    int top_k,
    int width,
    const half* __restrict__ addend,
    int addend_rows,
    const float* __restrict__ addend_gate = nullptr
)
{
    const int blocks = width / 128;
    const int64_t job = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (int64_t) rows * blocks) return;
    const int t = threadIdx.x & 31;
    const int blk = job % blocks;
    const int64_t row = job / blocks;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < top_k; ++k)
    {
        const int64_t slot = inverse_order[row * top_k + k];
        const int64_t e = selected[row * top_k + k];
        const float w = weights[row * top_k + k];
        const float4 fv = ((const float4*) (sorted_rows + slot * width + blk * 128))[t];
        float v0 = fv.x, v1 = fv.y, v2 = fv.z, v3 = fv.w;
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        const half4 sc = ((const half4*) ((const half*) svh_table[e] + blk * 128))[t];
        const float r = mpw::HAD_SCALE * w;
        sum.x += h0 * r * __low2float(sc.x);
        sum.y += h1 * r * __high2float(sc.x);
        sum.z += h2 * r * __low2float(sc.y);
        sum.w += h3 * r * __high2float(sc.y);
    }
    // Shared-expert output (fp16 GEMM result) added in the epilogue (EXL3_NC2_SHARED_FUSE): the exact
    // fp16 -> fp32 widen and the single fp32 add of the `y.copy_(y_)` + `final += y` pair it replaces.
    // Rows past addend_rows (alignment dummies) skip it.
    // EXL3_SHGATE_REDUCE: a sigmoid-gated shared expert (Qwen3.8) adds float(a) * s[row], s = sigmoid(gate) in fp32:
    // one fp32 multiply then one fp32 add, unfused (__fmul_rn / __fadd_rn), the arithmetic of gr_pf.shgate_add
    // (enable_fp_fusion = False) that it replaces, applied to the same routed fp32 sum.
    if (addend && row < addend_rows)
    {
        const half4 a = ((const half4*) (addend + row * width + blk * 128))[t];
        if (addend_gate)
        {
            // HIP maps __fmul_rn / __fadd_rn to plain operators and -ffp-contract=fast fuses them into an fma: the empty asm
            // makes each product an opaque value, so the add stays a separate rounding (shgate_add is unfused)
            const float g = addend_gate[row];
            float p0 = __low2float(a.x) * g, p1 = __high2float(a.x) * g, p2 = __low2float(a.y) * g, p3 = __high2float(a.y) * g;
#if defined(USE_ROCM)
            asm volatile("" : "+v"(p0), "+v"(p1), "+v"(p2), "+v"(p3));
#else
            asm volatile("" : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3));
#endif
            sum.x += p0; sum.y += p1; sum.z += p2; sum.w += p3;
        }
        else
        {
            sum.x += __low2float(a.x); sum.y += __high2float(a.x);
            sum.z += __low2float(a.y); sum.w += __high2float(a.y);
        }
    }
    ((float4*) (output + row * width + blk * 128))[t] = sum;
}

// ---------------------------------------------------------------------------------------------
// Glue v2 (EXL3_MPW_GLUE=1, default off). Same per-element arithmetic as the kernels above, same
// output bytes. Two changes: (1) the top_k index chain (inverse_order -> selected -> table pointer
// -> data) is fetched ONCE per wave, lane k holding pick k, and broadcast with shuffles, instead of
// a serial dependent load chain per pick; (2) the picks are unrolled so loads of different picks
// are in flight together. Gather also serves gate and up from one wave (shares the A row and the
// index chain). Needs top_k <= 32 (host check) and projections == 2.
#define MPW_GLUE_TK_MAX 32

__device__ __forceinline__ int64_t mpw_bcast64(int64_t v, int k)
{
    const int lo = mpw_shfl((int) (uint32_t) v, k);
    const int hi = mpw_shfl((int) (uint32_t) ((uint64_t) v >> 32), k);
    return (int64_t) (((uint64_t) (uint32_t) hi << 32) | (uint64_t) (uint32_t) lo);
}

__global__ __launch_bounds__(256)
void mpw_gather_had2_kernel
(
    const half* __restrict__ A,
    half* __restrict__ out,
    const int64_t* __restrict__ selected,
    const int64_t* __restrict__ inverse_order,
    const int64_t* __restrict__ suh_0,
    const int64_t* __restrict__ suh_1,
    int assignments,
    int top_k,
    int width,
    int lda,
    int a_rows
)
{
    const int blocks = width / 128;
    const int rows = assignments / top_k;
    const int64_t job = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (int64_t) rows * blocks) return;
    const int t = threadIdx.x & 31;
    const int blk = job % blocks;
    const int64_t r = job / blocks;
    int64_t slot_l = 0, p0_l = 0, p1_l = 0;
    if (t < top_k)
    {
        const int64_t orig = r * top_k + t;
        slot_l = inverse_order[orig];
        const int64_t e = selected[orig];
        p0_l = suh_0[e];
        p1_l = suh_1[e];
    }
    const half4 v0 = r < a_rows ? ((const half4*) (A + (int64_t) r * lda + blk * 128))[t]
                                : half4(__float2half2_rn(0.f), __float2half2_rn(0.f));
    #pragma unroll 5
    for (int k = 0; k < top_k; ++k)
    {
        const int64_t slot = mpw_bcast64(slot_l, k);
        const half* s0 = (const half*) mpw_bcast64(p0_l, k);
        const half* s1 = (const half*) mpw_bcast64(p1_l, k);
        half4 va = v0, vb = v0;
        mpw_had_h(va, s0 + blk * 128, nullptr, t);
        mpw_had_h(vb, s1 + blk * 128, nullptr, t);
        ((half4*) (out + (int64_t) slot * width + blk * 128))[t] = va;
        ((half4*) (out + ((int64_t) assignments + slot) * width + blk * 128))[t] = vb;
    }
}

template <int TK>
__global__ __launch_bounds__(256)
void mpw_reduce_had2_kernel
(
    const float* __restrict__ sorted_rows,
    const int64_t* __restrict__ selected,
    const float* __restrict__ weights,
    const int64_t* __restrict__ inverse_order,
    const int64_t* __restrict__ svh_table,
    float* __restrict__ output,
    int rows,
    int width
)
{
    const int blocks = width / 128;
    const int64_t job = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (job >= (int64_t) rows * blocks) return;
    const int t = threadIdx.x & 31;
    const int blk = job % blocks;
    const int64_t row = job / blocks;
    int64_t slot_l = 0, p_l = 0;
    float w_l = 0.f;
    if (t < TK)
    {
        const int64_t orig = row * TK + t;
        slot_l = inverse_order[orig];
        p_l = svh_table[selected[orig]];
        w_l = weights[orig];
    }
    float4 fv[TK];
    #pragma unroll
    for (int k = 0; k < TK; ++k)
    {
        const int64_t slot = mpw_bcast64(slot_l, k);
        fv[k] = ((const float4*) (sorted_rows + slot * width + blk * 128))[t];
    }
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int k = 0; k < TK; ++k)
    {
        const float w = mpw_shfl(w_l, k);
        const half* svh = (const half*) mpw_bcast64(p_l, k);
        float v0 = fv[k].x, v1 = fv[k].y, v2 = fv[k].z, v3 = fv[k].w;
        float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
        float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
        shuffle_had_f4x32(h0, h1, h2, h3, t);
        const half4 sc = ((const half4*) (svh + blk * 128))[t];
        const float r = mpw::HAD_SCALE * w;
        sum.x += h0 * r * __low2float(sc.x);
        sum.y += h1 * r * __high2float(sc.x);
        sum.z += h2 * r * __low2float(sc.y);
        sum.w += h3 * r * __high2float(sc.y);
    }
    ((float4*) (output + row * width + blk * 128))[t] = sum;
}

#if defined(USE_ROCM)

// ---------------------------------------------------------------------------------------------
// Grouped GEMM: blockIdx.x = 128-column block, blockIdx.y = tile slot, blockIdx.z = projection

// Fragment loads (LDM): 0 = each lane reads its full 16-k row (lanes 16-31 re-read lanes 0-15's
// bytes: half the LDS read traffic is duplicate); 1 = each lane reads one 8-k half (lanes 0-15 k 0-7,
// lanes 16-31 k 8-15) and v_permlanex16 fetches the other half from lane ^ 16. Lanes 16-31 then hold
// k 8-15 in the low 4 dwords and k 0-7 in the high 4, for A and B alike: v_wmma_f32_16x16x16_f16 on
// gfx1151 computes the odd output rows from the upper half-wave's own A/B, and a k permutation applied
// to both operands leaves the dot product unchanged (scratch/probe_lanes.cu, mode up-kswap).
#if defined(EXL3_HIP_WMMA_GFX115)
__device__ __forceinline__ HipFp16x16 mpw_frag_x16(const half* p)
{
    const uint4 o = *((const uint4*) p);
    uint4 q;
    q.x = __builtin_amdgcn_permlanex16(o.x, o.x, 0x76543210, 0xfedcba98, false, false);
    q.y = __builtin_amdgcn_permlanex16(o.y, o.y, 0x76543210, 0xfedcba98, false, false);
    q.z = __builtin_amdgcn_permlanex16(o.z, o.z, 0x76543210, 0xfedcba98, false, false);
    q.w = __builtin_amdgcn_permlanex16(o.w, o.w, 0x76543210, 0xfedcba98, false, false);
    HipFp16x16 f;
    ((uint4*) &f)[0] = o;
    ((uint4*) &f)[1] = q;
    return f;
}
#endif  // EXL3_HIP_WMMA_GFX115

template <int bits, bool HALF, bool OUT_FP32, int DBG = 0, int PFD = 2, int CB = 2, int LDM = 0>
__global__ __launch_bounds__(mpw::THREADS)
void mpw_gemm_kernel
(
    const half* __restrict__ A,
    int64_t a_proj_stride,
    const int64_t* __restrict__ expert_offsets,
    const int* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int64_t* __restrict__ B_table_0,
    const int64_t* __restrict__ B_table_1,
    void* __restrict__ C,
    int64_t c_proj_stride,
    int size_k,
    int size_n,
    int a_ld                        // A row pitch in elements (>= size_k); the old mpw kernel needs a_ld == size_k
)
{
#if defined(EXL3_HIP_WMMA_GFX115)
    using namespace mpw;
    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr int SEG = NTILES * TWORDS;
    constexpr int WORDS = KS * SEG;
    constexpr int WLOADS = (WORDS + THREADS - 1) / THREADS;
    constexpr int ALOADS = MT * KS * 16 / 8 / THREADS;
    static_assert(ALOADS * THREADS * 8 == MT * KS * 16, "whole 16-byte A loads");

    if (blockIdx.y >= *num_tiles) return;
    const int tile = tiles[blockIdx.y];
    const int expert = tile >> TILE_SHIFT;
    const int mtile = tile & ((1 << TILE_SHIFT) - 1);
    const int64_t row0 = expert_offsets[expert] + (int64_t) mtile * MT;
    const int rows = (int) min((int64_t) MT, expert_offsets[expert + 1] - row0);
    const int proj = blockIdx.z;
    const uint32_t* B32 = (const uint32_t*) (proj ? B_table_1 : B_table_0)[expert];
    A += proj * a_proj_stride + row0 * size_k;

    const int n0 = blockIdx.x * NT;
    const size_t slice_stride = (size_t) (size_n / 16) * TWORDS;
    const uint32_t* Bblk = B32 + (size_t) (n0 / 16) * TWORDS;

    // Double-buffered LDS, one barrier per iteration (KS k-slices):
    //   iteration it: barrier; store A(it+1) -> sh_a[(it+1)&1], W(it+2) -> sh_w[it&1];
    //   issue global loads A(it+2), W(it+3); WMMA on sh_a[it&1] x sh_b[it&1];
    //   decode sh_w[(it+1)&1] -> sh_b[(it+1)&1]
    __shared__ __align__(16) half sh_a[2][MT * A_STRIDE];
    __shared__ __align__(16) uint32_t sh_w[2][WORDS];
    __shared__ __align__(16) half sh_b[2][KS * NTILES * 256];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int iters = size_k / (KS * 16);

    // Global -> register prefetch
    const int a_r = t >> 2;             // + i * (THREADS / 4)
    const int a_c = (t & 3) * 8;
    const half* a_src = A + (int64_t) a_r * size_k + a_c;
    // Register ring: set r holds P(j) = {A(j), W(j + 1)} for j & 1 == r (PFD == 2), loaded two
    // iterations before it is stored to LDS; PFD == 1 keeps the single set (one iteration)
    uint4 ra_[2][ALOADS];
    uint32_t rw_[2][WLOADS];
    auto load_a = [&] (int it, auto set)
    {
        uint4* ra = ra_[decltype(set)::value];
        const int k0 = it * KS * 16;
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            ra[i] = a_r + i * (THREADS / 4) < rows
                ? *((const uint4*) (a_src + (int64_t) i * (THREADS / 4) * size_k + k0))
                : make_uint4(0, 0, 0, 0);
    };
    auto load_w = [&] (int it, auto set)
    {
        uint32_t* rw = rw_[decltype(set)::value];
        const uint32_t* bsrc = Bblk + (size_t) (it * KS) * slice_stride;
        #pragma unroll
        for (int i = 0; i < WLOADS; ++i)
        {
            const int idx = i * THREADS + t;
            if (WORDS % THREADS == 0 || idx < WORDS)
            {
                const int s = idx / SEG;
                const int w = idx - s * SEG;
                rw[i] = bsrc[(size_t) s * slice_stride + w];
            }
        }
    };
    auto store_a = [&] (int buf, auto set)
    {
        const uint4* ra = ra_[decltype(set)::value];
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            *((uint4*) (sh_a[buf] + (a_r + i * (THREADS / 4)) * A_STRIDE + a_c)) = ra[i];
    };
    auto store_w = [&] (int buf, auto set)
    {
        const uint32_t* rw = rw_[decltype(set)::value];
        #pragma unroll
        for (int i = 0; i < WLOADS; ++i)
        {
            const int idx = i * THREADS + t;
            if (WORDS % THREADS == 0 || idx < WORDS) sh_w[buf][idx] = rw[i];
        }
    };
    auto decode = [&] (int buf)
    {
        #pragma unroll
        for (int j = 0; j < KS * NTILES / 8; ++j)
        {
            const int tidx = warp * (KS * NTILES / 8) + j;
            const int s = tidx / NTILES;
            const int nt = tidx % NTILES;
            FragB f0, f1;
            if constexpr (DBG == 1)
            {
                f0[0] = f0[1] = f1[0] = f1[1] = *((const half2*) (sh_w[buf] + s * SEG + nt * TWORDS + (lane & 15)));
            }
            else
                dq_dispatch<bits, CB, HALF>(sh_w[buf] + s * SEG + nt * TWORDS, lane * 8, f0, f1);
            // CUDA m16n8k16 B fragment: col g = lane >> 2 (f0) and g + 8 (f1),
            // k = 2q, 2q+1 (elem 0) and 2q+8, 2q+9 (elem 1), q = lane & 3.
            // LDS layout: [s][nt][col][k]
            half* bt = sh_b[buf] + tidx * 256;
            const int g = lane >> 2;
            const int q = (lane & 3) * 2;
            *((half2*) (bt + g * 16 + q)) = f0[0];
            *((half2*) (bt + g * 16 + q + 8)) = f0[1];
            *((half2*) (bt + (g + 8) * 16 + q)) = f1[0];
            *((half2*) (bt + (g + 8) * 16 + q + 8)) = f1[1];
        }
    };

    const int wm = warp >> 2;           // row groups wm, wm + 2, wm + 4, ... (interleaved)
    const int wn = warp & 3;            // column quarter: n-tiles wn*2, wn*2+1
    bool g_act[RG];
    #pragma unroll
    for (int i = 0; i < RG; ++i) g_act[i] = (wm + 2 * i) * 16 < rows;

    HipFp32x8 acc[RG][2];
    #pragma unroll
    for (int i = 0; i < RG; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[i][j][r] = 0.0f;

    using S0 = std::integral_constant<int, 0>;
    using S1 = std::integral_constant<int, 1>;

    auto mma = [&] (int cur)
    {
        #pragma unroll
        for (int s = 0; s < KS; ++s)
        {
            HipFp16x16 bf[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const half* p = sh_b[cur] + (s * NTILES + wn * 2 + j) * 256 + (lane & 15) * 16;
                if constexpr (LDM == 1) bf[j] = mpw_frag_x16(p + (lane >> 4) * 8);
                else bf[j] = *((const HipFp16x16*) p);
            }
            #pragma unroll
            for (int i = 0; i < RG; ++i)
            {
                if (!g_act[i]) continue;
                const half* p = sh_a[cur] + ((wm + 2 * i) * 16 + (lane & 15)) * A_STRIDE + s * 16;
                HipFp16x16 af;
                if constexpr (LDM == 1) af = mpw_frag_x16(p + (lane >> 4) * 8);
                else
                {
                    ((uint4*) &af)[0] = ((const uint4*) p)[0];
                    ((uint4*) &af)[1] = ((const uint4*) p)[1];
                }
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    if constexpr (DBG == 2)
                        acc[i][j][0] += (float) af[0] * (float) bf[j][1];
                    else
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf[j], acc[i][j]);
                }
            }
        }
    };

    if constexpr (PFD == 1)
    {
        // Prologue: A(0), W(0), W(1) in LDS, W(0) decoded, A(1) and W(2) in flight
        load_a(0, S0{}); load_w(0, S0{});
        store_a(0, S0{}); store_w(0, S0{});
        if (iters > 1) { load_w(1, S0{}); store_w(1, S0{}); }
        __syncthreads();
        decode(0);
        if (iters > 1) load_a(1, S0{});
        if (iters > 2) load_w(2, S0{});

        for (int it = 0; it < iters; ++it)
        {
            const int cur = it & 1;
            __syncthreads();
            if (it + 1 < iters) store_a(cur ^ 1, S0{});
            if (it + 2 < iters) store_w(cur, S0{});
            if (it + 2 < iters) load_a(it + 2, S0{});
            if (it + 3 < iters) load_w(it + 3, S0{});
            mma(cur);
            if (it + 1 < iters) decode(cur ^ 1);
        }
    }
    else
    {
        // Prologue: W(0), A(0), W(1) in LDS, W(0) decoded, P(1) -> set 1, P(2) -> set 0
        load_a(0, S0{}); load_w(0, S0{});
        store_a(0, S0{}); store_w(0, S0{});
        if (iters > 1) { load_w(1, S1{}); store_w(1, S1{}); }
        __syncthreads();
        decode(0);
        if (iters > 1) { load_a(1, S1{}); if (iters > 2) load_w(2, S1{}); }
        if (iters > 2) { load_a(2, S0{}); if (iters > 3) load_w(3, S0{}); }

        // LDS-only barrier: __syncthreads() would drain vmcnt and with it the two iterations
        // of global prefetch in flight
        #define MPW_LDS_BARRIER asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
        auto step = [&] (int it, auto set)     // set = (it + 1) & 1
        {
            const int cur = it & 1;
            MPW_LDS_BARRIER;
            if (it + 1 < iters) store_a(cur ^ 1, set);
            if (it + 2 < iters) store_w(cur, set);
            if (it + 3 < iters) { load_a(it + 3, set); if (it + 4 < iters) load_w(it + 4, set); }
            mma(cur);
            if (it + 1 < iters) decode(cur ^ 1);
        };
        int it = 0;
        for (; it + 1 < iters; it += 2)
        {
            step(it, S1{});
            step(it + 1, S0{});
        }
        if (it < iters) step(it, S1{});
        #undef MPW_LDS_BARRIER
    }

    // Epilogue: C(lane, r) = C[row = 2r + (lane >> 4)][col = lane & 15]
    #pragma unroll
    for (int i = 0; i < RG; ++i)
    {
        if (!g_act[i]) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const int col = n0 + (wn * 2 + j) * 16 + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                const int row = (wm + 2 * i) * 16 + 2 * r + (lane >> 4);
                if (row >= rows) continue;
                const int64_t off = proj * c_proj_stride + (row0 + row) * size_n + col;
                if constexpr (OUT_FP32)
                    ((float*) C)[off] = acc[i][j][r];
                else
                    ((half*) C)[off] = sat_half(acc[i][j][r]);
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------
// mpw2 grouped GEMM (MPW_KERN=2, default). Measured on mpw_gemm (gemm_bench, HANDOFF step 7): a fixed
// per-tile cost of ~7.7 ms per 4096x2048 launch at 8 rows/expert and no overlap of WMMA with the rest.
// On gfx1151 WMMA, trellis-decode VALU and permlanes share the SIMD, so time >= WMMA + decode: the decode
// alone is ~3 ms per 4096x2048 call (no-decode ablation), paid once per m-tile. mpw2 changes the data flow:
//   - each wave owns NW adjacent 16-column n-tiles for all MT rows: it decodes its own B tiles into a
//     wave-private LDS stage and reads them back as WMMA fragments (no block barrier guards B). NW = 2
//     halves the A fragment reads per WMMA;
//   - A is the only block-shared operand: double-buffered, unpadded, 16-byte chunks XOR-swizzled
//     (conflict-free for the chunk stores and the fragment reads);
//   - PF iterations of global prefetch for A and W in registers (clamped addresses: one uniform
//     load stream, so vmcnt waits stay counted).
// Default MT 128, NW 2 (241-256 VGPR, 34-37 KB LDS, no spills). MT 64 NW 2 wins on uniform <= 64
// rows/expert but loses on skewed routing (experts of 65-128 rows decode twice); both bit-exact vs mpw_gemm.
// Per iteration and wave: KS x (NW B fragments + up to RG A fragments, RG * NW WMMAs), RG = MT / 16.

namespace mpw2
{
constexpr int NT = 128;                 // 8 waves x one 16-column n-tile
constexpr int KS = 2;                   // 16-wide k slices per iteration (one block barrier)
constexpr int THREADS = 256;
constexpr int WAVES = THREADS / 32;
}

// A tile in LDS: row r = 32 halves = 4 chunks of 16 bytes, chunk c stored at slot c ^ ((r >> 1) & 3).
// 8 lanes reading the same chunk of rows r..r+7 then hit 8 distinct 16-byte bank groups.
__device__ __forceinline__ int mpw2_a_off(int r, int c)
{
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}

#if defined(EXL3_CB_HAVE_SAD)
// x * C mod 2^32 for x < 2^16 as two full-rate v_mul_u32_u24 and one v_lshl_add_u32. codebook.cuh's
// mul_const_w16 writes the same split in C, but LLVM folds it back into one quarter-rate v_mul_lo_u32
// (seen in the mpw2 ISA, scratch/step8); the asm keeps the split.
template <uint32_t C>
__device__ __forceinline__ uint32_t mpw2_mul_w16(uint32_t x)
{
    uint32_t lo, hi;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(lo) : "s"(C & 0xffffu), "v"(x));
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(hi) : "s"(C >> 16), "v"(x));
    return lo + (hi << 16);
}

// dq8_aligned_2bits (exl3_dq.cuh) for CB 2 (mul1) with mpw2_mul_w16: same words, same bits
__device__ __forceinline__ void mpw2_dq8_2bits_mul1(const uint32_t* ptr, int t_offset, FragB& frag0, FragB& frag1)
{
    uint32_t i1 = t_offset >> 4;
    uint32_t i0 = (i1 + 15) & 15;
    uint32_t b = fshift(ptr[i1], ptr[i0], ((~t_offset) & 8) << 1);
    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = mpw2_mul_w16<0x83DCD12Du>((b >> (14 - 2 * j)) & 0xffffu);
    frag0[0] = decode_mul1_product_2_sad(w[0], w[1]);
    frag0[1] = decode_mul1_product_2_sad(w[2], w[3]);
    frag1[0] = decode_mul1_product_2_sad(w[4], w[5]);
    frag1[1] = decode_mul1_product_2_sad(w[6], w[7]);
}

// x * C mod 2^32 for x = the low (HI false) or high (HI true) 16 bits of y: v_mad_u32_u16 and v_mad_u16 read
// the half through op_sel, so the window needs no mask or shift (same bits as mpw2_mul_w16 on the masked x).
template <uint32_t C, bool HI>
__device__ __forceinline__ uint32_t mpw2_mul_half(uint32_t y)
{
    uint32_t d;
    if constexpr (HI)
    {
        asm("v_mad_u32_u16 %0, %1, %2, 0 op_sel:[1,0,0,0]" : "=v"(d) : "v"(y), "s"(C & 0xffffu));
        asm("v_mad_u16 %0, %1, %2, %0 op_sel:[1,0,1,1]" : "+v"(d) : "v"(y), "s"(C >> 16));
    }
    else
    {
        asm("v_mad_u32_u16 %0, %1, %2, 0" : "=v"(d) : "v"(y), "s"(C & 0xffffu));
        asm("v_mad_u16 %0, %1, %2, %0 op_sel:[0,0,1,1]" : "+v"(d) : "v"(y), "s"(C >> 16));
    }
    return d;
}

// Two trellis lanes of one 2-bit mul1 tile in one thread: lanes 2m (even) and 2m+1 (odd) of dq8_aligned_2bits.
// Window j of the odd lane is bits 14-2j.. of ptr[m]; of the even lane, bits 30-2j.. of (ptr[m-1]:ptr[m]).
// y_j = (ptr[m-1]:ptr[m]) >> (14-2j) holds both: odd window in the low half, even window in the high half,
// so 7 funnel shifts replace 2 x (1 funnel shift + 8 extracts). Same products, same byte sums, same fma:
// fe / fo = the even / odd lane's frag0, frag1 of dq8_aligned_2bits<2>, bit for bit.
__device__ __forceinline__ void mpw2_dq16_2bits_mul1_pair(const uint32_t* ptr, int m, FragB& fe0, FragB& fe1,
                                                          FragB& fo0, FragB& fo1)
{
    const uint32_t b = ptr[m];
    const uint32_t a = ptr[(m + 15) & 15];
    uint32_t pe[8], po[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const uint32_t y = j == 7 ? b : fshift(b, a, 14 - 2 * j);
        pe[j] = mpw2_mul_half<0x83DCD12Du, true>(y);
        po[j] = mpw2_mul_half<0x83DCD12Du, false>(y);
    }
    fe0[0] = decode_mul1_product_2_sad(pe[0], pe[1]);
    fe0[1] = decode_mul1_product_2_sad(pe[2], pe[3]);
    fe1[0] = decode_mul1_product_2_sad(pe[4], pe[5]);
    fe1[1] = decode_mul1_product_2_sad(pe[6], pe[7]);
    fo0[0] = decode_mul1_product_2_sad(po[0], po[1]);
    fo0[1] = decode_mul1_product_2_sad(po[2], po[3]);
    fo1[0] = decode_mul1_product_2_sad(po[4], po[5]);
    fo1[1] = decode_mul1_product_2_sad(po[6], po[7]);
}
#endif

// DBG (ablation, bench only): bit 0 = no decode (raw words as B), bit 1 = no WMMA, bit 2 = no weight loads
// OPT (MPW_OPT, bit-exact, default 2): bit 0 = B fragments as two direct LDS reads in the LDM=1 k order
// (lanes 16-31 read k 8-15 first), no permlanes; bit 1 = same for A; bit 2 = 2-bit mul1 decode with
// forced 24-bit multiplies (mpw2_dq8_2bits_mul1)
template <int bits, bool HALF, bool OUT_FP32, int CB, int LDM, int MT, int PF, int NW, int DBG = 0, int OPT = 0>
__global__ __launch_bounds__(mpw2::THREADS)
void mpw2_gemm_kernel
(
    const half* __restrict__ A,
    int64_t a_proj_stride,
    const int64_t* __restrict__ expert_offsets,
    const int* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int64_t* __restrict__ B_table_0,
    const int64_t* __restrict__ B_table_1,
    void* __restrict__ C,
    int64_t c_proj_stride,
    int size_k,
    int size_n,
    int a_ld,                       // A row pitch in elements (>= size_k); the old mpw kernel needs a_ld == size_k
    const int* __restrict__ n_of,   // per-expert output width I_e (gate / up), nullptr = size_n; size_n stays the row stride of C
    const int* __restrict__ k_of    // per-expert input width I_e (down), nullptr = size_k
)
{
#if defined(EXL3_HIP_WMMA_GFX115)
    constexpr int KS = mpw2::KS;
    constexpr int NT = mpw2::WAVES * 16 * NW;
    constexpr int THREADS = mpw2::THREADS;
    constexpr int RG = MT / 16;
    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr int WW = KS * NW * TWORDS;            // trellis words per wave per iteration
    constexpr int WL = (WW + 31) / 32;              // W loads per lane per iteration
    constexpr int ALOADS = MT * 4 / THREADS;        // 16-byte A chunks per thread per iteration
    static_assert(ALOADS * THREADS == MT * 4, "whole A passes");
    static_assert(PF >= 1 && PF <= 4, "prefetch depth");

    if (blockIdx.y >= *num_tiles) return;
    const int tile = tiles[blockIdx.y];
    const int expert = tile >> mpw::TILE_SHIFT;
    const int mtile = tile & ((1 << mpw::TILE_SHIFT) - 1);
    const int64_t row0 = expert_offsets[expert] + (int64_t) mtile * MT;
    const int rows = (int) min((int64_t) MT, expert_offsets[expert + 1] - row0);
    const int proj = blockIdx.z;
    const uint32_t* B32 = (const uint32_t*) (proj ? B_table_1 : B_table_0)[expert];
    A += proj * a_proj_stride + row0 * a_ld;

    const int n0 = blockIdx.x * NT;
    const int n_ext = n_of ? n_of[expert] : size_n;
    const int k_ext = k_of ? k_of[expert] : size_k;
    if (n0 >= n_ext) return;                        // a narrow expert: the whole block is past its width (before any barrier)
    const size_t slice_stride = (size_t) (n_ext / 16) * TWORDS;

    __shared__ __align__(16) half sh_a[2][MT * 32];
    __shared__ __align__(16) uint32_t sh_w[mpw2::WAVES][WW];
    __shared__ __align__(16) half sh_b[mpw2::WAVES][KS * NW * 256];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int iters = k_ext / (KS * 16);
    const int nrg = (rows + 15) >> 4;               // active 16-row groups (block-uniform)

    const int a_r = t >> 2;                         // + i * (THREADS / 4)
    const int a_c = t & 3;                          // 16-byte chunk (8 k)
    const half* a_src = A + (int64_t) a_r * a_ld + a_c * 8;
    // Tail block (size_n not a multiple of NT): waves past the last n-tile read the last valid NW tiles
    // (duplicate, never stored: the epilogue skips them), so no trellis read leaves the tensor.
    const int ntile_n = n_ext / 16;
    const int first_tile = min(n0 / 16 + warp * NW, ntile_n - NW);
    const uint32_t* w_src = B32 + (size_t) first_tile * TWORDS;   // NW adjacent tiles: contiguous

    uint4 ra[PF][ALOADS];
    uint32_t rw[PF][WL];

    // Loads past the last iteration re-read the last one (never stored): the load stream stays uniform
    auto load_a = [&] (int it, uint4* r)
    {
        const int k0 = min(it, iters - 1) * KS * 16;
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            r[i] = a_r + i * (THREADS / 4) < rows
                ? *((const uint4*) (a_src + (int64_t) i * (THREADS / 4) * a_ld + k0))
                : make_uint4(0, 0, 0, 0);
    };
    auto load_w = [&] (int it, uint32_t* r)
    {
        const uint32_t* src = w_src + (size_t) (min(it, iters - 1) * KS) * slice_stride;
        #pragma unroll
        for (int i = 0; i < WL; ++i)
        {
            const int idx = i * 32 + lane;
            if constexpr (DBG & 4) r[i] = idx * 0x9e3779b9u + it;
            else if (WW % 32 == 0 || idx < WW)
            {
                const int s = idx / (NW * TWORDS);
                r[i] = src[(size_t) s * slice_stride + (idx - s * NW * TWORDS)];
            }
        }
    };
    auto store_a = [&] (int buf, const uint4* r)
    {
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            *((uint4*) (sh_a[buf] + mpw2_a_off(a_r + i * (THREADS / 4), a_c))) = r[i];
    };
    auto store_w = [&] (const uint32_t* r)
    {
        #pragma unroll
        for (int i = 0; i < WL; ++i)
        {
            const int idx = i * 32 + lane;
            if (WW % 32 == 0 || idx < WW) sh_w[warp][idx] = r[i];
        }
    };
    // Decode this wave's KS x NW tiles through its private stage. LDS ops of one wave execute in order,
    // so the cross-lane RAW (store -> fragment read) and WAR (next iteration's stores) need no barrier.
    auto decode = [&] (HipFp16x16* bf)
    {
        #pragma unroll
        for (int s = 0; s < KS * NW; ++s)           // tile s = slice s / NW, n-tile s % NW
        {
            FragB f0, f1;
            if constexpr (DBG & 1)
                f0[0] = f0[1] = f1[0] = f1[1] = *((const half2*) (sh_w[warp] + s * TWORDS + (lane & 15)));
#if defined(EXL3_CB_HAVE_SAD)
            else if constexpr ((OPT & 4) && bits == 2 && !HALF && CB == 2)
                mpw2_dq8_2bits_mul1(sh_w[warp] + s * TWORDS, lane * 8, f0, f1);
#endif
            else
                dq_dispatch<bits, CB, HALF>(sh_w[warp] + s * TWORDS, lane * 8, f0, f1);
            // CUDA m16n8k16 B fragment: col g = lane >> 2 (f0) and g + 8 (f1), k = 2q, 2q+1 and
            // 2q+8, 2q+9, q = lane & 3. Stage layout [s][col][k]
            half* bt = sh_b[warp] + s * 256;
            const int g = lane >> 2;
            const int q = (lane & 3) * 2;
            *((half2*) (bt + g * 16 + q)) = f0[0];
            *((half2*) (bt + g * 16 + q + 8)) = f0[1];
            *((half2*) (bt + (g + 8) * 16 + q)) = f1[0];
            *((half2*) (bt + (g + 8) * 16 + q + 8)) = f1[1];
        }
        __builtin_amdgcn_wave_barrier();
        #pragma unroll
        for (int s = 0; s < KS * NW; ++s)
        {
            const half* p = sh_b[warp] + s * 256 + (lane & 15) * 16;
            if constexpr (OPT & 1)
            {
                ((uint4*) &bf[s])[0] = *((const uint4*) (p + (lane >> 4) * 8));
                ((uint4*) &bf[s])[1] = *((const uint4*) (p + ((lane >> 4) ^ 1) * 8));
            }
            else if constexpr (LDM == 1) bf[s] = mpw_frag_x16(p + (lane >> 4) * 8);
            else bf[s] = *((const HipFp16x16*) p);
        }
    };

    HipFp32x8 acc[RG][NW];
    #pragma unroll
    for (int i = 0; i < RG; ++i)
        #pragma unroll
        for (int j = 0; j < NW; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[i][j][r] = 0.0f;

    auto mma = [&] (int cur, const HipFp16x16* bf)
    {
        #pragma unroll
        for (int s = 0; s < KS; ++s)
        {
            #pragma unroll
            for (int i = 0; i < RG; ++i)
            {
                if (i >= nrg) continue;
                const int r = i * 16 + (lane & 15);
                HipFp16x16 af;
                if constexpr (DBG & 8) af = bf[s * NW];     // bench only: A operand from registers (no LDS read)
                else if constexpr (OPT & 2)
                {
                    ((uint4*) &af)[0] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + (lane >> 4))));
                    ((uint4*) &af)[1] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + ((lane >> 4) ^ 1))));
                }
                else if constexpr (LDM == 1) af = mpw_frag_x16(sh_a[cur] + mpw2_a_off(r, s * 2 + (lane >> 4)));
                else
                {
                    ((uint4*) &af)[0] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2)));
                    ((uint4*) &af)[1] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + 1)));
                }
                #pragma unroll
                for (int j = 0; j < NW; ++j)
                {
                    if constexpr (DBG & 2) acc[i][j][0] += (float) af[0] + (float) bf[s * NW + j][lane & 15];
                    else acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf[s * NW + j], acc[i][j]);
                }
            }
        }
    };

    // Ring: set j % PF holds A(j) and W(j) until consumed
    #pragma unroll
    for (int j = 0; j < PF; ++j) { load_a(j, ra[j]); load_w(j, rw[j]); }
    store_a(0, ra[0]);
    load_a(PF, ra[0]);
    __syncthreads();

    #define MPW_LDS_BARRIER asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
    auto step = [&] (int it, auto ic)               // ic = it % PF
    {
        constexpr int ws = decltype(ic)::value;
        constexpr int as = (ws + 1) % PF;
        MPW_LDS_BARRIER;                            // sh_a[(it + 1) & 1] free, A(it) visible
        store_w(rw[ws]);
        load_w(it + PF, rw[ws]);
        if (it + 1 < iters) store_a((it + 1) & 1, ra[as]);
        load_a(it + 1 + PF, ra[as]);
        if constexpr (OPT & 256)
        {
            // OPT bit 8: waves whose n-tiles all lie past size_n (tail block) skip decode and WMMA: their
            // results are never stored (the epilogue skips them), so the output is unchanged. Wave-uniform.
            if (n0 + warp * NW * 16 >= n_ext) return;
        }
        HipFp16x16 bf[KS * NW];
        decode(bf);
        mma(it & 1, bf);
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1 % PF>;
    using I2 = std::integral_constant<int, 2 % PF>;
    using I3 = std::integral_constant<int, 3 % PF>;
    int it = 0;
    for (; it + PF <= iters; it += PF)
    {
        step(it, I0{});
        if constexpr (PF > 1) step(it + 1, I1{});
        if constexpr (PF > 2) step(it + 2, I2{});
        if constexpr (PF > 3) step(it + 3, I3{});
    }
    if constexpr (PF > 1) if (it < iters) step(it, I0{});
    if constexpr (PF > 2) if (it + 1 < iters) step(it + 1, I1{});
    if constexpr (PF > 3) if (it + 2 < iters) step(it + 2, I2{});
    #undef MPW_LDS_BARRIER

    // Epilogue: C(lane, r) = C[row = 2r + (lane >> 4)][col = lane & 15]
    #pragma unroll
    for (int i = 0; i < RG; ++i)
    {
        if (i >= nrg) continue;
        #pragma unroll
        for (int j = 0; j < NW; ++j)
        {
            if (n0 + (warp * NW + j) * 16 >= n_ext) continue;      // tail block: tile past size_n (wave-uniform)
            const int col = n0 + (warp * NW + j) * 16 + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                const int row = i * 16 + 2 * r + (lane >> 4);
                if (row >= rows) continue;
                const int64_t off = proj * c_proj_stride + (row0 + row) * size_n + col;
                if constexpr (OUT_FP32)
                    ((float*) C)[off] = acc[i][j][r];
                else
                    ((half*) C)[off] = sat_half(acc[i][j][r]);
            }
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------
// mpw2x (EXL3_MPW2X, default off): mpw2 with the same math and summation order (bit-exact), plus
//   OPT bit 3 (8): trellis words read through a global (addrspace 1) pointer. The table-loaded B pointer
//     is generic in mpw2, so its W prefetch compiles to flat loads, which also count on lgkmcnt: every
//     LDS wait (lgkmcnt(0)) in the loop then drains the whole prefetch and exposes DRAM latency per step;
//   OPT bit 4 (16): A fragments software-pipelined one row group ahead;
//   OPT bit 5 (32): K loop specialized on the block-uniform row-group count 6/7/8 (branch-free chain);
//   OPT bit 7 (128): with bit 4, a scheduling barrier per row-group step (caps live A fragments at two);
//   OPT bit 6 (64): K 2 mul1 decode of two trellis lanes per thread (mpw2_dq16_2bits_mul1_pair).
// The K loop runs through always-inlined lambdas (ring/step/mma): different register allocation than
// mpw2 (224 vs 256 VGPR, no spill at PF 2), which is why this is a separate kernel and mpw2 is untouched.

template <int bits, bool HALF, bool OUT_FP32, int CB, int LDM, int MT, int PF, int NW, int DBG = 0, int OPT = 0>
__global__ __launch_bounds__(mpw2::THREADS)
void mpw2x_gemm_kernel
(
    const half* __restrict__ A,
    int64_t a_proj_stride,
    const int64_t* __restrict__ expert_offsets,
    const int* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int64_t* __restrict__ B_table_0,
    const int64_t* __restrict__ B_table_1,
    void* __restrict__ C,
    int64_t c_proj_stride,
    int size_k,
    int size_n,
    int a_ld                        // A row pitch in elements (>= size_k); the old mpw kernel needs a_ld == size_k
)
{
#if defined(EXL3_HIP_WMMA_GFX115)
    constexpr int KS = mpw2::KS;
    constexpr int NT = mpw2::WAVES * 16 * NW;
    constexpr int THREADS = mpw2::THREADS;
    constexpr int RG = MT / 16;
    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr int WW = KS * NW * TWORDS;            // trellis words per wave per iteration
    constexpr int WL = (WW + 31) / 32;              // W loads per lane per iteration
    constexpr int ALOADS = MT * 4 / THREADS;        // 16-byte A chunks per thread per iteration
    static_assert(ALOADS * THREADS == MT * 4, "whole A passes");
    static_assert(PF >= 1 && PF <= 4, "prefetch depth");

    if (blockIdx.y >= *num_tiles) return;
    const int tile = tiles[blockIdx.y];
    const int expert = tile >> mpw::TILE_SHIFT;
    const int mtile = tile & ((1 << mpw::TILE_SHIFT) - 1);
    const int64_t row0 = expert_offsets[expert] + (int64_t) mtile * MT;
    const int rows = (int) min((int64_t) MT, expert_offsets[expert + 1] - row0);
    const int proj = blockIdx.z;
    const uint32_t* B32 = (const uint32_t*) (proj ? B_table_1 : B_table_0)[expert];
    A += proj * a_proj_stride + row0 * a_ld;

    const int n0 = blockIdx.x * NT;
    const size_t slice_stride = (size_t) (size_n / 16) * TWORDS;

    __shared__ __align__(16) half sh_a[2][MT * 32];
    __shared__ __align__(16) uint32_t sh_w[mpw2::WAVES][WW];
    __shared__ __align__(16) half sh_b[mpw2::WAVES][KS * NW * 256];

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int iters = size_k / (KS * 16);
    const int nrg = (rows + 15) >> 4;               // active 16-row groups (block-uniform)

    const int a_r = t >> 2;                         // + i * (THREADS / 4)
    const int a_c = t & 3;                          // 16-byte chunk (8 k)
    const half* a_src = A + (int64_t) a_r * a_ld + a_c * 8;
    const int ntile_n = size_n / 16;                // tail block: clamp like mpw2_gemm_kernel (duplicate, never stored)
    const int first_tile = min(n0 / 16 + warp * NW, ntile_n - NW);
    const uint32_t* w_src = B32 + (size_t) first_tile * TWORDS;   // NW adjacent tiles: contiguous

    uint4 ra[PF][ALOADS];
    uint32_t rw[PF][WL];

    // Loads past the last iteration re-read the last one (never stored): the load stream stays uniform
    auto load_a = [&] (int it, uint4* r)
    {
        const int k0 = min(it, iters - 1) * KS * 16;
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            r[i] = a_r + i * (THREADS / 4) < rows
                ? *((const uint4*) (a_src + (int64_t) i * (THREADS / 4) * a_ld + k0))
                : make_uint4(0, 0, 0, 0);
    };
    auto load_w = [&] (int it, uint32_t* r)
    {
        const uint32_t* src = w_src + (size_t) (min(it, iters - 1) * KS) * slice_stride;
        #pragma unroll
        for (int i = 0; i < WL; ++i)
        {
            const int idx = i * 32 + lane;
            if constexpr (DBG & 4) r[i] = idx * 0x9e3779b9u + it;
            else if (WW % 32 == 0 || idx < WW)
            {
                const int s = idx / (NW * TWORDS);
                const size_t o = (size_t) s * slice_stride + (idx - s * NW * TWORDS);
                if constexpr (OPT & 8) r[i] = ((const __attribute__((address_space(1))) uint32_t*) src)[o];
                else r[i] = src[o];
            }
        }
    };
    auto store_a = [&] (int buf, const uint4* r)
    {
        #pragma unroll
        for (int i = 0; i < ALOADS; ++i)
            *((uint4*) (sh_a[buf] + mpw2_a_off(a_r + i * (THREADS / 4), a_c))) = r[i];
    };
    auto store_w = [&] (const uint32_t* r)
    {
        #pragma unroll
        for (int i = 0; i < WL; ++i)
        {
            const int idx = i * 32 + lane;
            if (WW % 32 == 0 || idx < WW) sh_w[warp][idx] = r[i];
        }
    };
    // Decode this wave's KS x NW tiles through its private stage. LDS ops of one wave execute in order,
    // so the cross-lane RAW (store -> fragment read) and WAR (next iteration's stores) need no barrier.
    auto decode = [&] (HipFp16x16* bf)
    {
#if defined(EXL3_CB_HAVE_SAD)
        if constexpr ((OPT & 64) && bits == 2 && !HALF && CB == 2 && !(DBG & 1) && KS * NW == 4)
        {
            // OPT bit 6: thread = trellis lanes 2m, 2m+1 (m = lane & 15) of tiles 2 (lane >> 4) + h. The two
            // lanes share column group g = m >> 1 and sit at k pairs q, q + 2 (q = (m & 1) * 4): their halves
            // of each stage row are adjacent, one 8-byte store per row instead of two 4-byte stores.
            const int m = lane & 15;
            const int g = m >> 1;
            const int q = (m & 1) * 4;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int s = (lane >> 4) * 2 + h;
                FragB fe0, fe1, fo0, fo1;
                mpw2_dq16_2bits_mul1_pair(sh_w[warp] + s * TWORDS, m, fe0, fe1, fo0, fo1);
                half* bt = sh_b[warp] + s * 256;
                auto st = [&] (half* p, half2 e, half2 o)
                {
                    uint2 v;
                    v.x = *((const uint32_t*) &e);
                    v.y = *((const uint32_t*) &o);
                    *((uint2*) p) = v;
                };
                st(bt + g * 16 + q, fe0[0], fo0[0]);
                st(bt + g * 16 + q + 8, fe0[1], fo0[1]);
                st(bt + (g + 8) * 16 + q, fe1[0], fo1[0]);
                st(bt + (g + 8) * 16 + q + 8, fe1[1], fo1[1]);
            }
        }
        else
#endif
        {
        #pragma unroll
        for (int s = 0; s < KS * NW; ++s)           // tile s = slice s / NW, n-tile s % NW
        {
            FragB f0, f1;
            if constexpr (DBG & 1)
                f0[0] = f0[1] = f1[0] = f1[1] = *((const half2*) (sh_w[warp] + s * TWORDS + (lane & 15)));
#if defined(EXL3_CB_HAVE_SAD)
            else if constexpr ((OPT & 4) && bits == 2 && !HALF && CB == 2)
                mpw2_dq8_2bits_mul1(sh_w[warp] + s * TWORDS, lane * 8, f0, f1);
#endif
            else
                dq_dispatch<bits, CB, HALF>(sh_w[warp] + s * TWORDS, lane * 8, f0, f1);
            // CUDA m16n8k16 B fragment: col g = lane >> 2 (f0) and g + 8 (f1), k = 2q, 2q+1 and
            // 2q+8, 2q+9, q = lane & 3. Stage layout [s][col][k]
            half* bt = sh_b[warp] + s * 256;
            const int g = lane >> 2;
            const int q = (lane & 3) * 2;
            *((half2*) (bt + g * 16 + q)) = f0[0];
            *((half2*) (bt + g * 16 + q + 8)) = f0[1];
            *((half2*) (bt + (g + 8) * 16 + q)) = f1[0];
            *((half2*) (bt + (g + 8) * 16 + q + 8)) = f1[1];
        }
        }
        __builtin_amdgcn_wave_barrier();
        #pragma unroll
        for (int s = 0; s < KS * NW; ++s)
        {
            const half* p = sh_b[warp] + s * 256 + (lane & 15) * 16;
            if constexpr (OPT & 1)
            {
                ((uint4*) &bf[s])[0] = *((const uint4*) (p + (lane >> 4) * 8));
                ((uint4*) &bf[s])[1] = *((const uint4*) (p + ((lane >> 4) ^ 1) * 8));
            }
            else if constexpr (LDM == 1) bf[s] = mpw_frag_x16(p + (lane >> 4) * 8);
            else bf[s] = *((const HipFp16x16*) p);
        }
    };

    HipFp32x8 acc[RG][NW];
    #pragma unroll
    for (int i = 0; i < RG; ++i)
        #pragma unroll
        for (int j = 0; j < NW; ++j)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[i][j][r] = 0.0f;

    auto mma = [&] (int cur, const HipFp16x16* bf, auto nrc) __attribute__((always_inline))
    {
        constexpr int NR = decltype(nrc)::value;    // > 0: row-group count known at compile time (OPT bit 5)
        const int nr = NR ? NR : nrg;
        if constexpr ((OPT & 16) && (OPT & 2) && !(DBG & 2))
        {
            // OPT bit 4: A fragments software-pipelined one step ahead (two live fragments, no per-group
            // lgkmcnt(0) drain, no spills). Loads are unconditional (block-uniform guard only around the
            // WMMAs), so the unrolled chain alternates two registers without phis. Same order: s outer,
            // i inner, j innermost -> every acc sees the same k sequence (bit-exact).
            auto lda = [&] (int q)
            {
                const int s = q / RG;
                const int r = (q % RG) * 16 + (lane & 15);
                HipFp16x16 af;
                ((uint4*) &af)[0] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + (lane >> 4))));
                ((uint4*) &af)[1] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + ((lane >> 4) ^ 1))));
                return af;
            };
            HipFp16x16 a0 = lda(0);
            #pragma unroll
            for (int q = 0; q < KS * RG; ++q)
            {
                const int s = q / RG;
                const int i = q % RG;
                HipFp16x16 a1;
                if (q + 1 < KS * RG) a1 = lda(q + 1);
                if (i < nr)
                {
                    #pragma unroll
                    for (int j = 0; j < NW; ++j)
                        acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bf[s * NW + j], acc[i][j]);
                }
                a0 = a1;
                if constexpr (OPT & 128) __builtin_amdgcn_sched_barrier(0);   // bit 7: keep one step in flight
            }
            return;
        }
        #pragma unroll
        for (int s = 0; s < KS; ++s)
        {
            #pragma unroll
            for (int i = 0; i < RG; ++i)
            {
                if (i >= nr) continue;
                const int r = i * 16 + (lane & 15);
                HipFp16x16 af;
                if constexpr (OPT & 2)
                {
                    ((uint4*) &af)[0] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + (lane >> 4))));
                    ((uint4*) &af)[1] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + ((lane >> 4) ^ 1))));
                }
                else if constexpr (LDM == 1) af = mpw_frag_x16(sh_a[cur] + mpw2_a_off(r, s * 2 + (lane >> 4)));
                else
                {
                    ((uint4*) &af)[0] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2)));
                    ((uint4*) &af)[1] = *((const uint4*) (sh_a[cur] + mpw2_a_off(r, s * 2 + 1)));
                }
                #pragma unroll
                for (int j = 0; j < NW; ++j)
                {
                    if constexpr (DBG & 2) acc[i][j][0] += (float) af[0] + (float) bf[s * NW + j][lane & 15];
                    else acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf[s * NW + j], acc[i][j]);
                }
            }
        }
    };

    // Ring: set j % PF holds A(j) and W(j) until consumed
    #pragma unroll
    for (int j = 0; j < PF; ++j) { load_a(j, ra[j]); load_w(j, rw[j]); }
    store_a(0, ra[0]);
    load_a(PF, ra[0]);
    __syncthreads();

    #define MPW_LDS_BARRIER asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory")
    auto step = [&] (int it, auto ic, auto nrc) __attribute__((always_inline))     // ic = it % PF
    {
        constexpr int ws = decltype(ic)::value;
        constexpr int as = (ws + 1) % PF;
        MPW_LDS_BARRIER;                            // sh_a[(it + 1) & 1] free, A(it) visible
        store_w(rw[ws]);
        load_w(it + PF, rw[ws]);
        if (it + 1 < iters) store_a((it + 1) & 1, ra[as]);
        load_a(it + 1 + PF, ra[as]);
        HipFp16x16 bf[KS * NW];
        decode(bf);
        mma(it & 1, bf, nrc);
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1 % PF>;
    using I2 = std::integral_constant<int, 2 % PF>;
    using I3 = std::integral_constant<int, 3 % PF>;
    auto ring = [&] (auto nrc) __attribute__((always_inline))
    {
        int it = 0;
        for (; it + PF <= iters; it += PF)
        {
            step(it, I0{}, nrc);
            if constexpr (PF > 1) step(it + 1, I1{}, nrc);
            if constexpr (PF > 2) step(it + 2, I2{}, nrc);
            if constexpr (PF > 3) step(it + 3, I3{}, nrc);
        }
        if constexpr (PF > 1) if (it < iters) step(it, I0{}, nrc);
        if constexpr (PF > 2) if (it + 1 < iters) step(it + 1, I1{}, nrc);
        if constexpr (PF > 3) if (it + 2 < iters) step(it + 2, I2{}, nrc);
    };
    using N0 = std::integral_constant<int, 0>;
    // OPT bit 5: the K loop specialized on the block-uniform row-group count (typical expert sizes), so
    // the row-group guards fold away and the WMMA chain is branch-free; other counts take the runtime loop
    if constexpr ((OPT & 32) && RG == 8)
    {
        switch (nrg)
        {
            case 8: ring(std::integral_constant<int, 8>{}); break;
            case 7: ring(std::integral_constant<int, 7>{}); break;
            case 6: ring(std::integral_constant<int, 6>{}); break;
            default: ring(std::integral_constant<int, 0>{}); break;
        }
    }
    else ring(N0{});
    #undef MPW_LDS_BARRIER

    // Epilogue: C(lane, r) = C[row = 2r + (lane >> 4)][col = lane & 15]
    #pragma unroll
    for (int i = 0; i < RG; ++i)
    {
        if (i >= nrg) continue;
        #pragma unroll
        for (int j = 0; j < NW; ++j)
        {
            if (n0 + (warp * NW + j) * 16 >= size_n) continue;      // tail block: tile past size_n (wave-uniform)
            const int col = n0 + (warp * NW + j) * 16 + (lane & 15);
            #pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                const int row = i * 16 + 2 * r + (lane >> 4);
                if (row >= rows) continue;
                const int64_t off = proj * c_proj_stride + (row0 + row) * size_n + col;
                if constexpr (OUT_FP32)
                    ((float*) C)[off] = acc[i][j][r];
                else
                    ((half*) C)[off] = sat_half(acc[i][j][r]);
            }
        }
    }
#endif
}

#else  // !USE_ROCM

// ---------------------------------------------------------------------------------------------
// mpc grouped GEMM (CUDA sm_80+, mma.sync m16n8k16, fp32 accumulate). Same grid, tile list and operands as mpw2:
// blockIdx.x = block of NT = 8 warps x NW 16-column n-tiles, blockIdx.y = (expert, MT-row tile) slot, blockIdx.z = projection.
// Each warp owns NW adjacent n-tiles for all MT rows: the trellis words of its tiles go to a warp-private shared stage
// (cp.async) and dq_dispatch decodes them straight into m16n8k16 B fragments (the exllamav3 exl3_gemm layout), so no fp16
// weight tile exists anywhere and each weight is decoded once per m-tile. A (expert-sorted rows, had domain) is the
// block-shared operand: STAGES-deep cp.async ring, 16-byte chunks XOR-swizzled (conflict-free stores and ldmatrix).
// Row groups past the tile's rows skip their loads and MMAs (block-uniform).

namespace mpc
{
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int KS = 2;                   // 16-wide k slices per stage
constexpr int NW = 2;                   // n-tiles per warp: NT = 256 columns per block
constexpr int MT = 64;                  // rows per tile (one expert per tile)
constexpr int STAGES = 4;               // cp.async ring depth
}

// A stage row = 32 halves = 4 chunks of 16 bytes, chunk c at slot c ^ ((r >> 1) & 3): the 8 rows of one ldmatrix
// matrix (or of 8 cp.async lanes) hit 8 distinct 16-byte bank groups
__device__ __forceinline__ int mpc_a_off(int r, int c)
{
    return r * 32 + ((c ^ ((r >> 1) & 3)) << 3);
}

template <int bits, bool HALF>
constexpr int mpc_tile_words() { return HALF ? 4 * (2 * bits + 1) : 8 * bits; }

template <int bits, bool HALF, int MT, int STAGES>
constexpr int mpc_smem_bytes()
{
    return STAGES * (MT * 32 * 2 + mpc::WARPS * mpc::KS * mpc::NW * mpc_tile_words<bits, HALF>() * 4);
}

template <int bits, bool HALF, bool OUT_FP32, int CB, int MT, int STAGES>
__global__ __launch_bounds__(mpc::THREADS)
void mpc_gemm_kernel
(
    const half* __restrict__ A,
    int64_t a_proj_stride,
    const int64_t* __restrict__ expert_offsets,
    const int* __restrict__ tiles,
    const int* __restrict__ num_tiles,
    const int64_t* __restrict__ B_table_0,
    const int64_t* __restrict__ B_table_1,
    void* __restrict__ C,
    int64_t c_proj_stride,
    int size_k,
    int size_n,
    int a_ld,
    const int* __restrict__ n_of,   // as mpw2_gemm_kernel: per-expert extents, size_n / size_k stay the strides
    const int* __restrict__ k_of
)
{
    constexpr int KS = mpc::KS;
    constexpr int NW = mpc::NW;
    constexpr int WARPS = mpc::WARPS;
    constexpr int THREADS = mpc::THREADS;
    constexpr int NT = WARPS * 16 * NW;
    constexpr int RG = MT / 16;
    constexpr int TWORDS = mpc_tile_words<bits, HALF>();    // trellis words per 16x16 tile
    constexpr int WW = KS * NW * TWORDS;                    // trellis words per warp per stage
    constexpr int WCH = WW / 4;                             // 16-byte chunks per warp per stage
    constexpr int RCH = NW * TWORDS / 4;                    // chunks per k slice (the NW tiles are contiguous)
    constexpr int ACH = MT * 4;                             // 16-byte A chunks per stage
    constexpr int ALD = (ACH + THREADS - 1) / THREADS;
    static_assert(TWORDS % 4 == 0, "16-byte trellis chunks");
    static_assert(STAGES >= 2, "ring depth");

    if (blockIdx.y >= *num_tiles) return;
    const int tile = tiles[blockIdx.y];
    const int expert = tile >> mpw::TILE_SHIFT;
    const int mtile = tile & ((1 << mpw::TILE_SHIFT) - 1);
    const int64_t row0 = expert_offsets[expert] + (int64_t) mtile * MT;
    const int rows = (int) min((int64_t) MT, expert_offsets[expert + 1] - row0);
    const int proj = blockIdx.z;
    const uint32_t* B32 = (const uint32_t*) (proj ? B_table_1 : B_table_0)[expert];
    A += proj * a_proj_stride + row0 * a_ld;

    extern __shared__ __align__(16) uint8_t mpc_smem[];
    half* sh_a = (half*) mpc_smem;                                          // [STAGES][MT * 32]
    uint32_t* sh_w = (uint32_t*) (mpc_smem + STAGES * MT * 32 * 2);         // [STAGES][WARPS][WW]

    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int iters = (k_of ? k_of[expert] : size_k) / (KS * 16);
    const int nrg = (rows + 15) >> 4;                       // active 16-row groups (block-uniform)
    const int arows = nrg * 16;

    const int ntile_n = (n_of ? n_of[expert] : size_n) / 16;
    const int my_tile = blockIdx.x * (NT / 16) + warp * NW;
    const bool w_live = my_tile < ntile_n;                  // tail block (size_n % NT): warps past size_n only join the barriers
    const uint32_t* w_src = B32 + (size_t) my_tile * TWORDS;
    const size_t slice_stride = (size_t) ntile_n * TWORDS;

    auto issue = [&] (int it)
    {
        if (it < iters)
        {
            const int st = it % STAGES;
            const int k0 = it * KS * 16;
            half* a_dst = sh_a + st * MT * 32;
            #pragma unroll
            for (int i = 0; i < ALD; ++i)
            {
                const int c = t + i * THREADS;
                const int r = c >> 2;
                if ((ACH % THREADS == 0 || c < ACH) && r < arows)
                {
                    const int rs = min(r, rows - 1);        // rows past the tile (inside its last group) re-read a valid row, never stored
                    cp_async(a_dst + mpc_a_off(r, c & 3), A + (int64_t) rs * a_ld + k0 + (c & 3) * 8);
                }
            }
            if (w_live)
            {
                uint32_t* w_dst = sh_w + (st * WARPS + warp) * WW;
                const uint32_t* src = w_src + (size_t) (it * KS) * slice_stride;
                #pragma unroll
                for (int i = 0; i < (WCH + 31) / 32; ++i)
                {
                    const int j = lane + i * 32;
                    if (WCH % 32 == 0 || j < WCH)
                    {
                        const int s = j / RCH;
                        cp_async(w_dst + j * 4, src + (size_t) s * slice_stride + (j - s * RCH) * 4);
                    }
                }
            }
        }
        cp_async_fence();                                   // one group per call, empty past the end: wait counts stay uniform
    };

    FragC acc[RG][2 * NW];
    #pragma unroll
    for (int i = 0; i < RG; ++i)
        #pragma unroll
        for (int j = 0; j < 2 * NW; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue(s);

    // TOP = the active row groups, known to the compiler: a branch between two matrix instructions keeps the next fragment read from running beside them
    auto ring = [&] (auto rn)
    {
        constexpr int TOP = decltype(rn)::value;
        for (int it = 0; it < iters; ++it)
        {
            cp_async_wait<STAGES - 2>();
            __syncthreads();                                // stage it visible; stage it - 1 free for the next issue
            issue(it + STAGES - 1);
            if (!w_live) continue;
            const int st = it % STAGES;
            const half* a_st = sh_a + st * MT * 32;
            const uint32_t* w_st = sh_w + (st * WARPS + warp) * WW;
            auto row_frag = [&] (FragA& f, int n) { ldsm4(f, a_st + mpc_a_off(n % TOP * 16 + (lane & 15), n / TOP * 2 + (lane >> 4))); };
            FragA next;
            row_frag(next, 0);
            #pragma unroll
            for (int s = 0; s < KS; ++s)
            {
                FragB fb[2 * NW];
                #pragma unroll
                for (int j = 0; j < NW; ++j)
                    dq_dispatch<bits, CB, HALF>(w_st + (s * NW + j) * TWORDS, lane << 3, fb[2 * j], fb[2 * j + 1]);
                #pragma unroll
                for (int i = 0; i < TOP; ++i)
                {
                    FragA fa = next;
                    if (s * TOP + i + 1 < KS * TOP) row_frag(next, s * TOP + i + 1);
                    #pragma unroll
                    for (int j = 0; j < 2 * NW; ++j) ptx_mma_m16n8k16(fa, fb[j], acc[i][j]);
                }
            }
        }
    };
    static_assert(RG == 4, "one body per count of row groups");
    switch (nrg)
    {
        case 4: ring(std::integral_constant<int, 4>{}); break;
        case 3: ring(std::integral_constant<int, 3>{}); break;
        case 2: ring(std::integral_constant<int, 2>{}); break;
        default: ring(std::integral_constant<int, 1>{}); break;
    }
    cp_async_wait<0>();

    // Epilogue: m16n8k16 C fragment, c0 c1 = row lane / 4, cols 2 (lane % 4) + 0, 1; c2 c3 = row + 8
    if (!w_live) return;
    #pragma unroll
    for (int i = 0; i < RG; ++i)
    {
        if (i >= nrg) break;
        #pragma unroll
        for (int j = 0; j < 2 * NW; ++j)
        {
            const int col = (my_tile + (j >> 1)) * 16 + (j & 1) * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int row = i * 16 + (lane >> 2) + h * 8;
                if (row >= rows) continue;
                const int64_t off = proj * c_proj_stride + (row0 + row) * size_n + col;
                if constexpr (OUT_FP32)
                    *((float2*) (((float*) C) + off)) = make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                else
                    *((half2*) (((half*) C) + off)) = sat_half2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
            }
        }
    }
}

#endif  // USE_ROCM

// ---------------------------------------------------------------------------------------------
// Host side

namespace
{

#if defined(USE_ROCM)
// MPW_KERN: 1 = mpw_gemm (old), 2 = mpw2_gemm (default).
// EXL3_MPW2_VARIANT selects compiled mpw2 shapes: 0 = old PF4/MT128, 1 = PF2 (default),
// 2 = PF3, 3 = PF1, 4 = PF4/MT64. MPW_MT/MPW_NW remain compatibility overrides for variant 0.
inline int mpw_variant()
{
    const char* e = getenv("EXL3_MPW2_VARIANT");
    return e ? atoi(e) : 1;
}

inline int mpw_kern(int64_t assignments, int64_t experts)
{
    const char* e = getenv("MPW_KERN");
    return e ? atoi(e) : 2;
}

// MPW_NW (mpw2 only): n-tiles per wave, 2 (default, needs N % 32 == 0, else 1) or 1
inline int mpw_nw(int size_n)
{
    const char* e = getenv("MPW_NW");
    const int nw = e ? atoi(e) : 2;
    return (nw == 2 && size_n % 32 == 0) ? 2 : 1;      // NW 2 pairs n-tiles; the tail block is handled in-kernel
}

inline int mpw_mt(int kern)
{
    if (kern != 2) return mpw::MT;
    if (mpw_variant() == 4) return 64;
    const char* e = getenv("MPW_MT");
    return (e && atoi(e) == 64) ? 64 : mpw::MT;
}

template <bool OUT_FP32, int CB>
void launch_gemm_cb
(
    float K, dim3 grid, hipStream_t stream,
    const half* A, int64_t a_proj_stride, const int64_t* offsets, const int* tiles,
    const int* num_tiles, const int64_t* t0, const int64_t* t1, void* C, int64_t c_proj_stride,
    int size_k, int size_n, int kern, int a_ld, const int* n_of, const int* k_of
)
{
    TORCH_CHECK(a_ld >= size_k && (a_ld * 2) % 16 == 0, "exl3_moe_prefill_wmma: A pitch must be >= K and 16-byte aligned");
    TORCH_CHECK(a_ld == size_k || kern == 2, "exl3_moe_prefill_wmma: padded A pitch needs the mpw2 kernel");
    #define MPW_ARGS A, a_proj_stride, offsets, tiles, num_tiles, t0, t1, C, c_proj_stride, size_k, size_n, a_ld
    #define MPW2_ARGS MPW_ARGS, n_of, k_of
    const char* ldm_env = getenv("MPW_LDM");   // read per launch: A/B harnesses flip it in-process
    const int ldm = ldm_env ? atoi(ldm_env) : 1;   // LDM=1 default: +3.4% e2e prefill@4K (HANDOFF step 2)
    const int k2 = (int) (K * 2.0f + 0.5f);
    if (kern == 2)
    {
        // grid.x arrives for NT = 128; mpw2 blocks span 128 * NW columns
        const int mt = mpw_mt(kern);
        const int nw = mpw_nw(size_n);
        grid.x = CEIL_DIVIDE(size_n, 128 * nw);        // last block may be a tail (mpw2_gemm_kernel clamps it)
        TORCH_CHECK(size_n % 16 == 0, "exl3_moe_prefill_wmma: size_n must be a multiple of 16");
        const char* pf_env = getenv("MPW_PF");
        const int pf = pf_env ? atoi(pf_env) : 4;
        const char* dbg_env = getenv("MPW_DBG");
        const int dbg = dbg_env ? atoi(dbg_env) : 0;
        // The kernel's NW template argument must equal nw: grid.x = size_n / (128 * nw) blocks of 128 * NW
        // columns. NW 2 with nw 1 (size_n % 256 != 0, e.g. Qwen3.8 gate/up N = 640) reads trellis tiles and
        // writes C columns past size_n.
        #define MPW2_L(b, h, M, P, W, D) \
            { TORCH_CHECK((W) == nw, "exl3_moe_prefill_wmma: mpw2 NW ", W, " != grid NW ", nw); \
              mpw2_gemm_kernel<b, h, OUT_FP32, CB, 1, M, P, W, D><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        #define MPW2_V(V, M, P, W) \
            { TORCH_CHECK((W) == nw, "exl3_moe_prefill_wmma: mpw2 NW ", W, " != grid NW ", nw); \
              mpw2_gemm_kernel<2, false, OUT_FP32, CB, 1, M, P, W, 0, 2><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        // EXL3_MPW2X=<OPT> (default 0 = off): mpw2x candidate (K 2, MT 128, NW 2 only), EXL3_MPW2X_PF=2|1.
        // Read per launch like MPW_LDM (A/B harnesses flip it in-process). Unknown values fall through.
        {
            const char* xe = getenv("EXL3_MPW2X");
            const int xo = xe ? atoi(xe) : 0;
            if (xo && !n_of && !k_of && k2 == 4 && nw == 2 && mt == 128 && (size_n % 256 == 0))
            {
                const char* xpe = getenv("EXL3_MPW2X_PF");
                const int xpf = xpe ? atoi(xpe) : 2;
                #define MPW2X(O, P) if (xo == O && xpf == P) \
                    { mpw2x_gemm_kernel<2, false, OUT_FP32, CB, 1, 128, P, 2, 0, O><<<grid, mpw2::THREADS, 0, stream>>>(MPW_ARGS); return; }
                MPW2X(2, 2) MPW2X(6, 2) MPW2X(10, 2) MPW2X(14, 2) MPW2X(2, 1) MPW2X(6, 1) MPW2X(66, 2)
                #undef MPW2X
            }
        }
        // EXL3_PF7_OPT=<opt> (default 0 = off), EXL3_PF7_PF=1..4: production-class MT 128 NW 2 kernel for any K with
        // an explicit OPT mask (bits 0/1 direct LDS fragment reads, bit 2 2-bit mul1 decode, bit 8 tail-wave skip).
        // Bit-exact against OPT 0 / 2: same index arithmetic, same summation order.
        {
            const char* poe = getenv("EXL3_PF7_OPT");
            const int po = poe ? atoi(poe) : 0;
            if (po && nw == 2 && mt == 128)
            {
                const char* ppe = getenv("EXL3_PF7_PF");
                const int pp = ppe ? atoi(ppe) : 2;
                #define PF7O(b, h, O, P) if (po == O && pp == P) \
                    { mpw2_gemm_kernel<b, h, OUT_FP32, CB, 1, 128, P, 2, 0, O><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
                #define PF7K(b, h) PF7O(b, h, 3, 2) PF7O(b, h, 3, 4) PF7O(b, h, 259, 2) PF7O(b, h, 259, 4) \
                                   PF7O(b, h, 2, 2) PF7O(b, h, 2, 4) PF7O(b, h, 258, 2) PF7O(b, h, 258, 4) \
                                   PF7O(b, h, 6, 2) PF7O(b, h, 6, 4) PF7O(b, h, 262, 2) PF7O(b, h, 262, 4)
                switch (k2)
                {
                    case 3: PF7K(1, true) break;
                    case 4: PF7K(2, false) break;
                    case 5: PF7K(2, true) break;
                    case 6: PF7K(3, false) break;
                    case 7: PF7K(3, true) break;
                    case 8: PF7K(4, false) break;
                    default: break;
                }
                #undef PF7K
                #undef PF7O
            }
        }
        // EXL3_PF7_DBG=<1..7> (bench only, default 0): the production K 2 kernel with the DBG ablation bits
        // (1 no decode, 2 no WMMA, 4 no weight loads). Same index arithmetic as DBG 0 (the bits only drop work).
        {
            const char* pde = getenv("EXL3_PF7_DBG");
            const int pd = pde ? atoi(pde) : 0;
            if (pd && k2 == 4 && nw == 2 && mt == 128)
            {
                #define PF7D(D) if (pd == D) \
                    { mpw2_gemm_kernel<2, false, OUT_FP32, CB, 1, 128, 2, 2, D, 2><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
                PF7D(1) PF7D(2) PF7D(3) PF7D(4) PF7D(5) PF7D(6) PF7D(7) PF7D(8) PF7D(9) PF7D(12) PF7D(13)
                #undef PF7D
            }
        }
        if (k2 == 4 && nw == 2)                      // variants are NW 2 shapes; nw 1 takes MPW2_K below
        {
            switch (mpw_variant())
            {
                case 1:
                    // pf7: tail-wave skip (OPT bit 8) when size_n is not a multiple of 256 (Qwen gate/up N = 640)
                    if (size_n % 256 && !getenv("EXL3_PF7_OFF"))
                    { mpw2_gemm_kernel<2, false, OUT_FP32, CB, 1, 128, 2, 2, 0, 258><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
                    MPW2_V(1, 128, 2, 2)
                case 2: MPW2_V(2, 128, 3, 2)
                case 3: MPW2_V(3, 128, 1, 2)
                case 4: MPW2_V(4, 64, 4, 2)
                default: break;
            }
        }
        #define MPW2_K(b, h) \
            { if (nw == 2) { if (mt == 64) MPW2_L(b, h, 64, 4, 2, 0) MPW2_L(b, h, 128, 4, 2, 0) } \
              if (mt == 64) MPW2_L(b, h, 64, 4, 1, 0) \
              MPW2_L(b, h, 128, 4, 1, 0) }
        #define MPW2_D(D) if (dbg == D) MPW2_L(2, false, 64, 4, 2, D)
        const char* opt_env = getenv("MPW_OPT");   // read per launch (K 2, MT 128, NW 2 only); MPW_OPT=0 = old path
        const int opt = opt_env ? atoi(opt_env) : 2;   // 2 default: bit-exact, +2.3% e2e prefill@4K/16K (HANDOFF step 8)
        #define MPW2_O(O) if (opt == O) \
            { mpw2_gemm_kernel<2, false, OUT_FP32, CB, 1, 128, 4, 2, 0, O><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        if (k2 == 4 && nw == 2 && mt == 128 && dbg == 0)
        {
            MPW2_O(1) MPW2_O(2) MPW2_O(3) MPW2_O(4) MPW2_O(5) MPW2_O(6) MPW2_O(7)
        }
        #undef MPW2_O
        if (k2 == 4 && nw == 2 && mt == 64)         // ablation instances (MPW_MT=64 MPW_NW=2, K 2 only)
        {
            MPW2_D(1) MPW2_D(2) MPW2_D(3) MPW2_D(4) MPW2_D(5) MPW2_D(6) MPW2_D(7)
            if (pf == 2) MPW2_L(2, false, 64, 2, 2, 0)
            if (ldm == 0)
            { mpw2_gemm_kernel<2, false, OUT_FP32, CB, 0, 64, 4, 2, 0><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        }
        // pf7: 3-bit experts (MiMo mixed layers) get the direct-LDS fragment reads (OPT bits 0/1) that K 2 already had
        if (k2 == 6 && nw == 2 && mt == 128 && dbg == 0 && !getenv("EXL3_PF7_OFF"))
        {
            if (size_n % 256)
            { mpw2_gemm_kernel<3, false, OUT_FP32, CB, 1, 128, 2, 2, 0, 259><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
            { mpw2_gemm_kernel<3, false, OUT_FP32, CB, 1, 128, 2, 2, 0, 3><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        }
        // 4-bit experts (Qwen3.8 K4 layers) take the same direct-LDS + tail-wave-skip variant as the 3-bit block
        // above (measured bit-identical to the default instance, +2 % prefill; the instance is already compiled for the
        // EXL3_PF7_OPT override)
        if (k2 == 8 && nw == 2 && mt == 128 && dbg == 0 && !getenv("EXL3_PF7_OFF"))
        {
            if (size_n % 256)
            { mpw2_gemm_kernel<4, false, OUT_FP32, CB, 1, 128, 2, 2, 0, 259><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
            { mpw2_gemm_kernel<4, false, OUT_FP32, CB, 1, 128, 2, 2, 0, 3><<<grid, mpw2::THREADS, 0, stream>>>(MPW2_ARGS); return; }
        }
        switch (k2)
        {
            case 2: MPW2_K(1, false)
            case 3: MPW2_K(1, true)
            case 4: MPW2_K(2, false)
            case 5: MPW2_K(2, true)
            case 6: MPW2_K(3, false)
            case 7: MPW2_K(3, true)
            case 8: MPW2_K(4, false)
            case 10: MPW2_K(5, false)
            case 12: MPW2_K(6, false)
            default: TORCH_CHECK(false, "exl3_moe_prefill_wmma: unsupported K ", K);
        }
        #undef MPW2_D
        #undef MPW2_V
        #undef MPW2_K
        #undef MPW2_L
    }
    TORCH_CHECK(!n_of && !k_of, "exl3_moe_prefill_wmma: per-expert widths need the mpw2 kernel (MPW_KERN=2)");
    #define MPW_K(b, h) \
        { if (ldm == 1) { mpw_gemm_kernel<b, h, OUT_FP32, 0, 2, CB, 1><<<grid, mpw::THREADS, 0, stream>>>(MPW_ARGS); } \
          else { mpw_gemm_kernel<b, h, OUT_FP32, 0, 2, CB, 0><<<grid, mpw::THREADS, 0, stream>>>(MPW_ARGS); } break; }
    switch (k2)
    {
        case 2: MPW_K(1, false)
        case 3: MPW_K(1, true)
        case 4: MPW_K(2, false)
        case 5:
        {
            static const int dbg = getenv("MPW_DBG") ? atoi(getenv("MPW_DBG")) : 0;
            if (dbg == 1) { mpw_gemm_kernel<2, true, OUT_FP32, 1, 2, CB><<<grid, mpw::THREADS, 0, stream>>>(MPW_ARGS); break; }
            if (dbg == 2) { mpw_gemm_kernel<2, true, OUT_FP32, 2, 2, CB><<<grid, mpw::THREADS, 0, stream>>>(MPW_ARGS); break; }
            if (dbg == 3) { mpw_gemm_kernel<2, true, OUT_FP32, 0, 1, CB><<<grid, mpw::THREADS, 0, stream>>>(MPW_ARGS); break; }
            MPW_K(2, true)
        }
        case 6: MPW_K(3, false)
        case 7: MPW_K(3, true)
        case 8: MPW_K(4, false)
        case 10: MPW_K(5, false)
        case 12: MPW_K(6, false)
        default: TORCH_CHECK(false, "exl3_moe_prefill_wmma: unsupported K ", K);
    }
    #undef MPW_K
    #undef MPW_ARGS
    #undef MPW2_ARGS
}

// CB 0 = 3inst, 1 = mcg, 2 = mul1 (codebook.cuh's decode_3inst_2 convention, same as exl3_dec.cu's CB).
// Nested angle brackets would break a single macro, hence the two-level dispatch.
template <bool OUT_FP32>
void launch_gemm
(
    float K, dim3 grid, hipStream_t stream,
    const half* A, int64_t a_proj_stride, const int64_t* offsets, const int* tiles,
    const int* num_tiles, const int64_t* t0, const int64_t* t1, void* C, int64_t c_proj_stride,
    int size_k, int size_n, int cb, int kern, int a_ld = 0, const int* n_of = nullptr, const int* k_of = nullptr
)
{
    if (a_ld == 0) a_ld = size_k;
    if (cb == 0)
        launch_gemm_cb<OUT_FP32, 0>(K, grid, stream, A, a_proj_stride, offsets, tiles, num_tiles,
                                    t0, t1, C, c_proj_stride, size_k, size_n, kern, a_ld, n_of, k_of);
    else if (cb == 1)
        launch_gemm_cb<OUT_FP32, 1>(K, grid, stream, A, a_proj_stride, offsets, tiles, num_tiles,
                                    t0, t1, C, c_proj_stride, size_k, size_n, kern, a_ld, n_of, k_of);
    else
        launch_gemm_cb<OUT_FP32, 2>(K, grid, stream, A, a_proj_stride, offsets, tiles, num_tiles,
                                    t0, t1, C, c_proj_stride, size_k, size_n, kern, a_ld, n_of, k_of);
}

#else  // !USE_ROCM

// CUDA: `kern` is the m-tile height of the tile list (metadata and GEMM agree through it): 64 rows. Measured on one q35
// layer (256 experts, top-8, T 512..8192): 32-row tiles tie at 16 rows/expert and lose above; 128-row tiles (one block
// per SM at ~190 registers) lose everywhere, 256 rows/expert included.
inline int mpw_kern(int64_t assignments, int64_t experts)
{
    return mpc::MT;
}

inline int mpw_mt(int kern)
{
    return mpc::MT;
}

inline int mpw_nw(int size_n)
{
    return mpc::NW;
}

template <int bits, bool HALF, bool OUT_FP32, int CB>
void mpc_launch
(
    dim3 grid, hipStream_t stream,
    const half* A, int64_t a_proj_stride, const int64_t* offsets, const int* tiles,
    const int* num_tiles, const int64_t* t0, const int64_t* t1, void* C, int64_t c_proj_stride,
    int size_k, int size_n, int a_ld, const int* n_of, const int* k_of
)
{
    constexpr int smem = mpc_smem_bytes<bits, HALF, mpc::MT, mpc::STAGES>();
    static_assert(smem <= 48 * 1024, "mpc stage ring fits the default dynamic shared memory");
    mpc_gemm_kernel<bits, HALF, OUT_FP32, CB, mpc::MT, mpc::STAGES><<<grid, mpc::THREADS, smem, stream>>>
        (A, a_proj_stride, offsets, tiles, num_tiles, t0, t1, C, c_proj_stride, size_k, size_n, a_ld, n_of, k_of);
}

// CB 0 = 3inst, 1 = mcg, 2 = mul1 (codebook.cuh's convention)
template <bool OUT_FP32, int CB>
void mpc_launch_k
(
    int k2, dim3 grid, hipStream_t stream,
    const half* A, int64_t a_proj_stride, const int64_t* offsets, const int* tiles,
    const int* num_tiles, const int64_t* t0, const int64_t* t1, void* C, int64_t c_proj_stride,
    int size_k, int size_n, int a_ld, const int* n_of, const int* k_of
)
{
    #define MPC_L(b, h) { mpc_launch<b, h, OUT_FP32, CB>(grid, stream, A, a_proj_stride, offsets, tiles, num_tiles, \
                                                        t0, t1, C, c_proj_stride, size_k, size_n, a_ld, n_of, k_of); return; }
    switch (k2)
    {
        case 2: MPC_L(1, false)
        case 3: MPC_L(1, true)
        case 4: MPC_L(2, false)
        case 5: MPC_L(2, true)
        case 6: MPC_L(3, false)
        case 7: MPC_L(3, true)
        case 8: MPC_L(4, false)
        case 10: MPC_L(5, false)
        case 12: MPC_L(6, false)
        default: break;
    }
    TORCH_CHECK(false, "exl3_moe_prefill: unsupported K ", k2 * 0.5);
    #undef MPC_L
}

template <bool OUT_FP32>
void launch_gemm
(
    float K, dim3 grid, hipStream_t stream,
    const half* A, int64_t a_proj_stride, const int64_t* offsets, const int* tiles,
    const int* num_tiles, const int64_t* t0, const int64_t* t1, void* C, int64_t c_proj_stride,
    int size_k, int size_n, int cb, int kern, int a_ld = 0, const int* n_of = nullptr, const int* k_of = nullptr
)
{
    if (a_ld == 0) a_ld = size_k;
    TORCH_CHECK(a_ld >= size_k && a_ld % 8 == 0 && ((uintptr_t) A) % 16 == 0 && (a_proj_stride % 8) == 0,
                "exl3_moe_prefill: A must be 16-byte aligned with a pitch >= K");
    TORCH_CHECK(size_n % 32 == 0 && size_k % (mpc::KS * 16) == 0, "exl3_moe_prefill: N % 32 and K % 32 must be 0");
    grid.x = CEIL_DIVIDE(size_n, mpc::WARPS * 16 * mpc::NW);
    const int k2 = (int) (K * 2.0f + 0.5f);
    #define MPC_CB(c) mpc_launch_k<OUT_FP32, c>(k2, grid, stream, A, a_proj_stride, offsets, tiles, num_tiles, t0, t1, C, c_proj_stride, \
                                               size_k, size_n, a_ld, n_of, k_of)
    if (cb == 0) MPC_CB(0); else if (cb == 1) MPC_CB(1); else MPC_CB(2);
    #undef MPC_CB
}

#endif  // USE_ROCM

// Codebook argument of the host entries = the ExpertStack code (0 mul1, 1 mcg, 2 3inst; a Python bool reads as mul1 / mcg)
// -> codebook.cuh's CB (2 mul1, 1 mcg, 0 3inst)
inline int mpw_cb(int64_t code)
{
    return code == 1 ? 1 : (code == 2 ? 0 : 2);
}

inline int tile_slots(int assignments, int experts, int kern)
{
    return CEIL_DIVIDE(assignments, mpw_mt(kern)) + experts;
}

void check_table(const at::Tensor& t, int64_t experts, const char* name)
{
    TORCH_CHECK(t.dtype() == at::kLong && t.is_contiguous() && t.numel() == experts,
                "exl3_moe_prefill_wmma: ", name, " must be int64[E]");
}

}  // namespace

void exl3_moe_prefill_wmma
(
    const at::Tensor& A,
    at::Tensor& output,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& order,
    const at::Tensor& expert_count,
    const at::Tensor& gate_trellis,
    const at::Tensor& gate_suh,
    const at::Tensor& gate_svh,
    const at::Tensor& up_trellis,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& down_trellis,
    const at::Tensor& down_suh,
    const at::Tensor& down_svh,
    double K_gu,
    double K_down,
    at::Tensor& gu_had,
    at::Tensor& gu_out,
    at::Tensor& down_out,
    at::Tensor& expert_offsets,
    at::Tensor& inverse_order,
    at::Tensor& tiles,
    at::Tensor& tile_count,
    double act_limit,
    int64_t codebook,
    const c10::optional<at::Tensor>& addend,
    const c10::optional<at::Tensor>& addend_gate,
    double act_beta,
    double act_linear_beta,
    const c10::optional<at::Tensor>& i_of,
    bool gated
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    // A may be a producer's row-padded view (exl3.row_pad_pitch): unit column stride, row pitch >= H, 8-byte rows
    TORCH_CHECK(A.dtype() == at::kHalf && A.dim() == 2 && A.stride(1) == 1 && A.stride(0) >= A.size(1) &&
                A.stride(0) % 4 == 0, "A must be fp16 [rows, H] with unit column stride");
    // A may also be SHORTER than selected (EXL3_MPW_SHORT_A): rows past A.size(0) are the aligned layout's
    // dummy rows, gathered as zeros (the bytes torch.cat((y, zeros)) appended before)
    const int rows = selected.size(0);
    const int a_rows = A.size(0);
    const int H = A.size(1);
    const int lda = (int) A.stride(0);
    TORCH_CHECK(selected.dtype() == at::kLong && selected.is_contiguous() && selected.dim() == 2 &&
                a_rows >= 1 && a_rows <= rows, "selected must be int64 [rows >= A rows, top_k]");
    const int top_k = selected.size(1);
    const int assignments = rows * top_k;
    const int64_t experts = gate_trellis.numel();
    TORCH_CHECK(experts < (1 << (31 - mpw::TILE_SHIFT)), "too many experts");
    TORCH_CHECK(H % 128 == 0, "hidden width must be a multiple of 128");
    TORCH_CHECK(output.dtype() == at::kFloat && output.is_contiguous() &&
                output.size(0) == rows && output.size(1) == H, "output must be fp32 [rows, H]");
    TORCH_CHECK(weights.dtype() == at::kFloat && weights.is_contiguous() && weights.sizes() == selected.sizes(),
                "weights must be fp32 [rows, top_k]");
    TORCH_CHECK(order.dtype() == at::kLong && order.numel() == assignments, "order must be int64 [A]");
    TORCH_CHECK(expert_count.dtype() == at::kLong && expert_count.numel() >= experts, "expert_count");
    check_table(gate_trellis, experts, "gate_trellis"); check_table(gate_suh, experts, "gate_suh");
    check_table(gate_svh, experts, "gate_svh"); check_table(up_trellis, experts, "up_trellis");
    check_table(up_suh, experts, "up_suh"); check_table(up_svh, experts, "up_svh");
    check_table(down_trellis, experts, "down_trellis"); check_table(down_suh, experts, "down_suh");
    check_table(down_svh, experts, "down_svh");
    TORCH_CHECK(gu_had.dtype() == at::kHalf && gu_had.numel() >= (int64_t) 2 * assignments * H, "gu_had too small");
    TORCH_CHECK(gu_out.dtype() == at::kHalf && gu_out.dim() == 2 && gu_out.size(0) >= 2 * assignments, "gu_out too small");
    const int I = gu_out.size(1);
    TORCH_CHECK(I % 128 == 0, "intermediate width must be a multiple of 128");
    const int* iop = nullptr;
    if (i_of.has_value())
    {
        TORCH_CHECK(i_of->dtype() == at::kInt && i_of->is_contiguous() && i_of->is_cuda() && i_of->numel() == experts, "exl3_moe_prefill: i_of int32 [E]");
        iop = i_of->data_ptr<int>();
    }
    const int nproj = gated ? 2 : 1;           // gated false: the gate tables are the up tables and only projection 0 is computed
    TORCH_CHECK(down_out.dtype() == at::kFloat && down_out.numel() >= (int64_t) assignments * H, "down_out too small");
    TORCH_CHECK(expert_offsets.dtype() == at::kLong && expert_offsets.numel() >= experts + 1, "expert_offsets");
    TORCH_CHECK(inverse_order.dtype() == at::kLong && inverse_order.numel() >= assignments, "inverse_order");
    const half* add_ptr = nullptr;
    int add_rows = 0;
    if (addend.has_value())
    {
        const at::Tensor& ad = addend.value();
        TORCH_CHECK(ad.dtype() == at::kHalf && ad.is_contiguous() && ad.dim() == 2 && ad.size(1) == H &&
                    ad.size(0) <= rows && ad.device() == A.device(), "addend must be fp16 [<= rows, H] contiguous");
        add_ptr = (const half*) ad.data_ptr();
        add_rows = ad.size(0);
    }
    const float* gate_ptr = nullptr;
    if (addend_gate.has_value())
    {
        const at::Tensor& ag = addend_gate.value();
        TORCH_CHECK(add_ptr, "exl3_moe_prefill_wmma: addend_gate needs addend");
        TORCH_CHECK(ag.dtype() == at::kFloat && ag.is_contiguous() && ag.numel() == add_rows && ag.device() == A.device(),
                    "addend_gate must be fp32 [addend rows] contiguous");
        gate_ptr = (const float*) ag.data_ptr();
    }
    const int kern = mpw_kern(assignments, experts);
    const int slots = tile_slots(assignments, experts, kern);
    TORCH_CHECK(tiles.dtype() == at::kInt && tiles.numel() >= slots, "tiles too small");
    TORCH_CHECK(tile_count.dtype() == at::kInt && tile_count.numel() >= 1, "tile_count");

    const int64_t* sel = (const int64_t*) selected.data_ptr();
    const int64_t* ord = (const int64_t*) order.data_ptr();
    int64_t* offs = (int64_t*) expert_offsets.data_ptr();
    int64_t* inv = (int64_t*) inverse_order.data_ptr();
    int* tl = (int*) tiles.data_ptr();
    int* tc = (int*) tile_count.data_ptr();
    auto P = [] (const at::Tensor& t) { return (const int64_t*) t.data_ptr(); };

    mpw_metadata_kernel<<<CEIL_DIVIDE(assignments, 256), 256, 0, stream>>>
    ((const int64_t*) expert_count.data_ptr(), ord, offs, inv, tl, tc, (int) experts, assignments, mpw_mt(kern));

    const char* glue_env = getenv("EXL3_MPW_GLUE");   // read per launch (A/B harnesses flip it in-process)
    const bool glue2 = glue_env && glue_env[0] == '1' && top_k >= 1 && top_k <= MPW_GLUE_TK_MAX && !add_ptr && gated;
    if (glue2)
    {
        const int64_t g2jobs = (int64_t) (assignments / top_k) * (H / 128);
        mpw_gather_had2_kernel<<<CEIL_DIVIDE(g2jobs, 8), 256, 0, stream>>>
        ((const half*) A.data_ptr(), (half*) gu_had.data_ptr(), sel, inv, P(gate_suh), P(up_suh),
         assignments, top_k, H, lda, a_rows);
    }
    else
    {
    const int64_t gjobs = (int64_t) nproj * (assignments / top_k) * (H / 128);
    mpw_gather_had_kernel<<<CEIL_DIVIDE(gjobs, 8), 256, 0, stream>>>
    ((const half*) A.data_ptr(), (half*) gu_had.data_ptr(), sel, inv, P(gate_suh), P(up_suh),
     assignments, top_k, H, nproj, lda, a_rows);
    }

    launch_gemm<false>((float) K_gu, dim3(I / mpw::NT, slots, nproj), stream,
        (const half*) gu_had.data_ptr(), (int64_t) assignments * H, offs, tl, tc,
        P(gate_trellis), P(up_trellis), gu_out.data_ptr(), (int64_t) assignments * I, H, I, mpw_cb(codebook), kern, 0, iop, nullptr);

    const int64_t ajobs = (int64_t) assignments * (I / 128);
    mpw_act_kernel<<<CEIL_DIVIDE(ajobs, 8), 256, 0, stream>>>
        ((half*) gu_out.data_ptr(), sel, ord, P(gate_svh), P(up_svh), P(down_suh), assignments, I,
         (float) act_limit, (float) act_beta, (float) act_linear_beta, iop, gated ? 1 : 0);

    // down_out = gu_had workspace viewed fp32 (same byte count): the down GEMM writes fp32 rows
    // so the weighted reduce consumes fp32 end to end (2x output bytes vs fp16; cost in REPORT-10c)
    launch_gemm<true>((float) K_down, dim3(H / mpw::NT, slots, 1), stream,
        (const half*) gu_out.data_ptr(), 0, offs, tl, tc,
        P(down_trellis), P(down_trellis), down_out.data_ptr(), 0, I, H, mpw_cb(codebook), kern, 0, nullptr, iop);

    const int64_t rjobs = (int64_t) rows * (H / 128);
#define MPW_RED2(TKV) mpw_reduce_had2_kernel<TKV><<<CEIL_DIVIDE(rjobs, 8), 256, 0, stream>>> \
    ((const float*) down_out.data_ptr(), sel, (const float*) weights.data_ptr(), inv, P(down_svh), \
     (float*) output.data_ptr(), rows, H)
    if (glue2 && top_k == 10) { MPW_RED2(10); }
    else if (glue2 && top_k == 8) { MPW_RED2(8); }
    else
    mpw_reduce_had_kernel<<<CEIL_DIVIDE(rjobs, 8), 256, 0, stream>>>
    ((const float*) down_out.data_ptr(), sel, (const float*) weights.data_ptr(), inv, P(down_svh),
     (float*) output.data_ptr(), rows, top_k, H, add_ptr, add_rows, gate_ptr);
    cuda_check(hipPeekAtLastError());
}

// Mixed-K layer in ONE pipeline: global expert ids, E-length pointer tables (entry e = the table of the K group
// that owns expert e), one metadata/gather/act/reduce pass, and only the two GEMMs launched once per K group over
// that group's tile list (tiles [G, slots], tile_count [G]). Same per-row math and reduce order as one
// exl3_moe_prefill_wmma call per group on compacted picks.
void exl3_moe_prefill_wmma_mixed
(
    const at::Tensor& A,
    at::Tensor& output,
    const at::Tensor& selected,
    const at::Tensor& weights,
    const at::Tensor& order,
    const at::Tensor& expert_count,
    const at::Tensor& gate_trellis, const at::Tensor& gate_suh, const at::Tensor& gate_svh,
    const at::Tensor& up_trellis, const at::Tensor& up_suh, const at::Tensor& up_svh,
    const at::Tensor& down_trellis, const at::Tensor& down_suh, const at::Tensor& down_svh,
    const at::Tensor& egroup,                 // int32 [E]
    const std::vector<double>& K_gu,
    const std::vector<double>& K_down,
    const std::vector<int64_t>& codebook,
    const std::vector<int64_t>& group_experts,
    at::Tensor& gu_had,
    at::Tensor& gu_out,
    at::Tensor& down_out,
    at::Tensor& expert_offsets,
    at::Tensor& inverse_order,
    at::Tensor& tiles,                        // int32 [G, slots]
    at::Tensor& tile_count,                   // int32 [>= G]
    double act_limit,
    const c10::optional<at::Tensor>& addend,
    double act_beta,
    double act_linear_beta,
    const c10::optional<at::Tensor>& i_of,
    bool gated
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int G = (int) K_gu.size();
    TORCH_CHECK(G >= 1 && (int) K_down.size() == G && (int) codebook.size() == G && (int) group_experts.size() == G, "group lists");
    TORCH_CHECK(A.dtype() == at::kHalf && A.dim() == 2 && A.stride(1) == 1 && A.stride(0) >= A.size(1) &&
                A.stride(0) % 4 == 0, "A must be fp16 [rows, H] with unit column stride");
    const int rows = selected.size(0);
    const int a_rows = A.size(0);
    const int H = A.size(1);
    const int lda = (int) A.stride(0);
    TORCH_CHECK(selected.dtype() == at::kLong && selected.is_contiguous() && selected.dim() == 2 &&
                a_rows >= 1 && a_rows <= rows, "selected must be int64 [rows >= A rows, top_k]");
    const int top_k = selected.size(1);
    const int assignments = rows * top_k;
    const int64_t experts = gate_trellis.numel();
    TORCH_CHECK(experts < (1 << (31 - mpw::TILE_SHIFT)), "too many experts");
    TORCH_CHECK(H % 128 == 0, "hidden width must be a multiple of 128");
    TORCH_CHECK(output.dtype() == at::kFloat && output.is_contiguous() &&
                output.size(0) == rows && output.size(1) == H, "output must be fp32 [rows, H]");
    TORCH_CHECK(weights.dtype() == at::kFloat && weights.is_contiguous() && weights.sizes() == selected.sizes(),
                "weights must be fp32 [rows, top_k]");
    TORCH_CHECK(order.dtype() == at::kLong && order.numel() == assignments, "order must be int64 [A]");
    TORCH_CHECK(expert_count.dtype() == at::kLong && expert_count.numel() >= experts, "expert_count");
    check_table(gate_trellis, experts, "gate_trellis"); check_table(gate_suh, experts, "gate_suh");
    check_table(gate_svh, experts, "gate_svh"); check_table(up_trellis, experts, "up_trellis");
    check_table(up_suh, experts, "up_suh"); check_table(up_svh, experts, "up_svh");
    check_table(down_trellis, experts, "down_trellis"); check_table(down_suh, experts, "down_suh");
    check_table(down_svh, experts, "down_svh");
    TORCH_CHECK(egroup.dtype() == at::kInt && egroup.numel() >= experts, "egroup");
    TORCH_CHECK(gu_had.dtype() == at::kHalf && gu_had.numel() >= (int64_t) 2 * assignments * H, "gu_had too small");
    TORCH_CHECK(gu_out.dtype() == at::kHalf && gu_out.dim() == 2 && gu_out.size(0) >= 2 * assignments, "gu_out too small");
    const int I = gu_out.size(1);
    TORCH_CHECK(I % 128 == 0, "intermediate width must be a multiple of 128");
    const int* iop = nullptr;
    if (i_of.has_value())
    {
        TORCH_CHECK(i_of->dtype() == at::kInt && i_of->is_contiguous() && i_of->is_cuda() && i_of->numel() == experts, "exl3_moe_prefill: i_of int32 [E]");
        iop = i_of->data_ptr<int>();
    }
    const int nproj = gated ? 2 : 1;           // gated false: the gate tables are the up tables and only projection 0 is computed
    TORCH_CHECK(down_out.dtype() == at::kFloat && down_out.numel() >= (int64_t) assignments * H, "down_out too small");
    TORCH_CHECK(expert_offsets.dtype() == at::kLong && expert_offsets.numel() >= experts + 1, "expert_offsets");
    TORCH_CHECK(inverse_order.dtype() == at::kLong && inverse_order.numel() >= assignments, "inverse_order");
    const half* add_ptr = nullptr;
    int add_rows = 0;
    if (addend.has_value())
    {
        const at::Tensor& ad = addend.value();
        TORCH_CHECK(ad.dtype() == at::kHalf && ad.is_contiguous() && ad.dim() == 2 && ad.size(1) == H &&
                    ad.size(0) <= rows && ad.device() == A.device(), "addend must be fp16 [<= rows, H] contiguous");
        add_ptr = (const half*) ad.data_ptr();
        add_rows = ad.size(0);
    }
    const int kern = mpw_kern(assignments, experts);
    const int slots = tile_slots(assignments, experts, kern);
    TORCH_CHECK(tiles.dtype() == at::kInt && tiles.dim() == 2 && tiles.size(0) >= G && tiles.size(1) >= slots, "tiles too small");
    TORCH_CHECK(tile_count.dtype() == at::kInt && tile_count.numel() >= G, "tile_count");

    const int64_t* sel = (const int64_t*) selected.data_ptr();
    const int64_t* ord = (const int64_t*) order.data_ptr();
    int64_t* offs = (int64_t*) expert_offsets.data_ptr();
    int64_t* inv = (int64_t*) inverse_order.data_ptr();
    int* tl = (int*) tiles.data_ptr();
    int* tc = (int*) tile_count.data_ptr();
    const int tstride = (int) tiles.size(1);
    auto P = [] (const at::Tensor& t) { return (const int64_t*) t.data_ptr(); };

    for (int g = 0; g < G; ++g)
        mpw_metadata_kernel<<<g == 0 ? CEIL_DIVIDE(assignments, 256) : 1, 256, 0, stream>>>
        ((const int64_t*) expert_count.data_ptr(), g == 0 ? ord : nullptr, offs, inv, tl + (int64_t) g * tstride, tc + g,
         (int) experts, assignments, mpw_mt(kern), (const int*) egroup.data_ptr(), g);

    const char* glue_env = getenv("EXL3_MPW_GLUE");
    const bool glue2 = glue_env && glue_env[0] == '1' && top_k >= 1 && top_k <= MPW_GLUE_TK_MAX && !add_ptr && gated;
    if (glue2)
    {
        const int64_t g2jobs = (int64_t) (assignments / top_k) * (H / 128);
        mpw_gather_had2_kernel<<<CEIL_DIVIDE(g2jobs, 8), 256, 0, stream>>>
        ((const half*) A.data_ptr(), (half*) gu_had.data_ptr(), sel, inv, P(gate_suh), P(up_suh),
         assignments, top_k, H, lda, a_rows);
    }
    else
    {
        const int64_t gjobs = (int64_t) nproj * (assignments / top_k) * (H / 128);
        mpw_gather_had_kernel<<<CEIL_DIVIDE(gjobs, 8), 256, 0, stream>>>
        ((const half*) A.data_ptr(), (half*) gu_had.data_ptr(), sel, inv, P(gate_suh), P(up_suh),
         assignments, top_k, H, nproj, lda, a_rows);
    }

    auto gslots = [&] (int g) { return std::min(slots, (int) CEIL_DIVIDE(assignments, mpw_mt(kern)) + (int) group_experts[g]); };
    for (int g = 0; g < G; ++g)
        launch_gemm<false>((float) K_gu[g], dim3(I / mpw::NT, gslots(g), nproj), stream,
            (const half*) gu_had.data_ptr(), (int64_t) assignments * H, offs, tl + (int64_t) g * tstride, tc + g,
            P(gate_trellis), P(up_trellis), gu_out.data_ptr(), (int64_t) assignments * I, H, I, mpw_cb(codebook[g]), kern, 0, iop, nullptr);

    const int64_t ajobs = (int64_t) assignments * (I / 128);
    mpw_act_kernel<<<CEIL_DIVIDE(ajobs, 8), 256, 0, stream>>>
        ((half*) gu_out.data_ptr(), sel, ord, P(gate_svh), P(up_svh), P(down_suh), assignments, I,
         (float) act_limit, (float) act_beta, (float) act_linear_beta, iop, gated ? 1 : 0);

    for (int g = 0; g < G; ++g)
        launch_gemm<true>((float) K_down[g], dim3(H / mpw::NT, gslots(g), 1), stream,
            (const half*) gu_out.data_ptr(), 0, offs, tl + (int64_t) g * tstride, tc + g,
            P(down_trellis), P(down_trellis), down_out.data_ptr(), 0, I, H, mpw_cb(codebook[g]), kern, 0, nullptr, iop);

    const int64_t rjobs = (int64_t) rows * (H / 128);
#define MPW_RED2M(TKV) mpw_reduce_had2_kernel<TKV><<<CEIL_DIVIDE(rjobs, 8), 256, 0, stream>>> \
    ((const float*) down_out.data_ptr(), sel, (const float*) weights.data_ptr(), inv, P(down_svh), \
     (float*) output.data_ptr(), rows, H)
    if (glue2 && top_k == 10) { MPW_RED2M(10); }
    else if (glue2 && top_k == 8) { MPW_RED2M(8); }
    else
    mpw_reduce_had_kernel<<<CEIL_DIVIDE(rjobs, 8), 256, 0, stream>>>
    ((const float*) down_out.data_ptr(), sel, (const float*) weights.data_ptr(), inv, P(down_svh),
     (float*) output.data_ptr(), rows, top_k, H, add_ptr, add_rows);
#undef MPW_RED2M
    cuda_check(hipPeekAtLastError());
}


void exl3_moe_prefill_gemm_test
(
    const at::Tensor& A,
    at::Tensor& C,
    const at::Tensor& expert_count,
    const at::Tensor& trellis_table,
    double K,
    int n_size,
    at::Tensor& expert_offsets,
    at::Tensor& tiles,
    at::Tensor& tile_count
)
{
    const at::cuda::OptionalCUDAGuard device_guard(A.device());
    hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    // EXL3_GEMMTEST_Z=2 (bench only) = gate/up form: A and C hold 2 projections of rows each, grid.z = 2.
    // A may be a row-strided view (stride(1) == 1, pitch = stride(0) >= K, 16-byte aligned): the A row pitch bench.
    const char* ze = getenv("EXL3_GEMMTEST_Z");
    const int nz = (ze && atoi(ze) == 2) ? 2 : 1;
    TORCH_CHECK(A.dim() == 2 && A.stride(1) == 1 && A.size(0) % nz == 0, "A must be row-strided [nz * rows, K]");
    const int rows = A.size(0) / nz;
    const int size_k = A.size(1);
    const int a_ld = (int) A.stride(0);
    const int64_t experts = trellis_table.numel();
    TORCH_CHECK(C.size(0) == rows * nz && C.size(1) == n_size && C.is_contiguous(), "C shape");
    TORCH_CHECK(size_k % (mpw::KS * 16) == 0 && n_size % mpw::NT == 0, "unsupported shape");
    const int kern = mpw_kern(rows, experts);
    const int slots = tile_slots(rows, experts, kern);
    TORCH_CHECK(tiles.numel() >= slots, "tiles too small");
    int64_t* offs = (int64_t*) expert_offsets.data_ptr();
    int* tl = (int*) tiles.data_ptr();
    int* tc = (int*) tile_count.data_ptr();
    mpw_metadata_kernel<<<1, 256, 0, stream>>>
    ((const int64_t*) expert_count.data_ptr(), nullptr, offs, nullptr, tl, tc, (int) experts, rows, mpw_mt(kern));
    const int64_t* tt = (const int64_t*) trellis_table.data_ptr();
    if (C.dtype() == at::kFloat)
        launch_gemm<true>((float) K, dim3(n_size / mpw::NT, slots, nz), stream,
            (const half*) A.data_ptr(), (int64_t) rows * a_ld, offs, tl, tc, tt, tt, C.data_ptr(), (int64_t) rows * n_size, size_k, n_size, 2, kern, a_ld);
    else
        launch_gemm<false>((float) K, dim3(n_size / mpw::NT, slots, nz), stream,
            (const half*) A.data_ptr(), (int64_t) rows * a_ld, offs, tl, tc, tt, tt, C.data_ptr(), (int64_t) rows * n_size, size_k, n_size, 2, kern, a_ld);
    cuda_check(hipPeekAtLastError());
}
