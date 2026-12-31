// SPDX-License-Identifier: MIT
// MoE router (+ expert union Plan) of any router matrix, T = 1..8 rows, compiled for the sizes of the weights it serves.
//   rh_router_launch      : F32, BF16 or F16 router [E, D] (read as stored) x F32 or F16 rows (widened on load) -> score (softmax | sigmoid | sqrt softplus) + selection bias + top-K + renorm * scale (+ sorted Plan), ONE launch
//   rh_stream_read_launch : streaming bandwidth floor probe (ROCm + CUDA)

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "port.cuh"

// sizes (ext/build.SIZED_LIBS): row width, experts, picks. The values here only serve a build nobody gave sizes to.
#ifndef SZ_D
#define SZ_D 1024
#define SZ_E 64
#define SZ_K 8
#endif

typedef unsigned int u32;

static constexpr int D = SZ_D, E = SZ_E, K = SZ_K;
static constexpr int MAXT = 8;                  // rows per launch: one warp per row in the selection
static constexpr int NJ = (E + 31) / 32;        // keys per lane in the selection
static constexpr bool SORTED = NJ <= 8;         // a lane sorts its keys before the rounds of the selection; 16 keys (512 experts): the sort costs more than it saves (gfx1151 +43 %)
static constexpr int MAXU = MAXT * K;           // (row, pick) pairs = entries of the expert union
static_assert(D % 4 == 0 && K >= 1 && K <= 32 && K <= E, "float4 rows, one lane per pick");

// MUST stay identical to struct Plan of kyojin_core/ext/csrc/moe_gguf_experts.cu
struct Plan { int nu; int pad; int eid[MAXU]; u32 mask[MAXU]; float w[MAXU][8]; };

__device__ unsigned int g_router_fire[2];
__device__ float g_router_scr[MAXT * NJ * 32];
__device__ unsigned int g_router_cnt[1];

__device__ __forceinline__ float wave_sum_shfl(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}
__device__ __forceinline__ float wave_max_shfl(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v = fmaxf(v, PORT_SHFL_XOR(v, o));
    return v;
}

enum { SCORE_SOFTMAX = 0, SCORE_SIGMOID = 1, SCORE_SQRTSOFTPLUS = 2, SCORE_SIGMOID_STABLE = 3 };      // backends/rocm/kernels/router_topk.SCORES

// the expert union of n = rows * K picks, sorted by expert id (the same for any rows): run by the first n threads after `ssel` / `swt` are written
__device__ __forceinline__ void write_plan(Plan* __restrict__ plan, const int* ssel, const float* swt, int n)
{
    __shared__ int pfirst[MAXU];
    const int i = threadIdx.x;
    const bool act = i < n;
    int d = i, r = 0;
    if (act) {
        plan->mask[i] = 0;
        #pragma unroll
        for (int m = 0; m < 8; m++) plan->w[i][m] = 0.0f;
        for (int j = 0; j < i; j++) if (ssel[j] == ssel[i]) { d = j; break; }
        pfirst[i] = d == i ? 1 : 0;
    }
    __syncthreads();
    if (act) {
        for (int j = 0; j < n; j++) r += (pfirst[j] && ssel[j] < ssel[i]) ? 1 : 0;
        if (d == i) plan->eid[r] = ssel[i];
        atomicOr(&plan->mask[r], 1u << (i / K));
        plan->w[r][i / K] = swt[i];
    }
    if (i == 0) {
        int c = 0;
        for (int j = 0; j < n; j++) c += pfirst[j];
        plan->nu = c;
    }
}

// four row elements at quad i, F16 widened in registers
__device__ __forceinline__ float4 row4(const float4* p, size_t i) { return PORT_LD_RO(p + i); }
__device__ __forceinline__ float4 row4(const uint2* p, size_t i)
{
    const uint2 u = PORT_LD_RO(p + i);
    const float2 a = __half22float2(*(const half2*)&u.x), b = __half22float2(*(const half2*)&u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
struct Hf4 { uint2 v; };      // four F16 values as stored
__device__ __forceinline__ float4 row4(const Hf4* p, size_t i) { return row4((const uint2*)p, i); }
struct Bf4 { uint2 v; };      // four BF16 values as stored
__device__ __forceinline__ float4 row4(const Bf4* p, size_t i)
{
    const uint2 u = PORT_LD_RO((const uint2*)p + i);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}

// =============================================================================================================== router (CUDA + ROCm)
// grid E / EPB: block = EPB experts, KS warps per expert row, NT token accumulators per warp.
// Warp partials summed in fixed order -> deterministic and independent of NT. The last block to finish scores and selects, one warp per row.
template <int EPB, int KS, int NT, class XQ, class WQ>        // four row elements XQ: float4 (F32) | uint2 (F16), four weights WQ: float4 | Bf4 | Hf4
__global__ void __launch_bounds__(EPB * KS * 32) router_k(const XQ* __restrict__ x4, const WQ* __restrict__ R, const float* __restrict__ bias, int score, int norm,
                                                          float wscale, float eps, float* __restrict__ scr, unsigned int* __restrict__ cnt, int* __restrict__ sel, long long* __restrict__ sel64,
                                                          float* __restrict__ wt, half* __restrict__ wt16, Plan* __restrict__ plan)
{
    static_assert(EPB * KS >= NT, "one warp per token in the selection");
    __shared__ float part[EPB * KS][NT];
    __shared__ int last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) atomicAdd(&g_router_fire[0], 1u);
    {
        const int e = blockIdx.x * EPB + warp / KS, k = warp % KS;
        constexpr int D4 = D / 4;
        const WQ* r4 = R + (size_t)(e < E ? e : 0) * D4;
        float a[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) a[t] = 0.f;
        for (int i = k * 32 + lane; i < D4; i += KS * 32) {
            const float4 rv = row4(r4, i);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                const float4 xv = row4(x4, (size_t)t * D4 + i);
                a[t] += rv.x * xv.x + rv.y * xv.y + rv.z * xv.z + rv.w * xv.w;
            }
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            float v = wave_sum_shfl(a[t]);
            if (lane == 0) part[warp][t] = v;
        }
    }
    __syncthreads();
    if (tid < EPB * NT) {
        const int el = tid % EPB, t = tid / EPB, e = blockIdx.x * EPB + el;
        float v = part[el * KS][t];
        #pragma unroll
        for (int k = 1; k < KS; k++) v += part[el * KS + k][t];
        if (e < E) scr[(size_t)t * NJ * 32 + e] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last = (atomicAdd(cnt, 1u) == gridDim.x - 1);
    __syncthreads();
    if (!last || warp >= NT) return;
    if (tid == 0) *cnt = 0;
    __threadfence();
    const int t = warp;
    float kv[NJ], sv[NJ];
    int ki[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) {
        ki[j] = lane + 32 * j;
        sv[j] = ki[j] < E ? PORT_LD_COHERENT(scr + (size_t)t * NJ * 32 + ki[j]) : -INFINITY;
    }
    if (score == SCORE_SOFTMAX) {
        float m = sv[0], tot = 0.f;
        #pragma unroll
        for (int j = 1; j < NJ; j++) m = fmaxf(m, sv[j]);
        m = wave_max_shfl(m);
        #pragma unroll
        for (int j = 0; j < NJ; j++) { sv[j] = expf(sv[j] - m); tot += sv[j]; }
        tot = wave_sum_shfl(tot);
        #pragma unroll
        for (int j = 0; j < NJ; j++) sv[j] /= tot;
    } else if (score == SCORE_SIGMOID || score == SCORE_SIGMOID_STABLE) {
        #pragma unroll
        for (int j = 0; j < NJ; j++) sv[j] = 1.f / (1.f + expf(-sv[j]));
    } else {
        #pragma unroll
        for (int j = 0; j < NJ; j++) sv[j] = sqrtf(fmaxf(sv[j], 0.f) + log1pf(expf(-fabsf(sv[j]))));
    }
    #pragma unroll
    for (int j = 0; j < NJ; j++) kv[j] = ki[j] < E ? sv[j] + (bias ? bias[ki[j]] : 0.f) : -3.0e38f;
    __shared__ int ssel[MAXU];
    __shared__ float swt[MAXU];
    // Order-preserving integer keys, 0 = taken. SORTED: a lane sorts its own keys first (stable: the lower expert of equals stays ahead), so a round of the
    // warp only compares the lane heads. Rolled rounds: one block runs them, their code is fetched cold.
    unsigned ku[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) { const unsigned u = __float_as_uint(kv[j] == 0.f ? 0.f : kv[j]); ku[j] = (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
    #pragma unroll
    for (int p = 0; p < (SORTED ? NJ : 0); p++)
        #pragma unroll
        for (int j = p & 1; j + 1 < NJ; j += 2) {
            const bool sw = ku[j + 1] > ku[j];
            const unsigned u = ku[j];
            const float v = sv[j];
            const int i = ki[j];
            ku[j] = sw ? ku[j + 1] : u; ku[j + 1] = sw ? u : ku[j + 1];
            sv[j] = sw ? sv[j + 1] : v; sv[j + 1] = sw ? v : sv[j + 1];
            ki[j] = sw ? ki[j + 1] : i; ki[j + 1] = sw ? i : ki[j + 1];
        }
    #pragma unroll 1
    for (int r = 0; r < K; r++) {
        unsigned top = ku[0];
        int id = ki[0];
        float val = sv[0];
        #pragma unroll
        for (int j = 1; j < (SORTED ? 0 : NJ); j++) if (ku[j] > top) { top = ku[j]; id = ki[j]; val = sv[j]; }
#if defined(USE_ROCM)
        unsigned m = top;
        int bi = id;
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            const unsigned om = PORT_SHFL_XOR(m, o);
            const int oi = PORT_SHFL_XOR(bi, o);
            if (om > m || (om == m && oi < bi)) { m = om; bi = oi; }
        }
#else
        const unsigned m = __reduce_max_sync(0xffffffffu, top);
        const int bi = (int)__reduce_min_sync(0xffffffffu, top == m ? (unsigned)id : 0xffffu);
#endif
        if (id == bi) {
            ssel[t * K + r] = bi;
            swt[t * K + r] = val;
            #pragma unroll
            for (int j = 0; j + 1 < NJ; j++) {
                if (SORTED) { ku[j] = ku[j + 1]; sv[j] = sv[j + 1]; ki[j] = ki[j + 1]; }
                else if (ki[j] == bi) ku[j] = 0u;
            }
            if (SORTED || ki[NJ - 1] == bi) ku[NJ - 1] = 0u;
        }
    }
    __syncwarp();
    float s = 0.f;
    #pragma unroll
    for (int r = 0; r < K; r++) s += swt[t * K + r];
    __syncwarp();
    if (lane < K) {
        const int o = t * K + lane;
        const float denom = (score == SCORE_SIGMOID_STABLE) ? fmaxf(s, eps) : (s + eps);
        const float w = swt[o] * (norm ? wscale / denom : wscale);
        sel[o] = ssel[o];
        sel64[o] = ssel[o];
        wt[o] = swt[o] = w;
        wt16[o] = __float2half_rn(w);
    }
    if (plan) {
        __syncthreads();
        write_plan(plan, ssel, swt, NT * K);
    }
}

// =============================================================================================================== streaming read + C ABI
__global__ void __launch_bounds__(256) rh_stream_read(const uint4* __restrict__ p, size_t n16, uint32_t* __restrict__ sink)
{
    uint32_t a = 0;
    size_t stride = (size_t)gridDim.x * 256;
    for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n16; i += stride) { uint4 v = PORT_LD_RO(p + i); a ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (a == 0x9e3779b9u) sink[blockIdx.x] = a;
}

#define DISPATCH_T(FN, W, ...) switch (T) { case 1: return FN<1, W>(__VA_ARGS__); case 2: return FN<2, W>(__VA_ARGS__); case 3: return FN<3, W>(__VA_ARGS__); case 4: return FN<4, W>(__VA_ARGS__); \
    case 5: return FN<5, W>(__VA_ARGS__); case 6: return FN<6, W>(__VA_ARGS__); case 7: return FN<7, W>(__VA_ARGS__); case 8: return FN<8, W>(__VA_ARGS__); default: return 2; }

template <int T, class WQ> static int run_router(const void* x, int x16, const WQ* R, const float* bias, int score, int norm, float scale, float eps, int* sel, long long* sel64, float* wt, half* wt16, Plan* plan, PORT_STREAM_T st)
{
    float* scr = nullptr;
    unsigned int* cnt = nullptr;
    PORT_GET_SYMBOL_ADDR(&scr, g_router_scr);
    PORT_GET_SYMBOL_ADDR(&cnt, g_router_cnt);
    if (x16) router_k<2, 4, T, uint2, WQ><<<(E + 1) / 2, 256, 0, st>>>((const uint2*)x, R, bias, score, norm, scale, eps, scr, cnt, sel, sel64, wt, wt16, plan);
    else router_k<2, 4, T, float4, WQ><<<(E + 1) / 2, 256, 0, st>>>((const float4*)x, R, bias, score, norm, scale, eps, scr, cnt, sel, sel64, wt, wt16, plan);
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}

extern "C" {
int gmoe_plan_bytes() { return (int)sizeof(Plan); }
int rh_size(int i) { return i == 0 ? D : i == 1 ? E : K; }

// sel / sel64: the picks in both integer widths, wt / wt16: the weights in both float widths (their readers differ). bias, plan: may be null.
// x, R 16-byte aligned; x16: the rows are F16, r16: the weights are F32 (0), BF16 (1) or F16 (2)
int rh_router_launch(int T, const void* x, int x16, const void* R, int r16, const float* bias, int score, int norm, float scale, float eps, int* sel, long long* sel64, float* wt, void* wt16,
                     void* plan, void* stream)
{
    if (((uintptr_t)R & 15) || ((uintptr_t)x & 15)) return -2;
    if (r16 == 2) DISPATCH_T(run_router, Hf4, x, x16, (const Hf4*)R, bias, score, norm, scale, eps, sel, sel64, wt, (half*)wt16, (Plan*)plan, (PORT_STREAM_T)stream)
    if (r16) DISPATCH_T(run_router, Bf4, x, x16, (const Bf4*)R, bias, score, norm, scale, eps, sel, sel64, wt, (half*)wt16, (Plan*)plan, (PORT_STREAM_T)stream)
    DISPATCH_T(run_router, float4, x, x16, (const float4*)R, bias, score, norm, scale, eps, sel, sel64, wt, (half*)wt16, (Plan*)plan, (PORT_STREAM_T)stream)
}

int rh_router_fires(unsigned int* host_out)
{
    PORT_DEVICE_SYNC();
    return (int)PORT_MEMCPY_FROM_SYMBOL(host_out, g_router_fire, 2 * sizeof(unsigned int));
}

int rh_stream_read_launch(const void* p, long bytes, int grid, void* sink, void* stream)
{
    rh_stream_read<<<grid, 256, 0, (PORT_STREAM_T)stream>>>((const uint4*)p, (size_t)bytes / 16, (uint32_t*)sink);
    return PORT_LAST_ERROR_OK() ? 0 : 3;
}
}
