// SPDX-License-Identifier: MIT
// Unified grouped routed-experts kernels (GGUF NVFP4 / Q8_0 bytes, T = 1..8 rows, one resident copy).
// Single port.cuh C++ source compiled for both ROCm (gfx1151 wave32 v_dot2_f32_f16) and CUDA (sm_80+ mma.sync + cp.async).
//   plan   : device-side sorted expert union of the router picks (no host sync, graph capturable, deterministic across T)
//   gate_up: per union entry, row j (gate) and row j + FF (up) of [E, 2*FF, rowbytes], softcapped SwiGLU fused -> h [entry, row, FF]
//   down   : per output row, loop over union entries, router weight x per-expert scale accumulated in registers, deterministic reduce
// NVFP4 = GGUF type 40 AS STORED (36-byte blocks: 4 UE4M3 scale bytes + 4 x 8 data bytes; low nibble = value i, high nibble = value i + 8).
// Q8_0  = GGUF type 8 AS STORED (34-byte blocks: fp16 d + 32 int8; block pair = 68 bytes = 17 aligned dwords).
// C ABI, Plan struct, and h scratch layout [(entry * T + row) * FF + j] are identical on ROCm and CUDA.

#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#ifndef INK_PF
#define INK_PF ""                                   // -DINK_PF='".L2::128B"' = L2 prefetch size hint of the cp.async copies
#endif
#include <map>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <stdint.h>
#include <string.h>
#include "port.cuh"

typedef unsigned int u32;

// sizes (ext/build.SIZED_LIBS): row width, expert width, picks per row. The values here only serve a build nobody gave sizes to.
#ifndef SZ_D
#define SZ_D 1024
#define SZ_FF 512
#define SZ_K 8
#endif
static constexpr int D = SZ_D, FF = SZ_FF, K = SZ_K;
static constexpr int MAXT = 8, MAXU = MAXT * K;         // rows per launch, entries of the expert union
static constexpr bool NV_OK = D % 64 == 0 && FF % 64 == 0;      // whole NVFP4 blocks per row
static_assert(D % 16 == 0 && FF % 16 == 0 && K >= 1 && K <= 32, "16 output rows per block, one plan thread per pick");
static constexpr int NV_BLK = 36;                       // bytes per 64 NVFP4 values
static constexpr int Q8_BLK = 34;                       // bytes per 32 Q8_0 values

struct Plan { int nu; int pad; int eid[MAXU]; u32 mask[MAXU]; float w[MAXU][8]; };

__device__ unsigned int g_fires[4];                     // path counters: [0] gate_up entries, [1] down blocks

// ------------------------------------------------------------------------------------------------------------------ shared helpers
__device__ __forceinline__ void plan_body(const int* __restrict__ sel, const float* __restrict__ wt, int T, Plan* __restrict__ p)
{
    __shared__ int s[MAXU], first[MAXU];
    int i = threadIdx.x, n = T * K;
    if (i < MAXU) {
        p->mask[i] = 0;
        for (int m = 0; m < 8; m++) p->w[i][m] = 0.0f;
        s[i] = i < n ? sel[i] : -1;
    }
    __syncthreads();
    int d = i;
    if (i < n) { for (int j = 0; j < i; j++) if (s[j] == s[i]) { d = j; break; } }
    if (i < MAXU) first[i] = (i < n && d == i) ? 1 : 0;
    __syncthreads();
    int r = 0;
    if (i < n) {
        for (int j = 0; j < n; j++) r += (first[j] && s[j] < s[i]) ? 1 : 0;  // union sorted by expert id: deterministic for any T
        if (d == i) p->eid[r] = s[i];
    }
    __syncthreads();
    if (i < n) {
        atomicOr(&p->mask[r], 1u << (i / K));
        p->w[r][i / K] = wt[i];
    }
    if (i == 0) { int c = 0; for (int j = 0; j < n; j++) c += first[j]; p->nu = c; }
}

__global__ void gmoe_plan(const int* __restrict__ sel, const float* __restrict__ wt, int T, Plan* __restrict__ p)
{
    plan_body(sel, wt, T, p);
}

__device__ __forceinline__ u32 dec_pair(u32 t) { return ((t & 0x00070007u) << 9) | ((t & 0x00080008u) << 12); }

__device__ __forceinline__ u32 pack_h(float a, float b)
{
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
#if defined(USE_ROCM)
    return (u32)__half_as_ushort(__float2half_rn(a)) | ((u32)__half_as_ushort(__float2half_rn(b)) << 16);
#else
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<u32*>(&h);
#endif
}

__device__ __forceinline__ float h16f(u32 bits) { return PORT_F16_BITS_TO_F32(bits); }

__device__ __forceinline__ float softcap_swiglu(float gg, float uu, float beta, float lb)
{
    float act = beta * tanhf(gg / beta) * (1.0f / (1.0f + expf(-gg)));
    float upv = lb > 0.0f ? lb * tanhf(uu / lb) : uu;
    return act * upv;
}

static int lerr() { return PORT_LAST_ERROR_OK() ? 0 : 3; }

// ================================================================================================================== ROCm (gfx1151 wave32 v_dot2_f32_f16)
#if defined(USE_ROCM)

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));
static constexpr float NV_FIN = 4194304.0f;             // 2^22

__device__ __forceinline__ float fd(u32 a, u32 b, float c)
{
    return PORT_FDOT2_F32(__builtin_bit_cast(h2_t, a), __builtin_bit_cast(h2_t, b), c);
}
__device__ __forceinline__ float sc_of(u32 s) { return h16f((s & 0x7fu) << 7); }

// one 16-group: 8 stored bytes (two dwords) against 16 activations laid out as pairs [lo02 lo13 hi02 hi13] per dword
__device__ __forceinline__ float dot_group(u32 w0, u32 w1, uint4 xa, uint4 xb)
{
    float p = fd(xa.x, dec_pair(w0), 0.0f);
    p = fd(xa.y, dec_pair(w0 >> 8), p);
    p = fd(xa.z, dec_pair(w0 >> 4), p);
    p = fd(xa.w, dec_pair(w0 >> 12), p);
    p = fd(xb.x, dec_pair(w1), p);
    p = fd(xb.y, dec_pair(w1 >> 8), p);
    p = fd(xb.z, dec_pair(w1 >> 4), p);
    p = fd(xb.w, dec_pair(w1 >> 12), p);
    return p;
}

__device__ __forceinline__ void stage_group(const float* __restrict__ xr, int g, uint4& A, uint4& B)
{
    const float4* p = reinterpret_cast<const float4*>(xr) + 4 * g;
    float4 a = p[0], b = p[1], c = p[2], d = p[3];
    float e[16] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
    A = make_uint4(pack_h(e[0], e[2]), pack_h(e[1], e[3]), pack_h(e[8], e[10]), pack_h(e[9], e[11]));
    B = make_uint4(pack_h(e[4], e[6]), pack_h(e[5], e[7]), pack_h(e[12], e[14]), pack_h(e[13], e[15]));
}

__device__ __forceinline__ float wave_sum(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}

template <int T, int NW, int UPW>
__global__ void __launch_bounds__(NW * 32) gmoe_gu_nvfp4(const float* __restrict__ x, const Plan* __restrict__ plan, const uint8_t* __restrict__ gu,
                                                          const float* __restrict__ s_gu, float* __restrict__ hs, float beta, float lb)
{
    constexpr int G = D / 16;
    constexpr int RB = D / 64 * NV_BLK;
    int u = blockIdx.y;
    if (u >= plan->nu) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[0], 1u);
    int e = plan->eid[u];
    u32 mask = plan->mask[u];
    __shared__ uint4 xa[T][G], xb[T][G];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < T; m++) {
        if (!((mask >> m) & 1)) continue;
        for (int g = tid; g < G; g += NW * 32) stage_group(x + (size_t)m * D, g, xa[m][g], xb[m][g]);
    }
    __syncthreads();
    float scale = NV_FIN * (s_gu ? s_gu[e] : 1.0f);
    const uint8_t* eb = gu + (size_t)e * (2 * FF) * RB;
    #pragma unroll
    for (int ui = 0; ui < UPW; ui++) {
        int j = (blockIdx.x * NW + wave) * UPW + ui;
        const u32* rg = reinterpret_cast<const u32*>(eb + (size_t)j * RB);
        const u32* ru = reinterpret_cast<const u32*>(eb + (size_t)(j + FF) * RB);
        constexpr int NIT = (G + 31) / 32;
        u32 g0[NIT], g1[NIT], u0[NIT], u1[NIT], sg[NIT], su[NIT];
        #pragma unroll
        for (int it = 0; it < NIT; it++) {
            int g = lane + 32 * it;
            if (g < G) {
                int blk = g >> 2, s4 = g & 3;
                const u32* a = rg + blk * 9, * b = ru + blk * 9;
                g0[it] = a[1 + 2 * s4]; g1[it] = a[2 + 2 * s4]; sg[it] = (a[0] >> (8 * s4)) & 0xff;
                u0[it] = b[1 + 2 * s4]; u1[it] = b[2 + 2 * s4]; su[it] = (b[0] >> (8 * s4)) & 0xff;
            }
        }
        float ag[T], au[T];
        #pragma unroll
        for (int m = 0; m < T; m++) { ag[m] = 0.0f; au[m] = 0.0f; }
        #pragma unroll
        for (int it = 0; it < NIT; it++) {
            int g = lane + 32 * it;
            if (g < G) {
                float fg = sc_of(sg[it]), fu = sc_of(su[it]);
                #pragma unroll
                for (int m = 0; m < T; m++) {
                    if ((mask >> m) & 1) {
                        uint4 A = xa[m][g], B = xb[m][g];
                        ag[m] += dot_group(g0[it], g1[it], A, B) * fg;
                        au[m] += dot_group(u0[it], u1[it], A, B) * fu;
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if ((mask >> m) & 1) {
                float gg = wave_sum(ag[m]) * scale, uu = wave_sum(au[m]) * scale;
                if (lane == 0) hs[((size_t)u * T + m) * FF + j] = softcap_swiglu(gg, uu, beta, lb);
            }
        }
    }
}

template <int T, int NW, int NPW>
__global__ void __launch_bounds__(NW * 32) gmoe_dn_nvfp4(const Plan* __restrict__ plan, const float* __restrict__ hs, const uint8_t* __restrict__ dn,
                                                          const float* __restrict__ s_dn, float* __restrict__ out)
{
    constexpr int G = FF / 16;
    constexpr int RB = FF / 64 * NV_BLK;
    constexpr int NIT = (G + 31) / 32;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[1], 1u);
    __shared__ uint4 xa[T][G], xb[T][G];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int n0 = (blockIdx.x * NW + wave) * NPW;
    float acc[NPW][T];
    #pragma unroll
    for (int r = 0; r < NPW; r++)
        #pragma unroll
        for (int m = 0; m < T; m++) acc[r][m] = 0.0f;
    int nu = plan->nu;
    for (int u = 0; u < nu; u++) {
        int e = plan->eid[u];
        u32 mask = plan->mask[u];
        float sd = s_dn ? s_dn[e] : 1.0f;
        u32 w0[NPW][NIT], w1[NPW][NIT], sb[NPW][NIT];
        #pragma unroll
        for (int r = 0; r < NPW; r++) {
            const u32* rw = reinterpret_cast<const u32*>(dn + ((size_t)e * D + n0 + r) * RB);
            #pragma unroll
            for (int it = 0; it < NIT; it++) {
                int g = lane + 32 * it;
                if (g < G) {
                    int blk = g >> 2, s4 = g & 3;
                    const u32* a = rw + blk * 9;
                    w0[r][it] = a[1 + 2 * s4]; w1[r][it] = a[2 + 2 * s4]; sb[r][it] = (a[0] >> (8 * s4)) & 0xff;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if (!((mask >> m) & 1)) continue;
            for (int g = tid; g < G; g += NW * 32) stage_group(hs + ((size_t)u * T + m) * FF, g, xa[m][g], xb[m][g]);
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if (!((mask >> m) & 1)) continue;
            float cw = plan->w[u][m] * sd;
            #pragma unroll
            for (int r = 0; r < NPW; r++) {
                float a = 0.0f;
                #pragma unroll
                for (int it = 0; it < NIT; it++) {
                    int g = lane + 32 * it;
                    if (g < G) a += dot_group(w0[r][it], w1[r][it], xa[m][g], xb[m][g]) * sc_of(sb[r][it]);
                }
                acc[r][m] += a * cw;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < NPW; r++)
        #pragma unroll
        for (int m = 0; m < T; m++) {
            float v = wave_sum(acc[r][m]) * NV_FIN;
            if (lane == 0) out[(size_t)m * D + n0 + r] = v;
        }
}

__device__ __forceinline__ float dot_dw(u32 wd, u32 xlo, u32 xhi, float p)
{
    u32 u = wd ^ 0x80808080u;
    u32 q0 = __builtin_amdgcn_perm(0x64646464u, u, 0x05010400u);
    u32 q1 = __builtin_amdgcn_perm(0x64646464u, u, 0x05030402u);
    const h2_t k = {(_Float16)1152.0f, (_Float16)1152.0f};
    h2_t v0 = __builtin_bit_cast(h2_t, q0) - k, v1 = __builtin_bit_cast(h2_t, q1) - k;
    p = fd(xlo, __builtin_bit_cast(u32, v0), p);
    return fd(xhi, __builtin_bit_cast(u32, v1), p);
}
__device__ __forceinline__ float dot_blk(const u32* d, uint4 X0, uint4 X1, uint4 X2, uint4 X3)
{
    float p = dot_dw(d[0], X0.x, X0.y, 0.0f);
    p = dot_dw(d[1], X0.z, X0.w, p);
    p = dot_dw(d[2], X1.x, X1.y, p);
    p = dot_dw(d[3], X1.z, X1.w, p);
    p = dot_dw(d[4], X2.x, X2.y, p);
    p = dot_dw(d[5], X2.z, X2.w, p);
    p = dot_dw(d[6], X3.x, X3.y, p);
    return dot_dw(d[7], X3.z, X3.w, p);
}
__device__ __forceinline__ float dot_pair_q8(const u32* a, const uint4* xq)
{
    u32 d0[8], d1[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) { d0[k] = PORT_ALIGNBIT(a[k + 1], a[k], 16); d1[k] = a[9 + k]; }
    float s0 = dot_blk(d0, xq[0], xq[1], xq[2], xq[3]), s1 = dot_blk(d1, xq[4], xq[5], xq[6], xq[7]);
    return s0 * h16f(a[0] & 0xffffu) + s1 * h16f(a[8] >> 16);
}
__device__ __forceinline__ void stage_q8(const float* __restrict__ xr, int q, uint4& A)
{
    const float4* p = reinterpret_cast<const float4*>(xr) + 2 * q;
    float4 a = p[0], b = p[1];
    A = make_uint4(pack_h(a.x, a.y), pack_h(a.z, a.w), pack_h(b.x, b.y), pack_h(b.z, b.w));
}

template <int T, int NW, int UPW>
__global__ void __launch_bounds__(NW * 32) gmoe_gu_q8(const float* __restrict__ x, const Plan* __restrict__ plan, const uint8_t* __restrict__ gu,
                                                       const float* __restrict__ s_gu, float* __restrict__ hs, float beta, float lb)
{
    constexpr int NP = D / 64;
    constexpr int Q4 = D / 8;
    constexpr int RB = D / 32 * Q8_BLK;
    int u = blockIdx.y;
    if (u >= plan->nu) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[0], 1u);
    int e = plan->eid[u];
    u32 mask = plan->mask[u];
    __shared__ uint4 xs[T][Q4];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int m = 0; m < T; m++) {
        if (!((mask >> m) & 1)) continue;
        for (int q = tid; q < Q4; q += NW * 32) stage_q8(x + (size_t)m * D, q, xs[m][q]);
    }
    __syncthreads();
    float scale = s_gu ? s_gu[e] : 1.0f;
    const uint8_t* eb = gu + (size_t)e * (2 * FF) * RB;
    #pragma unroll
    for (int ui = 0; ui < UPW; ui++) {
        int j = (blockIdx.x * NW + wave) * UPW + ui;
        const u32* rg = reinterpret_cast<const u32*>(eb + (size_t)j * RB);
        const u32* ru = reinterpret_cast<const u32*>(eb + (size_t)(j + FF) * RB);
        constexpr int NIT = (NP + 31) / 32;
        u32 wg[NIT][17], wu[NIT][17];
        #pragma unroll
        for (int it = 0; it < NIT; it++) {
            int p = lane + 32 * it;
            if (p < NP) {
                #pragma unroll
                for (int k = 0; k < 17; k++) { wg[it][k] = rg[p * 17 + k]; wu[it][k] = ru[p * 17 + k]; }
            }
        }
        float ag[T], au[T];
        #pragma unroll
        for (int m = 0; m < T; m++) { ag[m] = 0.0f; au[m] = 0.0f; }
        #pragma unroll
        for (int it = 0; it < NIT; it++) {
            int p = lane + 32 * it;
            if (p < NP) {
                #pragma unroll
                for (int m = 0; m < T; m++) {
                    if ((mask >> m) & 1) {
                        ag[m] += dot_pair_q8(wg[it], &xs[m][8 * p]);
                        au[m] += dot_pair_q8(wu[it], &xs[m][8 * p]);
                    }
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if ((mask >> m) & 1) {
                float gg = wave_sum(ag[m]) * scale, uu = wave_sum(au[m]) * scale;
                if (lane == 0) hs[((size_t)u * T + m) * FF + j] = softcap_swiglu(gg, uu, beta, lb);
            }
        }
    }
}

template <int T, int NW, int NPW>
__global__ void __launch_bounds__(NW * 32) gmoe_dn_q8(const Plan* __restrict__ plan, const float* __restrict__ hs, const uint8_t* __restrict__ dn,
                                                       const float* __restrict__ s_dn, float* __restrict__ out)
{
    constexpr int NP = FF / 64, NIT = (NP + 31) / 32;      // block pairs per row, per lane
    constexpr int Q4 = FF / 8;
    constexpr int RB = FF / 32 * Q8_BLK;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[1], 1u);
    __shared__ uint4 xs[T][Q4];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int n0 = (blockIdx.x * NW + wave) * NPW;
    float acc[NPW][T];
    #pragma unroll
    for (int r = 0; r < NPW; r++)
        #pragma unroll
        for (int m = 0; m < T; m++) acc[r][m] = 0.0f;
    int nu = plan->nu;
    for (int u = 0; u < nu; u++) {
        int e = plan->eid[u];
        u32 mask = plan->mask[u];
        float sd = s_dn ? s_dn[e] : 1.0f;
        u32 w[NPW][NIT][17];
        #pragma unroll
        for (int r = 0; r < NPW; r++) {
            const u32* rw = reinterpret_cast<const u32*>(dn + ((size_t)e * D + n0 + r) * RB);
            #pragma unroll
            for (int it = 0; it < NIT; it++) {
                if (lane + 32 * it < NP) {
                    #pragma unroll
                    for (int k = 0; k < 17; k++) w[r][it][k] = rw[(lane + 32 * it) * 17 + k];
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if (!((mask >> m) & 1)) continue;
            for (int q = tid; q < Q4; q += NW * 32) stage_q8(hs + ((size_t)u * T + m) * FF, q, xs[m][q]);
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < T; m++) {
            if (!((mask >> m) & 1)) continue;
            float cw = plan->w[u][m] * sd;
            #pragma unroll
            for (int r = 0; r < NPW; r++)
                #pragma unroll
                for (int it = 0; it < NIT; it++)
                    if (lane + 32 * it < NP) acc[r][m] += dot_pair_q8(w[r][it], &xs[m][8 * (lane + 32 * it)]) * cw;
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < NPW; r++)
        #pragma unroll
        for (int m = 0; m < T; m++) {
            float v = wave_sum(acc[r][m]);
            if (lane == 0) out[(size_t)m * D + n0 + r] = v;
        }
}

// the fp16 rows of the launch sit in the 64 KB of LDS of a block (the small per-block scalars beside them): 2 bytes per activation
template <int T, int N> static constexpr bool lds_ok() { return T * N * 2 <= 63 * 1024; }
static constexpr bool Q8_OK = NV_OK;                    // whole pairs of Q8_0 blocks per row
static int max_rows() { const int w = D > FF ? D : FF, r = 63 * 1024 / (2 * w); return r < MAXT ? r : MAXT; }

template <int T> static int run_gu(bool q8, const float* x, const Plan* plan, const uint8_t* gu, const float* sg, float* hs, float beta, float lb, PORT_STREAM_T st)
{
    if constexpr (NV_OK && lds_ok<T, D>()) {
        const dim3 g(FF / 8, K * T);
        if (q8) gmoe_gu_q8<T, 8, 1><<<g, 256, 0, st>>>(x, plan, gu, sg, hs, beta, lb);
        else gmoe_gu_nvfp4<T, 8, 1><<<g, 256, 0, st>>>(x, plan, gu, sg, hs, beta, lb);
        return lerr();
    }
    return 4;
}
template <int T> static int run_dn(bool q8, const Plan* plan, const float* hs, const uint8_t* dn, const float* sd, float* out, PORT_STREAM_T st)
{
    if constexpr (NV_OK && lds_ok<T, FF>()) {
        if (q8) gmoe_dn_q8<T, 8, 1><<<D / 8, 256, 0, st>>>(plan, hs, dn, sd, out);
        else gmoe_dn_nvfp4<T, 8, 1><<<D / 8, 256, 0, st>>>(plan, hs, dn, sd, out);
        return lerr();
    }
    return 4;
}

#define DISPATCH_T(FN, ...) switch (T) { case 1: return FN<1>(__VA_ARGS__); case 2: return FN<2>(__VA_ARGS__); case 3: return FN<3>(__VA_ARGS__); case 4: return FN<4>(__VA_ARGS__); \
    case 5: return FN<5>(__VA_ARGS__); case 6: return FN<6>(__VA_ARGS__); case 7: return FN<7>(__VA_ARGS__); case 8: return FN<8>(__VA_ARGS__); default: return 2; }

static int dispatch_gu(bool q8, int T, const float* x, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, void* stream)
{
    DISPATCH_T(run_gu, q8, x, (const Plan*)plan, gu, s_gu, hs, beta, lb, (PORT_STREAM_T)stream)
}
static int dispatch_dn(bool q8, int T, const void* plan, const float* hs, const uint8_t* dn, const float* s_dn, float* out, void* stream)
{
    DISPATCH_T(run_dn, q8, (const Plan*)plan, hs, dn, s_dn, out, (PORT_STREAM_T)stream)
}
static int dispatch_plan_x(const int* sel, const float* wt, int T, void* plan, const float* x, int fmt, void* stream)
{
    (void)x; (void)fmt;
    gmoe_plan<<<1, MAXU, 0, (PORT_STREAM_T)stream>>>(sel, wt, T, (Plan*)plan);
    return lerr();
}

// ================================================================================================================== CUDA (sm_80+ mma.sync + cp.async)
#else

static constexpr float NV_FIN = 128.0f;                 // 2^7

__device__ __forceinline__ u32 hmul2(u32 a, u32 b) { u32 r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 hsub2(u32 a, u32 b) { u32 r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
__device__ __forceinline__ u32 scale2(u32 sb)
{
    u32 s = (sb & 0x7fu) << 7;
    return hmul2(s | (s << 16), 0x78007800u);           // x 2^15
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void load_b(const float* __restrict__ xt, int b, int t, u32 xb[8])
{
    if (xt == nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; i++) xb[i] = 0u;
        return;
    }
    const float4* p = reinterpret_cast<const float4*>(xt + 64 * b + 16 * t);
    float4 a = p[0], bq = p[1], c = p[2], d = p[3];
    xb[0] = pack_h(a.x, a.z);   xb[1] = pack_h(a.y, a.w);
    xb[2] = pack_h(c.x, c.z);   xb[3] = pack_h(c.y, c.w);
    xb[4] = pack_h(bq.x, bq.z); xb[5] = pack_h(bq.y, bq.w);
    xb[6] = pack_h(d.x, d.z);   xb[7] = pack_h(d.y, d.w);
}
__device__ __forceinline__ void dec_q8(u32 w, u32& P, u32& Q)
{
    u32 u = w ^ 0x80808080u;
    P = hsub2(__byte_perm(u, 0x64646464u, 0x5140), 0x64806480u);
    Q = hsub2(__byte_perm(u, 0x64646464u, 0x5342), 0x64806480u);
}
__device__ __forceinline__ void cp_async16(void* sm, const void* gl)
{
    unsigned s = (unsigned)__cvta_generic_to_shared(sm);
    asm volatile("cp.async.cg.shared.global" INK_PF " [%0], [%1], 16;\n" :: "r"(s), "l"(gl));
}
__device__ __forceinline__ void cp_async8(void* sm, const void* gl)
{
    unsigned s = (unsigned)__cvta_generic_to_shared(sm);
    asm volatile("cp.async.ca.shared.global" INK_PF " [%0], [%1], 8;\n" :: "r"(s), "l"(gl));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

static constexpr bool Q8_OK = D % 256 == 0 && FF % 128 == 0;      // whole slices of 4 (gate_up) / 2 (down) block pairs
static int max_rows() { return MAXT; }
// waves of a block that split n 64-value columns evenly: the largest divisor of n up to m
static constexpr int waves(int n, int m) { while (m > 1 && n % m) m--; return m; }
static constexpr int SMEM_MAX = 99 * 1024;              // shared memory a block may ask for on sm_80+

// activations as fp16, one [rows, width] plane each: the token rows, the hidden rows of every union entry
__device__ __align__(16) u32 g_xh[MAXT * D / 2];
__device__ __align__(16) u32 g_hh[MAXU * MAXT * FF / 2];

__device__ __forceinline__ void xprep_nv(int T, const float* __restrict__ x, int i)
{
    int m = i / (D / 16), r = i - m * (D / 16), b = r >> 2, t = r & 3;
    u32 xb[8];
    load_b(m < T ? x + (size_t)m * D : nullptr, b, t, xb);
    uint4* o = reinterpret_cast<uint4*>(g_xh + (size_t)i * 8);
    o[0] = make_uint4(xb[0], xb[1], xb[2], xb[3]);
    o[1] = make_uint4(xb[4], xb[5], xb[6], xb[7]);
}
__device__ __forceinline__ void xprep_q8(int T, const float* __restrict__ x, int i)
{
    int m = i / (D / 8), r = i - m * (D / 8), b = r >> 2, t = r & 3;
    u32 xb[4] = {0u, 0u, 0u, 0u};
    if (m < T) {
        const float4* xp = reinterpret_cast<const float4*>(x + (size_t)m * D + 32 * b + 8 * t);
        float4 a = xp[0], c = xp[1];
        xb[0] = pack_h(a.x, a.y); xb[1] = pack_h(a.z, a.w); xb[2] = pack_h(c.x, c.y); xb[3] = pack_h(c.z, c.w);
    }
    reinterpret_cast<uint4*>(g_xh)[i] = make_uint4(xb[0], xb[1], xb[2], xb[3]);
}
static constexpr int PLAN_T = MAXU > 128 ? MAXU : 128;
__global__ void __launch_bounds__(PLAN_T) gmoe_plan_x(const int* __restrict__ sel, const float* __restrict__ wt, int T, Plan* __restrict__ p, const float* __restrict__ x, int fmt)
{
    if (blockIdx.x == 0) { plan_body(sel, wt, T, p); return; }
    int i = (blockIdx.x - 1) * PLAN_T + threadIdx.x;
    if (fmt == 1 && i < MAXT * D / 16) xprep_nv(T, x, i);
    else if (fmt == 2 && i < MAXT * D / 8) xprep_q8(T, x, i);
}
__device__ __forceinline__ void blk_mma(u32 sA, u32 wa0, u32 wa1, u32 sB, u32 wb0, u32 wb1, const u32 xb[8], int t, float* ca, float* cb)
{
    u32 pa[8], pb[8];
    u32 sa = scale2(sA >> (8 * t)), sb = scale2(sB >> (8 * t));
    pa[0] = hmul2(dec_pair(wa0), sa);       pb[0] = hmul2(dec_pair(wb0), sb);
    pa[1] = hmul2(dec_pair(wa0 >> 8), sa);  pb[1] = hmul2(dec_pair(wb0 >> 8), sb);
    pa[2] = hmul2(dec_pair(wa0 >> 4), sa);  pb[2] = hmul2(dec_pair(wb0 >> 4), sb);
    pa[3] = hmul2(dec_pair(wa0 >> 12), sa); pb[3] = hmul2(dec_pair(wb0 >> 12), sb);
    pa[4] = hmul2(dec_pair(wa1), sa);       pb[4] = hmul2(dec_pair(wb1), sb);
    pa[5] = hmul2(dec_pair(wa1 >> 8), sa);  pb[5] = hmul2(dec_pair(wb1 >> 8), sb);
    pa[6] = hmul2(dec_pair(wa1 >> 4), sa);  pb[6] = hmul2(dec_pair(wb1 >> 4), sb);
    pa[7] = hmul2(dec_pair(wa1 >> 12), sa); pb[7] = hmul2(dec_pair(wb1 >> 12), sb);
    mma16816(ca, pa[0], pb[0], pa[1], pb[1], xb[0], xb[1]);
    mma16816(cb, pa[2], pb[2], pa[3], pb[3], xb[2], xb[3]);
    mma16816(ca, pa[4], pb[4], pa[5], pb[5], xb[4], xb[5]);
    mma16816(cb, pa[6], pb[6], pa[7], pb[7], xb[6], xb[7]);
}

template <typename K> static void set_smem(K k, int bytes)
{
    static std::map<void*, int> done;
    if (bytes > 32 * 1024 && done[(void*)k] < bytes) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes); done[(void*)k] = bytes; }
}

template <int NW, int S>
__global__ void __launch_bounds__(NW * 32) gmoe_dn3(int T, const Plan* __restrict__ plan, const uint8_t* __restrict__ dn, const float* __restrict__ s_dn, float* __restrict__ out)
{
    extern __shared__ __align__(16) u32 smem[];
    constexpr int RB = FF / 64 * NV_BLK, TB = 16 * RB, NCH = TB / 16, BPW = FF / 64 / NW, TD = TB / 4;
    static_assert((FF / 64) % NW == 0, "K split");
    __shared__ float red[NW][4][32];
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[1], 1u);
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n0 = blockIdx.x * 16;
    int nu = plan->nu;
    auto issue = [&](int u, int st) {
        if (u < nu) {
            const uint8_t* src = dn + ((size_t)plan->eid[u] * D + n0) * RB;
            #pragma unroll
            for (int c = tid; c < NCH; c += NW * 32) cp_async16(reinterpret_cast<uint8_t*>(smem + st * TD) + 16 * c, src + 16 * c);
        }
        cp_commit();
    };
    #pragma unroll
    for (int s = 0; s < S - 1; s++) issue(s, s);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int u = 0; u < nu; u++) {
        cp_wait<S - 2>();
        __syncthreads();
        issue(u + S - 1, (u + S - 1) % S);
        const u32* ra = smem + (u % S) * TD + g * (RB / 4); const u32* rb = ra + 8 * (RB / 4);
        const uint4* xp = reinterpret_cast<const uint4*>(g_hh + (size_t)(u * 8 + g) * (FF / 2) + t * 8);
        float ca[4] = {0.f, 0.f, 0.f, 0.f}, cb[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int bb = 0; bb < BPW; bb++) {
            int b = wave * BPW + bb;
            u32 xb[8];
            uint4 x0 = xp[b * 8], x1 = xp[b * 8 + 1];
            xb[0] = x0.x; xb[1] = x0.y; xb[2] = x0.z; xb[3] = x0.w; xb[4] = x1.x; xb[5] = x1.y; xb[6] = x1.z; xb[7] = x1.w;
            blk_mma(ra[9 * b], ra[9 * b + 1 + 2 * t], ra[9 * b + 2 + 2 * t], rb[9 * b], rb[9 * b + 1 + 2 * t], rb[9 * b + 2 + 2 * t], xb, t, ca, cb);
        }
        int e = plan->eid[u];
        float sd = s_dn ? s_dn[e] : 1.0f;
        float cw0 = plan->w[u][2 * t] * sd, cw1 = plan->w[u][2 * t + 1] * sd;
        acc[0] += (ca[0] + cb[0]) * cw0; acc[1] += (ca[1] + cb[1]) * cw1; acc[2] += (ca[2] + cb[2]) * cw0; acc[3] += (ca[3] + cb[3]) * cw1;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) red[wave][i][lane] = acc[i];
    __syncthreads();
    if (wave == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < NW; w++)
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] += red[w][i][lane];
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            int m = 2 * t + q;
            if (m < T) { out[(size_t)m * D + n0 + g] = v[q] * NV_FIN; out[(size_t)m * D + n0 + g + 8] = v[2 + q] * NV_FIN; }
        }
    }
}

template <int NW, int S>
__global__ void __launch_bounds__(NW * 32) gmoe_gu3(int T, const Plan* __restrict__ plan, const uint8_t* __restrict__ gu, const float* __restrict__ s_gu, float* __restrict__ hs, float beta, float lb)
{
    extern __shared__ __align__(16) u32 smem[];
    constexpr int RB = D / 64 * NV_BLK, HB = 8 * RB, BPW = D / 64 / NW, NCH = 2 * HB / 16;
    static_assert((D / 64) % NW == 0, "K split");
    __shared__ float red[NW][4][32];
    int u = blockIdx.y;
    if (u >= plan->nu) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[0], 1u);
    int e = plan->eid[u];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int j0 = blockIdx.x * 8;
    const uint8_t* eb = gu + (size_t)e * (2 * FF) * RB;
    const uint8_t* sg = eb + (size_t)j0 * RB;
    const uint8_t* su = eb + (size_t)(j0 + FF) * RB;
    #pragma unroll
    for (int c = tid; c < NCH; c += NW * 32) cp_async16(reinterpret_cast<uint8_t*>(smem) + 16 * c, (c < NCH / 2 ? sg + 16 * c : su + 16 * (c - NCH / 2)));
    cp_commit();
    const uint4* xp = reinterpret_cast<const uint4*>(g_xh + (size_t)g * (D / 2) + t * 8);
    cp_wait<0>();
    __syncthreads();
    const u32* ra = smem + g * (RB / 4); const u32* rb = ra + 8 * (RB / 4);
    float ca[4] = {0.f, 0.f, 0.f, 0.f}, cb[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int bb = 0; bb < BPW; bb++) {
        int b = wave * BPW + bb;
        u32 xb[8];
        uint4 x0 = xp[b * 8], x1 = xp[b * 8 + 1];
        xb[0] = x0.x; xb[1] = x0.y; xb[2] = x0.z; xb[3] = x0.w; xb[4] = x1.x; xb[5] = x1.y; xb[6] = x1.z; xb[7] = x1.w;
        blk_mma(ra[9 * b], ra[9 * b + 1 + 2 * t], ra[9 * b + 2 + 2 * t], rb[9 * b], rb[9 * b + 1 + 2 * t], rb[9 * b + 2 + 2 * t], xb, t, ca, cb);
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) red[wave][i][lane] = ca[i] + cb[i];
    __syncthreads();
    if (wave == 0) {
        float c[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < NW; w++)
            #pragma unroll
            for (int i = 0; i < 4; i++) c[i] += red[w][i][lane];
        float scale = NV_FIN * (s_gu ? s_gu[e] : 1.0f);
        int j = j0 + g;
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            int m = 2 * t + q;
            if (m < T) {
                float hv = softcap_swiglu(c[q] * scale, c[2 + q] * scale, beta, lb);
                hs[((size_t)u * T + m) * FF + j] = hv;
                int b = j >> 6, tt = (j >> 4) & 3, pp = j & 15;
                int slot = (pp & 1) + 2 * ((pp >> 3) & 1) + 4 * ((pp >> 2) & 1);
                reinterpret_cast<unsigned short*>(g_hh)[((size_t)(u * 8 + m) * (FF / 2) + (b * 4 + tt) * 8 + slot) * 2 + ((pp >> 1) & 1)] = __half_as_ushort(__float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f)));
            }
        }
    }
}

__device__ __forceinline__ void pair_q8(const u32* pa, const u32* pb, uint4 xv0, uint4 xv1, int t, float acc[4])
{
    u32 wa[2][2], wb[2][2];
    wa[0][0] = PORT_ALIGNBIT(pa[2 * t + 1], pa[2 * t], 16); wa[0][1] = PORT_ALIGNBIT(pa[2 * t + 2], pa[2 * t + 1], 16);
    wa[1][0] = pa[9 + 2 * t]; wa[1][1] = pa[10 + 2 * t];
    wb[0][0] = PORT_ALIGNBIT(pb[2 * t + 1], pb[2 * t], 16); wb[0][1] = PORT_ALIGNBIT(pb[2 * t + 2], pb[2 * t + 1], 16);
    wb[1][0] = pb[9 + 2 * t]; wb[1][1] = pb[10 + 2 * t];
    float dA[2] = {h16f(pa[0] & 0xffffu), h16f(pa[8] >> 16)};
    float dB[2] = {h16f(pb[0] & 0xffffu), h16f(pb[8] >> 16)};
    #pragma unroll
    for (int blk = 0; blk < 2; blk++) {
        uint4 xv = blk ? xv1 : xv0;
        u32 xb[4] = {xv.x, xv.y, xv.z, xv.w};
        float cc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s = 0; s < 2; s++) {
            u32 PA, QA, PB, QB;
            dec_q8(wa[blk][s], PA, QA);
            dec_q8(wb[blk][s], PB, QB);
            mma16816(cc, PA, PB, QA, QB, xb[2 * s], xb[2 * s + 1]);
        }
        acc[0] += cc[0] * dA[blk]; acc[1] += cc[1] * dA[blk]; acc[2] += cc[2] * dB[blk]; acc[3] += cc[3] * dB[blk];
    }
}

template <int NW, int S>
__global__ void __launch_bounds__(NW * 32) gmoe_gu2q(int T, const Plan* __restrict__ plan, const uint8_t* __restrict__ gu, const float* __restrict__ s_gu, float* __restrict__ hs, float beta, float lb)
{
    extern __shared__ __align__(16) u32 smem[];
    constexpr int RB = D / 32 * Q8_BLK, NSL = D / 64 / 4;
    int u = blockIdx.y;
    if (u >= plan->nu) return;
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[0], 1u);
    int e = plan->eid[u];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int j0 = (blockIdx.x * NW + wave) * 8;
    const uint8_t* eb = gu + (size_t)e * (2 * FF) * RB;
    u32* ring = smem + wave * S * 1088;
    uint32_t goff[9], soff[9];
    #pragma unroll
    for (int i = 0; i < 9; i++) {
        int q = lane + 32 * i, r = q / 17, cc = q - 17 * r;
        int row = r < 8 ? j0 + r : j0 + (r - 8) + FF;
        goff[i] = (uint32_t)row * RB + 16 * cc;
        soff[i] = r * 272 + 16 * cc;
    }
    auto issue = [&](int sl, int st) {
        if (sl < NSL) {
            #pragma unroll
            for (int i = 0; i < 9; i++)
                if (lane + 32 * i < 272) cp_async16(reinterpret_cast<uint8_t*>(ring + st * 1088) + soff[i], eb + goff[i] + sl * 272);
        }
        cp_commit();
    };
    #pragma unroll
    for (int s = 0; s < S - 1; s++) issue(s, s);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const uint4* xq = reinterpret_cast<const uint4*>(g_xh) + g * (D / 8) + t;
    #pragma unroll 1
    for (int sl = 0; sl < NSL; sl++) {
        cp_wait<S - 2>();
        __syncwarp();
        issue(sl + S - 1, (sl + S - 1) % S);
        const u32* st = ring + (sl % S) * 1088;
        const u32* ra = st + g * 68; const u32* rb = ra + 544;
        #pragma unroll
        for (int pr = 0; pr < 4; pr++) {
            int bb = (sl * 4 + pr) * 2;
            pair_q8(ra + 17 * pr, rb + 17 * pr, xq[4 * bb], xq[4 * (bb + 1)], t, acc);
        }
    }
    float scale = (s_gu ? s_gu[e] : 1.0f);
    int j = j0 + g;
    #pragma unroll
    for (int q = 0; q < 2; q++) {
        int m = 2 * t + q;
        if (m < T) {
            float hv = softcap_swiglu(acc[q] * scale, acc[2 + q] * scale, beta, lb);
            hs[((size_t)u * T + m) * FF + j] = hv;
            reinterpret_cast<unsigned short*>(g_hh)[(size_t)(u * 8 + m) * FF + j] = __half_as_ushort(__float2half_rn(fminf(fmaxf(hv, -65504.0f), 65504.0f)));
        }
    }
}

template <int NW, int S>
__global__ void __launch_bounds__(NW * 32) gmoe_dn2q(int T, const Plan* __restrict__ plan, const uint8_t* __restrict__ dn, const float* __restrict__ s_dn, float* __restrict__ out)
{
    extern __shared__ __align__(16) u32 smem[];
    constexpr int RB = FF / 32 * Q8_BLK, NSL = FF / 64 / 2;
    __shared__ float red[NW][4][32];
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(&g_fires[1], 1u);
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n0 = blockIdx.x * 16;
    int nu = plan->nu;
    int nit = nu > wave ? (nu - wave + NW - 1) / NW : 0;
    int total = nit * NSL;
    u32* ring = smem + wave * S * 544;
    uint32_t goff[9], soff[9];
    #pragma unroll
    for (int i = 0; i < 9; i++) {
        int q = lane + 32 * i, r = q / 17, cc = q - 17 * r;
        goff[i] = (uint32_t)r * RB + 8 * cc;
        soff[i] = r * 136 + 8 * cc;
    }
    auto issue = [&](int f, int st) {
        if (f < total) {
            int it = f / NSL, sl = f - it * NSL;
            const uint8_t* eb = dn + ((size_t)plan->eid[wave + it * NW] * D + n0) * RB + sl * 136;
            #pragma unroll
            for (int i = 0; i < 9; i++)
                if (lane + 32 * i < 272) cp_async8(reinterpret_cast<uint8_t*>(ring + st * 544) + soff[i], eb + goff[i]);
        }
        cp_commit();
    };
    #pragma unroll
    for (int s = 0; s < S - 1; s++) issue(s, s);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll 1
    for (int f = 0; f < total; f++) {
        cp_wait<S - 2>();
        __syncwarp();
        issue(f + S - 1, (f + S - 1) % S);
        int it = f / NSL, sl = f - it * NSL, uu = wave + it * NW;
        const u32* st = ring + (f % S) * 544;
        const u32* ra = st + g * 34; const u32* rb = ra + 272;
        const uint4* xq = reinterpret_cast<const uint4*>(g_hh) + (size_t)(uu * 8 + g) * (FF / 8) + t;
        #pragma unroll
        for (int pr = 0; pr < 2; pr++) {
            int bb = (sl * 2 + pr) * 2;
            pair_q8(ra + 17 * pr, rb + 17 * pr, xq[4 * bb], xq[4 * (bb + 1)], t, c);
        }
        if (sl == NSL - 1) {
            int e = plan->eid[uu];
            float sd = s_dn ? s_dn[e] : 1.0f;
            float cw0 = plan->w[uu][2 * t] * sd, cw1 = plan->w[uu][2 * t + 1] * sd;
            acc[0] += c[0] * cw0; acc[1] += c[1] * cw1; acc[2] += c[2] * cw0; acc[3] += c[3] * cw1;
            #pragma unroll
            for (int i = 0; i < 4; i++) c[i] = 0.f;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) red[wave][i][lane] = acc[i];
    __syncthreads();
    if (wave == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < NW; w++)
            #pragma unroll
            for (int i = 0; i < 4; i++) v[i] += red[w][i][lane];
        #pragma unroll
        for (int q = 0; q < 2; q++) {
            int m = 2 * t + q;
            if (m < T) { out[(size_t)m * D + n0 + g] = v[q]; out[(size_t)m * D + n0 + g + 8] = v[2 + q]; }
        }
    }
}

// gate_up / down of the union: NW waves per block, S stages in flight
template <int NW, int S> static int launch_gu3(int T, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, PORT_STREAM_T st)
{
    constexpr int bytes = 2 * 8 * (D / 64 * NV_BLK);
    if (bytes + NW * 512 > SMEM_MAX) return 4;
    set_smem(gmoe_gu3<NW, S>, bytes);
    gmoe_gu3<NW, S><<<dim3(FF / 8, K * T), NW * 32, bytes, st>>>(T, (const Plan*)plan, gu, s_gu, hs, beta, lb);
    return lerr();
}
template <int NW, int S> static int launch_dn3(int T, const void* plan, const uint8_t* dn, const float* s_dn, float* out, PORT_STREAM_T st)
{
    constexpr int bytes = S * 16 * (FF / 64 * NV_BLK);
    if (bytes + NW * 512 > SMEM_MAX) return 4;
    set_smem(gmoe_dn3<NW, S>, bytes);
    gmoe_dn3<NW, S><<<D / 16, NW * 32, bytes, st>>>(T, (const Plan*)plan, dn, s_dn, out);
    return lerr();
}
template <int NW, int S> static int launch_gu2q(int T, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, PORT_STREAM_T st)
{
    constexpr int bytes = NW * S * 4352;
    set_smem(gmoe_gu2q<NW, S>, bytes);
    gmoe_gu2q<NW, S><<<dim3(FF / 8 / NW, K * T), NW * 32, bytes, st>>>(T, (const Plan*)plan, gu, s_gu, hs, beta, lb);
    return lerr();
}
template <int NW, int S> static int launch_dn2q(int T, const void* plan, const uint8_t* dn, const float* s_dn, float* out, PORT_STREAM_T st)
{
    constexpr int bytes = NW * S * 2176;
    set_smem(gmoe_dn2q<NW, S>, bytes);
    gmoe_dn2q<NW, S><<<D / 16, NW * 32, bytes, st>>>(T, (const Plan*)plan, dn, s_dn, out);
    return lerr();
}

static int dispatch_gu(bool q8, int T, const float* x, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, void* stream)
{
    (void)x;                                            // read from g_xh (the plan launch)
    if (T < 1 || T > MAXT) return 2;
    PORT_STREAM_T st = (PORT_STREAM_T)stream;
    if constexpr (Q8_OK) if (q8) return launch_gu2q<1, 2>(T, plan, gu, s_gu, hs, beta, lb, st);
    if constexpr (NV_OK) if (!q8) return launch_gu3<waves(D / 64, 18), 1>(T, plan, gu, s_gu, hs, beta, lb, st);
    return 4;
}
static int dispatch_dn(bool q8, int T, const void* plan, const float* hs, const uint8_t* dn, const float* s_dn, float* out, void* stream)
{
    (void)hs;                                           // read from g_hh (the gate_up launch)
    if (T < 1 || T > MAXT) return 2;
    PORT_STREAM_T st = (PORT_STREAM_T)stream;
    if constexpr (Q8_OK) if (q8) return launch_dn2q<4, 4>(T, plan, dn, s_dn, out, st);
    if constexpr (NV_OK) if (!q8) return launch_dn3<waves(FF / 64, 9), 2>(T, plan, dn, s_dn, out, st);
    return 4;
}
static int dispatch_plan_x(const int* sel, const float* wt, int T, void* plan, const float* x, int fmt, void* stream)
{
    gmoe_plan_x<<<1 + (MAXT * D / (fmt == 2 ? 8 : 16) + PLAN_T - 1) / PLAN_T, PLAN_T, 0, (PORT_STREAM_T)stream>>>(sel, wt, T, (Plan*)plan, x, fmt);
    return lerr();
}
#endif

// ------------------------------------------------------------------------------------------------------------------ shared counters, readbw & C ABI
__global__ void gmoe_fires_copy(unsigned int* dst) { if (threadIdx.x < 4) dst[threadIdx.x] = g_fires[threadIdx.x]; }

__global__ void __launch_bounds__(256) gmoe_readbw_exp(const uint4* __restrict__ gu, const uint4* __restrict__ dn, size_t gu_q, size_t dn_q, const int* __restrict__ ids, float* __restrict__ sink)
{
    size_t e = (size_t)ids[blockIdx.y];
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    const uint4* a = gu + e * gu_q;
    const uint4* b = dn + e * dn_q;
    uint4 acc = make_uint4(0, 0, 0, 0);
    #pragma unroll 4
    for (size_t i = tid; i < gu_q; i += stride) { uint4 v = PORT_LD_RO(a + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; }
    #pragma unroll 4
    for (size_t i = tid; i < dn_q; i += stride) { uint4 v = PORT_LD_RO(b + i); acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w; }
    if ((acc.x | acc.y | acc.z | acc.w) == 0x12345678u) sink[0] = 1.0f;
}

extern "C" {
int gmoe_plan_launch(const int* sel, const float* wt, int T, void* plan, void* stream)
{
    gmoe_plan<<<1, MAXU, 0, (PORT_STREAM_T)stream>>>(sel, wt, T, (Plan*)plan);
    return lerr();
}
int gmoe_plan_x_launch(const int* sel, const float* wt, int T, void* plan, const float* x, int fmt, void* stream)
{
    return dispatch_plan_x(sel, wt, T, plan, x, fmt, stream);
}
int gmoe_gu_launch(int T, const float* x, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, void* stream)
{
    return dispatch_gu(false, T, x, plan, gu, s_gu, hs, beta, lb, stream);
}
int gmoe_dn_launch(int T, const void* plan, const float* hs, const uint8_t* dn, const float* s_dn, float* out, void* stream)
{
    return dispatch_dn(false, T, plan, hs, dn, s_dn, out, stream);
}
int gmoe_gu_q8_launch(int T, const float* x, const void* plan, const uint8_t* gu, const float* s_gu, float* hs, float beta, float lb, void* stream)
{
    return dispatch_gu(true, T, x, plan, gu, s_gu, hs, beta, lb, stream);
}
int gmoe_dn_q8_launch(int T, const void* plan, const float* hs, const uint8_t* dn, const float* s_dn, float* out, void* stream)
{
    return dispatch_dn(true, T, plan, hs, dn, s_dn, out, stream);
}
int gmoe_plan_bytes() { return (int)sizeof(Plan); }
int gmoe_size(int i) { return i == 0 ? D : i == 1 ? FF : K; }
int gmoe_max_rows(int q8) { return (q8 ? Q8_OK : NV_OK) ? max_rows() : 0; }      // rows per launch, 0 = this geometry has no kernel (block windows)
int gmoe_fires_launch(unsigned int* dst, void* stream)
{
    gmoe_fires_copy<<<1, 32, 0, (PORT_STREAM_T)stream>>>(dst);
    return lerr();
}
int gmoe_readbw_launch(const void* gu, const void* dn, long gu_bytes, long dn_bytes, const int* ids, int n, float* sink, void* stream)
{
    gmoe_readbw_exp<<<dim3(256, n), 256, 0, (PORT_STREAM_T)stream>>>((const uint4*)gu, (const uint4*)dn, gu_bytes / 16, dn_bytes / 16, ids, sink);
    return lerr();
}
}
