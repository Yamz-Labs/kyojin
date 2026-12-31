// SPDX-License-Identifier: MIT
// LM head on stored bytes, T = 1..8 rows (gfx11 wave32, v_dot2_f32_f16): Q8_0 (GGUF bytes as they are) or BF16 rows x fp16 activations staged in LDS, fp32
// accumulation, optional softcap, argmax epilogue. Compiled for the row width of the weight (ext/build.SIZED_LIBS).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <math.h>
#include <stdint.h>
#include "port.cuh"

#ifndef SZ_D
#define SZ_D 1024             // only serves a build nobody gave sizes to
#endif

typedef unsigned int u32;
typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

static constexpr int D = SZ_D, Q8_BLK = 34;
static constexpr int NPAIR = D / 64;                                      // pairs of Q8_0 blocks per row
static constexpr int HMAXG = 1024;
struct HScratch { u32 counter; u32 pad[63]; float pv[8][HMAXG]; int pi[8][HMAXG]; };
static constexpr bool HEAD_Q8 = D % 64 == 0, HEAD_BF = D % 256 == 0;      // whole block pairs / whole 32-lane fragments per row
static constexpr int HEAD_LDS = 63 * 1024;                                // the fp16 rows of the launch sit in the 64 KB of LDS, the argmax exchange beside them

__device__ __forceinline__ float ldv(const float* p) { return *(const volatile float*)p; }
__device__ __forceinline__ int ldvi(const int* p) { return *(const volatile int*)p; }
__device__ __forceinline__ float wave_sum_shfl(float v)
{
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) v += PORT_SHFL_XOR(v, o);
    return v;
}
__device__ __forceinline__ u32 pack_h(float a, float b)
{
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    return (u32)__half_as_ushort(__float2half_rn(a)) | ((u32)__half_as_ushort(__float2half_rn(b)) << 16);
}
__device__ __forceinline__ float fd(u32 a, u32 b, float c)
{
    return PORT_FDOT2_F32(__builtin_bit_cast(h2_t, a), __builtin_bit_cast(h2_t, b), c);
}
__device__ __forceinline__ float h16(u32 bits) { return PORT_F16_BITS_TO_F32(bits); }
__device__ __forceinline__ void dec4(u32 wd, u32& v0, u32& v1)
{
    u32 u = wd ^ 0x80808080u;
    u32 q0 = __builtin_amdgcn_perm(0x64646464u, u, 0x05010400u);
    u32 q1 = __builtin_amdgcn_perm(0x64646464u, u, 0x05030402u);
    const h2_t k = {(_Float16)1152.0f, (_Float16)1152.0f};
    v0 = __builtin_bit_cast(u32, __builtin_bit_cast(h2_t, q0) - k);
    v1 = __builtin_bit_cast(u32, __builtin_bit_cast(h2_t, q1) - k);
}

template <int T>
__device__ __forceinline__ void pair_dot(const u32* a, const uint4* __restrict__ xb, float (&acc)[T])
{
    float sc[2] = {h16(a[0] & 0xffffu), h16(a[8] >> 16)};
    #pragma unroll
    for (int blk = 0; blk < 2; blk++) {
        float s[T];
        #pragma unroll
        for (int m = 0; m < T; m++) s[m] = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            u32 v0, v1, v2, v3;
            if (blk == 0) {
                dec4(PORT_ALIGNBIT(a[2 * q + 1], a[2 * q], 16), v0, v1);
                dec4(PORT_ALIGNBIT(a[2 * q + 2], a[2 * q + 1], 16), v2, v3);
            } else {
                dec4(a[9 + 2 * q], v0, v1);
                dec4(a[10 + 2 * q], v2, v3);
            }
            #pragma unroll
            for (int m = 0; m < T; m++) {
                uint4 X = xb[(m * 8 + blk * 4 + q) * NPAIR];
                s[m] = fd(X.x, v0, s[m]); s[m] = fd(X.y, v1, s[m]); s[m] = fd(X.z, v2, s[m]); s[m] = fd(X.w, v3, s[m]);
            }
            PORT_SCHED_BARRIER();
        }
        #pragma unroll
        for (int m = 0; m < T; m++) acc[m] += s[m] * sc[blk];
    }
}

template <int T>
__device__ __forceinline__ void stage_x_q8(const float* __restrict__ x, uint4* __restrict__ xs, int tid, int nthr)
{
    for (int i = tid; i < T * (D / 8); i += nthr) {
        int m = i / (D / 8), r = i - m * (D / 8);
        const float4* p = reinterpret_cast<const float4*>(x + (size_t)m * D) + 2 * r;
        float4 a = p[0], b = p[1];
        xs[(m * 8 + (r & 7)) * NPAIR + (r >> 3)] = make_uint4(pack_h(a.x, a.y), pack_h(a.z, a.w), pack_h(b.x, b.y), pack_h(b.z, b.w));
    }
}

struct Best { float v; int i; };

// one weight row done: lane m writes the logit of input row m and keeps its best
template <int T>
__device__ __forceinline__ void head_row(const float (&acc)[T], int lane, int n, int N, float softcap, float* __restrict__ logits, Best& best)
{
    float mine = 0.0f;
    #pragma unroll
    for (int m = 0; m < T; m++) { float s = wave_sum_shfl(acc[m]); if (lane == m) mine = s; }
    if (lane < T) {
        float c = softcap > 0.0f ? softcap * tanhf(mine / softcap) : mine;
        if (logits) logits[(size_t)lane * N + n] = c;
        if (c > best.v) { best.v = c; best.i = n; }
    }
}

template <int T, int NW>
__device__ __forceinline__ void head_finish(Best b, HScratch* __restrict__ hs, int* __restrict__ out_idx, float* __restrict__ out_val, const int* __restrict__ cand)
{
    __shared__ float wv[NW][8];
    __shared__ int wi[NW][8];
    __shared__ int amlast;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (lane < T) { wv[wave][lane] = b.v; wi[wave][lane] = b.i; }
    __syncthreads();
    if (tid < T) {
        float v = wv[0][tid]; int i = wi[0][tid];
        #pragma unroll
        for (int w = 1; w < NW; w++) { float ov = wv[w][tid]; int oi = wi[w][tid]; if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; } }
        hs->pv[tid][blockIdx.x] = v; hs->pi[tid][blockIdx.x] = i;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) amlast = (atomicAdd(&hs->counter, 1u) == gridDim.x - 1) ? 1 : 0;
    __syncthreads();
    if (!amlast) return;
    __threadfence();
    float bv[T]; int bi[T];
    #pragma unroll
    for (int m = 0; m < T; m++) { bv[m] = -INFINITY; bi[m] = 0x7fffffff; }
    for (int g = tid; g < (int)gridDim.x; g += NW * 32) {
        #pragma unroll
        for (int m = 0; m < T; m++) {
            float ov = ldv(&hs->pv[m][g]); int oi = ldvi(&hs->pi[m][g]);
            if (ov > bv[m] || (ov == bv[m] && oi < bi[m])) { bv[m] = ov; bi[m] = oi; }
        }
    }
    #pragma unroll
    for (int m = 0; m < T; m++) {
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = PORT_SHFL_XOR(bv[m], o); int oi = PORT_SHFL_XOR(bi[m], o);
            if (ov > bv[m] || (ov == bv[m] && oi < bi[m])) { bv[m] = ov; bi[m] = oi; }
        }
        if (lane == 0) { wv[wave][m] = bv[m]; wi[wave][m] = bi[m]; }
    }
    __syncthreads();
    if (tid < T) {
        float v = wv[0][tid]; int i = wi[0][tid];
        #pragma unroll
        for (int w = 1; w < NW; w++) { float ov = wv[w][tid]; int oi = wi[w][tid]; if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; } }
        out_idx[tid] = cand ? cand[i] : i;
        out_val[tid] = v;
    }
    if (tid == 0) hs->counter = 0;
    __threadfence();
}

template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) rh_head_q8(const float* __restrict__ x, const uint8_t* __restrict__ W, int N, const int* __restrict__ cand, float softcap,
                                                         float* __restrict__ logits, HScratch* __restrict__ hs, int* __restrict__ out_idx, float* __restrict__ out_val)
{
    constexpr int RB = D / 32 * Q8_BLK, NIT = (NPAIR + 31) / 32;           // NIT block pairs per lane
    __shared__ uint4 xs[T * 8 * NPAIR];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    stage_x_q8<T>(x, xs, tid, NW * 32);
    __syncthreads();
    Best best; best.v = -INFINITY; best.i = 0x7fffffff;
    int stride = gridDim.x * NW;
    for (int n = blockIdx.x * NW + wave; n < N; n += stride) {
        u32 w[NIT][17];
        const u32* rw = reinterpret_cast<const u32*>(W + (size_t)(cand ? cand[n] : n) * RB);
        #pragma unroll
        for (int i = 0; i < NIT; i++) {
            if (lane + 32 * i < NPAIR) {
                #pragma unroll
                for (int k = 0; k < 17; k++) w[i][k] = rw[(lane + 32 * i) * 17 + k];
            }
        }
        float acc[T];
        #pragma unroll
        for (int m = 0; m < T; m++) acc[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NIT; i++) if (lane + 32 * i < NPAIR) pair_dot<T>(w[i], xs + lane + 32 * i, acc);
        head_row<T>(acc, lane, n, N, softcap, logits, best);
    }
    head_finish<T, NW>(best, hs, out_idx, out_val, cand);
}

template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) rh_head_bf16(const float* __restrict__ x, const uint16_t* __restrict__ W, int N, const int* __restrict__ cand, float softcap,
                                                           float* __restrict__ logits, HScratch* __restrict__ hs, int* __restrict__ out_idx, float* __restrict__ out_val)
{
    constexpr int NQ = D / 8;
    constexpr int NI = NQ / 32;
    __shared__ uint4 xs[T * NQ];
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    for (int i = tid; i < T * NQ; i += NW * 32) {
        const float4* p = reinterpret_cast<const float4*>(x) + 2 * i;
        float4 a = p[0], b = p[1];
        xs[i] = make_uint4(pack_h(a.x, a.y), pack_h(a.z, a.w), pack_h(b.x, b.y), pack_h(b.z, b.w));
    }
    __syncthreads();
    Best best; best.v = -INFINITY; best.i = 0x7fffffff;
    int stride = gridDim.x * NW;
    for (int n = blockIdx.x * NW + wave; n < N; n += stride) {
        uint4 w[NI];
        const uint4* rw = reinterpret_cast<const uint4*>(W + (size_t)(cand ? cand[n] : n) * D);
        #pragma unroll
        for (int i = 0; i < NI; i++) w[i] = rw[lane + 32 * i];
        float acc[T];
        #pragma unroll
        for (int m = 0; m < T; m++) acc[m] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NI; i++) {
            const u32 d[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
            #pragma unroll
            for (int m = 0; m < T; m++) {
                const uint4 X = xs[m * NQ + lane + 32 * i];
                const u32 xd[4] = {X.x, X.y, X.z, X.w};
                float s = acc[m];
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                    s = fmaf(__builtin_bit_cast(float, d[q] << 16), h16(xd[q] & 0xffffu), s);
                    s = fmaf(__builtin_bit_cast(float, d[q] & 0xffff0000u), h16(xd[q] >> 16), s);
                }
                acc[m] = s;
            }
            PORT_SCHED_BARRIER();
        }
        head_row<T>(acc, lane, n, N, softcap, logits, best);
    }
    head_finish<T, NW>(best, hs, out_idx, out_val, cand);
}

template <int T> static int run_head_q8(const float* x, const uint8_t* W, int N, const int* cand, float sc, float* lg, HScratch* hs, int* oi, float* ov, PORT_STREAM_T st)
{
    if constexpr (HEAD_Q8 && T * D * 2 <= HEAD_LDS) { rh_head_q8<T, 8><<<240, 256, 0, st>>>(x, W, N, cand, sc, lg, hs, oi, ov); return PORT_LAST_ERROR_OK() ? 0 : 3; }
    return 1;
}
template <int T> static int run_head_bf16(const float* x, const uint16_t* W, int N, const int* cand, float sc, float* lg, HScratch* hs, int* oi, float* ov, PORT_STREAM_T st)
{
    if constexpr (HEAD_BF && T * D * 2 <= HEAD_LDS) { rh_head_bf16<T, 8><<<240, 256, 0, st>>>(x, W, N, cand, sc, lg, hs, oi, ov); return PORT_LAST_ERROR_OK() ? 0 : 3; }
    return 1;
}

#define DISPATCH_T(FN, ...) switch (T) { case 1: return FN<1>(__VA_ARGS__); case 2: return FN<2>(__VA_ARGS__); case 3: return FN<3>(__VA_ARGS__); case 4: return FN<4>(__VA_ARGS__); \
    case 5: return FN<5>(__VA_ARGS__); case 6: return FN<6>(__VA_ARGS__); case 7: return FN<7>(__VA_ARGS__); case 8: return FN<8>(__VA_ARGS__); default: return 2; }

extern "C" {
int rh_head_scratch_bytes() { return (int)sizeof(HScratch); }
int rh_head_size(int) { return D; }

// 1 = no kernel for this geometry (block alignment, LDS)
int rh_head_q8_launch(int T, const float* x, const uint8_t* W, int N, const int* cand, float softcap, float* logits, void* scr, int* out_idx, float* out_val, void* stream)
{
    DISPATCH_T(run_head_q8, x, W, N, cand, softcap, logits, (HScratch*)scr, out_idx, out_val, (PORT_STREAM_T)stream)
}
int rh_head_bf16_launch(int T, const float* x, const uint16_t* W, int N, const int* cand, float softcap, float* logits, void* scr, int* out_idx, float* out_val, void* stream)
{
    DISPATCH_T(run_head_bf16, x, W, N, cand, softcap, logits, (HScratch*)scr, out_idx, out_val, (PORT_STREAM_T)stream)
}
}
