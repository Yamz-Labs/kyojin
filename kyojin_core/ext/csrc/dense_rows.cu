// SPDX-License-Identifier: MIT
// Decode rows on dense 16-bit weights, one launch for all the products that read the same rows: y_s [T, N_s] = x [T, K] @ W_s [N_s, K]^T, T = 1..8, s < 12.
// One source for nvcc and hipcc. What stood around each product as launches of their own is done where the value is read or written:
//   x      any float type, rounded to the type of the weights on load (the cast in front of the product)
//   y      the fp32 sum rounded to the type of the weights, then to the type of y (the product's own rounding, then the cast behind it)
//   gated  two weights per segment: y = silu(x W^T) * (x U^T), the products rounded as above first (gate and up of a gated MLP)
//   add    y = add + x W^T (the residual add behind the last product of a block)
// A warp owns one or two weight rows and reads them once for the T rows. The sum order depends on K alone: a row has the same bits at every T.
#include "gpu_port.h"
#include "port.cuh"
#include <stdint.h>
#include <string.h>

#if defined(USE_ROCM)
typedef hipStream_t gpu_stream_t;
#define GPU_LAUNCH_OK() (hipGetLastError() == hipSuccess ? 0 : -1)
#else
typedef cudaStream_t gpu_stream_t;
#define GPU_LAUNCH_OK() (cudaGetLastError() == cudaSuccess ? 0 : -1)
#endif

namespace {

constexpr int MAX_SEG = 12;
enum { F16 = 0, BF16 = 1, F32 = 2 };

struct Seg {
    const void* w; const void* u; const void* add; void* y;
    int rows, first, ydt, adt;                    // first: first block of the segment
};
struct Params {
    const void* x;
    int K, T, nseg, blocks, xdt, warps, slice, pad;
    Seg s[MAX_SEG];
};

GPU_INLINE float load(const void* p, size_t i, int dt)
{
    if (dt == F16) return gpu_to_f32(static_cast<const gpu_f16*>(p)[i]);
    if (dt == BF16) return gpu_to_f32(static_cast<const gpu_bf16*>(p)[i]);
    return static_cast<const float*>(p)[i];
}
GPU_INLINE float round_to(float v, int dt)
{
    if (dt == F16) return gpu_to_f32(gpu_from_f32<gpu_f16>(v));
    if (dt == BF16) return gpu_to_f32(gpu_from_f32<gpu_bf16>(v));
    return v;
}
GPU_INLINE void store(void* p, size_t i, int dt, float v)
{
    if (dt == F16) static_cast<gpu_f16*>(p)[i] = gpu_from_f32<gpu_f16>(v);
    else if (dt == BF16) static_cast<gpu_bf16*>(p)[i] = gpu_from_f32<gpu_bf16>(v);
    else static_cast<float*>(p)[i] = v;
}

template <int WT> struct Half;
template <> struct Half<BF16> {
    typedef gpu_bf16 T;
    GPU_INLINE static float lo(uint32_t v) { return __uint_as_float(v << 16); }
    GPU_INLINE static float hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
};
template <> struct Half<F16> {
    typedef gpu_f16 T;
    GPU_INLINE static float lo(uint32_t v) { return PORT_F16_BITS_TO_F32(v & 0xffffu); }
    GPU_INLINE static float hi(uint32_t v) { return PORT_F16_BITS_TO_F32(v >> 16); }
};

// two fp32 values -> two halves of the type of the weights in a word
template <int WT>
GPU_INLINE uint32_t pack2(float a, float b)
{
    const typename Half<WT>::T h[2] = {gpu_from_f32<typename Half<WT>::T>(a), gpu_from_f32<typename Half<WT>::T>(b)};
    uint32_t v;
    memcpy(&v, h, 4);
    return v;
}

// 8 values of x in the type of the weights, read as whole vectors
template <int WT>
GPU_INLINE uint4 x_unit(const void* x, size_t at, int xdt)
{
#if defined(USE_ROCM)
    // gfx1151, fp32 x under fp16 weights, 8192 + 4096 x 2048, us at 1 | 2 rows: whole vectors 345 | 346, one value at a time 309 | 308; no other pair of types moves
    if (WT == F16 && xdt == F32) {
        const auto e = [&](int i) { return load(x, at + i, xdt); };
        return make_uint4(pack2<WT>(e(0), e(1)), pack2<WT>(e(2), e(3)), pack2<WT>(e(4), e(5)), pack2<WT>(e(6), e(7)));
    }
#endif
    if (xdt == F32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
        const float4 a = p[0], b = p[1];
        return make_uint4(pack2<WT>(a.x, a.y), pack2<WT>(a.z, a.w), pack2<WT>(b.x, b.y), pack2<WT>(b.z, b.w));
    }
    const uint4 q = *reinterpret_cast<const uint4*>(static_cast<const char*>(x) + 2 * at);
    if (xdt == WT) return q;
    typedef Half<WT == F16 ? BF16 : F16> O;                          // the other 16-bit type
    return make_uint4(pack2<WT>(O::lo(q.x), O::hi(q.x)), pack2<WT>(O::lo(q.y), O::hi(q.y)), pack2<WT>(O::lo(q.z), O::hi(q.z)), pack2<WT>(O::lo(q.w), O::hi(q.w)));
}

template <int WT>
GPU_INLINE float dot8(uint4 w, uint4 x, float a)
{
    typedef Half<WT> H;
    a = fmaf(H::lo(w.x), H::lo(x.x), a); a = fmaf(H::hi(w.x), H::hi(x.x), a);
    a = fmaf(H::lo(w.y), H::lo(x.y), a); a = fmaf(H::hi(w.y), H::hi(x.y), a);
    a = fmaf(H::lo(w.z), H::lo(x.z), a); a = fmaf(H::hi(w.z), H::hi(x.z), a);
    a = fmaf(H::lo(w.w), H::lo(x.w), a); a = fmaf(H::hi(w.w), H::hi(x.w), a);
    return a;
}

extern __shared__ __attribute__((aligned(16))) unsigned char shm[];

constexpr int PASSES = 4;                         // weight words of a lane in flight together: 4 x 256 columns
enum { ONE = 0, PAIR = 1, GATED = 2 };            // weight rows of a warp: one, two of the same weight (x read once for both), the same row of gate and up

template <int WT, int MODE>
struct Words {
    uint4 w[PASSES], u[MODE == ONE ? 1 : PASSES];
    GPU_INLINE void load(const char* wr, const char* ur, int v, int units)
    {
        #pragma unroll
        for (int j = 0; j < PASSES; ++j) {
            const int c = v + 32 * j;
            if (c < units) {
                w[j] = *reinterpret_cast<const uint4*>(wr + 16 * c);
                if (MODE != ONE) u[j] = *reinterpret_cast<const uint4*>(ur + 16 * c);
            }
        }
    }
};

template <int WT, int T, int MODE>
__global__ void dense_rows_k(Params P)
{
    constexpr int R = MODE == PAIR ? 2 : 1;
    int s = 0;
    while (s + 1 < P.nseg && static_cast<int>(blockIdx.x) >= P.s[s + 1].first) ++s;
    const Seg S = P.s[s];
    const int lane = threadIdx.x & 31, n = R * ((blockIdx.x - S.first) * P.warps + (threadIdx.x >> 5)), K = P.K;
    const bool live = n < S.rows, both = MODE == PAIR && n + 1 < S.rows;
    const char* wr = static_cast<const char*>(S.w) + static_cast<size_t>(n) * K * 2;
    const char* ur = MODE == PAIR ? (both ? wr + static_cast<size_t>(K) * 2 : wr) : static_cast<const char*>(S.u) + static_cast<size_t>(n) * K * 2;
    uint4* st = reinterpret_cast<uint4*>(shm);
    float a[T], b[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) a[t] = b[t] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += P.slice, wr += 2 * P.slice, ur += 2 * P.slice) {
        const int units = (K - k0 < P.slice ? K - k0 : P.slice) / 8;
        Words<WT, MODE> W;
        if (T <= 2 && live) W.load(wr, ur, lane, units);             // in flight while x is staged; at more rows the registers they hold cost more
        if (k0) __syncthreads();
        for (int i = threadIdx.x; i < T * units; i += blockDim.x) st[i] = x_unit<WT>(P.x, static_cast<size_t>(i / units) * K + k0 + 8 * (i % units), P.xdt);
        __syncthreads();
        if (!live) continue;
        for (int v = lane; v < units; v += 32 * PASSES) {
            if (T > 2 || v != lane) W.load(wr, ur, v, units);
            #pragma unroll
            for (int j = 0; j < PASSES; ++j) {
                const int c = v + 32 * j;
                if (c >= units) break;
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint4 x = st[t * units + c];
                    a[t] = dot8<WT>(W.w[j], x, a[t]);
                    if (MODE != ONE) b[t] = dot8<WT>(W.u[j], x, b[t]);
                }
            }
        }
    }
    if (!live) return;
    float va = 0.0f, vb = 0.0f;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int m = 16; m; m >>= 1) {
            a[t] += PORT_SHFL_XOR(a[t], m);
            if (MODE != ONE) b[t] += PORT_SHFL_XOR(b[t], m);
        }
        if (lane == t) { va = a[t]; vb = b[t]; }
    }
    if (lane >= T) return;
    const size_t at = static_cast<size_t>(lane) * S.rows + n;
    const auto put = [&](size_t i, float y) { store(S.y, i, S.ydt, S.add ? y + load(S.add, i, S.adt) : y); };
    const float y = round_to(round_to(va, WT), S.ydt);
    put(at, MODE == GATED ? gpu_silu(y) * round_to(round_to(vb, WT), S.ydt) : y);
    if (both) put(at + 1, round_to(round_to(vb, WT), S.ydt));
}

template <int WT, int T>
void launch_t(const Params& P, int mode, gpu_stream_t stream)
{
    const int threads = 32 * P.warps;
    const size_t bytes = static_cast<size_t>(T) * P.slice * 2;
    if (mode == GATED) dense_rows_k<WT, T, GATED><<<P.blocks, threads, bytes, stream>>>(P);
    else if (mode == PAIR) dense_rows_k<WT, T, PAIR><<<P.blocks, threads, bytes, stream>>>(P);
    else dense_rows_k<WT, T, ONE><<<P.blocks, threads, bytes, stream>>>(P);
}
template <int WT>
int launch_w(const Params& P, int mode, gpu_stream_t stream)
{
    switch (P.T) {
        case 1: launch_t<WT, 1>(P, mode, stream); break;
        case 2: launch_t<WT, 2>(P, mode, stream); break;
        case 3: launch_t<WT, 3>(P, mode, stream); break;
        case 4: launch_t<WT, 4>(P, mode, stream); break;
        case 5: launch_t<WT, 5>(P, mode, stream); break;
        case 6: launch_t<WT, 6>(P, mode, stream); break;
        case 7: launch_t<WT, 7>(P, mode, stream); break;
        case 8: launch_t<WT, 8>(P, mode, stream); break;
        default: return -1;
    }
    return GPU_LAUNCH_OK();
}

}  // namespace

extern "C" int dense_rows_sizeof() { return static_cast<int>(sizeof(Params)); }

// wt: type of the weights (F16 | BF16); x goes through shared memory in slices of P.slice columns
extern "C" int dense_rows_launch(const void* params, int wt, int mode, void* stream)      // void: a type of this file would make the entry local
{
    const Params* P = static_cast<const Params*>(params);
    const gpu_stream_t s = static_cast<gpu_stream_t>(stream);
    if (P->T < 1 || P->nseg < 1 || P->nseg > MAX_SEG || P->K % 8) return -1;
    return wt == BF16 ? launch_w<BF16>(*P, mode, s) : wt == F16 ? launch_w<F16>(*P, mode, s) : -1;
}
