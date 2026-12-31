// SPDX-License-Identifier: MIT
// y [M, N] = x [M, K] @ W^T for M = 1..8 rows (ROCm: 24), W stored by input: an input that is zero in every row (many are behind a ReLU-type activation) is never read. W is
//   live_cols_k     the 8.25-bit copy of graph/block_exp: codes int8 [K, N], steps uint8 [K / 32, N], base
//   live_experts_k  the last product of routed experts, one W an expert (MXFP4): e2m1 codes [K, N / 2 bytes], scale exponents uint8 [K / 32, N], 8 outputs in the
//                   order 0 4 1 5 2 6 3 7 (graph/packed_experts.py, by_input). The slots of one expert share its reads (the plan of expert_plan.cuh)
// A block owns 32 * R outputs; its WS warps share the units of 32 inputs in turn. A lane tests one input of the unit, the warp's mask is the list of inputs to read.
// The sums run in the order of the inputs and a skipped product would add 0: a row's bits depend neither on M nor on the other rows.
#if defined(USE_ROCM) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include <stdint.h>
#include <string.h>
#include <type_traits>
#include "expert_plan.cuh"

namespace {
// longer than the longest loop over the rows of a launch (MOST): a row loop left rolled indexes acc[] at run time, in scratch memory
#if defined(USE_ROCM)
#define COLS_ALL PORT_UNROLL(32)
#else
#define COLS_ALL PORT_UNROLL(16)
#endif

enum Kind { F32, BF16, F16 };                                         // dtypes of x and y

__device__ __forceinline__ float bits_f32(uint32_t b)
{
    float f;
    memcpy(&f, &b, 4);
    return f;
}
__device__ __forceinline__ float read(const void* x, size_t i, int kind)
{
    if (kind == F32) return ((const float*)x)[i];
    const uint16_t h = ((const uint16_t*)x)[i];
    return kind == BF16 ? bits_f32((uint32_t)h << 16) : PORT_F16_BITS_TO_F32(h);
}
__device__ __forceinline__ uint16_t round_bf16(float v)               // to nearest, ties to even; a NaN stays one
{
    uint32_t b;
    memcpy(&b, &v, 4);
    return v != v ? 0x7fc0u : (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint16_t round_f16(float v)
{
#if defined(USE_ROCM)
    return __builtin_bit_cast(uint16_t, (_Float16)v);
#else
    return __half_as_ushort(__float2half_rn(v));
#endif
}
__device__ __forceinline__ void write(void* y, size_t i, int kind, int through, float v)      // through: the 16-bit dtype the sum is rounded to first, or F32
{
    if (through == BF16) v = bits_f32((uint32_t)round_bf16(v) << 16);
    if (through == F16) { const uint16_t h = round_f16(v); v = PORT_F16_BITS_TO_F32(h); }
    if (kind == F32) ((float*)y)[i] = v;
    else ((uint16_t*)y)[i] = kind == BF16 ? round_bf16(v) : round_f16(v);
}

// ---- the stored codes of the R outputs of a lane under one input (Codes) and their steps, one for 32 inputs (Steps)
template <int R> struct Int8Codes
{
    typedef typename std::conditional<R == 2, uint16_t, uint8_t>::type Codes;
    typedef Codes Steps;
    static __device__ __forceinline__ size_t bytes(size_t outputs) { return outputs; }
    static __device__ __forceinline__ float step(uint32_t s, int r, int base) { return bits_f32((uint32_t)((int)((s >> (8 * r)) & 255u) + base) << 19); }
    static __device__ __forceinline__ float code(uint32_t c, int r) { return (float)(int8_t)((c >> (8 * r)) & 255u); }
};
template <int R> struct Fp4Codes
{
    typedef typename std::conditional<R == 4, uint16_t, uint8_t>::type Codes;
    typedef typename std::conditional<R == 4, uint32_t, uint16_t>::type Steps;
    static constexpr float UNIT = 0.5f;                               // what a sum is still to be multiplied by
    static __device__ __forceinline__ size_t bytes(size_t outputs) { return outputs / 2; }
    static __device__ __forceinline__ float step(uint32_t s, int r, int base) { return bits_f32((uint32_t)((int)((s >> (8 * r)) & 255u) - base + 127) << 23); }
    static __device__ __forceinline__ float code(uint32_t c, int r)   // twice the e2m1 value
    {
        const uint32_t d = c >> (4 * r);
        const float twice = (float)((0xC8643210u >> (4 * (d & 7u))) & 15u);
        return d & 8u ? -twice : twice;
    }
};

__device__ __forceinline__ int take_first(uint32_t& m) { const int i = __ffs(m) - 1; m &= m - 1; return i; }
__device__ __forceinline__ int take_first(uint64_t& m) { const int i = __ffsll((unsigned long long)m) - 1; m &= m - 1; return i; }

// warp w of WS: its units of 32 inputs times the outputs n0 .. n0 + R - 1 of this lane, for the rows x(0 .. T - 1, input) -> acc
// WIN units (1 or 2) make a window: their live inputs are one list, so the loads in flight do not run short at the end of a sparse unit; the inputs and steps of the
// next window are on their way while this one is summed
template <class W, int T, int R, int WS, int WIN, class X>
__device__ __forceinline__ void live_sums(const X& x, const uint8_t* q, const uint8_t* s, int base, int N, int K, int n0, int w, int lane, float (&acc)[T][R])
{
    static_assert(WIN == 1 || WIN == 2, "one or two units");
    typedef typename std::conditional<WIN == 1, uint32_t, uint64_t>::type Mask;
    constexpr int AHEAD = 8;                                          // weight loads in flight
    const int units = K / 32;
    q += W::bytes(n0);
    s += n0;
    float ahead[WIN][T];
    typename W::Steps ahead_steps[WIN];
    const auto fetch = [&](int u) {
        COLS_ALL
        for (int k = 0; k < WIN; k++) {
            const int v = u + k * WS;
            const bool in = v < units;
            COLS_ALL
            for (int t = 0; t < T; t++) ahead[k][t] = in ? x(t, v * 32 + lane) : 0.f;
            ahead_steps[k] = *reinterpret_cast<const typename W::Steps*>(s + (size_t)(in ? v : u) * N);
        }
    };
    if (w < units) fetch(w);
    for (int u = w; u < units; u += WIN * WS) {
        float xs[WIN][T];
        typename W::Steps steps[WIN];
        Mask live = 0;
        COLS_ALL
        for (int k = 0; k < WIN; k++) {
            bool any = false;
            COLS_ALL
            for (int t = 0; t < T; t++) {
                xs[k][t] = ahead[k][t];
                any |= xs[k][t] != 0.f;
            }
            steps[k] = ahead_steps[k];
            live |= (Mask)PORT_BALLOT(any) << (32 * k);
        }
        if (u + WIN * WS < units) fetch(u + WIN * WS);
        while (live) {
            int at[AHEAD], n = 0;
            uint32_t c[AHEAD];
            COLS_ALL
            for (int i = 0; i < AHEAD; i++) {
                at[i] = 0;
                if (live) {
                    at[i] = take_first(live);
                    c[i] = *reinterpret_cast<const typename W::Codes*>(q + (size_t)((u + (at[i] >> 5) * WS) * 32 + (at[i] & 31)) * W::bytes(N));
                    n++;
                }
            }
            COLS_ALL
            for (int i = 0; i < AHEAD; i++) {
                if (i >= n) continue;
                const bool second = WIN == 2 && at[i] >= 32;
                float v[R];
                COLS_ALL
                for (int r = 0; r < R; r++) v[r] = W::code(c[i], r) * W::step(second ? steps[WIN - 1] : steps[0], r, base);
                COLS_ALL
                for (int t = 0; t < T; t++) {
                    const float xv = PORT_SHFL(second ? xs[WIN - 1][t] : xs[0][t], at[i] & 31);
                    COLS_ALL
                    for (int r = 0; r < R; r++) acc[t][r] = fmaf(xv, v[r], acc[t][r]);
                }
            }
        }
    }
}

template <int T, int R, int WS>
__global__ void __launch_bounds__(WS * 32) live_cols_k(const void* __restrict__ x, int xkind, const uint8_t* __restrict__ q, const uint8_t* __restrict__ s, int base, void* __restrict__ y,
                                                      int ykind, int through, int M, int N, int K)
{
    constexpr int H = T < 8 ? T : T % 8 ? 4 : 8;                      // rows whose sums are in shared memory at once, a divisor of T: <= 32 KB, two blocks a WGP
    __shared__ float part[WS][H * R][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, n0 = blockIdx.x * 32 * R + lane * R;
    float acc[T][R] = {};
    live_sums<Int8Codes<R>, T, R, WS, 1>([&](int t, int k) { return read(x, (size_t)(t < M ? t : M - 1) * K + k, xkind); }, q, s, base, N, K, n0, w, lane, acc);
    COLS_ALL
    for (int t0 = 0; t0 < T; t0 += H) {
        if (t0) __syncthreads();
        COLS_ALL
        for (int t = 0; t < H; t++)
            COLS_ALL
            for (int r = 0; r < R; r++) part[w][t * R + r][lane] = acc[t0 + t][r];
        __syncthreads();
        // the warps share the outputs of the last sum: (t, r) pairs by turns
        for (int j = w; j < H * R; j += WS) {
            const int t = t0 + j / R, r = j % R;
            float v = 0.f;
            COLS_ALL
            for (int i = 0; i < WS; i++) v += part[i][j][lane];
            if (t < M && n0 + r < N) write(y, (size_t)t * N + n0 + r, ykind, through, v);
        }
    }
}

// ---- routed experts: h fp16 [S, K], one row a slot; y fp32 [S, N] = wt[slot] * gs * h[slot] @ W[its expert]^T
struct Routed
{
    const int* plan;                                                  // null: slot i is alone with the expert ids[i]
    const int* ids32;
    const long long* ids64;
    const uint8_t *q, *s;                                             // of expert 0; eq, es: bytes to the next one
    long long eq, es;
    const uint16_t* h;
    const float* wt;
    float* y;
    float gs;
    int base, N, K;
};

template <int T, int R, int WS, int WIN>
__device__ __forceinline__ void slots_out(const Routed& c, int e, const int* slot, int rows, int n0, int w, int lane, float (*mem)[32])
{
    float (*part)[T * R][32] = reinterpret_cast<float (*)[T * R][32]>(mem);
    float acc[T][R] = {};
    live_sums<Fp4Codes<R>, T, R, WS, WIN>([&](int t, int k) { return PORT_F16_BITS_TO_F32(c.h[(size_t)slot[t < rows ? t : rows - 1] * c.K + k]); },
                                     c.q + e * c.eq, c.s + e * c.es, c.base, c.N, c.K, n0, w, lane, acc);
    COLS_ALL
    for (int t = 0; t < T; t++)
        COLS_ALL
        for (int r = 0; r < R; r++) part[w][t * R + r][lane] = acc[t][r];
    __syncthreads();
    for (int j = w; j < rows * R; j += WS) {
        float v = 0.f;
        COLS_ALL
        for (int i = 0; i < WS; i++) v += part[i][j][lane];
        const int sl = slot[j / R];
        const int p = n0 + j % R;                                     // the place of output (p & ~7) + (p & 7) / 2 + 4 (p & 1)
        c.y[(size_t)sl * c.N + (p & ~7 | (p & 7) >> 1 | (p & 1) << 2)] = v * (c.gs * Fp4Codes<R>::UNIT) * c.wt[sl];
    }
    __syncthreads();
}

// ROWS slots of an expert at a time: the block holds their partial sums, and what a block holds decides how many run at once
template <int R, int WS, int ROWS, int WIN>
__global__ void __launch_bounds__(WS * 32) live_experts_k(const Routed c)
{
    __shared__ float part[WS * ROWS * R][32];
    const int strips = c.N / (32 * R), g = blockIdx.x / strips, lane = threadIdx.x & 31, w = threadIdx.x >> 5, n0 = (blockIdx.x % strips) * 32 * R + lane * R;
    if (c.plan && g >= c.plan[0]) return;
    const int one[3] = {c.plan ? 0 : (int)(c.ids64 ? c.ids64[g] : c.ids32[g]), 1, g};
    const int* p = c.plan ? c.plan + PLAN_HEAD + g * PLAN_W : one;
    for (int m = 0; m < p[1]; m += ROWS) {
        const int rows = min(p[1] - m, ROWS);
        const int* slot = p + 2 + m;
        if (rows == 1) slots_out<1, R, WS, WIN>(c, p[0], slot, rows, n0, w, lane, part);
        else if (rows == 2) slots_out<2, R, WS, WIN>(c, p[0], slot, rows, n0, w, lane, part);
        else if (rows <= 4) slots_out<4, R, WS, WIN>(c, p[0], slot, rows, n0, w, lane, part);
        else if constexpr (ROWS > 4) slots_out<8, R, WS, WIN>(c, p[0], slot, rows, n0, w, lane, part);
    }
}

#if defined(USE_ROCM)
// rows of one launch. gfx1151, us, [3072, 16384] all live: 16 rows 290, 20 rows 338, 24 rows 508 (wdtype_mm.b8_rows 580 at each); 32 rows 626 for b8_rows 587
constexpr int MOST = 24;
#else
constexpr int MOST = 8;                                               // more were not measured
#endif

template <int T>
int launch(const void* x, int xkind, const void* q, const void* s, int base, void* y, int ykind, int through, int M, int N, int K, PORT_STREAM_T st)
{
    const dim3 g((N + 63) / 64);          // sm_86, 3072 x 12288, a tenth live, 1 row, us: 128 outputs a block 59, 64 31, 32 38
    live_cols_k<T, 2, 16><<<g, 512, 0, st>>>(x, xkind, (const uint8_t*)q, (const uint8_t*)s, base, y, ykind, through, M, N, K);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
}  // namespace

extern "C" {
int live_cols_rows() { return MOST; }
// x [M, K], q int8 [K, N], s uint8 [K / 32, N], y [M, N]; xkind, ykind, through: Kind. 0 = launched, < 0 = refused
int live_cols_launch(const void* x, int xkind, const void* q, const void* s, int base, void* y, int ykind, int through, int M, int N, int K, void* stream)
{
    if (M < 1 || M > MOST || K % 32 || N % 64) return -1;
    PORT_STREAM_T st = (PORT_STREAM_T)stream;
#if defined(USE_ROCM)
    if (M > 8) {
        const auto g = M <= 16 ? launch<16> : M <= 20 ? launch<20> : launch<24>;
        return g(x, xkind, q, s, base, y, ykind, through, M, N, K, st);
    }
#endif
    const auto f = M == 1 ? launch<1> : M == 2 ? launch<2> : M <= 4 ? launch<4> : launch<8>;
    return f(x, xkind, q, s, base, y, ykind, through, M, N, K, st);
}
// q, s: expert 0 of the stack stored by input, eq, es bytes to the next expert; plan: fp4_plan_launch's (null: one row, its experts are distinct). S slots, N % 128 == 0
int live_experts_launch(const void* plan, const void* ids, int ids64, const void* q, const void* s, long long eq, long long es, const void* h, const void* wt, void* y, float gs, int base, int S,
                        int N, int K, void* stream)
{
    if (S < 1 || S > MAX_SLOTS || N % 128 || K % 32) return -1;
    const Routed c = {(const int*)plan, ids64 ? nullptr : (const int*)ids, ids64 ? (const long long*)ids : nullptr, (const uint8_t*)q, (const uint8_t*)s, eq, es, (const uint16_t*)h,
                      (const float*)wt, (float*)y, gs, base, N, K};
    // gfx1151, 40 slots of 28 experts, 0.085 of the inputs live, us: ROWS 8 WIN 1 74, ROWS 4 WIN 1 61, ROWS 4 WIN 2 57
    live_experts_k<4, 8, 4, 2><<<S * (N / 128), 256, 0, (PORT_STREAM_T)stream>>>(c);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
}
