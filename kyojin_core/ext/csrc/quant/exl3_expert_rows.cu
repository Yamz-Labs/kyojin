// SPDX-License-Identifier: MIT
// Routed experts of 1..8 decode rows on EXL3 trellis weights, two launches: A = gate and up of every (row, expert) pair, their activation and the input
// rotation of down; B = down, the output rotations and the weighted sum of a row's experts. out [R, H] fp32 = sum_k w_k * down_k(silu(gate_k x) * up_k x).
//
// A unit is a 128-column chunk of one matrix x one of S parts of k (exl3_rows_core.cuh); two rows that share an expert share its decode.
// The last block of a chunk runs what follows it; the sums have a fixed order. A pair of weight 0 is skipped.
#include "exl3_rows_core.cuh"

namespace {

struct Params {
    const half* x; const int64_t* sel; const half* rw;
    const int64_t *gw, *gs, *gv, *uw, *us, *uv, *dw, *ds, *dv;                 // per expert: trellis, input signs, output signs of gate, up, down
    half* act; float* part; int* ctr; float* out;                              // act [pairs, I]
    int R, topk, H, I, Sa, Sb;
    float limit; int pad;
    uint32_t up2[16];
};

__device__ __forceinline__ const half* table(const int64_t* t, int64_t e) { return reinterpret_cast<const half*>(t[e]); }

__device__ __forceinline__ void scale4(const half* p, float (&v)[4])
{
    float u[4];
    load4(p, u);
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= u[j];
}

__device__ __forceinline__ void put_part(float* part, const float* sm)
{
    if (threadIdx.x < 32) {
        const int i = threadIdx.x * 4;
        *reinterpret_cast<float4*>(part + i) = make_float4(sm[i], sm[i + 1], sm[i + 2], sm[i + 3]);
    }
}

// The (row, expert) pairs one block computes: its own and, with ROWS 2, the next pair of the same expert: the trellis is decoded once for both. The pairs of an
// expert go by twos in pair order; n = 0: the block of the pair before computes this one
struct Pairs { int n, at[2]; };

template <int ROWS>
__device__ __forceinline__ Pairs pairs_of(const Params& P, int pair, int lane)
{
    Pairs s = {1, {pair, pair}};
    if (ROWS == 1) return s;
    const int64_t e = P.sel[pair];
    int before = 0, next = -1;
    for (int p0 = 0; p0 < P.R * P.topk; p0 += 32) {
        const int p = p0 + lane;
        const uint32_t same = __ballot_sync(0xffffffffu, p < P.R * P.topk && P.sel[p] == e && __half2float(P.rw[p]) != 0.0f);
        const uint32_t under = pair >= p0 + 32 ? 0xffffffffu : pair <= p0 ? 0u : (1u << (pair - p0)) - 1u;
        const uint32_t over = pair >= p0 + 31 ? 0u : pair < p0 ? 0xffffffffu : 0xffffffffu << (pair - p0 + 1);
        before += __popc(same & under);
        if (next < 0 && (same & over)) next = p0 + __ffs(same & over) - 1;
    }
    if (before & 1) s.n = 0;
    else if (next >= 0) { s.n = 2; s.at[1] = next; }
    return s;
}

template <int B, int CB, int ROWS, class Fill>
__device__ __forceinline__ void pair_tiles(const uint32_t* w, int chunks, int chunk, int k0, int k1, int n, const uint32_t (&up2)[16], float* sm, Fill fill)
{
    if (ROWS == 2 && n == 2) tiles<B, CB, 2>(w, chunks, chunk, k0, k1, 2, up2, sm, fill);
    else tiles<B, CB, 1>(w, chunks, chunk, k0, k1, 1, up2, sm, fill);
}

// two blocks resident on a compute unit (64 registers a thread): one is a quarter slower
template <int B, int CB, int ROWS>
__global__ __launch_bounds__(THREADS, 2) void exl3_experts_a(const Params P)
{
    extern __shared__ float sm[];
    const int lane = threadIdx.x % 32, CI = P.I / 128, KS = P.H / 16;
    const int q = blockIdx.x % P.Sa, u = blockIdx.x / P.Sa, chunk = u % CI, up = u / CI % 2, pair = u / CI / 2;
    if (__half2float(P.rw[pair]) == 0.0f) return;
    const Pairs s = pairs_of<ROWS>(P, pair, lane);
    if (!s.n) return;
    const int64_t e = P.sel[pair];
    const half* suh = table(up ? P.us : P.gs, e);
    pair_tiles<B, CB, ROWS>(reinterpret_cast<const uint32_t*>((up ? P.uw : P.gw)[e]), CI, chunk, KS * q / P.Sa, KS * (q + 1) / P.Sa, s.n, P.up2, sm,
                            [&](int c, int r, float (&v)[4]) {
                                load4(P.x + static_cast<size_t>(s.at[r] / P.topk) * P.H + c * 128 + lane * 4, v);
                                scale4(suh + c * 128 + lane * 4, v);
                                had128(v, lane);
                            });
    __syncthreads();
    const size_t step = static_cast<size_t>(2) * P.Sa * 128;                   // a chunk of a pair: [gate, up][Sa][128]
    for (int j = 0; j < s.n; j++) put_part(P.part + (s.at[j] * CI + chunk) * step + (up * P.Sa + q) * 128, sm + j * 128);
    if (!arrives_last(P.ctr + pair * CI + chunk, 2 * P.Sa, reinterpret_cast<int*>(sm)) || threadIdx.x >= 32) return;
    const int col = chunk * 128 + lane * 4;
    for (int j = 0; j < s.n; j++) {
        const float* part = P.part + (s.at[j] * CI + chunk) * step;
        float g[4], v[4];
        sum_parts(part, P.Sa, 128, lane, g);
        sum_parts(part + P.Sa * 128, P.Sa, 128, lane, v);
        had128(g, lane);
        had128(v, lane);
        scale4(table(P.gv, e) + col, g);
        scale4(table(P.uv, e) + col, v);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float a = g[i] / (1.0f + expf(-g[i]));
            if (P.limit != 0.0f) { a = fminf(a, P.limit); v[i] = fminf(fmaxf(v[i], -P.limit), P.limit); }
            v[i] *= a;
        }
        scale4(table(P.ds, e) + col, v);
        had128(v, lane);
        half2* o = reinterpret_cast<half2*>(P.act + static_cast<size_t>(s.at[j]) * P.I + col);
        o[0] = __floats2half2_rn(sat16(v[0]), sat16(v[1]));
        o[1] = __floats2half2_rn(sat16(v[2]), sat16(v[3]));
    }
}

// the weighted sum of a row's experts on one chunk, part [topk][Sb][128]; every thread of the block calls it
__device__ __forceinline__ void sum_experts(const Params& P, const float* part, int row, int col, float4* y)
{
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;                // y [16 warps][32]: the experts warp, warp + 16, .. of the row
    float s[4] = {};
    for (int k = warp; k < P.topk; k += WN * WK) {
        const float w = __half2float(P.rw[row * P.topk + k]);
        if (w == 0.0f) continue;
        float v[4];
        sum_parts(part + static_cast<size_t>(k) * P.Sb * 128, P.Sb, 128, lane, v);
        had128(v, lane);
        scale4(table(P.dv, P.sel[row * P.topk + k]) + col, v);
        #pragma unroll
        for (int j = 0; j < 4; j++) s[j] += w * v[j];
    }
    y[threadIdx.x] = make_float4(s[0], s[1], s[2], s[3]);
    __syncthreads();
    if (warp == 0) {
        float4 t = y[lane];
        for (int k = 1; k < min(P.topk, WN * WK); k++) {
            const float4 a = y[k * 32 + lane];
            t.x += a.x; t.y += a.y; t.z += a.z; t.w += a.w;
        }
        *reinterpret_cast<float4*>(P.out + static_cast<size_t>(row) * P.H + col) = t;
    }
}

template <int B, int CB, int ROWS>
__global__ __launch_bounds__(THREADS, 2) void exl3_experts_b(const Params P)
{
    extern __shared__ float sm[];
    const int lane = threadIdx.x % 32, CH = P.H / 128, KS = P.I / 16;
    const int q = blockIdx.x % P.Sb, u = blockIdx.x / P.Sb, chunk = u % CH, pair = u / CH;
    const size_t step = static_cast<size_t>(P.topk) * P.Sb * 128;              // a chunk of a row: [topk][Sb][128]
    Pairs s = {1, {pair, pair}};
    if (__half2float(P.rw[pair]) != 0.0f) {
        s = pairs_of<ROWS>(P, pair, lane);
        if (!s.n) return;
        pair_tiles<B, CB, ROWS>(reinterpret_cast<const uint32_t*>(P.dw[P.sel[pair]]), CH, chunk, KS * q / P.Sb, KS * (q + 1) / P.Sb, s.n, P.up2, sm,
                                [&](int c, int r, float (&v)[4]) { load4(P.act + static_cast<size_t>(s.at[r]) * P.I + c * 128 + lane * 4, v); });
        __syncthreads();
        for (int j = 0; j < s.n; j++) put_part(P.part + (s.at[j] / P.topk * CH + chunk) * step + (s.at[j] % P.topk * P.Sb + q) * 128, sm + j * 128);
    }
    for (int j = 0; j < s.n; j++) {
        const int at = s.at[j] / P.topk * CH + chunk;
        if (arrives_last(P.ctr + at, P.topk * P.Sb, reinterpret_cast<int*>(sm)))
            sum_experts(P, P.part + at * step, s.at[j] / P.topk, chunk * 128 + lane * 4, reinterpret_cast<float4*>(sm));
    }
}

template <int B, int CB>
void launch_a(const Params& P, cudaStream_t st)
{
    const int blocks = P.R * P.topk * 2 * (P.I / 128) * P.Sa, span = (P.H / 16 + P.Sa - 1) / P.Sa;
    if (P.R == 1) exl3_experts_a<B, CB, 1><<<blocks, THREADS, shared_bytes(1, span), st>>>(P);
    else exl3_experts_a<B, CB, 2><<<blocks, THREADS, shared_bytes(2, span), st>>>(P);
}
template <int B, int CB>
void launch_b(const Params& P, cudaStream_t st)
{
    const int blocks = P.R * P.topk * (P.H / 128) * P.Sb, span = (P.I / 16 + P.Sb - 1) / P.Sb;
    const size_t rows = shared_bytes(P.R == 1 ? 1 : 2, span), sums = THREADS * sizeof(float4);
    if (P.R == 1) exl3_experts_b<B, CB, 1><<<blocks, THREADS, rows > sums ? rows : sums, st>>>(P);
    else exl3_experts_b<B, CB, 2><<<blocks, THREADS, rows > sums ? rows : sums, st>>>(P);
}
typedef void (*Launch)(const Params&, cudaStream_t);
#define BOOKS(f, b) {f<b, 0>, f<b, 1>, f<b, 2>}
const Launch A[9][3] = {{}, {}, BOOKS(launch_a, 2), BOOKS(launch_a, 3), BOOKS(launch_a, 4), BOOKS(launch_a, 5), BOOKS(launch_a, 6), {}, BOOKS(launch_a, 8)};
const Launch D[9][3] = {{}, {}, BOOKS(launch_b, 2), BOOKS(launch_b, 3), BOOKS(launch_b, 4), BOOKS(launch_b, 5), BOOKS(launch_b, 6), {}, BOOKS(launch_b, 8)};

}  // namespace

extern "C" int exl3_expert_rows_sizeof() { return static_cast<int>(sizeof(Params)); }

// bits of gate and up, bits of down; cb: the numbers of codebook.cuh
extern "C" int exl3_expert_rows_launch(const void* params, int bits, int bits_down, int cb, void* stream)
{
    Params P = *static_cast<const Params*>(params);
    for (int i = 0; i < 16; i++) P.up2[i] = 1u << (16 - i);
    if (bits < 2 || bits > 8 || bits_down < 2 || bits_down > 8 || !A[bits][cb] || !D[bits_down][cb] || P.H % 128 || P.I % 128) return -1;
    A[bits][cb](P, static_cast<cudaStream_t>(stream));
    D[bits_down][cb](P, static_cast<cudaStream_t>(stream));
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
