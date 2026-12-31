// SPDX-License-Identifier: MIT
// Routed experts of a few rows on EXL3 trellis weights, the rows that chose an expert together: out [R, H] fp32 = sum_k w_k * down_k(silu(gate_k x) * up_k x).
//
// Four launches, no host sync: 1. the plan (groups of up to MR pairs (row, rank) of one expert) beside the input rotations of gate and up; 2. gate and up of a
// 128-column chunk in one block, half of its warps each, then their output rotations, the activation and the input rotation of down; 3. two chunks of down and
// their output rotations; 4. the weighted sum of a row's experts, in the order of its ranks. A block runs through all of k (exl3_sweep.cuh). A pair of weight 0 joins no group and no sum.
#include "exl3_sweep.cuh"

namespace {

constexpr int HEAD = 4, PW = MR + 2;         // plan: group count at 0, group g at HEAD + g * PW = expert, pairs, pair ids
constexpr int MAX_PAIRS = 512;

struct Params {
    const half* x; const int64_t* sel; const half* rw;
    const int64_t *gw, *gs, *gv, *uw, *us, *uv, *dw, *ds, *dv;                 // per expert: trellis, input signs, output signs of gate, up, down
    half* had; half* act; float* down; int* plan; float* out;                  // had [2][pairs, H], act [pairs, I], down [pairs, H]
    int R, topk, H, I;
    float limit;
};

__device__ __forceinline__ const half* table(const int64_t* t, int64_t e) { return reinterpret_cast<const half*>(t[e]); }

// block 0: the groups, in the order of their first pairs; the others: a warp per (pair, projection, 128 inputs)
__global__ __launch_bounds__(GT) void groups_plan(const Params P)
{
    const int S = P.R * P.topk, tid = threadIdx.x, lane = tid & 31;
    if (blockIdx.x) {
        const int CH = P.H / 128, at = (blockIdx.x - 1) * GW + tid / 32;
        if (at >= S * 2 * CH) return;
        const int c = at % CH, up = at / CH % 2, pair = at / CH / 2, col = c * 128 + lane * 4;
        if (__half2float(P.rw[pair]) == 0.0f) return;
        float v[4];
        load4(P.x + static_cast<size_t>(pair / P.topk) * P.H + col, v);
        scale4(table(up ? P.us : P.gs, P.sel[pair]) + col, v);
        had128(v, lane);
        store4(P.had + (static_cast<size_t>(up) * S + pair) * P.H + col, v);
        return;
    }
    __shared__ int id[MAX_PAIRS + 8], rank[MAX_PAIRS], first[MAX_PAIRS], firsts[MAX_PAIRS / 32], count[MAX_PAIRS];
    for (int i = tid; i < S; i += GT) { id[i] = __half2float(P.rw[i]) == 0.0f ? -1 : static_cast<int>(P.sel[i]); count[i] = 0; }
    __syncthreads();
    for (int i = tid; i < S; i += GT) {
        const int mine = id[i];
        int r = 0, l = i;
        for (int j = 0; j < i; j += 8) {
            int v[8];
            #pragma unroll
            for (int u = 0; u < 8; u++) v[u] = id[j + u];
            #pragma unroll
            for (int u = 0; u < 8; u++)
                if (v[u] == mine && j + u < i) {
                    if (r % MR == 0) l = j + u;
                    r++;
                }
        }
        rank[i] = mine < 0 ? -1 : r % MR;
        first[i] = r % MR ? l : i;
    }
    __syncthreads();
    for (int base = tid - lane; base < S; base += GT) {
        const uint32_t open = __ballot_sync(0xffffffffu, base + lane < S && rank[base + lane] == 0);
        if (lane == 0) firsts[base / 32] = open;
    }
    __syncthreads();
    auto group = [&](int l) {
        int g = __popc(firsts[l / 32] & ((1u << (l & 31)) - 1u));
        for (int w = 0; w < l / 32; w++) g += __popc(firsts[w]);
        return g;
    };
    for (int i = tid; i < S; i += GT) {
        if (rank[i] < 0) continue;
        P.plan[HEAD + group(first[i]) * PW + 2 + rank[i]] = i;
        atomicAdd(&count[first[i]], 1);
    }
    __syncthreads();
    for (int i = tid; i < S; i += GT)
        if (rank[i] == 0) {
            int* p = P.plan + HEAD + group(i) * PW;
            p[0] = id[i];
            p[1] = count[i];
        }
    if (tid == 0) {
        int g = 0;
        for (int w = 0; w < (S + 31) / 32; w++) g += __popc(firsts[w]);
        P.plan[0] = g;
    }
}

template <int B, int CB>
__global__ __launch_bounds__(GT) void groups_a(const Params P)
{
    extern __shared__ __align__(16) uint8_t sm[];
    const int CI = P.I / 128, g = blockIdx.x / CI, chunk = blockIdx.x % CI;
    if (g >= P.plan[0]) return;
    const int* plan = P.plan + HEAD + g * PW;
    const int e = plan[0], rows = plan[1], S = P.R * P.topk;
    const half* had = P.had;
    const size_t up = static_cast<size_t>(S) * P.H;
    sweep<B, CB, 2>([=](int side, int r) { return had + side * up + static_cast<size_t>(plan[2 + r]) * P.H; }, rows, reinterpret_cast<const uint32_t*>(P.gw[e]), reinterpret_cast<const uint32_t*>(P.uw[e]),
                    P.H, P.I, chunk * 128, sm);
    const int lane = threadIdx.x % 32, col = chunk * 128 + lane * 4;
    for (int r = threadIdx.x / 32; r < rows; r += GW) {
        float a[4], v[4];
        red4(reinterpret_cast<float*>(sm), r, lane * 4, a);
        red4(reinterpret_cast<float*>(sm), r, 128 + lane * 4, v);
        had128(a, lane);
        had128(v, lane);
        scale4(table(P.gv, e) + col, a);
        scale4(table(P.uv, e) + col, v);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float s = a[i] / (1.0f + expf(-a[i]));
            if (P.limit != 0.0f) { s = fminf(s, P.limit); v[i] = fminf(fmaxf(v[i], -P.limit), P.limit); }
            v[i] *= s;
        }
        scale4(table(P.ds, e) + col, v);
        had128(v, lane);
        store4(P.act + static_cast<size_t>(plan[2 + r]) * P.I + col, v);
    }
}

template <int B, int CB>
__global__ __launch_bounds__(GT) void groups_b(const Params P)
{
    extern __shared__ __align__(16) uint8_t sm[];
    const int two = (P.H + 255) / 256, g = blockIdx.x / two, n0 = blockIdx.x % two * 256;
    if (g >= P.plan[0]) return;
    const int* plan = P.plan + HEAD + g * PW;
    const int e = plan[0], rows = plan[1], lane = threadIdx.x % 32;
    const half* act = P.act;
    sweep<B, CB, 1>([=](int, int r) { return act + static_cast<size_t>(plan[2 + r]) * P.I; }, rows, reinterpret_cast<const uint32_t*>(P.dw[e]), nullptr, P.I, P.H, n0, sm);
    for (int i = threadIdx.x / 32; i < rows * 2; i += GW) {
        const int r = i / 2, at = i % 2 * 128 + lane * 4;
        if (n0 + at >= P.H) continue;
        float v[4];
        red4(reinterpret_cast<float*>(sm), r, at, v);
        had128(v, lane);
        scale4(table(P.dv, e) + n0 + at, v);
        *reinterpret_cast<float4*>(P.down + static_cast<size_t>(plan[2 + r]) * P.H + n0 + at) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

__global__ __launch_bounds__(GT) void groups_sum(const Params P)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * GT + threadIdx.x, H4 = P.H / 4;
    if (i >= P.R * H4) return;
    const int row = i / H4, col = i % H4 * 4;
    float s[4] = {};
    for (int k = 0; k < P.topk; k++) {
        const int pair = row * P.topk + k;
        const float w = __half2float(P.rw[pair]);
        if (w == 0.0f) continue;
        const float4 v = *reinterpret_cast<const float4*>(P.down + static_cast<size_t>(pair) * P.H + col);
        s[0] += w * v.x; s[1] += w * v.y; s[2] += w * v.z; s[3] += w * v.w;
    }
    *reinterpret_cast<float4*>(P.out + static_cast<size_t>(row) * P.H + col) = make_float4(s[0], s[1], s[2], s[3]);
}

template <int B, int CB> void launch_a(const Params& P, cudaStream_t st) { groups_a<B, CB><<<P.R * P.topk * (P.I / 128), GT, block_bytes<B>(2), st>>>(P); }
template <int B, int CB> void launch_b(const Params& P, cudaStream_t st) { groups_b<B, CB><<<P.R * P.topk * ((P.H + 255) / 256), GT, block_bytes<B>(1), st>>>(P); }
typedef void (*Launch)(const Params&, cudaStream_t);
#define BOOKS(f, b) {f<b, 0>, f<b, 1>, f<b, 2>}
const Launch A[9][3] = {{}, {}, BOOKS(launch_a, 2), BOOKS(launch_a, 3), BOOKS(launch_a, 4), BOOKS(launch_a, 5), BOOKS(launch_a, 6), {}, BOOKS(launch_a, 8)};
const Launch D[9][3] = {{}, {}, BOOKS(launch_b, 2), BOOKS(launch_b, 3), BOOKS(launch_b, 4), BOOKS(launch_b, 5), BOOKS(launch_b, 6), {}, BOOKS(launch_b, 8)};

}  // namespace

extern "C" int exl3_expert_groups_sizeof() { return static_cast<int>(sizeof(Params)); }

// bits of gate and up, bits of down; cb: the numbers of codebook.cuh
extern "C" int exl3_expert_groups_launch(const void* params, int bits, int bits_down, int cb, void* stream)
{
    Params P = *static_cast<const Params*>(params);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int S = P.R * P.topk;
    if (bits < 2 || bits > 8 || bits_down < 2 || bits_down > 8 || !A[bits][cb] || !D[bits_down][cb] || P.H % 128 || P.I % 128 || S < 1 || S > MAX_PAIRS) return -1;
    groups_plan<<<1 + (S * 2 * (P.H / 128) + GW - 1) / GW, GT, 0, st>>>(P);
    A[bits][cb](P, st);
    D[bits_down][cb](P, st);
    groups_sum<<<(P.R * (P.H / 4) + GT - 1) / GT, GT, 0, st>>>(P);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
