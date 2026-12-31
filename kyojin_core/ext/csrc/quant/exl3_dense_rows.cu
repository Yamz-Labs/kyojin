// SPDX-License-Identifier: MIT
// Up to 16 rows on EXL3 trellis weights that read the same rows (one product, or siblings of one bitrate and codebook), rotations inside:
// 1. the rows times each weight's input signs, rotated; 2. blocks of 256 columns x a part of k (exl3_sweep.cuh), their fp32 sums stored; 3. the parts summed in
// their order, rotated, times the output signs. The parts depend on the weights and the card, never on the row count: a row has the same bits in any company.
#include "exl3_sweep.cuh"

namespace {

constexpr int SEG = 8;
struct Seg {
    const uint32_t* w; const half *suh, *svh; void* y;
    int N, first, f32, w_n;                               // columns; first 256-column block of the launch; y in fp32; trellis column stride (0 -> N)
};
struct Params {
    const half* x; half* had; float* part;                // had [nseg, T, K]; part [S, blocks, T, 256]
    int K, T, nseg, S, blocks, pad;
    Seg s[SEG];
};

__device__ __forceinline__ const Seg& of_block(const Params& P, int b)
{
    int i = 0;
    while (i + 1 < P.nseg && b >= P.s[i + 1].first) i++;
    return P.s[i];
}

__global__ __launch_bounds__(GT) void dense_in(const Params P)
{
    const int at = blockIdx.x * GW + threadIdx.x / 32, lane = threadIdx.x % 32, C = P.K / 128;
    if (at >= P.nseg * P.T * C) return;
    const int c = at % C, row = at / C, col = c * 128 + lane * 4;
    float v[4];
    load4(P.x + static_cast<size_t>(row % P.T) * P.K + col, v);
    scale4(P.s[row / P.T].suh + col, v);
    had128(v, lane);
    store4(P.had + static_cast<size_t>(row) * P.K + col, v);
}

template <int B, int CB, int M>
__global__ __launch_bounds__(GT) void dense_mid(const Params P)
{
    extern __shared__ __align__(16) uint8_t sm[];
    const int b = blockIdx.x % P.blocks, s = blockIdx.x / P.blocks, T = P.T;
    const Seg& g = of_block(P, b);
    const int wn = g.w_n ? g.w_n : g.N;
    const int steps = P.K / (KS * 16), k0 = steps * s / P.S * KS * 16, k1 = steps * (s + 1) / P.S * KS * 16, n0 = (b - g.first) * 256;
    const half* x = P.had + (static_cast<size_t>(&g - P.s) * T) * P.K + k0;
    const size_t K = P.K;
    sweep<B, CB, 1, M>([=](int, int r) { return x + r * K; }, T, g.w + static_cast<size_t>(k0 / 16) * (wn / 16) * 8 * B, nullptr, k1 - k0, g.N, n0, sm, wn);
    float* out = P.part + static_cast<size_t>(blockIdx.x) * T * 256;
    for (int i = threadIdx.x; i < T * 64; i += GT) reinterpret_cast<float4*>(out)[i] = reinterpret_cast<const float4*>(sm)[i];
}

__global__ __launch_bounds__(GT) void dense_out(const Params P)
{
    const int at = blockIdx.x * GW + threadIdx.x / 32, lane = threadIdx.x % 32, half_ = at % (P.blocks * 2), b = half_ / 2, row = at / (P.blocks * 2);
    if (row >= P.T) return;
    const Seg& g = of_block(P, b);
    const int c = half_ % 2 * 128 + lane * 4, col = (b - g.first) * 256 + c;
    if (col >= g.N) return;
    float v[4] = {};
    for (int s = 0; s < P.S; s++) {
        const float4 p = *reinterpret_cast<const float4*>(P.part + ((static_cast<size_t>(s) * P.blocks + b) * P.T + row) * 256 + c);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    had128(v, lane);
    scale4(g.svh + col, v);
    const size_t o = static_cast<size_t>(row) * g.N + col;
    if (g.f32) *reinterpret_cast<float4*>(static_cast<float*>(g.y) + o) = make_float4(v[0], v[1], v[2], v[3]);
    else store4(static_cast<half*>(g.y) + o, v);
}

template <int B, int CB> void launch(const Params& P, cudaStream_t st)
{
    if (P.T <= 8) dense_mid<B, CB, 8><<<P.blocks * P.S, GT, block_bytes<B, 8>(1), st>>>(P);
    else          dense_mid<B, CB, 16><<<P.blocks * P.S, GT, block_bytes<B, 16>(1), st>>>(P);
}
typedef void (*Launch)(const Params&, cudaStream_t);
#define BOOKS(b) {launch<b, 0>, launch<b, 1>, launch<b, 2>}
const Launch L[9][3] = {{}, {}, BOOKS(2), BOOKS(3), BOOKS(4), BOOKS(5), BOOKS(6), {}, BOOKS(8)};

}  // namespace

extern "C" int exl3_dense_rows_sizeof() { return static_cast<int>(sizeof(Params)); }

extern "C" int exl3_dense_rows_launch(const void* params, int bits, int cb, void* stream)
{
    const Params P = *static_cast<const Params*>(params);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (bits < 2 || bits > 8 || !L[bits][cb] || P.K % 128 || P.T < 1 || P.T > MR || P.nseg < 1 || P.nseg > SEG) return -1;
    for (int i = 0; i < P.nseg; i++) {
        const int wn = P.s[i].w_n ? P.s[i].w_n : P.s[i].N;
        if (P.s[i].N <= 0 || P.s[i].N % 128 || wn < P.s[i].N || wn % 16) return -1;
    }
    dense_in<<<(P.nseg * P.T * (P.K / 128) + GW - 1) / GW, GT, 0, st>>>(P);
    L[bits][cb](P, st);
    dense_out<<<(P.T * P.blocks * 2 + GW - 1) / GW, GT, 0, st>>>(P);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
