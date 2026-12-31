// SPDX-License-Identifier: MIT
// Decode rows on EXL3 trellis weights, one launch for all the products that read the same rows: y_s [T, N_s] = x [T, K] @ W_s [N_s, K]^T, T = 1..8, s < 8,
// with the input rotation (suh, Hadamard) and the output rotation (Hadamard, svh) inside.
//
// One row reads a few MB: too few 128-column units for the SMs of a large card, and each unit too long a chain of trellis tiles. So a unit is a
// 128-column chunk x one of S equal parts of k, S from the launcher so that the units fill the card. A block rotates its own part of x in shared memory
// while its first tiles are on their way, decodes the tiles straight from the L1 (each lane loads the words of its own 16-bit windows: no staging, no
// shuffle), and leaves an fp32 partial row; the last block of a chunk adds the S partials in order and rotates the sum. The sum order depends on K and S.
#include "exl3_rows_core.cuh"

namespace {

constexpr int MAX_SEG = 8, MAX_T = 8;

struct Seg {
    const uint32_t* w; const half* suh; const half* svh; void* y;
    int chunks, first, chunk0, f32;                        // 128-column chunks, first block, first chunk of the partial rows, type of y
};
struct Params {
    const half* x; float* part; int* ctr;
    int K, T, nseg, S, ldx, pad;
    uint32_t up2[16];                                      // 2^(16 - i): read at run time, so that the compiler keeps the multiply
    Seg s[MAX_SEG];
};

template <int B, int CB, int R>
__global__ __launch_bounds__(THREADS) void exl3_rows_k(const Params P)
{
    extern __shared__ float sm[];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int s = 0;
    while (s + 1 < P.nseg && static_cast<int>(blockIdx.x) >= P.s[s + 1].first) s++;
    const Seg& g = P.s[s];
    const int unit = blockIdx.x - g.first, chunk = unit / P.S, q = unit % P.S, KS = P.K / 16;
    tiles<B, CB, R>(g.w, g.chunks, chunk, KS * q / P.S, KS * (q + 1) / P.S, P.T, P.up2, sm, [&](int c, int r, float (&v)[4]) {
        float u[4];
        load4(P.x + static_cast<size_t>(r) * P.ldx + c * 128 + lane * 4, v);
        load4(g.suh + c * 128 + lane * 4, u);
        #pragma unroll
        for (int j = 0; j < 4; j++) v[j] *= u[j];
        had128(v, lane);
    });
    __syncthreads();

    float* part = P.part + static_cast<size_t>(g.chunk0 + chunk) * P.S * P.T * 128;          // [S][T][128]
    if (P.S > 1) {
        for (int i = threadIdx.x; i < P.T * 128; i += THREADS) part[q * P.T * 128 + i] = sm[i];
        if (!arrives_last(P.ctr + g.chunk0 + chunk, P.S, reinterpret_cast<int*>(sm + WK * P.T * 128))) return;
    }
    for (int r = warp; r < P.T; r += WN * WK) {
        float v[4], u[4];
        if (P.S > 1) sum_parts(part + r * 128, P.S, P.T * 128, lane, v);
        else
            #pragma unroll
            for (int j = 0; j < 4; j++) v[j] = sm[r * 128 + lane * 4 + j];
        had128(v, lane);
        load4(g.svh + chunk * 128 + lane * 4, u);
        const size_t at = static_cast<size_t>(r) * g.chunks * 128 + chunk * 128 + lane * 4;
        #pragma unroll
        for (int j = 0; j < 4; j++) v[j] *= u[j];
        if (g.f32) *reinterpret_cast<float4*>(static_cast<float*>(g.y) + at) = make_float4(v[0], v[1], v[2], v[3]);
        else {
            half2* o = reinterpret_cast<half2*>(static_cast<half*>(g.y) + at);
            o[0] = __floats2half2_rn(sat16(v[0]), sat16(v[1]));
            o[1] = __floats2half2_rn(sat16(v[2]), sat16(v[3]));
        }
    }
}

template <int B, int CB, int R>
void launch_r(const Params& P, int blocks, size_t bytes, cudaStream_t st)
{
    if constexpr (R > 2) exl3_rows_k<B, CB, 0><<<blocks, THREADS, bytes, st>>>(P);
    else if (P.T == R) exl3_rows_k<B, CB, R><<<blocks, THREADS, bytes, st>>>(P);
    else launch_r<B, CB, R + 1>(P, blocks, bytes, st);
}
template <int B>
void launch_b(const Params& P, int cb, int blocks, size_t bytes, cudaStream_t st)
{
    if (cb == 0) launch_r<B, 0, 1>(P, blocks, bytes, st);
    else if (cb == 1) launch_r<B, 1, 1>(P, blocks, bytes, st);
    else launch_r<B, 2, 1>(P, blocks, bytes, st);
}

}  // namespace

extern "C" int exl3_rows_sizeof() { return static_cast<int>(sizeof(Params)); }

// bits: whole bitrates 2..8; cb: the numbers of codebook.cuh; blocks: sum of chunks x S
extern "C" int exl3_rows_launch(const void* params, int bits, int cb, int blocks, void* stream)
{
    Params P = *static_cast<const Params*>(params);
    for (int i = 0; i < 16; i++) P.up2[i] = 1u << (16 - i);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (P.T < 1 || P.T > MAX_T || P.nseg < 1 || P.nseg > MAX_SEG || P.K % 128 || P.S < 1 || P.S > P.K / 16) return -1;
    const size_t bytes = shared_bytes(P.T, (P.K / 16 + P.S - 1) / P.S);
    switch (bits) {
        case 2: launch_b<2>(P, cb, blocks, bytes, st); break;
        case 3: launch_b<3>(P, cb, blocks, bytes, st); break;
        case 4: launch_b<4>(P, cb, blocks, bytes, st); break;
        case 5: launch_b<5>(P, cb, blocks, bytes, st); break;
        case 6: launch_b<6>(P, cb, blocks, bytes, st); break;
        case 8: launch_b<8>(P, cb, blocks, bytes, st); break;
        default: return -1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
