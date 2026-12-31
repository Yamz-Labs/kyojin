// SPDX-License-Identifier: MIT
// A few rows (up to 16) of fp16 through 256 columns of an EXL3 trellis (or 128 of two), fp32 sums: the block of exl3_expert_groups.cu and exl3_dense_rows.cu.
// Weights and rows come through a ring of cp.async stages, so a warp always has a tile to decode and multiply; accumulators for 16 rows and two tiles of columns
// leave the registers of four resident blocks. Decoded weights a second on an RTX 3090: 1.6e12, against 1.1 .. 1.4e12 of the blocks that wait for each load.
// Tried and slower: the trellis words in registers, lent between lanes by warp shuffles, in blocks of 64 or 128 threads. us at its best number of parts, ring / held,
// 3 bits, 16 rows: 5120 x 17408 69 / 81, 17408 x 5120 75 / 81, 4096 x 4096 22 / 23, 5120 x 1280 13 / 14; fp16 sums joined every 16 tiles: the same time, 2.3 times the error.
#pragma once
#include "exl3_rows_core.cuh"

namespace {

constexpr int MR = 16, GW = 8, KS = 2, GNT = 2, GT = GW * 32;                  // rows; warps of a block; k tiles of a stage; 16-column tiles of a warp; threads

__device__ __forceinline__ void scale4(const half* p, float (&v)[4])
{
    float u[4];
    load4(p, u);
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] *= u[j];
}

__device__ __forceinline__ void store4(half* p, const float (&v)[4])
{
    half2* o = reinterpret_cast<half2*>(p);
    o[0] = __floats2half2_rn(sat16(v[0]), sat16(v[1]));
    o[1] = __floats2half2_rn(sat16(v[2]), sat16(v[3]));
}

// a stage of rows: 16-byte pieces of row r at (piece ^ (r / 2 % 4)), so that the eight rows of an ldmatrix hit eight banks
__device__ __forceinline__ int a_at(int r, int c) { return r * KS * 16 + ((c ^ ((r >> 1) & 3)) << 3); }

template <int B, int M = MR> constexpr int stage_bytes(int sides, int stages) { return stages * (sides * M * KS * 32 + GW * KS * GNT * B * 32); }
template <int B> struct Ring { static constexpr int N = B <= 4 ? 4 : 3; };       // stages
template <int B, int M = MR> constexpr size_t block_bytes(int sides)
{
    const int ring = stage_bytes<B, M>(sides, Ring<B>::N), rows = M * GW * GNT * 16 * 4;
    return ring > rows ? ring : rows;
}

// red [M][256] = the group's rows @ the block's columns. SIDES 2: warps 0..3 chunk n0 of w0 on the rows of x0, warps 4..7 the same chunk of w1 on those of x1;
// SIDES 1: 256 columns from n0 on of w0. row(side, r): the address of an input row; K inputs from there and from w0 / w1 on, a multiple of 32.
// M must be 8 or 16 (defaults to MR = 16 for exl3_expert_groups.cu).
template <int B, int CB, int SIDES, int M = MR, typename Row>
__device__ __forceinline__ void sweep(Row row, int rows, const uint32_t* w0, const uint32_t* w1, int K, int N, int n0, uint8_t* sm, int w_n = 0)
{
    static_assert(M == 8 || M == 16, "sweep M must be 8 or 16");
    constexpr int ST = Ring<B>::N, TW = 8 * B, WCH = KS * GNT * TW / 4, RCH = GNT * TW / 4, ACH = SIDES * M * KS * 2;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, side = SIDES == 2 ? warp / 4 : 0;
    const int iters = K / (KS * 16), n = n0 + (SIDES == 2 ? warp % 4 : warp) * GNT * 16;
    const bool live = n < N;
    half* sa = reinterpret_cast<half*>(sm);                                                // [ST][SIDES][M][KS * 16]
    uint32_t* sw = reinterpret_cast<uint32_t*>(sm + ST * SIDES * M * KS * 32);             // [ST][GW][WCH * 4]
    const uint32_t* w = (side ? w1 : w0) + static_cast<size_t>(n / 16) * TW;
    const size_t slice = static_cast<size_t>((w_n ? w_n : N) / 16) * TW;

    // this thread's piece of a stage of rows
    const int ap = threadIdx.x, ar = ap % (M * KS * 2) / (KS * 2), ac = ap % (KS * 2);
    const bool mine = ap < ACH && ar < rows;
    const half* xs = mine ? row(ap / (M * KS * 2), ar) + ac * 8 : nullptr;
    auto issue = [&](int it) {
        if (it < iters) {
            const int s = it % ST;
            if (mine) cp_async(sa + (s * SIDES + ap / (M * KS * 2)) * M * KS * 16 + a_at(ar, ac), xs + it * KS * 16);
            if (live)
                #pragma unroll
                for (int j = lane; j < WCH; j += 32)
                    cp_async(sw + ((s * GW + warp) * WCH + j) * 4, w + (it * KS + j / RCH) * slice + j % RCH * 4);
        }
        cp_async_fence();
    };
    FragC acc[2 * GNT];
    #pragma unroll
    for (int j = 0; j < 2 * GNT; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    #pragma unroll
    for (int s = 0; s < ST - 1; s++) issue(s);
    for (int it = 0; it < iters; it++) {
        cp_async_wait<ST - 2>();
        __syncthreads();
        issue(it + ST - 1);
        if (!live) continue;
        const int s = it % ST;
        #pragma unroll
        for (int k = 0; k < KS; k++) {
            FragA a;
            ldsm4(a, sa + (s * SIDES + side) * M * KS * 16 + a_at(lane & (M - 1), k * 2 + (lane >> 4)));
            #pragma unroll
            for (int t = 0; t < GNT; t++) {
                FragB f0, f1;
                dq_dispatch<B, CB>(sw + (s * GW + warp) * WCH * 4 + (k * GNT + t) * TW, lane << 3, f0, f1);
                ptx_mma_m16n8k16(a, f0, acc[2 * t]);
                ptx_mma_m16n8k16(a, f1, acc[2 * t + 1]);
            }
        }
    }
    __syncthreads();
    float* red = reinterpret_cast<float*>(sm);
    #pragma unroll
    for (int j = 0; j < 2 * GNT; j++)
        #pragma unroll
        for (int h = 0; h < (M > 8 ? 2 : 1); h++)
            *reinterpret_cast<float2*>(red + ((lane >> 2) + h * 8) * 256 + warp * 32 + j * 8 + (lane & 3) * 2) = make_float2(acc[j][2 * h], acc[j][2 * h + 1]);
    __syncthreads();
}

__device__ __forceinline__ void red4(const float* red, int r, int col, float (&v)[4])
{
    const float4 p = *reinterpret_cast<const float4*>(red + r * 256 + col);
    v[0] = p.x; v[1] = p.y; v[2] = p.z; v[3] = p.w;
}

}  // namespace
