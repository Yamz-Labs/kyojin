// SPDX-License-Identifier: MIT
// The products of 1..8 rows with a part of k of one 128-column chunk of an EXL3 trellis, a block of 512 threads: shared by exl3_rows.cu and exl3_expert_rows.cu.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "../half_bits.cuh"
#include "../ptx.cuh"
#include "exl3_dq.cuh"

namespace {

constexpr int WN = 4, WK = 4, NT = 2;                      // warps along n and k, 16-column tiles per warp
constexpr int PF = 2, FOLD = 4;                            // k tiles in flight per warp; tiles summed in fp16 before they join the fp32 sum
constexpr int THREADS = WN * WK * 32;
constexpr float R128 = 0.088388347648f;                    // 1 / sqrt(128)

__device__ __forceinline__ void had128(float (&v)[4], int lane)
{
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    float h[4] = {s0 + s1, d0 + d1, s0 - s1, d0 - d1};
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const float o = __shfl_xor_sync(0xffffffffu, h[j], i);
            h[j] = (lane & i) ? o - h[j] : o + h[j];
        }
    #pragma unroll
    for (int j = 0; j < 4; j++) v[j] = h[j] * R128;
}

__device__ __forceinline__ void load4(const half* p, float (&v)[4])
{
    const half2 a = reinterpret_cast<const half2*>(p)[0], b = reinterpret_cast<const half2*>(p)[1];
    v[0] = __low2float(a); v[1] = __high2float(a); v[2] = __low2float(b); v[3] = __high2float(b);
}

__device__ __forceinline__ float sat16(float v) { return fminf(fmaxf(v, -65504.0f), 65504.0f); }

__device__ __forceinline__ void mma(const uint32_t (&a)[2], uint32_t b0, uint32_t b1, float (&c)[4])     // rows 8..15 of the operand are zero
{
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(0), "r"(a[1]), "r"(0), "r"(b0), "r"(b1));
}

// the 16-bit windows of the 8 weights a lane owns in a tile, from the two (B <= 4) or four words that hold them
template <int B>
struct Window {
    static constexpr int HALVES = B <= 4 ? 1 : 2, PER = 8 / HALVES, WORDS = 8 * B;
    int hi[HALVES], lo[HALVES], sh[HALVES];
    __device__ __forceinline__ Window(int lane)
    {
        #pragma unroll
        for (int h = 0; h < HALVES; h++) {
            const int b1 = (lane * 8 + h * PER + 257) * B, b2 = b1 + B * (PER - 1);
            hi[h] = ((b1 - 16) / 32) % WORDS;
            lo[h] = ((b2 - 1) / 32) % WORDS;
            sh[h] = ((b2 - 1) / 32 + 1) * 32 - b2;
        }
    }
    struct Raw { uint32_t a[HALVES], b[HALVES]; };
    __device__ __forceinline__ Raw load(const uint32_t* p) const
    {
        Raw r;
        #pragma unroll
        for (int h = 0; h < HALVES; h++) { r.a[h] = p[hi[h]]; r.b[h] = p[lo[h]]; }
        return r;
    }
    // weight i of the lane's 8 as a 16-bit window: the words hold it `back` bits above the last one. Up to 32 bits come from one funnel shift; the window
    // is cut out by a left shift (a multiply: not on the busy integer unit) and a right shift
    __device__ __forceinline__ void windows(const Raw& r, const uint32_t (&up2)[16], uint32_t (&w)[8]) const
    {
        constexpr int G = 16 / B + 1 < PER ? 16 / B + 1 : PER;                                // windows one 32-bit word holds
        #pragma unroll
        for (int h = 0; h < HALVES; h++)
            #pragma unroll
            for (int g = 0; g < PER; g += G) {
                const int n = PER - g < G ? PER - g : G, top = (n - 1) * B, up = 16 - top;     // the highest of them ends at bit 31
                const int sft = sh[h] + g * B - (g ? up : 0);
                const uint32_t v = fshift(r.b[h], r.a[h], sft);
                #pragma unroll
                for (int j = 0; j < n; j++) {
                    const int at = j * B + (g ? up : 0);
                    w[h * PER + PER - 1 - g - j] = at == 16 ? v >> 16 : ((v * up2[at]) >> 16);
                }
            }
    }
};

// Codebooks 3inst and mcg: a weight is the sum of the two fp16 halves of a word. The words go to the matrix unit as they are, against x written twice
// (sum of x lo + x hi): no packing, no addition, and the weight is not rounded to fp16.
template <int CB> __device__ __forceinline__ uint32_t halves(uint32_t w)
{
    return lop3_0x6a(CB == 0 ? w * 89226354u + 64248484u : w * 0xCBAC1FEDu, 0x8fff8fffu, 0x3b603b60u);
}

// bytes of shared memory for T rows of a part of `tiles` tiles
constexpr size_t shared_bytes(int T, int tiles) { return static_cast<size_t>(T) * (WK * 128 * 4 + (tiles + 16) * 16 * 4); }

// red [T][128] = the rows @ tiles [ks0, ks1) of chunk `chunk` of w0 (`chunks` chunks wide), before the output rotation. fill(c, r, v): the lane's 4 values of
// 128-column piece c of row r, rotated. Shared memory: red [WK][T][128], then the rows. R: rows by fp16 multiply-adds (= T), 0 = the matrix unit
template <int B, int CB, int R, class Fill>
__device__ __forceinline__ void tiles(const uint32_t* w0, int chunks, int chunk, int ks0, int ks1, int T, const uint32_t (&up2)[16], float* red, Fill fill)
{
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wn = warp % WN, wk = warp / WN;
    const int k0 = ks0 + (ks1 - ks0) * wk / WK, k1 = ks0 + (ks1 - ks0) * (wk + 1) / WK;      // this warp's tiles
    const int c0 = ks0 / 8, c1 = (ks1 + 7) / 8, wide = (c1 - c0) * 128;                      // rotated 128-column pieces of the rows that hold them
    uint32_t* xs = reinterpret_cast<uint32_t*>(red + WK * T * 128);                          // [T][wide]: x_k twice (TWICE), or x_k and x_k+1

    constexpr bool TWICE = CB != 2;
    const Window<B> win(lane);
    typedef typename Window<B>::Raw Raw;
    constexpr int TW = 8 * B;
    const size_t slice = static_cast<size_t>(chunks) * 8 * TW;
    const uint32_t* wp = w0 + slice * k0 + (chunk * 8 + wn * NT) * TW;
    Raw pf[PF][NT];
    #pragma unroll
    for (int d = 0; d < PF; d++)
        if (k0 + d < k1)
            #pragma unroll
            for (int t = 0; t < NT; t++) pf[d][t] = win.load(wp + d * slice + t * TW);

    for (int i = warp; i < T * (c1 - c0); i += WN * WK) {
        const int r = i / (c1 - c0), c = i % (c1 - c0);
        float v[4];
        fill(c0 + c, r, v);
        #pragma unroll
        for (int j = 0; j < 4; j++) xs[r * wide + c * 128 + lane * 4 + j] = half2_uint32(TWICE ? __floats2half2_rn(v[j], v[j]) : __floats2half2_rn(v[j & 2], v[j | 1])).as_uint32;
    }
    __syncthreads();

    float acc[NT][2][4] = {};                              // R = 0: a fragment of the matrix unit; else [.][.][row], one column a lane
    half2 part2[NT][2][R ? R : 1];
    #pragma unroll
    for (int i = 0; i < NT * 2 * (R ? R : 1); i++) part2[0][0][i] = __half2half2(__ushort_as_half(0));
    const int row = lane >> 2;
    const bool mine = R == 0 && row < T;
    const uint32_t* xr = xs + (mine ? row : 0) * wide + (k0 - c0 * 8) * 16 + 2 * (lane & 3);
    for (int k = k0; k < k1; k += PF, xr += 16 * PF, wp += PF * slice) {
        #pragma unroll
        for (int d = 0; d < PF; d++) {
            if (k + d >= k1) break;
            Raw r[NT];
            #pragma unroll
            for (int t = 0; t < NT; t++) r[t] = pf[d][t];
            if (k + d + PF < k1)
                #pragma unroll
                for (int t = 0; t < NT; t++) pf[d][t] = win.load(wp + (d + PF) * slice + t * TW);
            const uint32_t* xk = xr + d * 16;
            const uint32_t a0[2] = {mine ? xk[0] : 0, mine ? xk[8] : 0};
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                uint32_t w[8];
                win.windows(r[t], up2, w);
                if constexpr (R > 0) {
                    #pragma unroll
                    for (int j = 0; j < (TWICE ? 8 : 4); j++) {
                        const half2 y = TWICE ? half2_uint32(halves<CB>(w[j])).as_half2 : decode_3inst_2_w16<CB>(w[2 * j % 8], w[(2 * j + 1) % 8]);
                        const int f = TWICE ? j >> 2 : j >> 1, at = TWICE ? (j & 1) + (j & 2) * 4 : (j & 1) * 8;
                        #pragma unroll
                        for (int q2 = 0; q2 < R; q2++) part2[t][f][q2] = __hfma2(half2_uint32(xk[q2 * wide + at]).as_half2, y, part2[t][f][q2]);
                    }
                } else if constexpr (TWICE) {
                    const uint32_t a1[2] = {mine ? xk[1] : 0, mine ? xk[9] : 0};
                    mma(a0, halves<CB>(w[0]), halves<CB>(w[2]), acc[t][0]);
                    mma(a1, halves<CB>(w[1]), halves<CB>(w[3]), acc[t][0]);
                    mma(a0, halves<CB>(w[4]), halves<CB>(w[6]), acc[t][1]);
                    mma(a1, halves<CB>(w[5]), halves<CB>(w[7]), acc[t][1]);
                } else {
                    uint32_t f[4];
                    #pragma unroll
                    for (int j = 0; j < 4; j++) f[j] = half2_uint32(decode_3inst_2_w16<CB>(w[2 * j], w[2 * j + 1])).as_uint32;
                    mma(a0, f[0], f[1], acc[t][0]);
                    mma(a0, f[2], f[3], acc[t][1]);
                }
            }
            if constexpr (R > 0)
                if ((k + d - k0) % FOLD == FOLD - 1 || k + d + 1 == k1)
                    #pragma unroll
                    for (int i = 0; i < NT * 2; i++)
                        #pragma unroll
                        for (int q2 = 0; q2 < R; q2++) {
                            const half2 h = part2[i / 2][i % 2][q2];
                            acc[i / 2][i % 2][q2] += __low2float(h) + __high2float(h);
                            part2[i / 2][i % 2][q2] = __half2half2(__ushort_as_half(0));
                        }
        }
    }
    if constexpr (R > 0) {
        #pragma unroll
        for (int i = 0; i < NT * 2; i++)
            #pragma unroll
            for (int q2 = 0; q2 < R; q2++) {
                float v = acc[i / 2][i % 2][q2];
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                v += __shfl_xor_sync(0xffffffffu, v, 2);
                if ((lane & 3) == 0) red[(wk * R + q2) * 128 + wn * 32 + i * 8 + (lane >> 2)] = v;
            }
    } else if (mine) {
        float* o = red + (wk * T + row) * 128 + wn * 32 + 2 * (lane & 3);
        #pragma unroll
        for (int t = 0; t < NT; t++)
            #pragma unroll
            for (int f = 0; f < 2; f++) { o[t * 16 + f * 8] = acc[t][f][0]; o[t * 16 + f * 8 + 1] = acc[t][f][1]; }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < T * 128; i += THREADS) {
        #pragma unroll
        for (int j = 1; j < WK; j++) red[i] += red[j * T * 128 + i];
    }
}

// the lane's 4 values of the sum of n partial rows, `step` floats apart, in order
__device__ __forceinline__ void sum_parts(const float* part, int n, size_t step, int lane, float (&v)[4])
{
    v[0] = v[1] = v[2] = v[3] = 0.0f;
    for (int j = 0; j < n; j++) {
        const float4 p = __ldcg(reinterpret_cast<const float4*>(part + j * step + lane * 4));
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
}

// every thread has stored its part: true for the last of n blocks, which puts the counter back to 0 for the next launch. flag: shared memory
__device__ __forceinline__ bool arrives_last(int* ctr, int n, int* flag)
{
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        *flag = atomicAdd(ctr, 1) == n - 1;
        if (*flag) *ctr = 0;
    }
    __syncthreads();
    if (!*flag) return false;
    __threadfence();
    return true;
}

}  // namespace
