// Q8_0 weights x q8_1 activations, 1..16 rows, on the gfx11 integer WMMA (v_wmma_i32_16x16x16_iu8, wave32): the decode / verify / small-batch GEMV of a
// Q8_0 dense matrix with the packed weights read ONCE for all rows and no per-row dp4a work (the multi-token dp4a kernel fq_gemv_q8_q8_4row_mt costs
// ~2.5x its one-row time at 8 rows and ~6x at 16 on gfx1151).
// Inputs: qb [M][K / 32] q8_1 blocks of 36 B (fp16 d, fp16 s, 32 int8; ext.fq_quant_q8_1_rows), packed [N][K / 32] Q8_0 blocks of 34 B (fp16 d, 32 int8).
// out[m, n] = sum over 32-blocks c of (d_w[n, c] * d_a[m, c]) * sum_32(q_w * q_a): the integer block dot is exact (|.| <= 32 * 127 * 127 < 2^24, exact in
// fp32), the fp32 terms are the multi-token kernel's; only the order of the block sums differs (each wave sums its blocks in order, 4 waves are added in a
// fixed order). A row's result does not depend on the other rows (no cross-row arithmetic): row m of an M-row call equals the same row alone.
// Block = 4 waves on 16 output columns; wave w takes the 32-blocks c = w, w + 4, ...: per block 2 WMMAs (K 0..15, 16..31) give the 16 x 16 int32 dots.
// A fragment: lane l holds row l & 15 (rows >= M read row M - 1, discarded), B fragment: lane l holds column l & 15 (both wave halves the same).
// C: lane l holds rows 2 i + (l >> 4), column l & 15. The 34 B weight blocks are 2-byte aligned: 9 dword loads from the dword below + byte align.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int NW = 4, NT = NW * 32, QB = 36, WB = 34;    // 2 / 8 waves or 2x unrolled blocks: within +-5% (gfx1151)

__device__ __forceinline__ float h2f(uint32_t bits) { return (float)__builtin_bit_cast(_Float16, (uint16_t)bits); }

template <typename OUT>
__global__ void __launch_bounds__(NT) q8w_k(const uint8_t* __restrict__ qb, const uint8_t* __restrict__ pk, OUT* __restrict__ out, int M, int N, int K)
{
    __shared__ float red[NW][16 * 16];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, hr = l >> 4;
    const int n0 = blockIdx.x * 16;
    const int nb = K >> 5;
    const int n = min(n0 + l16, N - 1);
    const int m = min(l16, M - 1);
    const uint8_t* wr = pk + (size_t)n * nb * WB;
    const uint8_t* ar = qb + (size_t)m * nb * QB;
    const bool last_row = (n == N - 1);
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.0f;

    for (int c = w; c < nb; c += NW) {
        // weights: 34 B at wr + 34 c (2-byte aligned)
        const uint8_t* wp = wr + (size_t)c * WB;
        const int s = (int)((uintptr_t)wp & 3);                  // 0 or 2
        const uint32_t* wd = reinterpret_cast<const uint32_t*>(wp - s);
        uint32_t d[9];
        #pragma unroll
        for (int j = 0; j < 8; j++) d[j] = wd[j];
        d[8] = (s == 0 && last_row && c == nb - 1) ? (uint32_t)*reinterpret_cast<const uint16_t*>(wp + 32)   // s == 0: bytes 34, 35 of the 9th dword are past
                                                   : wd[8];                                                    // the block: at the tensor's last block read only 32, 33
        const float dw = h2f(s ? (d[0] >> 16) : (d[0] & 0xffffu));
        v4i b0, b1;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint32_t q = s ? d[j + 1] : __builtin_amdgcn_alignbyte(d[j + 1], d[j], 2);
            if (j < 4) b0[j] = (int)q; else b1[j - 4] = (int)q;
        }
        // activations: q8_1 block 36 B at ar + 36 c (4-byte aligned): fp16 d, fp16 s, 32 int8
        const uint32_t* ad = reinterpret_cast<const uint32_t*>(ar + (size_t)c * QB);
        const float da = h2f(ad[0] & 0xffffu);
        v4i a0, a1;
        #pragma unroll
        for (int j = 0; j < 4; j++) { a0[j] = (int)ad[1 + j]; a1[j] = (int)ad[5 + j]; }
        v8i ci = {};
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, ci, false);
        ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, ci, false);
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            const float dar = __shfl(da, 2 * i + hr, 32);         // d_a of C row 2 i + hr (lane r holds row r's)
            acc[i] = __fadd_rn(acc[i], __fmul_rn(__fmul_rn(dw, dar), (float)ci[i]));
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) red[w][(2 * i + hr) * 16 + l16] = acc[i];
    __syncthreads();
    for (int e = t; e < 256; e += NT) {
        const int r = e >> 4, cc = e & 15;
        if (r >= M || n0 + cc >= N) continue;
        float v = red[0][e];
        #pragma unroll
        for (int ww = 1; ww < NW; ww++) v = __fadd_rn(v, red[ww][e]);
        if constexpr (sizeof(OUT) == 2) out[(size_t)r * N + n0 + cc] = (OUT)v;
        else out[(size_t)r * N + n0 + cc] = v;
    }
}

extern "C" {
int fq_q8w_api() { return 1; }
// qb [M][K/32 * 36] u8, packed [N][K/32 * 34] u8, out [M][N] fp16 (out_half) or fp32. 1 <= M <= 16, K % 32 == 0.
int fq_q8w_launch(const void* qb, const void* pk, void* out, int M, int N, int K, int out_half, void* stream)
{
    if (M < 1 || M > 16 || K % 32 || N < 1) return -1;
    dim3 g((N + 15) / 16);
    if (out_half) q8w_k<_Float16><<<g, NT, 0, (hipStream_t)stream>>>((const uint8_t*)qb, (const uint8_t*)pk, (_Float16*)out, M, N, K);
    else q8w_k<float><<<g, NT, 0, (hipStream_t)stream>>>((const uint8_t*)qb, (const uint8_t*)pk, (float*)out, M, N, K);
    return 0;
}
}
