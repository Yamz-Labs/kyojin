// K-quant weights (Q4_K, Q5_K, Q6_K, Q3_K; GGUF block layouts) and NVFP4 (e2m1 + per-16 ue4m3 scale) x q8_1 activations, 1..16 rows, on the
// gfx11 integer WMMA (v_wmma_i32_16x16x16_iu8, wave32): the decode / verify / small-batch GEMV with the packed weights read ONCE for all rows
// and no per-row dot work. The multi-token dp4a kernels
// (fq_gemv_kq.cu) scale ~linearly in rows past 2..4 on gfx1151 (8 rows: 40-80 GB/s, 16 rows: 20-40 GB/s).
// Unit = the sub-blocks (32 values = one q8_1 activation block each) of a 256-value super-block that share packed bytes (Q4_K / Q5_K: a nibble pair,
// Q6_K / Q3_K: a 128-value half), decoded from one load. Per sub-block and wave (16 output columns): each lane decodes its column's 32 values to int8
// (two B fragments, K 0..15 / 16..31), 2 WMMAs give the exact integer dots of the 16 rows x 16 columns per 16-value half, then
//   out[m, n] += d_a[m] * (f0[n] * dot0 + f1[n] * dot1 - mn[n] * sum_a[m])
// with f0 / f1 the weight scale of each 16-value half (Q4_K / Q5_K: d * sc for both, min mn = dmin * m; Q6_K: d * sc16; Q3_K: d * (sc16 - 32)) and sum_a
// the exact integer sum of the activation block (min formats only). Same per-term values as ggml's dequantization; fp32 accumulation order differs from
// the dp4a kernels (~1e-6 relative). A row's result does not depend on the other rows.
// Block = 4 waves on 16 output columns; wave w takes units w, w + 4, ... (wave-uniform unit index: no divergence in the decode).
// Activations are first quantized by kqw_quant_k straight into the operand layout (int8 rows, zero past M, + per-block d / sum laid out for the C rows),
// so the GEMV loop does no shuffles: A fragment = 16 contiguous bytes of row l & 15, B fragment: column l & 15; C: lane l holds rows 2 i + (l >> 4).
// (Reading the 36-byte q8_1 blocks + 16 row-scalar shuffles per sub-block ran 5-20% slower; staging those scalars through LDS was slower still.)
// 2 / 8 waves per block or unrolling the unit loop: no better on gfx1151.
// Q4_K / Q5_K blocks (144 / 176 B) are 16-byte aligned (uint4 loads); Q6_K / Q3_K (210 / 110 B) are 2-byte aligned: 32-byte runs are read as 9 dwords
// from the dword below + byte align (the runs are ql / qh / qs / hmask, never the last bytes of a block, so the 9th dword stays inside the block), the
// trailing scales / d as u16.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "q4_rows.cuh"

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int NW = 4, NT = NW * 32;     // 2 / 8 waves per block: no better on gfx1151
enum { F_Q4K = 0, F_Q5K = 1, F_Q6K = 2, F_Q3K = 3, F_Q4ONE = 4 };          // F_Q4ONE: Q4_K rows in the one-scale form (q4_rows.cuh)
template <int F> struct Tr;
template <> struct Tr<F_Q4K> { static constexpr int BYTES = 144, G = 2; static constexpr bool MIN = true; };
template <> struct Tr<F_Q4ONE> : Tr<F_Q4K> {};
template <> struct Tr<F_Q5K> { static constexpr int BYTES = 176, G = 2; static constexpr bool MIN = true; };
template <> struct Tr<F_Q6K> { static constexpr int BYTES = 210, G = 4; static constexpr bool MIN = false; };
template <> struct Tr<F_Q3K> { static constexpr int BYTES = 110, G = 4; static constexpr bool MIN = false; };

__device__ __forceinline__ float h2f(uint32_t bits) { return (float)__builtin_bit_cast(_Float16, (uint16_t)bits); }
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }

// 32 bytes from a 2-byte aligned address p into o[8]; reads the 9 dwords from p & ~3 (p + 33 must be readable)
__device__ __forceinline__ void ld32b_2a(const uint8_t* p, uint32_t* o)
{
    const uint32_t s = (uint32_t)((uintptr_t)p & 3);
    const uint32_t* d = reinterpret_cast<const uint32_t*>(p - s);
    uint32_t t[9];
    #pragma unroll
    for (int j = 0; j < 9; j++) t[j] = d[j];
    #pragma unroll
    for (int j = 0; j < 8; j++) o[j] = __builtin_amdgcn_alignbyte(t[j + 1], t[j], s);
}

__device__ __forceinline__ void ld32b_16a(const uint8_t* p, uint32_t* o)
{
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 16);
    o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w; o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}

// Q4_K / Q5_K 6-bit scale and min of sub-block s from the 12 scale bytes (ggml get_scale_min_k4)
__device__ __forceinline__ void q4k_sm(const uint8_t* q, int s, int& sc, int& m)
{
    if (s < 4) { sc = q[s] & 63; m = q[s + 4] & 63; }
    else { sc = (q[s + 4] & 0xF) | ((q[s - 4] >> 6) << 4); m = (q[s + 4] >> 4) | ((q[s] >> 6) << 4); }
}

// same from the three scale dwords (no byte array: a runtime-indexed local array went to scratch)
__device__ __forceinline__ void q4k_sm_w(uint32_t w0, uint32_t w1, uint32_t w2, int s, int& sc, int& m)
{
    if (s < 4) { sc = (int)((w0 >> (8 * s)) & 63u); m = (int)((w1 >> (8 * s)) & 63u); }
    else {
        const int j = s - 4;
        const uint32_t b2 = (w2 >> (8 * j)) & 0xFFu, b0 = (w0 >> (8 * j)) & 0xFFu, b1 = (w1 >> (8 * j)) & 0xFFu;
        sc = (int)((b2 & 0xFu) | ((b0 >> 6) << 4)); m = (int)((b2 >> 4) | ((b1 >> 6) << 4));
    }
}

// decode unit g of the super-block at blk = sub-blocks g * G .. g * G + G - 1 (G = Tr<F>::G: the sub-blocks that share their packed bytes, loaded once):
// int8 values v[k][0..3] (K 0..15) / v[k][4..7] (K 16..31), half scales f0[k] / f1[k], min multiplier mn[k]
struct Raw { uint4 h; uint32_t q[8], qh[8]; };
struct Heads { uint4 s; uint32_t m; };          // one-scale rows: the scales and mins of the next blocks of one column, the first one in s.x / the low byte of m
template <int F>
__device__ __forceinline__ void load_raw(const uint8_t* __restrict__ row, int nb, int b, int g, Raw& r, Heads& hd)
{
    if constexpr (F == F_Q4ONE) {
        // a wave walks the blocks in order: four headers per load (b and the branch are wave-uniform; past the last block the load stays in the row)
        if ((b & 3) == 0) { hd.s = *reinterpret_cast<const uint4*>(row + 128 * (size_t)nb + 4 * b); hd.m = *reinterpret_cast<const uint32_t*>(row + 132 * (size_t)nb + b); }
        r.h.x = hd.s.x;
        r.h.y = hd.m & 255u;
        hd.s.x = hd.s.y; hd.s.y = hd.s.z; hd.s.z = hd.s.w;
        hd.m >>= 8;
        ld32b_16a(q4_one_codes(row, b) + 32 * g, r.q);
        return;
    }
    const uint8_t* blk = row + (size_t)b * Tr<F>::BYTES;
    r.h = *reinterpret_cast<const uint4*>(blk);
    if constexpr (F == F_Q4K) ld32b_16a(blk + 16 + 32 * g, r.q);
    else if constexpr (F == F_Q5K) { ld32b_16a(blk + 48 + 32 * g, r.q); ld32b_16a(blk + 16, r.qh); }
}
template <int F>
__device__ __forceinline__ void conv_raw(const Raw& r, int g, uint32_t (*v)[8], float* f0, float* f1, float* mn)
{
    uint8_t sb[12];
    *reinterpret_cast<uint32_t*>(sb) = r.h.y; *reinterpret_cast<uint32_t*>(sb + 4) = r.h.z; *reinterpret_cast<uint32_t*>(sb + 8) = r.h.w;
    const float d = h2f(r.h.x & 0xffffu), dmin = h2f(r.h.x >> 16);
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const int s = 2 * g + k;
        int sc = 1, m = (int)r.h.y;
        if constexpr (F != F_Q4ONE) q4k_sm_w(r.h.y, r.h.z, r.h.w, s, sc, m);
        f0[k] = f1[k] = d * (float)sc;
        mn[k] = dmin * (float)m;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            uint32_t x = (r.q[j] >> (4 * k)) & 0x0F0F0F0Fu;
            if constexpr (F == F_Q5K) x |= ((r.qh[j] >> s) & 0x01010101u) << 4;
            v[k][j] = x;
        }
    }
}
template <int F>
__device__ __forceinline__ void decode(const uint8_t* __restrict__ blk, int g, uint32_t (*v)[8], float* f0, float* f1, float* mn)
{
    if constexpr (F == F_Q4K || F == F_Q5K) {                          // G = 2: the pair 2 g, 2 g + 1 = low / high nibbles of the same 32 bytes
        const uint4 h = *reinterpret_cast<const uint4*>(blk);
        uint8_t sb[12];
        *reinterpret_cast<uint32_t*>(sb) = h.y; *reinterpret_cast<uint32_t*>(sb + 4) = h.z; *reinterpret_cast<uint32_t*>(sb + 8) = h.w;
        const float d = h2f(h.x & 0xffffu), dmin = h2f(h.x >> 16);
        uint32_t q[8], qh[8];
        if constexpr (F == F_Q4K) ld32b_16a(blk + 16 + 32 * g, q);
        else { ld32b_16a(blk + 48 + 32 * g, q); ld32b_16a(blk + 16, qh); }
        #pragma unroll
        for (int k = 0; k < 2; k++) {
            const int s = 2 * g + k;
            int sc, m;
            q4k_sm_w(h.y, h.z, h.w, s, sc, m);
            f0[k] = f1[k] = d * (float)sc;
            mn[k] = dmin * (float)m;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                uint32_t x = (q[j] >> (4 * k)) & 0x0F0F0F0Fu;
                if constexpr (F == F_Q5K) x |= ((qh[j] >> s) & 0x01010101u) << 4;
                v[k][j] = x;
            }
        }
    } else if constexpr (F == F_Q6K) {                                 // G = 4: half g (128 values): ql 64 B, qh 32 B, 8 scales
        uint32_t ql0[8], ql1[8], qh[8];
        ld32b_2a(blk + 64 * g, ql0);
        ld32b_2a(blk + 64 * g + 32, ql1);
        ld32b_2a(blk + 128 + 32 * g, qh);
        const float d = h2f(ld16(blk + 208));
        #pragma unroll
        for (int qq = 0; qq < 4; qq++) {
            const uint32_t* ql = (qq & 1) ? ql1 : ql0;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint32_t u = ((ql[j] >> (4 * (qq >> 1))) & 0x0F0F0F0Fu) | (((qh[j] >> (2 * qq)) & 0x03030303u) << 4);   // 0..63 per byte
                v[qq][j] = (u & 0x1F1F1F1Fu) | (((~u & 0x20202020u) >> 5) * 0xE0u);                                         // - 32
            }
            const uint32_t scw = ld16(blk + 192 + 8 * g + 2 * qq);
            f0[qq] = d * (float)(int8_t)(scw & 0xff);
            f1[qq] = d * (float)(int8_t)(scw >> 8);
            mn[qq] = 0.0f;
        }
    } else {                                                           // Q3_K, G = 4: half g: qs 32 B (2-bit planes j2), hmask 32 B (bit 4 g + j2)
        uint32_t qs[8], hm[8];
        ld32b_2a(blk + 32 + 32 * g, qs);
        ld32b_2a(blk, hm);
        uint32_t a0 = ld16(blk + 96) | (ld16(blk + 98) << 16), a1 = ld16(blk + 100) | (ld16(blk + 102) << 16), t = ld16(blk + 104) | (ld16(blk + 106) << 16);
        uint32_t aux[4];
        aux[0] = (a0 & 0x0f0f0f0fu) | (((t >> 0) & 0x03030303u) << 4);
        aux[1] = (a1 & 0x0f0f0f0fu) | (((t >> 2) & 0x03030303u) << 4);
        aux[2] = ((a0 >> 4) & 0x0f0f0f0fu) | (((t >> 4) & 0x03030303u) << 4);
        aux[3] = ((a1 >> 4) & 0x0f0f0f0fu) | (((t >> 6) & 0x03030303u) << 4);
        const float d = h2f(ld16(blk + 108));
        #pragma unroll
        for (int j2 = 0; j2 < 4; j2++) {
            const int s = 4 * g + j2;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint32_t u = ((qs[j] >> (2 * j2)) & 0x03030303u) | (((hm[j] >> s) & 0x01010101u) << 2);   // 0..7 per byte
                v[j2][j] = (u & 0x03030303u) | (((~u & 0x04040404u) >> 2) * 0xFCu);                             // - 4
            }
            const uint32_t w2 = aux[s >> 1] >> (16 * (s & 1));                                                 // scales 2 s, 2 s + 1
            f0[j2] = d * (float)((int)(w2 & 0xff) - 32);
            f1[j2] = d * (float)((int)((w2 >> 8) & 0xff) - 32);
            mn[j2] = 0.0f;
        }
    }
}

// Activation rows -> the WMMA operand layout, with exactly fq_quant_q8_1's arithmetic (ggml quantize_q8_1: per 32 values d = amax / 127,
// q = round(x / d) clamped to +-127, d stored as fp16): aq [16][K] int8 (rows >= M zero), ds [K / 32][2][16] fp32 = (fp16 d, exact integer sum of the
// 32 q) of row r at (r & 1) * 8 + r / 2, so the lanes of C half hr read rows 2 i + hr as 8 consecutive floats (2 x 16 B loads).
// Grid (ceil(nsb / 4), 16) x 128 threads: one wave per (32-value block, row), lane = value.
template <typename IN>
__global__ void __launch_bounds__(128) kqw_quant_k(const IN* __restrict__ x, int8_t* __restrict__ aq, float* __restrict__ ds, int M, int K)
{
    const int nsb = K >> 5;
    const int sb = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31, m = blockIdx.y;
    if (sb >= nsb) return;
    const int pos = (m & 1) * 8 + (m >> 1);
    if (m >= M) {
        aq[(size_t)m * K + sb * 32 + l] = 0;
        if (l < 2) ds[(sb * 2 + l) * 16 + pos] = 0.0f;
        return;
    }
    const float v = (float)x[(size_t)m * K + sb * 32 + l];
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float d = amax / 127.0f;
    int q = (amax == 0.0f) ? 0 : (int)roundf(v / d);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    aq[(size_t)m * K + sb * 32 + l] = (int8_t)q;
    int sum = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    if (l == 0) {
        ds[(sb * 2) * 16 + pos] = (float)(_Float16)d;
        ds[(sb * 2 + 1) * 16 + pos] = (float)sum;
    }
}

// NI = C row slots a lane carries (rows 2 i + hr, i < NI): 1 / 2 / 4 / 8 for M <= 2 / 4 / 8 / 16; the activation and epilogue work of the empty rows is skipped
template <int F, int NI, typename OUT>
__global__ void __launch_bounds__(NT) kqw_k(const int8_t* __restrict__ aq, const float* __restrict__ ds, const uint8_t* __restrict__ pk, OUT* __restrict__ out,
                                         int M, int N, int K)
{
    constexpr int BY = Tr<F>::BYTES;
    __shared__ float red[NW][16 * 16];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, hr = l >> 4;
    const int n0 = blockIdx.x * 16;
    const int nsb = K >> 5, nsup = K >> 8;
    const int n = min(n0 + l16, N - 1);
    const uint8_t* wr = pk + (size_t)n * (F == F_Q4ONE ? (size_t)q4_one_stride(K) : (size_t)nsup * BY);
    const int8_t* ar = aq + (size_t)l16 * K;                           // A row l16 (rows >= M are zero)
    float acc[NI];
    #pragma unroll
    for (int i = 0; i < NI; i++) acc[i] = 0.0f;

    constexpr int G = Tr<F>::G, UPB = 8 / G;                           // sub-blocks per unit, units per super-block
    const int nun = nsb / G;
    Raw rw;
    Heads hd;
    constexpr bool RAW = F == F_Q4K || F == F_Q5K || F == F_Q4ONE;
    if constexpr (RAW) { if (w < nun) load_raw<F>(wr, nsup, w / UPB, w % UPB, rw, hd); }
    for (int u = w; u < nun; u += NW) {
        const int b = u / UPB, gi = u % UPB;
        uint32_t v[G][8];
        float f0[G], f1[G], mn[G];
        if constexpr (RAW) {
            conv_raw<F>(rw, gi, v, f0, f1, mn);
            const int un = u + NW;
            if (un < nun) load_raw<F>(wr, nsup, un / UPB, un % UPB, rw, hd);
        } else
        decode<F>(wr + (size_t)b * BY, gi, v, f0, f1, mn);
        #pragma unroll
        for (int k = 0; k < G; k++) {
            const int sb = u * G + k;
            v4i a0 = {}, a1 = {};
            if (l16 < M) { a0 = *reinterpret_cast<const v4i*>(ar + sb * 32); a1 = *reinterpret_cast<const v4i*>(ar + sb * 32 + 16); }
            float dar[8];
            {
                const float4 d0 = *reinterpret_cast<const float4*>(ds + (sb * 2) * 16 + hr * 8);
                dar[0] = d0.x; dar[1] = d0.y; dar[2] = d0.z; dar[3] = d0.w;
                if constexpr (NI > 4) {
                    const float4 d1 = *reinterpret_cast<const float4*>(ds + (sb * 2) * 16 + hr * 8 + 4);
                    dar[4] = d1.x; dar[5] = d1.y; dar[6] = d1.z; dar[7] = d1.w;
                }
            }
            v4i b0, b1;
            #pragma unroll
            for (int j = 0; j < 4; j++) { b0[j] = (int)v[k][j]; b1[j] = (int)v[k][4 + j]; }
            if constexpr (Tr<F>::MIN) {
                float sar[8];
                const float4 s0 = *reinterpret_cast<const float4*>(ds + (sb * 2 + 1) * 16 + hr * 8);
                sar[0] = s0.x; sar[1] = s0.y; sar[2] = s0.z; sar[3] = s0.w;
                if constexpr (NI > 4) {
                    const float4 s1 = *reinterpret_cast<const float4*>(ds + (sb * 2 + 1) * 16 + hr * 8 + 4);
                    sar[4] = s1.x; sar[5] = s1.y; sar[6] = s1.z; sar[7] = s1.w;
                }
                v8i c = {};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c, false);
                #pragma unroll
                for (int i = 0; i < NI; i++) acc[i] += dar[i] * (f0[k] * (float)c[i] - mn[k] * sar[i]);
            } else {
                v8i c0 = {}, c1 = {};
                c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c0, false);
                c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c1, false);
                #pragma unroll
                for (int i = 0; i < NI; i++) acc[i] += dar[i] * (f0[k] * (float)c0[i] + f1[k] * (float)c1[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < NI; i++) red[w][(2 * i + hr) * 16 + l16] = acc[i];
    __syncthreads();
    for (int e = t; e < 256; e += NT) {
        const int r = e >> 4, cc = e & 15;
        if (r >= M || n0 + cc >= N) continue;
        float v = red[0][e];
        #pragma unroll
        for (int ww = 1; ww < NW; ww++) v += red[ww][e];
        if constexpr (sizeof(OUT) == 2) out[(size_t)r * N + n0 + cc] = (OUT)v;
        else out[(size_t)r * N + n0 + cc] = v;
    }
}

// ---- NVFP4 dense (ModelOpt W4A16: packed e2m1 nibbles [N][K/2], ue4m3 scale per 16 values [N][K/16], one global scale) x q8_1 rows.
// Same gfx11 integer WMMA as the K-quants: one 32-value chunk = one q8_1 activation block = two 16-value NVFP4 groups. Per group the integer
// dot of 16 doubled-e2m1 values x 16 activation int8 is exact (one wmma iu8, K = 16); the group term is d_a[m] * (ue4m3[n, g] * 0.5) * dot,
// summed in chunk order per C row, times the global scale once in the epilogue. The packed weights (16 bytes + 2 scale bytes per chunk) are
// read ONCE for all rows, so the time is ~flat in M (weights out of cache: ~the same bandwidth as the 1-row kernel at every M; the dp4a
// kernel fq_gemv_q8_nvfp4_kernel pays the per-row integer dot and scales ~linearly in rows past 2 on gfx1151). A row's result does not
// depend on the other rows (no cross-row arithmetic); fp32 accumulation order differs from the dp4a kernels (~1e-6 relative).
// __byte_perm(a, b, s16) in CUDA order (0..3 = a, 4..7 = b): v_perm_b32 has i[3:0] = the second operand, so a / b are passed swapped
// (rocwmma blend_impl.hpp: "spec's select concatenation i[3:0] = src1 and i[7:4] = src0").
__device__ __forceinline__ uint32_t nv4_perm4(uint32_t a, uint32_t b, uint32_t s16)
{
    const uint32_t s = (s16 & 0x0007u) | ((s16 & 0x0070u) << 4) | ((s16 & 0x0700u) << 8) | ((s16 & 0x7000u) << 12);
    return __builtin_amdgcn_perm(b, a, s);
}
// 8 packed nibbles (u32, low nibble = even element) -> 8 doubled e2m1 int8 in two u32: two-level v_perm_b32 over the 16-byte table
// [0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12] (the ext's FQ_E2M1_DBL), same algorithm as fq_e2m1_expand_8 in foreign_quant/fq_gemv.cuh.
__device__ __forceinline__ void nv4_expand8(uint32_t q4, uint32_t& w0, uint32_t& w1)
{
    constexpr uint32_t T0 = 0x03020100u, T1 = 0x0c080604u, T2 = 0xfdfeff00u, T3 = 0xf4f8fafcu;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t lo = nv4_perm4(T0, T1, q4), hi = nv4_perm4(T2, T3, q4);
    w0 = nv4_perm4(lo, hi, sel);
    const uint32_t q4h = q4 >> 16;
    lo = nv4_perm4(T0, T1, q4h); hi = nv4_perm4(T2, T3, q4h);
    w1 = nv4_perm4(lo, hi, sel >> 16);
}
// ue4m3 byte -> fp32 of (value * 0.5): exact dyadic, bit-identical to __uint_as_float(FQ_E4M3_BITS[b]) * 0.5 (same formula as fq_ue4m3_half).
__device__ __forceinline__ float nv4_ue4m3_half(uint8_t b)
{
    const uint32_t u = (uint32_t)b;
    const uint32_t e = (u >> 3) & 0xFu, m = u & 7u, sgn = (u >> 7) << 31;
    if (e == 0) {
        if (m == 0) return __builtin_bit_cast(float, sgn);
        const uint32_t k = 31u - (uint32_t)__builtin_clz(m);
        return __builtin_bit_cast(float, sgn | ((117u + k) << 23) | ((m << (23u - k)) & 0x7FFFFFu));
    }
    return __builtin_bit_cast(float, sgn | ((e + 119u) << 23) | (m << 20));
}

constexpr int NP = 2;                   // chunk pairs in flight per wave: 1 / 3 within the spread, 4 slower (register pressure)
// lane l <- lane l ^ 16
__device__ __forceinline__ uint32_t swap16(uint32_t v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, false); }

// NI = C row slots a lane carries (same as kqw_k); aq / ds are the K-quant WMMA's operand buffers (fq_kqw_quant output; ds[:, 0, :] = d).
template <int NI, typename OUT>
__global__ void __launch_bounds__(NT) nv4w_k(const int8_t* __restrict__ aq, const float* __restrict__ ds, const uint8_t* __restrict__ pk,
                                             const uint8_t* __restrict__ sc, float global, OUT* __restrict__ out, int M, int N, int K)
{
    __shared__ float red[NW][16 * 16];
    const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, hr = l >> 4;
    const int n0 = blockIdx.x * 16;
    const int nc = K >> 5;
    const int n = min(n0 + l16, N - 1);
    const uint8_t* wr = pk + (size_t)n * (K >> 1);
    const uint8_t* sr = sc + (size_t)n * (K >> 4);
    const int8_t* ar = aq + (size_t)l16 * K;                           // A row l16 (rows >= M are zero)
    float acc[NI];
    #pragma unroll
    for (int i = 0; i < NI; i++) acc[i] = 0.0f;
    // Both halves of a wave need the same B row and A fragment, so half hr reads chunk c0 + hr * NW for the two of them and permlanex16 hands it over:
    // a load brings 32 different values instead of 16 read twice, and two chunk pairs are in flight.
    // Row strides of a multiple of 1 KB put the 16 rows of a load on the same memory channels and every block walks them in step (29 GB/s at K 4096):
    // each block starts one pair further round the row (157 GB/s). Other strides start at 0.
    const int np = (nc + 2 * NW - 1) / (2 * NW), r0 = (K >> 1) % 1024 == 0 ? blockIdx.x % np : 0;
    auto rot = [&](int p) { const int v = p + r0; return p < np ? (v < np ? v : v - np) : p; };      // p >= np: past the row
    uint4 qp[NP];
    uint32_t sp[NP];
    auto load = [&](int k, int pr) {
        const int c = w + (2 * rot(pr) + hr) * NW, cc = c < nc ? c : nc - 1;
        qp[k] = *reinterpret_cast<const uint4*>(wr + (size_t)cc * 16);
        const uint32_t s = *reinterpret_cast<const uint16_t*>(sr + cc * 2);
        sp[k] = c < nc ? s : 0u;                                       // past the row: scale 0
    };
    #pragma unroll
    for (int k = 0; k < NP; k++) load(k, k);
    for (int pr = 0; pr < np; pr += NP) {
        #pragma unroll
        for (int k = 0; k < NP; k++) {
            const uint4 q = qp[k];
            const uint32_t s = sp[k];
            load(k, pr + NP + k);
            const int c0 = w + 2 * rot(pr + k) * NW, cm = min(c0 + hr * NW, nc - 1);
            uint32_t e[8], a[8], ex[8], ax[8];
            nv4_expand8(q.x, e[0], e[1]);
            nv4_expand8(q.y, e[2], e[3]);
            nv4_expand8(q.z, e[4], e[5]);
            nv4_expand8(q.w, e[6], e[7]);
            const uint4 x0 = *reinterpret_cast<const uint4*>(ar + (size_t)cm * 32), x1 = *reinterpret_cast<const uint4*>(ar + (size_t)cm * 32 + 16);
            a[0] = x0.x; a[1] = x0.y; a[2] = x0.z; a[3] = x0.w; a[4] = x1.x; a[5] = x1.y; a[6] = x1.z; a[7] = x1.w;
            #pragma unroll
            for (int i = 0; i < 8; i++) { ex[i] = swap16(e[i]); ax[i] = swap16(a[i]); }
            const uint32_t sx = swap16(s);
            #pragma unroll
            for (int h = 0; h < 2; h++) {                              // chunk c0 (read by half 0), then c0 + NW (read by half 1)
                const bool own = hr == h;
                v4i b0, b1, a0, a1;
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    b0[i] = (int)(own ? e[i] : ex[i]); b1[i] = (int)(own ? e[4 + i] : ex[4 + i]);
                    a0[i] = (int)(own ? a[i] : ax[i]); a1[i] = (int)(own ? a[4 + i] : ax[4 + i]);
                }
                const uint32_t ss = own ? s : sx;
                const float u0 = nv4_ue4m3_half((uint8_t)(ss & 0xFF)), u1 = nv4_ue4m3_half((uint8_t)(ss >> 8));
                const int c = min(c0 + h * NW, nc - 1);
                float dar[8];
                const float4 d0 = *reinterpret_cast<const float4*>(ds + (size_t)(c * 2) * 16 + hr * 8);
                dar[0] = d0.x; dar[1] = d0.y; dar[2] = d0.z; dar[3] = d0.w;
                if constexpr (NI > 4) {
                    const float4 d1 = *reinterpret_cast<const float4*>(ds + (size_t)(c * 2) * 16 + hr * 8 + 4);
                    dar[4] = d1.x; dar[5] = d1.y; dar[6] = d1.z; dar[7] = d1.w;
                }
                const v8i z = {};
                const v8i r0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, z, false);   // group 0 (K 0..15 of the chunk)
                const v8i r1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, z, false);   // group 1 (K 16..31)
                #pragma unroll
                for (int i = 0; i < NI; i++) acc[i] += dar[i] * (u0 * (float)r0[i] + u1 * (float)r1[i]);
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < NI; i++) red[w][(2 * i + hr) * 16 + l16] = acc[i] * global;
    __syncthreads();
    for (int e = t; e < 256; e += NT) {
        const int r = e >> 4, cc = e & 15;
        if (r >= M || n0 + cc >= N) continue;
        float v = red[0][e];
        #pragma unroll
        for (int ww = 1; ww < NW; ww++) v += red[ww][e];
        if constexpr (sizeof(OUT) == 2) out[(size_t)r * N + n0 + cc] = (OUT)v;
        else out[(size_t)r * N + n0 + cc] = v;
    }
}

template <int F>
static void go(const void* aq, const void* ds, const void* pk, void* out, int M, int N, int K, int out_half, hipStream_t st)
{
    dim3 g((N + 15) / 16);
#define KQW_LAUNCH(NI) do { \
        if (out_half) kqw_k<F, NI, _Float16><<<g, NT, 0, st>>>((const int8_t*)aq, (const float*)ds, (const uint8_t*)pk, (_Float16*)out, M, N, K); \
        else kqw_k<F, NI, float><<<g, NT, 0, st>>>((const int8_t*)aq, (const float*)ds, (const uint8_t*)pk, (float*)out, M, N, K); } while (0)
    if (M <= 2) KQW_LAUNCH(1);
    else if (M <= 4) KQW_LAUNCH(2);
    else if (M <= 8) KQW_LAUNCH(4);
    else KQW_LAUNCH(8);
#undef KQW_LAUNCH
}

extern "C" {
int fq_kqw_api() { return 4; }
// x [M][K] fp16 (x_half) or fp32 -> aq [16][K] int8, ds [K / 32][2][16] fp32 (scratch the caller keeps). 1 <= M <= 16, K % 32 == 0.
int fq_kqw_quant(const void* x, int x_half, void* aq, void* ds, int M, int K, void* stream)
{
    if (M < 1 || M > 16 || K % 32) return -1;
    dim3 g((K / 32 + 3) / 4, 16);
    if (x_half) kqw_quant_k<_Float16><<<g, 128, 0, (hipStream_t)stream>>>((const _Float16*)x, (int8_t*)aq, (float*)ds, M, K);
    else kqw_quant_k<float><<<g, 128, 0, (hipStream_t)stream>>>((const float*)x, (int8_t*)aq, (float*)ds, M, K);
    return 0;
}
// fmt 0 Q4_K, 1 Q5_K, 2 Q6_K, 3 Q3_K; aq / ds from fq_kqw_quant; packed [N][K/256 * block bytes] u8; out [M][N] fp16 (out_half) or fp32. K % 256 == 0.
int fq_kqw_launch(int fmt, const void* aq, const void* ds, const void* pk, void* out, int M, int N, int K, int out_half, void* stream)
{
    if (M < 1 || M > 16 || K % 256 || N < 1) return -1;
    hipStream_t st = (hipStream_t)stream;
    switch (fmt) {
        case F_Q4K: go<F_Q4K>(aq, ds, pk, out, M, N, K, out_half, st); return 0;
        case F_Q4ONE: go<F_Q4ONE>(aq, ds, pk, out, M, N, K, out_half, st); return 0;
        case F_Q5K: go<F_Q5K>(aq, ds, pk, out, M, N, K, out_half, st); return 0;
        case F_Q6K: go<F_Q6K>(aq, ds, pk, out, M, N, K, out_half, st); return 0;
        case F_Q3K: go<F_Q3K>(aq, ds, pk, out, M, N, K, out_half, st); return 0;
    }
    return -2;
}
// NVFP4 (ModelOpt W4A16): aq / ds from fq_kqw_quant (its layout, ds[:, 0, :] = the fp16-rounded activation block d), packed [N][K/2] u8,
// scales [N][K/16] u8 (e4m3 bytes), global = the tensor's weight_scale_2; out [M][N] fp16 (out_half) or fp32. 1 <= M <= 16, K % 32 == 0.
int fq_nv4w_launch(const void* aq, const void* ds, const void* pk, const void* sc, float global, void* out, int M, int N, int K, int out_half, void* stream)
{
    if (M < 1 || M > 16 || K % 32 || N < 1) return -1;
    hipStream_t st = (hipStream_t)stream;
    dim3 g((N + 15) / 16);
#define NV4W_LAUNCH(NI) do { \
        if (out_half) nv4w_k<NI, _Float16><<<g, NT, 0, st>>>((const int8_t*)aq, (const float*)ds, (const uint8_t*)pk, (const uint8_t*)sc, global, (_Float16*)out, M, N, K); \
        else nv4w_k<NI, float><<<g, NT, 0, st>>>((const int8_t*)aq, (const float*)ds, (const uint8_t*)pk, (const uint8_t*)sc, global, (float*)out, M, N, K); } while (0)
    if (M <= 2) NV4W_LAUNCH(1);
    else if (M <= 4) NV4W_LAUNCH(2);
    else if (M <= 8) NV4W_LAUNCH(4);
    else NV4W_LAUNCH(8);
#undef NV4W_LAUNCH
    return 0;
}
}
