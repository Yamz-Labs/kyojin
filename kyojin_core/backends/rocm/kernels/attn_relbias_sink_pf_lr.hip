// Prefill attention with a low-rank relative-position bias and a sink logit, on the gfx11 WMMA units (wave32). Any T, local window (SWA) or global, GQA.
// Same maths as attn_relbias_sink_pf._attn_pf_lr (Triton): s = q.k * scale + bias[t, h, dist] (0 <= dist < EXT), bias = R[t, h, :] . tbl[:, dist] (rank RK = 16),
// mask dist < 0 (and dist >= WIN on local layers), one extra sink logit per (row, head) with a zero value. Output o [T, NH, 128] fp32 (before the output gate).
//
// Layout: the scores are computed transposed, S^T = K . Q^T, so one lane owns one query row (lanes l and l + 16 hold the two halves of its keys):
//  - row max / row sum are in-lane plus one cross-half swap (v_permlanex16), no 16-lane butterfly through LDS;
//  - P^T is already the B operand of O^T = V^T . P^T: 8 own fp16 values + 8 swapped from the other half, no P round trip through LDS;
//  - the running max / sum and the rescale factor are one value per lane.
// WMMA A rows are permuted (row 2i + h -> 8h + i) for K, V^T and the bias table, so each lane's 8 accumulator values are 8 consecutive keys / head dims / bias columns.
// Online softmax in exp2; the O rescale is skipped when no row of the wave raised its max (wave-uniform). A lazy max (move only when beaten by > 2^8) gained
// 0.4% and cost precision (fp64 error 1.44x the Triton kernel's on a SWA case): not kept. Each wave decides per key tile: skip (all masked), mask (diagonal,
// window edge, tails), bias band (dist < EXT).
// The bias band (16 rows x 48 dists per wave and key tile) is one rank-16 WMMA K step: R and tbl split fp16 hi + lo (hi*hi + hi*lo + lo*hi: ~2^-22 relative),
// written to LDS by rows and read back skewed per score element.
// Block = 8 waves = 128 query rows of one head (4 waves: +11% time, the K / V^T tile fill is amortised over half the rows); K tile [32 keys x 128] and V^T
// tile [128 x 32 keys] fp16 in LDS, 45.5 KB. R is re-read (L1) and split per banded tile to keep 16 VGPRs free (256 VGPRs, 2 spills outside the hot loop).
// gfx1151, Inkling2 8K chunk (T 8192, 24 / 8 heads, window = extent 1024), A/B in one process vs the previous lane-per-key kernel (57 VGPR spills with
// ROCm 7.2): local 11.8 -> 7.2 ms, global 33.7 -> 23.2 ms per layer. Dead ends: register prefetch of the next V tile (spills, +10-20%).
// LDS layout: K rows and V^T rows are stored in the A-row order (LDS row a holds source row arow(a)), so the WMMA A reads walk 16 consecutive rows; reading
// the permuted rows directly put rows r and r + 8 side by side in every 8-lane group, which share banks for any row stride = 4 mod 32 dwords (58% of the
// LDS busy time was bank-conflict stall). V^T is filled with the key pair fastest across lanes (the u32 stores of a wave hit distinct banks). The next K
// tile is loaded into registers during the current tile (8 VGPRs). exp2 is the raw v_exp_f32 (the libm exp2f adds a denormal range fix per call; inputs
// are <= 0 and results below 2^-126 flush to 0, which rounds to the same fp16 P / fp32 sum). gfx1151, chunk 2048, 24 / 8 heads, window = extent 1024,
// outputs bitwise equal to the previous kernel on the tested shapes: global layer 57 -> 78-82% and local 42 -> 51% of the 31.7 TF fp16 GEMM roof (ctx 8K .. 245K).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef int int8v __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float8 wmma(half16 a, half16 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

constexpr int HD = 128, RK = 16, NW = 8, BQ = NW * 16, BN = 32, NT = NW * 32;
constexpr int LDK = HD + 8;          // K tile row (halves)
constexpr int LDV = BN + 8;          // V^T tile row (halves)
constexpr int NB = 48;               // band columns per wave: dists of (row r, key jj) span r - jj + 31 in 0 .. 46
constexpr int LDB = NB + 4;          // band row (floats)
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ int arow(int a) { return (a & 1) * 8 + (a >> 1); }   // WMMA A row a -> source row, so that C element i of half h is row 8h + i
__device__ __forceinline__ int prow(int r) { return (r & ~15) | ((r & 7) << 1) | ((r >> 3) & 1); }   // LDS row of source row r (inverse of arow per 16 rows)

__device__ __forceinline__ float xswap(float v)                                   // value of the same l16 lane in the other 16-lane half
{
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), 0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ int xswapi(int v) { return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false); }

__global__ void __launch_bounds__(NT) attn_pf_lr_k(const _Float16* __restrict__ Q, const _Float16* __restrict__ K, const _Float16* __restrict__ V,
                                                 const float* __restrict__ R, const _Float16* __restrict__ TBH, const float* __restrict__ SINK, float* __restrict__ OUT,
                                                 int T, int N, int pos0, int kstart, float scale, int NH, int NKV, int WIN, int EXT, int SWA)
{
    __shared__ __attribute__((aligned(16))) _Float16 ks[BN * LDK];
    __shared__ __attribute__((aligned(16))) _Float16 vt[HD * LDV];
    __shared__ __attribute__((aligned(16))) float band[NW][16 * LDB];

    const int head = blockIdx.x, tq = blockIdx.y, kvh = head / (NH / NKV);
    const int t = threadIdx.x, w = t >> 5, l = t & 31, l16 = l & 15, hr = l >> 4;
    const int i0 = tq * BQ + w * 16;                                     // first query row of the wave
    const int qrow = i0 + l16;                                           // this lane's query row
    const bool qv = qrow < T;
    const int ar = arow(l16);                                            // this lane's permuted A row

    half16 qf[HD / 16];                                                  // B operand of S^T = K . Q^T: column = query row, K dim = head dims
    #pragma unroll
    for (int c = 0; c < HD / 16; c++) {
        if (qv) qf[c] = *reinterpret_cast<const half16*>(Q + ((size_t)qrow * NH + head) * HD + c * 16);
        else qf[c] = (half16){};
    }
    const float* rrow = R + ((size_t)(qv ? qrow : 0) * NH + head) * RK;   // reloaded (L1) and split per banded tile: keeps 16 VGPRs free
    float8 o[HD / 16];                                                   // O^T tiles: column = query row, element i = head dim c * 16 + 8 * hr + i
    #pragma unroll
    for (int c = 0; c < HD / 16; c++) o[c] = (float8){};
    float m = -INFINITY, ls = 0.0f;                                      // running max (log2 units) and this half's partial sum

    const int qb = pos0 + tq * BQ - kstart;                              // dist of (block row 0, key 0)
    const int qw = qb + w * 16;                                          // dist of (wave row 0, key 0)
    const int rlast = min(BQ - 1, T - 1 - tq * BQ);
    const int hi = min(qb + rlast + 1, N);
    int start = 0;
    if (SWA) { start = max(qb - (WIN - 1), 0); start = (start / BN) * BN; }
    const float sc = scale * LOG2E;
    const _Float16* kb = K + (size_t)kvh * N * HD;
    const _Float16* vb = V + (size_t)kvh * N * HD;
    float* bw = band[w];
    const bool wlive = i0 < T;
    constexpr int KQ = BN * HD / 8 / NT;                                 // uint4s of K per thread and tile
    uint4 kn[KQ];                                                        // the next K tile, loaded during the current one
    auto load_k = [&](int jb) {
        #pragma unroll
        for (int q = 0; q < KQ; q++) {
            const int it = t + q * NT, j = jb + it / (HD / 8);
            kn[q] = j < N ? *reinterpret_cast<const uint4*>(kb + (size_t)j * HD + (it % (HD / 8)) * 8) : make_uint4(0, 0, 0, 0);
        }
    };
    load_k(start);

    for (int j0 = start; j0 < hi; j0 += BN) {
        __syncthreads();                                                 // previous tile's ks / vt reads are done
        #pragma unroll
        for (int q = 0; q < KQ; q++) {
            const int it = t + q * NT;
            *reinterpret_cast<uint4*>(ks + prow(it / (HD / 8)) * LDK + (it % (HD / 8)) * 8) = kn[q];
        }
        if (j0 + BN < hi) load_k(j0 + BN);
        #pragma unroll
        for (int q = 0; q < BN * HD / 16 / NT; q++) {                    // V^T: two keys per item, written as 8 packed key pairs (u32) per 8 head dims
            int it = t + q * NT, kp = it % (BN / 2), c8 = it / (BN / 2);
            int j = j0 + 2 * kp;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = make_uint4(0, 0, 0, 0);
            if (j < N) v0 = *reinterpret_cast<const uint4*>(vb + (size_t)j * HD + c8 * 8);
            if (j + 1 < N) v1 = *reinterpret_cast<const uint4*>(vb + (size_t)(j + 1) * HD + c8 * 8);
            const _Float16* a = reinterpret_cast<const _Float16*>(&v0);
            const _Float16* b = reinterpret_cast<const _Float16*>(&v1);
            #pragma unroll
            for (int e = 0; e < 8; e++) {
                half2_t pr = {a[e], b[e]};
                *reinterpret_cast<half2_t*>(vt + prow(c8 * 8 + e) * LDV + 2 * kp) = pr;
            }
        }
        const int dmin = qw - j0 - (BN - 1), dmax = qw + 15 - j0;        // dist range of the wave's (row, key) pairs in this tile
        const bool skip = !wlive || dmax < 0 || (SWA && dmin >= WIN);
        const bool masked = dmin < 0 || (SWA && dmax >= WIN) || j0 + BN > N || i0 + 16 > T;
        const bool banded = EXT > 0 && dmin < EXT;
        if (!skip && banded) {                                           // band^T[m, r] = tbl[:, dmin + m] . R[r, :], m in 0 .. 47 (dist = dmin + m)
            half16 rhi, rlo;
            #pragma unroll
            for (int k4 = 0; k4 < RK / 4; k4++) {
                float4 v4 = qv ? reinterpret_cast<const float4*>(rrow)[k4] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int e = 0; e < 4; e++) { const _Float16 h = (_Float16)vv[e]; rhi[4 * k4 + e] = h; rlo[4 * k4 + e] = (_Float16)(vv[e] - (float)h); }
            }
            #pragma unroll
            for (int mt = 0; mt < NB / 16; mt++) {
                const int dd = dmin + mt * 16 + ar;
                half16 bhi = {}, blo = {};
                if (dd >= 0 && dd < EXT) {
                    bhi = *reinterpret_cast<const half16*>(TBH + (size_t)dd * RK);
                    blo = *reinterpret_cast<const half16*>(TBH + ((size_t)EXT + dd) * RK);
                }
                float8 bc = wmma(bhi, rhi, (float8){});
                bc = wmma(blo, rhi, bc);
                bc = wmma(bhi, rlo, bc);
                float4* dst = reinterpret_cast<float4*>(bw + l16 * LDB + mt * 16 + hr * 8);
                dst[0] = (float4){bc[0], bc[1], bc[2], bc[3]};
                dst[1] = (float4){bc[4], bc[5], bc[6], bc[7]};
            }
        }
        __syncthreads();                                                 // ks / vt ready (the band rows are per wave and per lane-row: written and read by the same wave)
        if (skip) continue;

        float8 s[BN / 16];                                               // S^T tiles: column = query row, element i = key c * 16 + 8 * hr + i
        #pragma unroll
        for (int c = 0; c < BN / 16; c++) {
            s[c] = (float8){};
            #pragma unroll
            for (int kk = 0; kk < HD / 16; kk++) {
                half16 a = *reinterpret_cast<const half16*>(ks + (c * 16 + l16) * LDK + kk * 16);
                s[c] = wmma(a, qf[kk], s[c]);
            }
        }
        float mx = -INFINITY;
        #pragma unroll
        for (int c = 0; c < BN / 16; c++) {
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                const int jj = c * 16 + hr * 8 + i;
                float v = s[c][i] * sc;
                if (banded) {
                    const int bm = l16 - jj + (BN - 1);                  // band column of (row l16, key jj): dist = dmin + bm
                    v = fmaf(bw[l16 * LDB + bm], LOG2E, v);              // dists >= EXT or < 0 read a zero band (zero table rows)
                }
                if (masked) {
                    const int dist = qw + l16 - j0 - jj;
                    const bool ok = qv && (j0 + jj < N) && dist >= 0 && (!SWA || dist < WIN);
                    v = ok ? v : -INFINITY;
                }
                s[c][i] = v;
                mx = fmaxf(mx, v);
            }
        }
        mx = fmaxf(mx, xswap(mx));
        if (__builtin_amdgcn_ballot_w32(mx > m)) {                       // some row's max moved: rescale (wave-uniform skip when none did)
            const float mn = fmaxf(m, mx);
            const float al = mn == m ? 1.0f : __builtin_amdgcn_exp2f(m - mn);
            ls *= al;
            #pragma unroll
            for (int c = 0; c < HD / 16; c++) o[c] *= al;
            m = mn;
        }
        const float mu = m == -INFINITY ? 0.0f : m;
        #pragma unroll
        for (int c = 0; c < BN / 16; c++) {
            int own[4];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const float p0 = __builtin_amdgcn_exp2f(s[c][2 * i] - mu), p1 = __builtin_amdgcn_exp2f(s[c][2 * i + 1] - mu);
                ls += p0 + p1;
                half2_t pr = {(_Float16)p0, (_Float16)p1};
                own[i] = __builtin_bit_cast(int, pr);
            }
            int8v pb;                                                    // B operand of O^T += V^T . P^T: keys c * 16 + 0 .. 15 of this query row
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                const int oth = xswapi(own[i]);
                pb[i] = hr ? oth : own[i];
                pb[4 + i] = hr ? own[i] : oth;
            }
            const half16 pf = __builtin_bit_cast(half16, pb);
            #pragma unroll
            for (int cc = 0; cc < HD / 16; cc++) {
                half16 a = *reinterpret_cast<const half16*>(vt + (cc * 16 + l16) * LDV + c * 16);
                o[cc] = wmma(a, pf, o[cc]);
            }
        }
    }

    const float sum = ls + xswap(ls);
    if (!qv) return;
    const float sk = SINK[(size_t)qrow * NH + head] * LOG2E;
    const float M = fmaxf(m, sk);
    const float wgt = exp2f(m - M);
    const float den = sum * wgt + exp2f(sk - M);
    const float f = wgt / den;
    float* op = OUT + ((size_t)qrow * NH + head) * HD + hr * 8;
    #pragma unroll
    for (int c = 0; c < HD / 16; c++) {
        float4* d = reinterpret_cast<float4*>(op + c * 16);
        d[0] = (float4){o[c][0] * f, o[c][1] * f, o[c][2] * f, o[c][3] * f};
        d[1] = (float4){o[c][4] * f, o[c][5] * f, o[c][6] * f, o[c][7] * f};
    }
}

extern "C" {
int attn_pf_lr_api() { return 2; }       // 2: the table comes split fp16 hi / lo [2, EXT, 16]
// q [T, NH, 128] fp16, k / v [NKV, N, 128] fp16, R [T, NH, 16] fp32, tbh [2, EXT, 16] fp16 (the rank-16 table transposed, split hi = fp16(tbl), lo = fp16(tbl - hi)),
// sinks [T, NH] fp32 -> out [T, NH, 128] fp32
int attn_pf_lr_launch(const void* q, const void* k, const void* v, const void* R, const void* tbh, const void* sinks, void* out,
                      int T, int N, int pos0, int kstart, float scale, int NH, int NKV, int WIN, int EXT, int SWA, void* stream)
{
    if (T <= 0) return 0;
    if (NKV <= 0 || NH % NKV) return -1;
    dim3 g(NH, (T + BQ - 1) / BQ);
    attn_pf_lr_k<<<g, NT, 0, (hipStream_t)stream>>>((const _Float16*)q, (const _Float16*)k, (const _Float16*)v, (const float*)R, (const _Float16*)tbh,
                                                    (const float*)sinks, (float*)out, T, N, pos0, kstart, scale, NH, NKV, WIN, EXT, SWA);
    return 0;
}
}
