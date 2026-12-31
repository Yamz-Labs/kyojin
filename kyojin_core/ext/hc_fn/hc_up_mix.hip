// Hyper-connection prefill: up projection fused with the stream combine, hand-written for gfx11.5 WMMA f16 (wave32).
//   g = t (R x RANK) . up^T (HS*DD x RANK), fp32 accumulate (g never written)
//   mixed[r, d] = inv_hc * sum_h sigmoid(g[r, h*DD + d]) * (x[r, h, d] * rs[r*HS + h] * nw[h*DD + d])
// Ported from the Kyojin V1 gr_g2s kernel (exllamav3/modules/gr_fn/gr_mix.hip, same author); the epilogue recomputes the normed
// stream from x, the per-row rms factor and (1 + norm weight) in fp32 like the Triton combine it replaces, and keeps g in fp32.
// WG tile BM = 32 * MW rows x (4 streams x 32 d); 2 * MW waves = MW (32 rows each) x 2 (16 d each); the bits do not depend on MW / KS; a wave owns the 4 stream tiles of its
// (rows, d) block, so the mean over streams stays in registers. Both operands staged through LDS, two stages in flight.
// Fragment layout (gfx1151): A: lane l, elem r -> A[l & 15][r]; B: lane l, elem r -> B[r][l & 15]; C: lane l, reg r -> C[2r + (l >> 4)][l & 15]
// Memory safety: rows are clamped to R - 1 on load (RCL), stores are guarded by row < R; DD % 32 == 0 and RANK % 64 == 0 are asserted.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 half_t;
typedef uint32_t v4u __attribute__((ext_vector_type(4)));
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

#ifndef DD
#define DD 2560
#endif
#ifndef RANK
#define RANK 320
#endif
#define HS 4
#ifndef MW
#define MW 4                 // waves over the rows: few rows leave the waves of a tall tile without work while its LDS keeps other blocks off the unit
#endif
#ifndef KS
#define KS 32
#endif
#define BM (32 * MW)
#define NTH (64 * MW)
#define IA (BM * KS / 8 / NTH)      // 16-byte items per thread and stage, A tile
#define IB (128 * KS / 8 / NTH)     // B tile
#define NS (RANK / KS)
#define LDK (KS + 8)
#ifndef NBUF
#define NBUF 2               // LDS tile buffers: 2 = double buffer, 1 = single buffer (2 blocks per CU) with two barriers per stage
#endif
#define SA_ELEMS (BM * LDK)
#define SB_ELEMS (128 * LDK)
static_assert(DD % 32 == 0, "DD % 32");
static_assert(RANK % (NBUF * KS) == 0 && IA * NTH * 8 == BM * KS && IB * NTH * 8 == 128 * KS, "RANK % (NBUF * KS), tile");

#define LD_R(idx_) ((idx_) / (KS / 8))
#define LD_C(idx_) (((idx_) % (KS / 8)) * 8)
#define LAI(row_, col_) ((row_) * LDK + (col_))
#define UROW(row_, db_) ((((row_) >> 5) * DD) + (db_) * 32 + ((row_) & 31))   // up row of B-tile row: stream row / 32, d = db * 32 + row % 32
#define RCL(r_, R_) min((r_), (R_) - 1)
#define IX_T(r_, k_) (((int64_t) (r_)) * RANK + (k_))
#define IX_U(n_, k_) (((int64_t) (n_)) * RANK + (k_))
#define IX_X(r_, h_, d_) ((((int64_t) (r_)) * HS + (h_)) * DD + (d_))
#define IX_MX(r_, d_) (((int64_t) (r_)) * DD + (d_))

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }

__device__ __forceinline__ v16h ldl16(const half_t* base, int off)     // 16 halves from LDS
{
    const uint4* p = (const uint4*) (base + off);
    uint4 x = p[0], y = p[1];
    typedef uint32_t v8u __attribute__((ext_vector_type(8)));
    v8u r = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    return __builtin_bit_cast(v16h, r);
}

extern "C" __global__ __launch_bounds__(NTH) void hc_up_mix(const half_t* __restrict__ T, const half_t* __restrict__ U,
                                                             const half_t* __restrict__ X, const float* __restrict__ RS,
                                                             const float* __restrict__ NW, half_t* __restrict__ MX, int R, float inv_hc)
{
    __shared__ __attribute__((aligned(16))) half_t sA[NBUF][SA_ELEMS];
    __shared__ __attribute__((aligned(16))) half_t sB[NBUF][SB_ELEMS];
    const int tid = threadIdx.x, wv = tid >> 5, lane = tid & 31, ll = lane & 15, half = lane >> 4;
    const int wm = wv & (MW - 1), wd = wv / MW;
    const int dblk = blockIdx.x, m0 = blockIdx.y * BM;
    v8f acc[2][HS];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int h = 0; h < HS; ++h) acc[mi][h] = (v8f) {0, 0, 0, 0, 0, 0, 0, 0};
    v4u ra[IA], rb[IB];
#if NBUF == 2
    v4u qa[IA], qb[IB];
#endif
    #define GLOAD(RA_, RB_, s_) do { const int kk_ = (s_) * KS; \
        _Pragma("unroll") for (int i_ = 0; i_ < IA; ++i_) { const int idx = tid + NTH * i_; RA_[i_] = *(const v4u*) (T + IX_T(RCL(m0 + LD_R(idx), R), kk_ + LD_C(idx))); } \
        _Pragma("unroll") for (int i_ = 0; i_ < IB; ++i_) { const int idx = tid + NTH * i_; RB_[i_] = *(const v4u*) (U + IX_U(UROW(LD_R(idx), dblk), kk_ + LD_C(idx))); } } while (0)
    #define GSTORE(RA_, RB_, buf_) do { \
        _Pragma("unroll") for (int i_ = 0; i_ < IA; ++i_) { const int idx = tid + NTH * i_; *(v4u*) (&sA[buf_][LAI(LD_R(idx), LD_C(idx))]) = RA_[i_]; } \
        _Pragma("unroll") for (int i_ = 0; i_ < IB; ++i_) { const int idx = tid + NTH * i_; *(v4u*) (&sB[buf_][LAI(LD_R(idx), LD_C(idx))]) = RB_[i_]; } } while (0)
    #define GCOMPUTE(cur_) do { \
        _Pragma("unroll") for (int ks = 0; ks < KS / 16; ++ks) { \
            v16h a[2]; \
            _Pragma("unroll") for (int mi = 0; mi < 2; ++mi) a[mi] = ldl16(sA[cur_], LAI(32 * wm + 16 * mi + ll, 16 * ks)); \
            _Pragma("unroll") for (int h = 0; h < HS; ++h) { \
                v16h b = ldl16(sB[cur_], LAI(32 * h + 16 * wd + ll, 16 * ks)); \
                _Pragma("unroll") for (int mi = 0; mi < 2; ++mi) acc[mi][h] = wmma(a[mi], b, acc[mi][h]); } } } while (0)
#if NBUF == 2
    GLOAD(ra, rb, 0);
    GLOAD(qa, qb, 1);
    GSTORE(ra, rb, 0);
    __syncthreads();
    for (int s = 0; s < NS; s += 2)
    {
        if (s + 2 < NS) GLOAD(ra, rb, s + 2);
        GCOMPUTE(0);
        GSTORE(qa, qb, 1);
        __syncthreads();
        if (s + 3 < NS) GLOAD(qa, qb, s + 3);
        GCOMPUTE(1);
        if (s + 2 < NS) GSTORE(ra, rb, 0);
        __syncthreads();
    }
#else
    GLOAD(ra, rb, 0);
    GSTORE(ra, rb, 0);
    __syncthreads();
    for (int s = 0; s < NS; ++s)
    {
        if (s + 1 < NS) GLOAD(ra, rb, s + 1);
        GCOMPUTE(0);
        __syncthreads();
        if (s + 1 < NS) GSTORE(ra, rb, 0);
        __syncthreads();
    }
#endif
    const int d = dblk * 32 + 16 * wd + ll;
    float nw[HS];
    #pragma unroll
    for (int h = 0; h < HS; ++h) nw[h] = NW[h * DD + d];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int r = 0; r < 8; ++r)
        {
            const int row = m0 + 32 * wm + 16 * mi + 2 * r + half;
            const int rowc = RCL(row, R);
            float a = 0.0f;
            #pragma unroll
            for (int h = 0; h < HS; ++h)
            {
                const float xn = ((float) X[IX_X(rowc, h, d)] * RS[(int64_t) rowc * HS + h]) * nw[h];
                a += (1.0f / (1.0f + expf(-acc[mi][h][r]))) * xn;
            }
            if (row < R) MX[IX_MX(row, d)] = (_Float16) (a * inv_hc);
        }
}
