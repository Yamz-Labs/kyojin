// SPDX-License-Identifier: MIT
// Few-row product on stored quantized weights: y [M, N] = gs * x [M, K] @ W [N, K]^T for M = 1..64 rows, one source for nvcc (sm_80+ tensor cores)
// and hipcc (gfx11 WMMA, wave32). One pass over the packed weights serves up to BM rows, so the time follows the weight bytes, not M. The weight format is
// ROWS_FMT, a reader of weight_readers.cuh (one library per format); nothing below knows it.
//
// A block owns 16 * NT * WC weight rows and BM activation rows; WS warps split K and add their fp32 partials through shared memory. The weight rows are
// the 16-row operand of the matrix instruction: a lane reads whole stored words of its rows, and k is permuted (Reader::pos) so that these words are the
// operand (the activations are read in the same order, no copy of them). The weights are the bits of the dequantized fp16 matrix, the sums are fp32: that
// matrix's product without the matrix. A row gets the same bits at any M (the sum order depends on N and K only).
#include "rows_tile.cuh"
#include "expert_act.cuh"
#include "expert_plan.cuh"

namespace {

constexpr int MAX_M = ROWS_FMT == EX3 ? 1024 : 64;      // rows of a launch: past 64 the callers of the other formats have their own products

// WS warps along k, and they take its windows in turn: the 256 bytes of a row that four windows hold leave the memory together. A quarter of k for each warp reads
// 64 bytes at four far places instead: NVFP4, 8 rows, us before -> now, sm_86 (859 GB/s: 174 and 87) 6656 x 39936 326 -> 186, 19968 x 6656 179 -> 97; gfx1151
// 19968 x 6656 608 -> 413, Q2_K 502 -> 296. A warp holds NT x 16 weight rows, a block WC such columns (they read the same activations through the L1); routed
// experts always have two, the gate rows and the up rows.
constexpr int WS = 4, EXPERT_WC = 2;
// routed experts of these readers keep a quarter of K for each warp: sm_86, us, 128 experts top 8, 8 | 16 rows, quarters / in turn: Q5_K 306/325 | 480/513,
// IQ2_S 217/225 | 487/484, IQ1_M 212/203 | 350/366, Q3_K 64 rows 926/974; IQ4_XS gains (1 row 65/56, 64 rows 799/755)
#if defined(USE_ROCM)
// gfx1151, 8 rows, 32 experts top 4: Q4_K 719/787, Q6_K 1344/1481, Q8_0 1318/1369; NVFP4 gains (1060/996), IQ4_XS too (16 rows 1228/944); 128 experts top 8, 16 rows IQ3_S 1694/1881
constexpr bool EXPERT_TURNS = !(ROWS_FMT == Q3K || ROWS_FMT == Q5K || ROWS_FMT == IQ2S || ROWS_FMT == IQ1M || ROWS_FMT == Q4K || ROWS_FMT == Q6K || ROWS_FMT == Q80 ||
                                ROWS_FMT == IQ3XXS || ROWS_FMT == IQ3S);
#else
constexpr bool EXPERT_TURNS = !(ROWS_FMT == Q3K || ROWS_FMT == Q5K || ROWS_FMT == IQ2S || ROWS_FMT == IQ1M);
#endif
#if defined(USE_ROCM)
constexpr bool STAGGER = ROWS_FMT == NV4 || ROWS_FMT == MX4;
#else
constexpr bool STAGGER = false;
#endif
// one-scale Q4_K, 2048 columns: the quarters stay ahead there. sm_86, 2048 x 5120, 12 | 16 rows, us, quarters / in turn: 13.6/14.2 | 14.1/15.2, but 4096 x 6656 36.2/26.3 | 37.6/26.0
constexpr bool NARROW_QUARTERS = ROWS_FMT == Q4U;
#ifndef ROWS_WORDS
#define ROWS_WORDS 9
#endif
// a reader of many stored words next to 4 row tiles takes one weight tile: two spill
template <int MT> struct WeightTiles { static constexpr int N = MT == 4 && sizeof(Rd) > 4 * ROWS_WORDS ? 1 : 2; };
#if defined(USE_ROCM)
// gfx1151, us with 1 | 2 columns: up to 16 rows 5120 x 17408 Q4_K 325 | 305, IQ4_XS 334 | 311, 19968 x 6656 NVFP4 413 | 422, Q2_K 296 | 325; 32 rows 19968 x 6656 NVFP4 490 | 617
template <int MT> struct Columns { static constexpr int N = MT == 1 && sizeof(Rd) > 20 ? 2 : 1; };
#else
// sm_86, us with 1 | 2 columns: 8 rows 19968 x 6656 NVFP4 97 | 113, 16 rows 108 | 159; 32 rows 217 | 208, 64 rows 392 | 298
template <int MT> struct Columns { static constexpr int N = MT == 4 ? 2 : 1; };
#endif

// the partial sums of the WS parts of K (window w belongs to part w % WS), in pairs
template <int L> FR_FN float part_sum(const float (*red)[L], int i) { return (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]); }

// one warp's share of k: 16 * NT weight rows from n0 on, against the activation rows whose lane pointers are xr
template <bool TURNS = true, int NT, int MT>
FR_FN void share(Tile::Acc (&acc)[NT][MT], const Mat& W, int n0, const u16* const (&xr)[MT], int warp, int lane)
{
    const int nw = W.K / WIN, step = TURNS ? WS : 1, start = TURNS ? warp : warp * nw / WS, end = TURNS ? nw : (warp + 1) * nw / WS;
    const int turns = (end - start + step - 1) / step;
    // a row without block headers is 2^n bytes for K = 2^n: gfx1151 has all rows of a block on one memory channel then. Its blocks start at different windows: NVFP4,
    // 8 rows, us, 2048 x 5120 99 -> 39, 5120 x 17408 325 -> 269
    int w = STAGGER ? (n0 >> 5) % max(turns, 1) * step + start : start;
    // a block of 64 weight rows: its second 32 rows are one window ahead, the order a block of 32 rows starting there has, so a row has the same bits in both
    constexpr int LO = STAGGER && NT == 4 ? 2 : NT;
    // windows on their way while the matrix unit works: two for the one-tile block, else one
    constexpr int AHEAD = STAGGER && MT == 1 && NT == 1 ? 2 : 1;
    Tile::Wt wt[NT], wn[AHEAD][NT];
    Tile::Xt xt[MT], xn[AHEAD][MT];
    FR_ALL
    for (int i = 0; i < MT; i++)
        FR_ALL
        for (int j = 0; j < NT; j++) acc[j][i].zero();
    const auto after = [&](int k) { return STAGGER && k + step >= start + turns * step ? start : k + step; };
    auto load = [&](int a, int k) {
        FR_ALL
        for (int j = 0; j < NT; j++) wn[a][j].load(W, n0 + 16 * j, j < LO ? k : after(k), lane);
        FR_ALL
        for (int i = 0; i < MT; i++) xn[a][i].load(xr[i], k, lane);
    };
    if (w < end) load(0, w);
    if constexpr (AHEAD == 2) if (turns > 1) load(1, after(w));
    for (int left = turns; STAGGER ? left > 0 : w < end; left--) {
        FR_ALL
        for (int j = 0; j < NT; j++) wt[j] = wn[0][j];
        FR_ALL
        for (int i = 0; i < MT; i++) xt[i] = xn[0][i];
        const int next = after(w);
        if constexpr (AHEAD == 2) {
            FR_ALL
            for (int j = 0; j < NT; j++) wn[0][j] = wn[1][j];
            FR_ALL
            for (int i = 0; i < MT; i++) xn[0][i] = xn[1][i];
            if (left > 2) load(1, after(next));
        } else if (STAGGER ? left > 1 || LO < NT : next < end) load(0, next);
#if defined(USE_ROCM)
        FR_ALL
        for (int t = 0; t < 4; t++) {
            Tile::Wf a[NT];
            FR_ALL
            for (int j = 0; j < NT; j++) wt[j].step(W, j < LO ? w : next, t, lane, a[j]);
            FR_ALL
            for (int i = 0; i < MT; i++) {
                Tile::Xf b;
                xt[i].step(t, lane, b);
                FR_ALL
                for (int j = 0; j < LO; j++) acc[j][i].mma(a[j], b);
                if constexpr (LO < NT) {
                    xn[0][i].step(t, lane, b);
                    FR_ALL
                    for (int j = LO; j < NT; j++) acc[j][i].mma(a[j], b);
                }
            }
        }
#else
        FR_ALL
        for (int j = 0; j < NT; j++) {
            FR_ALL
            for (int i = 0; i < 4; i++) {
                u32 d[2][4];
                wt[j].run(W, w, i, lane, d);
                FR_ALL
                for (int e = 0; e < 2; e++) {
                    const Tile::Wf a = {{d[0][2 * e], d[1][2 * e], d[0][2 * e + 1], d[1][2 * e + 1]}};
                    FR_ALL
                    for (int c = 0; c < MT; c++) acc[j][c].mma(a, xt[c].step(2 * i + e));
                }
            }
        }
#endif
        w = next;
    }
}

template <int MT, int NT, int WC>
__global__ void __launch_bounds__(WC * WS * 32) fp4_rows_k(const u16* __restrict__ x, const Mat W, const Out y, int M, int ldx, int ldy)
{
    constexpr int XR = Tile::XR, BM = MT * XR;
    __shared__ float reds[WC][WS][16 * BM];
    const int groups = (M + BM - 1) / BM, m0 = (blockIdx.x % groups) * BM, wc = (threadIdx.x >> 5) % WC;      // blocks on the same weights are neighbours
    const int n0 = ((blockIdx.x / groups) * WC + wc) * 16 * NT;
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) / WC, tid = warp * 32 + lane;
    float (*red)[16 * BM] = reds[wc];
    Tile::Acc acc[NT][MT];
    const u16* xr[MT];
    FR_ALL
    for (int i = 0; i < MT; i++) xr[i] = x + (size_t)min(m0 + i * XR + Tile::Xt::row(lane), M - 1) * ldx;
    if (NARROW_QUARTERS && W.K <= 2048) share<false>(acc, W, n0, xr, warp, lane);
    else share<true>(acc, W, n0, xr, warp, lane);
    FR_ALL
    for (int j = 0; j < NT; j++) {
        FR_ALL
        for (int i = 0; i < MT; i++) acc[j][i].put(red[warp] + i * XR, BM, lane);
        __syncthreads();
        for (int c = tid; c < 16 * BM; c += WS * 32) {
            const int n = n0 + 16 * j + c / BM, m = m0 + c % BM;
            if (n >= W.N || m >= M) continue;
            y.put((size_t)m * ldy + n, part_sum(red, c) * W.gs);
        }
        __syncthreads();
    }
}

#if !defined(USE_ROCM)
int compute_units()
{
    static const int units = [] { int d = 0, n = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d); return n; }();
    return units;
}

// More rows: the activations are what a block reads most, so its warps share one copy of them in shared memory (two windows, a load is one lane's own 16 bytes of
// it: no bank conflict) and every warp has its own 16 weight rows, decoded once for the MT activation tiles. WC weight tiles, SG groups of WC warps on their own
// parts of K. MT is any count of 8-row tiles (the warps share the MT * 4 loads of them as evenly as they divide); SG = 2 holds 64 KiB past MT = 6: not built.
// A tile keeps one sum per part of K, so a row has the bits fp4_rows_k gives it.
template <int MT, int WC, int SG>
__global__ void __launch_bounds__(WC * SG * 32) fp4_rows_wide_k(const u16* __restrict__ x, const Mat W, const Out y, int M, int ldx, int ldy)
{
    constexpr int XR = Tile::XR, OWN = (MT * 4 + WC - 1) / WC, PARTS = WS / SG;      // warp wc loads OWN of the MT * 4 activation quarters, the last warps what is left
    __shared__ uint4 xs[SG][2][MT * 4][32];
    const int groups = (M + MT * XR - 1) / (MT * XR), m0 = (blockIdx.x % groups) * MT * XR;
    const int lane = threadIdx.x & 31, wc = (threadIdx.x >> 5) % WC, sg = (threadIdx.x >> 5) / WC, n0 = ((blockIdx.x / groups) * WC + wc) * 16, nw = W.K / WIN;
    Tile::Acc acc[PARTS][MT], sum[MT];
    FR_ALL
    for (int p = 0; p < PARTS; p++)
        FR_ALL
        for (int i = 0; i < MT; i++) acc[p][i].zero();
    const u16* xr[OWN];
    FR_ALL
    for (int o = 0; o < OWN; o++) xr[o] = x + (size_t)min(m0 + (wc * OWN + o) / 4 * XR + Tile::Xt::row(lane), M - 1) * ldx;
    Tile::Wt wt, wn;
    uint4 xn[OWN];
    auto load = [&](int w) {
        if (w < 0) return;
        wn.load(W, n0, w, lane);
        FR_ALL
        for (int o = 0; o < OWN; o++)
            if (MT * 4 % WC == 0 || wc * OWN + o < MT * 4) xn[o] = gather<Rd>(xr[o], CH * w + (lane & 3), (wc * OWN + o) & 3, 0);
    };
    auto window = [&](int w, int next, int turn, Tile::Acc (&to)[MT]) {
        uint4 (*xw)[32] = xs[sg][turn & 1];
        FR_ALL
        for (int o = 0; o < OWN; o++)
            if (MT * 4 % WC == 0 || wc * OWN + o < MT * 4) xw[wc * OWN + o][lane] = xn[o];
        wt = wn;
        load(next);
        __syncthreads();
        if (w < 0) return;
        FR_ALL
        for (int r = 0; r < 4; r++) {
            uint4 v[MT];
            FR_ALL
            for (int c = 0; c < MT; c++) v[c] = xw[4 * c + r][lane];
            u32 d[2][4];
            wt.run(W, w, r, lane, d);
            FR_ALL
            for (int e = 0; e < 2; e++) {
                const Tile::Wf a = {{d[0][2 * e], d[1][2 * e], d[0][2 * e + 1], d[1][2 * e + 1]}};
                FR_ALL
                for (int c = 0; c < MT; c++) to[c].mma(a, e ? Tile::Xf{{v[c].z, v[c].w}} : Tile::Xf{{v[c].x, v[c].y}});
            }
        }
    };
    const int first = sg * PARTS, turns = (nw + WS - 1) / WS;      // this warp takes the parts first .. first + PARTS - 1; every warp of a block turns as often
    const bool q = NARROW_QUARTERS && W.K <= 2048;         // the order of share(): a row has the same bits at every row count
    const int stride = q ? 1 : WS;
    int from[PARTS], end[PARTS];
    FR_ALL
    for (int p = 0; p < PARTS; p++) from[p] = q ? (first + p) * nw / WS : first + p, end[p] = q ? (first + p + 1) * nw / WS : nw;
    // window of turn t of this warp's part p, -1 past its end
    auto at = [&](int p, int t) {
        const int w = from[p] + stride * t;
        return w < end[p] ? w : -1;
    };
    load(at(0, 0));
    for (int t = 0; t < turns; t++)
        FR_ALL
        for (int p = 0; p < PARTS; p++) window(at(p, t), p + 1 < PARTS ? at(p + 1, t) : at(0, t + 1), p, acc[p % PARTS]);
    FR_ALL
    for (int c = 0; c < MT; c++)
        FR_ALL
        for (int k = 0; k < 4; k++) {                      // part_sum's order
            auto f = [&](int p) { return acc[p % PARTS][c].f[k]; };
            sum[c].f[k] = PARTS == 2 ? f(0) + f(1) : (f(0) + f(1)) + (f(2) + f(3));
        }
    float4 (*half)[32] = reinterpret_cast<float4 (*)[32]>(&xs[0][0][0]);
    if (SG == 2) {
        __syncthreads();
        FR_ALL
        for (int c = 0; c < MT && sg; c++) half[wc * MT + c][lane] = make_float4(sum[c].f[0], sum[c].f[1], sum[c].f[2], sum[c].f[3]);
        __syncthreads();
        if (sg) return;
    }
    FR_ALL
    for (int c = 0; c < MT; c++) {
        const float4 o = SG == 2 ? half[wc * MT + c][lane] : make_float4(0.f, 0.f, 0.f, 0.f);
        const float h[4] = {o.x, o.y, o.z, o.w};
        FR_ALL
        for (int k = 0; k < 4; k++) {
            const int n = n0 + (lane >> 2) + 8 * (k >> 1), m = m0 + c * XR + 2 * (lane & 3) + (k & 1);
            if (n < W.N && m < M) y.put((size_t)m * ldy + n, (SG == 2 ? sum[c].f[k] + h[k] : sum[c].f[k]) * W.gs);
        }
    }
}

template <int MT, int WC, int SG>
int launch_wide(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    const dim3 g((W.N + 16 * WC - 1) / (16 * WC) * ((M + MT * Tile::XR - 1) / (MT * Tile::XR)));
    fp4_rows_wide_k<MT, WC, SG><<<g, WC * SG * 32, 0, st>>>(x, W, y, M, ldx, ldy);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}

// Past 16 rows, from 48 weight rows a compute unit: row tiles for the rows asked, no more, and one read of the weights at any count.
// A unit works through (waves of blocks) x (weight tiles of a block), so the block is 6, 7 or 8 tiles, whichever makes that least: the widest among equals, and 8
// from three waves on. Two groups of warps on K (readers of few registers) where one leaves a unit waiting for the memory: 3 row tiles (too little arithmetic
// for a window to arrive behind it), blocks under 8 warps that all run at once, or long rows.
// sm_86 (82 units), NVFP4, us before -> with it, N x K, rows of a launch:
//   6656 x 19968   24 rows 166 -> 124   32: 174 -> 147   40: 251 -> 178   64: 302 -> 271
//   8704 x 6656    40 rows 123 -> 75    48: 126 -> 89    64: 144 -> 101
//   39936 x 6656   40 rows 407 -> 301   48: 409 -> 348   (64 rows: the launch it had)
//   4096 x 6656    24 rows 47 -> 34     40: 61 -> 49     (under 64 weight rows a unit: 17..48 rows only, past them two reads stay ahead)
// The other formats of this file, 40 rows: 0.53-0.87 x on the first three shapes. Gives -1 where the launches below keep the shape.
template <int MT, int SG>
int launch_cols(int wc, const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    return wc == 6 ? launch_wide<MT, 6, SG>(x, W, y, M, ldx, ldy, st) : wc == 7 ? launch_wide<MT, 7, SG>(x, W, y, M, ldx, ldy, st) : launch_wide<MT, 8, SG>(x, W, y, M, ldx, ldy, st);
}

int block_rows(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st, int units)
{
    constexpr bool wide_reader = sizeof(Rd) > 4 * ROWS_WORDS;            // two groups of warps beside its registers spill: one group, from 4 row tiles
    const int mt = max((M + Tile::XR - 1) / Tile::XR, wide_reader ? 4 : 3);
    constexpr bool float4bit = ROWS_FMT == NV4 || ROWS_FMT == MX4;
    // readers of 48 and 56 bytes keep the launches below on their last row tiles: 8 x 17408 x 5120 Q3_K Q5_K 1.15-1.19 x slower, Q6_K 56 and 64 rows 1.08 x
    if (W.N < 48 * units || (sizeof(Rd) > 40 && mt > (sizeof(Rd) > 48 ? 6 : 7))) return -1;
    if (W.N < 64 * units)                                            // too few rows to give 6 tiles to every unit
        return wide_reader || (mt < 5 && !float4bit) ? -1 : mt == 3 ? launch_wide<3, 5, 2>(x, W, y, M, ldx, ldy, st) : mt == 4 ? launch_wide<4, 5, 2>(x, W, y, M, ldx, ldy, st)
             : mt == 5 ? launch_wide<5, 4, 1>(x, W, y, M, ldx, ldy, st) : mt == 6 ? launch_wide<6, 4, 1>(x, W, y, M, ldx, ldy, st) : -1;
    auto waves = [&](int wc) { return ((W.N + 16 * wc - 1) / (16 * wc) + units - 1) / units; };
    int wc = 8;
    for (int c = 7; c >= 6 && waves(8) <= 2; c--)
        if (waves(c) * c < waves(wc) * wc) wc = c;
    const bool two = !wide_reader && (mt == 3 || (wc < 8 && waves(wc) == 1) || W.K >= 16384);
    switch (mt) {
    case 3: return launch_cols<3, 2>(wc, x, W, y, M, ldx, ldy, st);
    case 4: return two ? launch_cols<4, 2>(wc, x, W, y, M, ldx, ldy, st) : launch_cols<4, 1>(wc, x, W, y, M, ldx, ldy, st);
    case 5: return two ? launch_cols<5, 2>(wc, x, W, y, M, ldx, ldy, st) : launch_cols<5, 1>(wc, x, W, y, M, ldx, ldy, st);
    case 6: return two ? launch_cols<6, 2>(wc, x, W, y, M, ldx, ldy, st) : launch_cols<6, 1>(wc, x, W, y, M, ldx, ldy, st);
    case 7: return launch_cols<7, 1>(wc, x, W, y, M, ldx, ldy, st);
    default: return launch_cols<8, 1>(wc, x, W, y, M, ldx, ldy, st);
    }
}
#endif

template <int MT, int NT, int WC>
int launch_tiles(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    constexpr int BM = MT * Tile::XR, BN = 16 * NT * WC;
    const dim3 g((W.N + BN - 1) / BN * ((M + BM - 1) / BM));
    fp4_rows_k<MT, NT, WC><<<g, WC * WS * 32, 0, st>>>(x, W, y, M, ldx, ldy);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}

template <int MT>
int launch(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    // gfx1151, MXFP4, 17-32 rows: blocks of 64 weight rows against 32. us at 32 rows, 6656 x 19968 514 -> 451, 12288 x 3072 135 -> 122, 8192 x 8192 259 -> 249, 19968 x 6656
    // 450 -> 457. NVFP4 keeps 32: -13..-21 % at N = 6656, but +6..+21 % at 8192 x 8192, 12288 x 3072 and 19968 x 6656. 33-64 rows keep 32; up to 16: below
    if constexpr (ROWS_FMT == MX4 && STAGGER && MT == 2) if (W.N >= 4096) return launch_tiles<MT, 4, 1>(x, W, y, M, ldx, ldy, st);   // fewer rows leave compute units idle
    // gfx1151, NVFP4 / MXFP4 up to 16 rows past 6144 weight rows: four columns of one weight tile with two windows in flight, against two columns of two tiles. A block
    // has the same 64 weight rows, a row the same bits. NVFP4, cold, 1 | 8 | 16 rows, N x K, us: 39936 x 6656 733/752/785 -> 679/697/720, 6656 x 4096 96/99/102 ->
    // 85/88/91, 6656 x 12288 290/301/309 -> 228/242/268. With fewer blocks it loses: 3072 x 6656 +18..20 %, 5120 x 6656 +7..20, 6144 x 6656 +2..5
    if constexpr (STAGGER && MT == 1) if (W.N > 6144) return launch_tiles<1, 1, 4>(x, W, y, M, ldx, ldy, st);
    constexpr int NT = WeightTiles<MT>::N;
#if !defined(USE_ROCM)
    // weight rows of the busiest of the compute units, by the weight rows of a block
    const int units = compute_units();
    auto busiest = [&](int bn) { return bn * (((W.N + bn - 1) / bn + units - 1) / units); };
    // up to 8 rows: half blocks where they balance the units and the reader holds many words; us, 6656 x 39936 (31 blocks of 16 weight rows a unit or 16 of 32)
    // IQ4_XS 252 -> 223, Q4_K 230 -> 221; the same work, whole blocks (19968 x 6656 IQ4_XS 130 against 173)
    if constexpr (MT == 1 && sizeof(Rd) > 20) if (busiest(16) < busiest(32)) return launch_tiles<1, 1, 1>(x, W, y, M, ldx, ldy, st);
    // up to 16: two columns read the activations once, one column where that leaves the busiest unit an eighth less work
    if constexpr (MT == 2) return 8 * busiest(32) <= 7 * busiest(64) ? launch_tiles<2, NT, 1>(x, W, y, M, ldx, ldy, st) : launch_tiles<2, NT, 2>(x, W, y, M, ldx, ldy, st);
#endif
    return launch_tiles<MT, NT, Columns<MT>::N>(x, W, y, M, ldx, ldy, st);
}

int rows(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    const int tiles = (min(M, Tile::BM) + Tile::XR - 1) / Tile::XR;
#if !defined(USE_ROCM)
    // us before -> with it at 32 | 64 rows, 5120 x 17408: NVFP4 114 -> 112 | 223 -> 178, Q8_0 160 -> 140 | 362 -> 208, Q6_K 171 -> 162 | 326 -> 212, Q4_K 127 -> 118 |
    // 253 -> 184, Q2_K 112 -> 102 | 234 -> 175. Fewer weight rows than one block per compute unit (5120 of them): the 8 x 1 block loses (a third of the units idle), the
    // 4 x 2 one wins for readers of many words (17408 x 5120, Q6_K 32 rows 441 -> 151, 64 rows 682 -> 269; Q8_0 332 -> 297), not for the others.
    // Trellis readers: from 9 rows at every shape, their two-tile block holds one block a compute unit (16 rows of 4 bits 133 -> 86)
    const int units = compute_units();
    // block-scaled 4-bit floats, 12..16 rows (a verify pass): two row tiles, two K parts a warp. sm_86, NVFP4 12 | 16 rows: 6656 x 39936 218/226 -> 196/205, 5120 x 17408
    // 78/83 -> 75/76, 19968 x 19968 336/345 -> 323/328 us; MXFP4 alike. 9 rows lose on two shapes. From 96 weight rows a unit (below the other wide tiles' 128): K x N
    // 6656 x 8704 54/57 -> 47/48, 19968 x 8192 146/156 -> 137/138, 3584 x 9984 33/35 -> 30/30, 2048 x 8192 20/22 -> 16/17. N = 6656 is even, N <= 4608 loses up to 45 %
    if constexpr (ROWS_FMT == NV4 || ROWS_FMT == MX4) if (M >= 12 && M <= 16 && W.N >= 96 * units) return launch_wide<2, 8, 2>(x, W, y, M, ldx, ldy, st);
    if constexpr (ROWS_FMT != EX3)                  // a trellis takes up to 1024 rows
        if (M > 16) {
            const int r = block_rows(x, W, y, M, ldx, ldy, st, units);
            if (r != -1) return r;
        }
    if (W.N >= 128 * units) {
        if (M > 32) return launch_wide<8, 8, 1>(x, W, y, M, ldx, ldy, st);
        if (M > 16) return launch_wide<4, 8, 1>(x, W, y, M, ldx, ldy, st);
        if constexpr (ROWS_FMT == EX3) if (M > 8) return launch_wide<2, 8, 1>(x, W, y, M, ldx, ldy, st);
    } else {
        if constexpr (sizeof(Rd) >= 4 * ROWS_WORDS) if (M > 32) return launch_wide<4, 4, 2>(x, W, y, M, ldx, ldy, st);
        if constexpr (sizeof(Rd) > 4 * ROWS_WORDS) if (M > 16) return launch_wide<4, 4, 2>(x, W, y, M, ldx, ldy, st);
    }
#endif
    return tiles <= 1 ? launch<1>(x, W, y, M, ldx, ldy, st) : tiles == 2 ? launch<2>(x, W, y, M, ldx, ldy, st) : launch<4>(x, W, y, M, ldx, ldy, st);
}

// ---------------------------------------------------------------------------------------------------------------- routed experts
// expert 0 of a stack, bytes to the next expert, per-expert factor or null; at: address of each expert's rows instead, their scales em bytes behind the codes, or null
struct Stack
{
    Mat W;
    long long eq, em;
    const float* fac;
    const long long* at;
    FR_FN Mat of(int e, const long long* t, long long q, long long m) const      // expert e, from the table t; q, m: bytes further when there is none
    {
        Mat w = W;
        w.qs = t ? (const uint8_t*)t[e] : w.qs + e * eq + q;
        w.meta = t ? w.qs + em : w.meta + e * em + m;
        return w;
    }
};
// One product of every slot: x row slot / xdiv -> y row slot. up_q, up_m | up_at: where the up rows are when one launch does both; gate: fp32 [S, ldy], the gate
// product when an earlier launch did it (gate and up in two formats)
struct Slots
{
    const int* plan;
    const int* ids32;
    const long long* ids64;
    const float* wt;
    const float* gate;
    const long long* up_at;
    long long up_q, up_m;
    int xdiv, ldx, ldy, kind;
    float beta, lb, limit;
};


// GLU: the two columns of a block are the gate rows and the up rows of the same hidden units; else they are neighbours
template <bool GLU>
__global__ void __launch_bounds__(EXPERT_WC * WS * 32) fp4_experts_k(const u16* __restrict__ x, const Stack st, const Slots c, const Out y)
{
    __shared__ float reds[EXPERT_WC][WS][16 * XR];
    constexpr int NT = WeightTiles<1>::N, BN = GLU ? 16 * NT : 16 * NT * EXPERT_WC;
    const int tiles = (st.W.N + BN - 1) / BN, g = blockIdx.x / tiles;
    if (c.plan && g >= c.plan[0]) return;
    const int one[3] = {c.plan ? 0 : (int)(c.ids64 ? c.ids64[g] : c.ids32[g]), 1, g};      // no plan: every slot is its own group
    const int* p = c.plan ? c.plan + PLAN_HEAD + g * PLAN_W : one;
    const int e = p[0], rows = p[1], wc = (threadIdx.x >> 5) % EXPERT_WC;
    const int n0 = (blockIdx.x % tiles) * BN + (GLU ? 0 : wc * 16 * NT);
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) / EXPERT_WC, tid = warp * 32 + lane, r = Tile::Xt::row(lane);
    const Mat W = GLU && wc ? st.of(e, c.up_at, c.up_q, c.up_m) : st.of(e, st.at, 0, 0);
    const float f = W.gs * (st.fac ? st.fac[e] : 1.f);

    Tile::Acc acc[NT][1];
    const u16* const xr[1] = {x + (size_t)(p[2 + (r < rows ? r : 0)] / c.xdiv) * c.ldx};
    share<EXPERT_TURNS>(acc, W, n0, xr, warp, lane);
    FR_ALL
    for (int j = 0; j < NT; j++) {
        acc[j][0].put(reds[wc][warp], XR, lane);
        __syncthreads();
        for (int i = GLU ? threadIdx.x : tid; i < 16 * XR; i += GLU ? EXPERT_WC * WS * 32 : WS * 32) {
            const int n = n0 + 16 * j + i / XR, m = i % XR;
            if (n >= W.N || m >= rows) continue;
            float v[2] = {0.f, 0.f};
            FR_ALL
            for (int k = 0; k < (GLU ? 2 : 1); k++) {
                float (*red)[16 * XR] = reds[GLU ? k : wc];
                v[k] = part_sum(red, i) * f;
            }
            const int slot = p[2 + m];
            const size_t o = (size_t)slot * c.ldy + n;
            y.put(o, c.kind == DOWN ? v[0] * (c.wt ? c.wt[slot] : 1.f) : GLU ? expert_act(c.kind, v[0], v[1], c.beta, c.lb, c.limit)
                                    : expert_act(c.kind, c.gate ? c.gate[o] : 0.f, v[0], c.beta, c.lb, c.limit));
        }
        __syncthreads();
    }
}

template <bool GLU>
int experts(const u16* x, const Stack& st, const Slots& c, const Out& y, int S, PORT_STREAM_T stream)
{
    constexpr int NT = WeightTiles<1>::N, BN = GLU ? 16 * NT : 16 * NT * EXPERT_WC;
    fp4_experts_k<GLU><<<dim3(S * ((st.W.N + BN - 1) / BN)), EXPERT_WC * WS * 32, 0, stream>>>(x, st, c, y);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}

__global__ void __launch_bounds__(256) fp4_decode_k(const Mat W, u16* __restrict__ w)
{
    const int q = blockIdx.x * 256 + threadIdx.x, n = blockIdx.y;
    if (q >= W.K / 32) return;
    Rd r;
    r.load(W, n, q);
    FR_ALL
    for (int i = 0; i < 4; i++) {
        u32 o[4];
        r.run(W, q, i, o);
        scatter<Rd>(w + (size_t)n * W.K, q, i, o, 0);
    }
}

// Second stage of a screened output head (graph/head_screen) on the STORED rows; the bound is portable_head_rescore_core's. One warp owns 32 vocab rows: a row the
// screen cannot rule out is read as stored, its fp16 values put in the warp's row buffer, then one fp32 dot. s / out fp32 [T, V], lim [T, 2] = (floor, |x|).
__global__ void __launch_bounds__(32) fp4_rescore_k(const float* __restrict__ s, const void* __restrict__ x, int x32, const Mat W, const float* __restrict__ err,
                                                    const float* __restrict__ lim, float* __restrict__ out, float rel)
{
    extern __shared__ u16 row[];
    __shared__ float red[32];
    const int t = blockIdx.y, lane = threadIdx.x;
    const float floor = lim[2 * t], xn = lim[2 * t + 1];
    for (int n = blockIdx.x * 32; n < min((int)blockIdx.x * 32 + 32, W.N); n++) {      // every lane takes the same branch
        const size_t at = (size_t)t * W.N + n, xa = (size_t)t * W.K;
        const float sv = s[at];
        if (sv + err[n] * xn + rel * fabsf(sv) < floor) {
            if (!lane) out[at] = sv;
            continue;
        }
        __syncthreads();
        for (int q = lane; q < W.K / 32; q += 32) {
            Rd r;
            r.load(W, n, q);
            FR_ALL
            for (int i = 0; i < 4; i++) {
                u32 o[4];
                r.run(W, q, i, o);
                scatter<Rd>(row, q, i, o, 0);
            }
        }
        __syncthreads();
        float acc = 0.f;
        for (int k = lane; k < W.K; k += 32) acc = fmaf(rd::h2f(row[k]), x32 ? ((const float*)x)[xa + k] : rd::h2f(((const u16*)x)[xa + k]), acc);
        red[lane] = acc;
        __syncthreads();
        if (!lane) {
            float sum = 0.f;
            for (int i = 0; i < 32; i++) sum += red[i];
            out[at] = sum * W.gs;
        }
    }
}

bool aligned(const Mat& W) { return W.rq % Rd::ALIGN == 0 && !((uintptr_t)W.qs % Rd::ALIGN) && !((uintptr_t)W.meta & 1); }
bool readable(const void* x, const Mat& W, int S, int ldx)
{
    return S > 0 && S <= MAX_SLOTS && W.N > 0 && W.K >= WIN * WS && W.K % WIN == 0 && W.K % Rd::K_ALIGN == 0 && ldx >= W.K && ldx % 8 == 0 && !((uintptr_t)x & 15) && aligned(W);
}

}  // namespace

extern "C" {
// smallest k multiple the kernel takes
int fp4_rows_window() { return WIN > Rd::K_ALIGN ? WIN : Rd::K_ALIGN; }
// bytes the weight rows must be aligned to
int fp4_rows_align() { return Rd::ALIGN; }
// the format this library reads (rd::Fmt)
int fp4_rows_fmt() { return ROWS_FMT; }
// x fp16 [M, ldx] 16-byte aligned, qs fp4_rows_align(), y fp16 (saturated) or fp32 [M, ldy]. NVFP4 / MXFP4: codes and scales apart; ggml blocks: qs alone. MXFP4
// base: the exponent byte that stands for 2^0; the caller folds 2^(base - 127) into gs and checks that every 2^(scale - base) times a code is a normal fp16.
// 0 = launched, < 0 = refused, nothing launched.
int fp4_rows_launch(const void* x, const void* qs, const void* meta, float gs, int base, void* y, int y32, int M, int N, int K, int ldx, int ldy, void* stream)
{
    const Mat W = mat_of<ROWS_FMT, Rd>(qs, meta, gs, base, N, K);
    if (M < 1 || M > MAX_M || ldy < N || !readable(x, W, 1, ldx)) return -1;
    return rows((const u16*)x, W, Out{y, y32}, M, ldx, ldy, (PORT_STREAM_T)stream);
}
// w fp16 [N, K]: the matrix the products above multiply by, without gs
int fp4_rows_decode(const void* qs, const void* meta, int base, void* w, int N, int K, void* stream)
{
    const Mat W = mat_of<ROWS_FMT, Rd>(qs, meta, 1.f, base, N, K);
    if (N < 1 || K % WIN || K % Rd::K_ALIGN || !aligned(W)) return -1;
    fp4_decode_k<<<dim3((K / 32 + 255) / 256, N), 256, 0, (PORT_STREAM_T)stream>>>(W, (u16*)w);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
// head rescore: x fp16 or (x32) fp32 [T, K]; W [V, K] stored; s, out fp32 [T, V]; err fp32 [V]; lim fp32 [T, 2]
int fp4_rows_rescore(const void* s, const void* x, int x32, const void* qs, const void* meta, float gs, int base, const void* err, const void* lim, void* out,
                     int T, int V, int K, float rel, void* stream)
{
    const Mat W = mat_of<ROWS_FMT, Rd>(qs, meta, gs, base, V, K);
    if (T < 1 || V < 1 || K % WIN || K % Rd::K_ALIGN || K > 16384 || !aligned(W)) return -1;
    fp4_rescore_k<<<dim3((V + 31) / 32, T), 32, K * sizeof(u16), (PORT_STREAM_T)stream>>>((const float*)s, x, x32, W, (const float*)err, (const float*)lim, (float*)out, rel);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
// ---- routed experts, S = rows x top-k slots
int fp4_plan_ints(int S) { return PLAN_HEAD + S * PLAN_W; }
int fp4_plan_launch(const void* ids, int ids64, int S, void* plan, void* stream)
{
    if (S < 1 || S > MAX_SLOTS) return -1;
    fp4_plan_k<<<1, 256, 0, (PORT_STREAM_T)stream>>>(ids64 ? nullptr : (const int*)ids, ids64 ? (const long long*)ids : nullptr, S, (int*)plan);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}
// One product of every slot, y [S, N] fp32 or fp16 (saturated). kind 0..2: act(gate, up), both read here (up rows uq / um bytes after the gate rows, or up_at), or
// `gate` = the fp32 gate product of an earlier launch and the matrix is up; 3: relu2(up); 4: the plain product, times wt [S] when given. x fp16 [S / topk, ldx].
// plan null: the slots of `ids` as they are (one row: its experts are distinct). rq, rm / eq, em: bytes between weight rows / experts of the codes and of the
// scales; at (up_at): int64 [E] address of each expert's rows instead of qs + e * eq; fac: fp32 [E] or null.
int fp4_experts_launch(int kind, const void* x, const void* plan, const void* ids, int ids64, const void* qs, const void* meta, const void* at, const void* up_at, const void* fac, int base,
                       const void* gate, const void* wt, void* y, int y32, int S, int topk, int N, int K, int ldx, long long rq, long long rm, long long eq, long long em, long long uq,
                       long long um, float gs, float beta, float lb, float limit, void* stream)
{
    const Stack st = {{(const uint8_t*)qs, (const uint8_t*)meta, gs, base, N, K, (int)rq, (int)rm}, eq, em, (const float*)fac, (const long long*)at};
    const Slots c = {(const int*)plan, ids64 ? nullptr : (const int*)ids, ids64 ? (const long long*)ids : nullptr, (const float*)wt, (const float*)gate, (const long long*)up_at,
                     uq, um, topk, ldx, N, kind, beta, lb, limit};
    const bool glu = kind < RELU2 && !gate;
    if (!readable(x, st.W, S, ldx) || kind < 0 || kind > DOWN || topk < 1 || uq % Rd::ALIGN || eq % Rd::ALIGN || (!qs && !at) || (glu && !at != !up_at)) return -1;
    return (glu ? experts<true> : experts<false>)((const u16*)x, st, c, Out{y, y32}, S, (PORT_STREAM_T)stream);
}
}
