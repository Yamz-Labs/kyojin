// SPDX-License-Identifier: MIT
// Few-row product on stored quantized weights: y [M, N] = gs * x [M, K] @ W [N, K]^T for M = 1..64 rows, one source for nvcc (sm_80+ tensor cores)
// and hipcc (gfx11 WMMA, wave32). One pass over the packed weights serves up to BM rows, so the time follows the weight bytes, not M. The weight format is
// ROWS_FMT, a reader of weight_readers.cuh (one library per format); nothing below knows it.
//
// A block owns 16 * NT * WC weight rows and BM activation rows; WS warps split K and add their fp32 partials through shared memory. The weight rows are
// the 16-row operand of the matrix instruction: a lane reads whole stored words of its rows, and k is permuted (Reader::pos) so that these words are the
// operand (the activations are read in the same order, no copy of them). The weights are the bits of the dequantized fp16 matrix, the sums are fp32: that
// matrix's product without the matrix. A row gets the same bits at any M (the sum order depends on N and K only).
// fp4_rows.cu before its warps took the windows of K in turn (each warp a contiguous quarter). ext/build.py names the formats that moved; this file goes with the last.
#include "rows_tile.cuh"
#include "expert_act.cuh"
#include "expert_plan.cuh"

namespace {

constexpr int MAX_M = ROWS_FMT == EX3 ? 1024 : 64;      // rows of a launch: past 64 the callers of the other formats have their own products

// 2 x 16 weight rows per warp, 4 warps along k, 2 such columns per block: the two columns read the same activations through the L1. The best or within a few
// percent of it from 8 to 64 rows on both cards (sm_86: 1 column 5120x17408 R64 260 -> 217 us; 64 weight rows per warp spill)
constexpr int WS = 4, WC = 2;
#ifndef ROWS_WORDS
#define ROWS_WORDS 9
#endif
// a reader of many stored words next to 4 row tiles takes one weight tile: two spill
template <int MT> struct WeightTiles { static constexpr int N = MT == 4 && sizeof(Rd) > 4 * ROWS_WORDS ? 1 : 2; };

// the partial sums of the WS parts of K, in pairs
template <int L> FR_FN float part_sum(const float (*red)[L], int i) { return (red[0][i] + red[1][i]) + (red[2][i] + red[3][i]); }

// one warp's share of k: 16 * NT weight rows from n0 on, against the activation rows whose lane pointers are xr
template <int NT, int MT>
FR_FN void share(Tile::Acc (&acc)[NT][MT], const Mat& W, int n0, const u16* const (&xr)[MT], int warp, int lane)
{
    const int nw = W.K / WIN, w1 = (warp + 1) * nw / WS;
    int w = warp * nw / WS;
    Tile::Wt wt[NT], wn[NT];
    Tile::Xt xt[MT], xn[MT];
    FR_ALL
    for (int i = 0; i < MT; i++)
        FR_ALL
        for (int j = 0; j < NT; j++) acc[j][i].zero();
    auto load = [&](int k) {
        FR_ALL
        for (int j = 0; j < NT; j++) wn[j].load(W, n0 + 16 * j, k, lane);
        FR_ALL
        for (int i = 0; i < MT; i++) xn[i].load(xr[i], k, lane);
    };
    if (w < w1) load(w);
    for (; w < w1; w++) {
        FR_ALL
        for (int j = 0; j < NT; j++) wt[j] = wn[j];
        FR_ALL
        for (int i = 0; i < MT; i++) xt[i] = xn[i];
        if (w + 1 < w1) load(w + 1);                       // on its way while the matrix unit works on this window
#if defined(USE_ROCM)
        FR_ALL
        for (int t = 0; t < 4; t++) {
            Tile::Wf a[NT];
            FR_ALL
            for (int j = 0; j < NT; j++) wt[j].step(W, w, t, lane, a[j]);
            FR_ALL
            for (int i = 0; i < MT; i++) {
                Tile::Xf b;
                xt[i].step(t, lane, b);
                FR_ALL
                for (int j = 0; j < NT; j++) acc[j][i].mma(a[j], b);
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
    }
}

template <int MT, int NT>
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
    share<NT, MT>(acc, W, n0, xr, warp, lane);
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
// it: no bank conflict) and every warp has its own 16 weight rows, decoded once for the MT activation tiles. WC weight tiles, SG parts of K: 8 x 1, or 4 x 2 where
// the matrix has too few rows to give every compute unit a block.
template <int MT, int WC, int SG>
__global__ void __launch_bounds__(WC * SG * 32) fp4_rows_wide_k(const u16* __restrict__ x, const Mat W, const Out y, int M, int ldx, int ldy)
{
    constexpr int XR = Tile::XR, OWN = MT * 4 / WC, PARTS = WS / SG;
    __shared__ uint4 xs[SG][2][MT * 4][32];
    const int groups = (M + MT * XR - 1) / (MT * XR), m0 = (blockIdx.x % groups) * MT * XR;
    const int lane = threadIdx.x & 31, wc = (threadIdx.x >> 5) % WC, sg = (threadIdx.x >> 5) / WC, n0 = ((blockIdx.x / groups) * WC + wc) * 16, nw = W.K / WIN;
    Tile::Acc acc[MT], sum[MT], pre[MT];
    FR_ALL
    for (int i = 0; i < MT; i++) acc[i].zero();
    const u16* xr[OWN];
    FR_ALL
    for (int o = 0; o < OWN; o++) xr[o] = x + (size_t)min(m0 + (wc * OWN + o) / 4 * XR + Tile::Xt::row(lane), M - 1) * ldx;
    Tile::Wt wt, wn;
    uint4 xn[OWN];
    auto load = [&](int w) {
        wn.load(W, n0, w, lane);
        FR_ALL
        for (int o = 0; o < OWN; o++) xn[o] = gather<Rd>(xr[o], CH * w + (lane & 3), (wc * OWN + o) & 3, 0);
    };
    int s = sg * PARTS;
    const int wa = s * nw / WS, wb = (s + PARTS) * nw / WS, wm = SG == 2 ? (nw + 1) / 2 : nw;      // every part steps wm times: the barriers are the block's
    load(wa);
    for (int i = 0; i < wm; i++) {
        const int w = wa + i;
        uint4 (*xw)[32] = xs[sg][i & 1];
        FR_ALL
        for (int o = 0; o < OWN; o++) xw[wc * OWN + o][lane] = xn[o];
        wt = wn;
        if (w + 1 < wb) load(w + 1);
        __syncthreads();
        if (w >= wb) continue;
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
                for (int c = 0; c < MT; c++) acc[c].mma(a, e ? Tile::Xf{{v[c].z, v[c].w}} : Tile::Xf{{v[c].x, v[c].y}});
            }
        }
        for (; s < (sg + 1) * PARTS && w + 1 == (s + 1) * nw / WS; s++) {                          // the partial sums of fp4_rows_k, in its order (part_sum)
            FR_ALL
            for (int c = 0; c < MT; c++)
                FR_ALL
                for (int k = 0; k < 4; k++) {
                    const float f = acc[c].f[k];
                    if (PARTS == 2) sum[c].f[k] = s & 1 ? sum[c].f[k] + f : f;
                    else if (s == 0 || s == 2) { if (s) pre[c].f[k] = sum[c].f[k]; sum[c].f[k] = f; }
                    else sum[c].f[k] = s == 1 ? sum[c].f[k] + f : pre[c].f[k] + (sum[c].f[k] + f);
                    acc[c].f[k] = 0.f;
                }
        }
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
#endif

template <int MT, int NT>
int launch_tiles(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    constexpr int BM = MT * Tile::XR, BN = 16 * NT * WC;
    const dim3 g((W.N + BN - 1) / BN * ((M + BM - 1) / BM));
    fp4_rows_k<MT, NT><<<g, WC * WS * 32, 0, st>>>(x, W, y, M, ldx, ldy);
    return PORT_LAST_ERROR_OK() ? 0 : -4;
}

template <int MT>
int launch(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    constexpr int NT = WeightTiles<MT>::N;
#if !defined(USE_ROCM)
    // up to 16 rows, half blocks where they leave the busiest compute unit less work (6656 weight rows on 82 units: 2 blocks of 64 or 3 of 32), on wide
    // matrices or where 32 weight rows a unit are all there is. sm_86, us at 4 | 16 rows, K x N: 19968 x 6656 NVFP4 187/172 | 183/163, Q4_K 174/173 | 186/167;
    // 6656 x 2048 NVFP4 19/18 | 23.5/23, Q4_K 23/18 | 28/23. Not elsewhere: 6656 x 6656 NVFP4 55/61 at 16 rows, 19968 x 6656 Q4_K 231/352 at 32
    if constexpr (NT == 2 && MT <= 2) {
        const int units = compute_units();
        auto busiest = [&](int nt) { return nt * (((W.N + 16 * nt * WC - 1) / (16 * nt * WC) + units - 1) / units); };
        if (M <= MT * Tile::XR && (W.K > 8192 || W.N <= 16 * WC * units) && busiest(1) < busiest(2)) return launch_tiles<MT, 1>(x, W, y, M, ldx, ldy, st);
    }
#endif
    return launch_tiles<MT, NT>(x, W, y, M, ldx, ldy, st);
}

int rows(const u16* x, const Mat& W, const Out& y, int M, int ldx, int ldy, PORT_STREAM_T st)
{
    const int tiles = (min(M, Tile::BM) + Tile::XR - 1) / Tile::XR;
#if !defined(USE_ROCM)
    // us before -> with it at 32 | 64 rows, 5120 x 17408: NVFP4 114 -> 112 | 223 -> 178, Q8_0 160 -> 140 | 362 -> 208, Q6_K 171 -> 162 | 326 -> 212, Q4_K 127 -> 118 |
    // 253 -> 184, Q2_K 112 -> 102 | 234 -> 175. Fewer weight rows than one block per compute unit (5120 of them): the 8 x 1 block loses (a third of the units idle), the
    // 4 x 2 one wins for readers of many words (17408 x 5120, Q6_K 16 rows 177 -> 146, 32 rows 441 -> 151, 64 rows 682 -> 269; Q8_0 332 -> 297), not for the others.
    // Trellis readers: from 9 rows at every shape, their two-tile block holds one block a compute unit (16 rows of 4 bits 133 -> 86)
    const int units = compute_units();
    if (W.N >= 128 * units) {
        if (M > 32) return launch_wide<8, 8, 1>(x, W, y, M, ldx, ldy, st);
        if (M > 16) return launch_wide<4, 8, 1>(x, W, y, M, ldx, ldy, st);
        if constexpr (ROWS_FMT == EX3) if (M > 8) return launch_wide<2, 8, 1>(x, W, y, M, ldx, ldy, st);
    } else {
        if constexpr (sizeof(Rd) >= 4 * ROWS_WORDS) if (M > 32) return launch_wide<4, 4, 2>(x, W, y, M, ldx, ldy, st);
        if constexpr (sizeof(Rd) > 4 * ROWS_WORDS) if (M > 8) return M <= 16 ? launch_wide<2, 4, 2>(x, W, y, M, ldx, ldy, st) : launch_wide<4, 4, 2>(x, W, y, M, ldx, ldy, st);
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
__global__ void __launch_bounds__(WC * WS * 32) fp4_experts_k(const u16* __restrict__ x, const Stack st, const Slots c, const Out y)
{
    __shared__ float reds[WC][WS][16 * XR];
    constexpr int NT = WeightTiles<1>::N, BN = GLU ? 16 * NT : 16 * NT * WC;
    const int tiles = (st.W.N + BN - 1) / BN, g = blockIdx.x / tiles;
    if (c.plan && g >= c.plan[0]) return;
    const int one[3] = {c.plan ? 0 : (int)(c.ids64 ? c.ids64[g] : c.ids32[g]), 1, g};      // no plan: every slot is its own group
    const int* p = c.plan ? c.plan + PLAN_HEAD + g * PLAN_W : one;
    const int e = p[0], rows = p[1], wc = (threadIdx.x >> 5) % WC;
    const int n0 = (blockIdx.x % tiles) * BN + (GLU ? 0 : wc * 16 * NT);
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) / WC, tid = warp * 32 + lane, r = Tile::Xt::row(lane);
    const Mat W = GLU && wc ? st.of(e, c.up_at, c.up_q, c.up_m) : st.of(e, st.at, 0, 0);
    const float f = W.gs * (st.fac ? st.fac[e] : 1.f);

    Tile::Acc acc[NT][1];
    const u16* const xr[1] = {x + (size_t)(p[2 + (r < rows ? r : 0)] / c.xdiv) * c.ldx};
    share<NT, 1>(acc, W, n0, xr, warp, lane);
    FR_ALL
    for (int j = 0; j < NT; j++) {
        acc[j][0].put(reds[wc][warp], XR, lane);
        __syncthreads();
        for (int i = GLU ? threadIdx.x : tid; i < 16 * XR; i += GLU ? WC * WS * 32 : WS * 32) {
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
    constexpr int NT = WeightTiles<1>::N, BN = GLU ? 16 * NT : 16 * NT * WC;
    fp4_experts_k<GLU><<<dim3(S * ((st.W.N + BN - 1) / BN)), WC * WS * 32, 0, stream>>>(x, st, c, y);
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
