// SPDX-License-Identifier: MIT
// Thin CUDA + ROCm HIP entrypoints and PyTorch/ATen wrappers for `portable_glue.h`
// (single-source C++14 over `gpu_port.h`).
// Compiles cleanly with both `nvcc -arch=sm_86` and `hipcc --offload-arch=gfx1151`.

#include "portable_glue.h"

template <typename T>
__global__ void k_portable_idx_score_post(
    const T* __restrict__ mm, const float* __restrict__ w, const int* __restrict__ lim, gpu_u32 n0, float* __restrict__ out, gpu_u32 H, gpu_u32 W, gpu_u32 zinit
) {
    portable_idx_score_post_core<T>(mm, w, lim, n0, out, H, W, zinit, GPU_MAKE_CTX_GRID());
}

template <typename T>
__global__ void k_portable_sparse_gqa(
    const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v, const int* __restrict__ idx, const unsigned char* __restrict__ valid,
    const float* __restrict__ sinks, const long* __restrict__ pq, const long* __restrict__ pk, T* __restrict__ out,
    gpu_u32 Hq, gpu_u32 g, gpu_u32 K, gpu_u32 D, gpu_u64 ksn, gpu_u64 ksh, gpu_u64 vsn, gpu_u64 vsh, float scale, long window, gpu_u32 flags
) {
    GPU_SHM_DECL float qs[PORTABLE_SGQA_MAXD];
    GPU_SHM_DECL float sc[PORTABLE_SGQA_MAXK];
    GPU_SHM_DECL float part[32];
    portable_sparse_gqa_core<T>(q, k, v, idx, valid, sinks, pq, pk, out, Hq, g, K, D, ksn, ksh, vsn, vsh, scale, window, flags, qs, sc, part, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_project_out(const T* __restrict__ y, const float* __restrict__ r, float w, T* __restrict__ out, gpu_u32 D, gpu_u32 K) {
    GPU_SHM_DECL float part[32];
    portable_project_out_core<T>(y, r, w, out, D, K, part, GPU_MAKE_CTX_TG());
}

template <typename TX>
__global__ void k_portable_sign_scores(
    const gpu_u32* __restrict__ bits, const float* __restrict__ scale, const TX* __restrict__ x, float* __restrict__ s, gpu_u32 V, gpu_u32 D
) {
    GPU_SHM_DECL gpu_f16 lut[PORTABLE_SIGN_MAXD * 4u];
    portable_sign_scores_core<TX>(bits, scale, x, s, V, D, lut, GPU_MAKE_CTX_TG());
}

template <typename TX>
__global__ void k_portable_sign_scores_group(
    const gpu_u32* __restrict__ bits, const float* __restrict__ scale, const TX* __restrict__ x, float* __restrict__ s, gpu_u32 V, gpu_u32 D, gpu_u32 T
) {
    GPU_SHM_DECL gpu_f16 lut[PORTABLE_SIGN_MAXD * 4u];
    portable_sign_scores_group_core<TX>(bits, scale, x, s, V, D, T, lut, GPU_MAKE_CTX_TG());
}

template <typename TX, typename TW>
__global__ void k_portable_head_rescore(
    const float* __restrict__ s, const TX* __restrict__ x, const TW* __restrict__ w, const float* __restrict__ err, const float* __restrict__ lim, float* __restrict__ out,
    gpu_u32 V, gpu_u32 D, float rel
) {
    portable_head_rescore_core<TX, TW>(s, x, w, err, lim, out, V, D, rel, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_stream_write(
    const T* __restrict__ x, const T* __restrict__ u, const float* __restrict__ wr, const float* __restrict__ rt, T* __restrict__ out, gpu_u32 S, gpu_u32 D, gpu_u64 N
) {
    portable_stream_write_core<T>(x, u, wr, rt, out, S, D, N, GPU_MAKE_CTX_GRID());
}

__global__ void k_portable_draft_tree(
    const float* __restrict__ tab, const long* __restrict__ root, long* __restrict__ out, float* __restrict__ score, unsigned char* __restrict__ anc, gpu_u32 S, gpu_u32 K,
    gpu_u32 A, gpu_u32 KIDS, gpu_u32 W
) {
    GPU_SHM_DECL gpu_u32 words[PORTABLE_TREE_ROWS];
    portable_draft_tree_core(tab, root[0], out, score, anc, S, K, A, KIDS, W, words, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_group_conv(
    const T* __restrict__ x, const float* __restrict__ base, const T* __restrict__ dyn, T* __restrict__ y, gpu_u32 R, gpu_u32 D, gpu_u32 KS, gpu_u32 GS, gpu_u32 NB,
    gpu_u32 SIDES, gpu_u32 SIDE
) {
    portable_group_conv_core<T>(x, base, dyn, y, R, D, KS, GS, NB, SIDES, SIDE, GPU_MAKE_CTX_GRID());
}

template <gpu_u32 HC, gpu_u32 ITERS>
__global__ void k_portable_hc_gates_fin(
    const float* __restrict__ part, gpu_u32 NS, gpu_u32 PS, gpu_u32 SQ, gpu_u32 K, const float* __restrict__ scale, const float* __restrict__ bs, float eps, float hc_eps, float mag, gpu_u32 outside,
    float* __restrict__ pre, float* __restrict__ post, float* __restrict__ comb
) {
    GPU_SHM_DECL float g[2 * HC + HC * HC + 1];
    GPU_SHM_DECL float cb[HC * HC];
    portable_hc_gates_fin_core<HC, ITERS>(part, NS, PS, SQ, K, scale, bs, eps, hc_eps, mag, outside, pre, post, comb, g, cb, GPU_MAKE_CTX_TG());
}

template <typename T, typename TF, typename TO>
__global__ void k_portable_hc_norm(
    const T* __restrict__ x, const float* __restrict__ nw, float eps, T* __restrict__ xs, const float* __restrict__ post, const TO* __restrict__ out,
    float* __restrict__ n32, TF* __restrict__ nf, gpu_u32 HC, gpu_u32 D, gpu_u32 flags
) {
    GPU_SHM_DECL float part[32];
    portable_hc_norm_core<T, TF, TO>(x, nw, eps, xs, post, out, n32, nf, HC, D, flags, part, GPU_MAKE_CTX_TG());
}

template <typename T, typename TO, int HCN, int VEC>
__global__ void k_portable_hc_residual(
    const T* __restrict__ x, const float* __restrict__ post, const TO* __restrict__ out, const float* __restrict__ comb,
    gpu_u32 flags, T* __restrict__ y, gpu_u32 D
) {
    portable_hc_residual_core<T, HCN, VEC>(x, post, out, comb, flags, y, D, GPU_MAKE_CTX_GRID());
}

#if !defined(KYOJIN_PORTABLE_GLUE_STANDALONE)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <limits>
#endif

#include <stddef.h>

static_assert(sizeof(gpu_f16) == 2, "gpu_f16 must be 2 bytes");
static_assert(sizeof(gpu_bf16) == 2, "gpu_bf16 must be 2 bytes");
static_assert(sizeof(float) == 4, "float must be 4 bytes");

#if defined(GPU_BACKEND_HIP)
using gpu_stream_t = hipStream_t;
#define GPU_LAUNCH_OK() (hipGetLastError() == hipSuccess ? 0 : -1)
#else
using gpu_stream_t = cudaStream_t;
#define GPU_LAUNCH_OK() (cudaGetLastError() == cudaSuccess ? 0 : -1)
#endif

template <typename T>
__global__ void k_portable_add_rmsnorm(
    const T* __restrict__ x, const T* __restrict__ r, const T* __restrict__ w,
    float eps, T* __restrict__ hout, T* __restrict__ nout, gpu_u32 D
) {
    GPU_SHM_DECL float part[32];
    portable_add_rmsnorm_core<T>(x, r, w, eps, hout, nout, D, part, GPU_MAKE_CTX_TG());
}

__global__ void k_portable_head_clip(const float* __restrict__ x, const float* __restrict__ sx, const float* __restrict__ tau, float* __restrict__ y,
                                     gpu_u32 NH, gpu_u32 D, gpu_u32 ss, float thr, gpu_u32 flags) {
    GPU_SHM_DECL float part[32];
    portable_head_clip_core<float, float>(x, sx, tau, y, NH, D, ss, thr, flags, part, GPU_MAKE_CTX_TG());
}

template <typename TT>
__global__ void k_portable_qr_clip(const float* __restrict__ q, const float* __restrict__ sq, float* __restrict__ yq, const float* __restrict__ r,
                                   const float* __restrict__ sr, float* __restrict__ yr, const float* __restrict__ tau, const TT* __restrict__ tbl,
                                   float* __restrict__ ob, gpu_u32 NH, gpu_u32 D, gpu_u32 DR, gpu_u32 ssq, gpu_u32 ssr, float thr_q, float thr_r,
                                   gpu_u32 flags, gpu_u32 EXT, gpu_u32 s_tr, gpu_u32 s_te) {
    GPU_SHM_DECL float part[32];
    GPU_SHM_DECL float rs[PORTABLE_CLIP_MAXR];
    portable_qr_clip_core<TT>(q, sq, yq, r, sr, yr, tau, tbl, ob, NH, D, DR, ssq, ssr, thr_q, thr_r, flags, EXT, s_tr, s_te, part, rs, GPU_MAKE_CTX_TG());
}

// decode / verify rows (prefill: glue_short_conv._conv_prefill_kernel). PORTABLE_SC_BATCH: grid y = b * seq_t + t (seq_t = 1..8 rows of session b,
// starting at pos[b * seq_t] when PORTABLE_SC_POS_PER_ROW else pos[b]; ring = ring + slot[b] * s_slot, or with PTAB the absolute ring address slot[b]);
// else grid y = row t of one stream at pos[0], ring of slot[0] when given.
#define PORTABLE_SC_BATCH 128u
#define PORTABLE_SC_PTAB 256u
#define PORTABLE_SC_POS64 512u
#define PORTABLE_SC_SLOT64 1024u
#define PORTABLE_SC_POS_PER_ROW 2048u

// The taps, the tile and the block are constants here and DYN / NORM are template flags: the core's loops unroll, no private array, no unused operand.
template <typename TO, int DYN, bool NORM>
__global__ void k_portable_short_conv(const float* x, float* ring, const float* w, const float* dyn, const float* res, TO* y, const void* pos,
                                      const void* slot, ScShape s, gpu_u32 sorow, gpu_u64 s_slot, int out_mod, float inv, float thr, gpu_u32 flags, int seq_t) {
    GPU_SHM_DECL float part[32];
    int t = (int)blockIdx.y, b = 0, row0 = 0;
    if ((flags & PORTABLE_SC_BATCH) != 0u) {
        const int st = seq_t > 0 ? seq_t : 1;
        b = t / st;
        t = t % st;
        row0 = b * st;
    }
    const int pos_idx = (flags & PORTABLE_SC_BATCH) != 0u ? ((flags & PORTABLE_SC_POS_PER_ROW) != 0u ? row0 : b) : 0;
    const int pos0 = (flags & PORTABLE_SC_POS64) != 0u ? (int)((const long long*)pos)[pos_idx] : ((const int*)pos)[pos_idx];
    if ((flags & PORTABLE_SC_PTAB) != 0u) { ring = reinterpret_cast<float*>(((const long long*)slot)[b]); }
    else if (slot) { ring += s_slot * (gpu_u64)((flags & PORTABLE_SC_SLOT64) != 0u ? ((const long long*)slot)[b] : (long long)((const int*)slot)[b]); }
    x += (gpu_u64)row0 * s.sx;
    if (dyn) { dyn += (gpu_u64)row0 * s.sdyn; }
    if (res) { res += (gpu_u64)row0 * s.sres; }
    const int orow = out_mod > 0 ? (pos0 + t) % out_mod : t;
    y += (gpu_u64)(row0 + orow) * sorow;
    s.k = 4u; s.Wt = 128u;
    if (DYN == 2) { s.dg = 128u; }                          // one dyn head per tile (a runtime divisor costs a branch per tap)
    flags = (flags & ~(DYN != 0 ? 0u : PORTABLE_SC_DYN) & ~(NORM ? 0u : (PORTABLE_SC_L2CLIP | PORTABLE_SC_RMS))) | PORTABLE_SC_RING | PORTABLE_SC_STORE;
    GpuCtx ctx = GPU_MAKE_CTX_TG();
    ctx.ntg_x = 128u;
    portable_short_conv_core<float, TO, float, float, float, 4u>(x, ring, ring, w, dyn, res, y, s, t, pos0, inv, thr, flags, part, ctx);
}

// Row r of y [rows, D] reads the D values at x + (r / group) * stride + (r % group) * D: rows of a strided [T, group * D] view (the per-head
// norms of a slice of a wider product) in place. Contiguous x: group 1, stride D.
template <typename T>
__global__ void k_portable_rmsnorm(
    const T* __restrict__ x, const T* __restrict__ w,
    float eps, T* __restrict__ y, gpu_u32 D, gpu_u32 group, gpu_u64 stride
) {
    GPU_SHM_DECL float part[32];
    const gpu_u64 row = blockIdx.x;
    // the core reads x and writes y at row * D: hand it x shifted by what the layout differs from that
    portable_rmsnorm_core<T>(x + (row / group) * stride + (row % group) * D - row * D, w, eps, y, D, part, GPU_MAKE_CTX_TG());
}

template <typename TH, typename TZ>
__global__ void k_portable_gated_norm(
    const TH* __restrict__ h, const TZ* __restrict__ z, const float* __restrict__ w,
    float eps, TZ* __restrict__ out, gpu_u32 D, gpu_u32 rows, gpu_u32 wmod, int sig, int gf
) {
    portable_gated_norm_core<TH, TZ, TZ>(h, z, w, eps, out, D, rows, wmod, sig, gf, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_swiglu(
    const T* __restrict__ g, const T* __restrict__ u, T* __restrict__ y, gpu_u32 N, float limit
) {
    portable_swiglu_core<T>(g, u, y, N, limit, GPU_MAKE_CTX_GRID());
}

template <typename T>
__global__ void k_portable_swiglu_rows(const T* __restrict__ g, const T* __restrict__ u, T* __restrict__ y, gpu_f16* __restrict__ y16, gpu_u32 R, gpu_u32 C, gpu_u32 LG, gpu_u32 LU, float limit) {
    portable_swiglu_rows_core<T>(g, u, y, y16, R, C, LG, LU, limit, GPU_MAKE_CTX_GRID());
}

template <typename T>
__global__ void k_portable_rows_cast(const T* __restrict__ w, gpu_f16* __restrict__ y, float s, gpu_u32 R, gpu_u32 K8, gpu_u32 LW, gpu_u32 LY) {
    portable_rows_cast_core<T, gpu_f16>(w, y, s, R, K8, LW, LY, GPU_MAKE_CTX_GRID());
}


template <typename T>
__global__ void k_portable_kda_gates(
    const T* __restrict__ f, const float* __restrict__ dt, const float* __restrict__ alog, float* __restrict__ g,
    gpu_u32 N, gpu_u32 C, gpu_u32 DK, float LB
) {
    portable_kda_gates_core<T>(f, dt, alog, g, N, C, DK, LB, GPU_MAKE_CTX_GRID());
}

__global__ void k_portable_exl3_rows(
    const unsigned short* __restrict__ packed, const gpu_u64* __restrict__ ids, const gpu_f16* __restrict__ cb,
    const float* __restrict__ signs, float* __restrict__ y, gpu_u32 groups, gpu_u32 pw, gpu_u32 k
) {
    GPU_SHM_DECL float sh[256];
    portable_exl3_rows_core(packed, ids, cb, signs, y, groups, pw, k, sh, GPU_MAKE_CTX_TG());
}


template <typename T>
__global__ void k_portable_qsa_qnorm(
    const T* __restrict__ q, const float* __restrict__ w, float eps, float* __restrict__ y, gpu_u32 D
) {
    GPU_SHM_DECL float part[32];
    portable_qsa_qnorm_core<T>(q, w, eps, y, D, part, GPU_MAKE_CTX_TG());
}

__global__ void k_portable_qsa_score(
    const float* __restrict__ q, const float* __restrict__ blk, const long* __restrict__ pos, float* __restrict__ sc,
    gpu_u32 n_head, gpu_u32 D, gpu_u32 cap, gpu_u32 ratio, float scale
) {
    portable_qsa_score_core(q, blk, pos, sc, n_head, D, cap, ratio, scale, GPU_MAKE_CTX_TG());
}


template <typename XT, typename KT>
__global__ void k_portable_engram_epilogue(
    const XT* __restrict__ x, const KT* __restrict__ kvv, const float* __restrict__ kb, const float* __restrict__ gate, const float* __restrict__ hcs,
    const float* __restrict__ pg, const float* __restrict__ live, XT* __restrict__ out, gpu_u32 D, gpu_u32 HC, float eps, gpu_u32 round_x
) {
    GPU_SHM_DECL float p0[32];
    GPU_SHM_DECL float p1[32];
    GPU_SHM_DECL float p2[32];
    GPU_SHM_DECL float p3[32];
    portable_engram_epilogue_core<XT, KT>(x, kvv, kb, gate, hcs, pg, live, out, D, HC, eps, round_x, p0, p1, p2, p3, GPU_MAKE_CTX_TG());
}

__global__ void k_portable_topn_sel(
    const float* __restrict__ sc, float* __restrict__ v, long* __restrict__ idx, unsigned char* __restrict__ ok, gpu_u32 P, gpu_u32 n
) {
    GPU_SHM_DECL float wsum[240];
    GPU_SHM_DECL gpu_u32 cnt[528];
    GPU_SHM_DECL gpu_u64 sel[PORTABLE_TOPN_SEL_MAXN];
    portable_topn_sel_core(sc, v, idx, ok, P, n, wsum, cnt, sel, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_tok_topk(const T* __restrict__ sc, int* __restrict__ out, gpu_u32 P, gpu_u32 K) {
    GPU_SHM_DECL float wsum[240];
    GPU_SHM_DECL gpu_u32 cnt[264];
    portable_tok_topk_core<T>(sc, out, P, K, wsum, cnt, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_tok_pick_bound(const T* __restrict__ sc, gpu_u32* __restrict__ work, gpu_u32 P, gpu_u32 K) {
    GPU_SHM_DECL gpu_u32 hist[256], cnt[264];
    portable_tok_pick_bound_core<T>(sc, work, P, K, hist, cnt, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_tok_pick_keep(const T* __restrict__ sc, gpu_u32* __restrict__ work, gpu_u32* __restrict__ cand, gpu_u32 P, gpu_u32 K) {
    GPU_SHM_DECL gpu_u32 cnt[264];
    portable_tok_pick_keep_core<T>(sc, work, cand, P, K, cnt, GPU_MAKE_CTX_TG());
}

template <typename T>
__global__ void k_portable_tok_pick_rank(const T* __restrict__ sc, const gpu_u32* __restrict__ work, const gpu_u32* __restrict__ cand, int* __restrict__ out, gpu_u32 P, gpu_u32 K) {
    GPU_SHM_DECL gpu_u32 pool[TOK_PICK_POOL], hist[256], cnt[264];
    portable_tok_pick_rank_core<T>(sc, work, cand, out, P, K, pool, hist, cnt, GPU_MAKE_CTX_TG());
}

__global__ void k_portable_topn_rank(
    const float* __restrict__ sc, float* __restrict__ v, long* __restrict__ idx, unsigned char* __restrict__ ok, gpu_u32 P, gpu_u32 n
) {
    GPU_SHM_DECL float row[PORTABLE_TOPN_MAXP];
    GPU_SHM_DECL gpu_u32 part[256];
    portable_topn_rank_core(sc, v, idx, ok, P, n, row, part, GPU_MAKE_CTX_TG());
}

template <typename T, bool INTERLEAVED>
__global__ void k_portable_rope(
    const T* __restrict__ x, const float* __restrict__ cs, const float* __restrict__ sn,
    T* __restrict__ y, gpu_u32 D, gpu_u32 H
) {
    portable_rope_core<T, INTERLEAVED>(x, cs, sn, y, D, H, GPU_MAKE_CTX_GRID());
}

template <typename T, typename PT>
__global__ void k_portable_rope_heads(
    const T* __restrict__ x, const PT* __restrict__ pos, T* __restrict__ y,
    gpu_u64 sx_t, gpu_u64 sx_h, gpu_u64 so_t, gpu_u64 so_h, float log_base,
    gpu_u32 H, gpu_u32 HD, gpu_u32 DIMS, gpu_u32 MODE, gpu_u32 ROT_OFF, gpu_u32 REST_OFF, gpu_u32 D_BASE
) {
    portable_rope_heads_core<T>(x, static_cast<float>(pos[blockIdx.x]), y, sx_t, sx_h, so_t, so_h, log_base, H, HD, DIMS, MODE, ROT_OFF, REST_OFF, D_BASE, GPU_MAKE_CTX_TG());
}

template <typename PT>
__global__ void k_portable_rope_pos(
    const float* __restrict__ x, const PT* __restrict__ pos, const float* __restrict__ cs,
    float* __restrict__ y, gpu_u32 H, gpu_u32 HD, gpu_u32 DIMS, gpu_u32 total
) {
    portable_rope_pos_core<PT>(x, pos, cs, y, H, HD, DIMS, total, GPU_MAKE_CTX_GRID());
}

template <typename T, typename PT>
__global__ void k_portable_rope_norm(
    const T* __restrict__ x, const PT* __restrict__ pos, const float* __restrict__ fh, const float* __restrict__ fl, T* __restrict__ y,
    gpu_u32 NH, gpu_u32 HD, gpu_u32 ROPE, float eps, gpu_u32 NORM, gpu_u32 INV
) {
    portable_rope_norm_core<T, PT>(x, pos, fh, fl, y, NH, HD, ROPE, eps, NORM, INV, GPU_MAKE_CTX_TG());
}

static inline gpu_u32 _pick_tg(gpu_u32 D) {
    gpu_u32 tg = 32u * ((D + 127u) / 128u);
    if (tg < 32u) tg = 32u;
    if (tg > 1024u) tg = 1024u;
    return tg;
}

template <typename T>
static inline int _launch_add_rmsnorm(
    const void* x, const void* r, const void* w, float eps,
    void* hout, void* nout, int rows, int D, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) return 0;
    const gpu_u32 tg = _pick_tg((gpu_u32)D);
    k_portable_add_rmsnorm<T><<<(gpu_u32)rows, tg, 0, (gpu_stream_t)stream_ptr>>>(
        (const T*)x, (const T*)r, (const T*)w, eps, (T*)hout, (T*)nout, (gpu_u32)D);
    return GPU_LAUNCH_OK();
}

template <typename T>
static inline int _launch_rmsnorm(
    const void* x, const void* w, float eps,
    void* y, int rows, int D, int group, long long stride, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) return 0;
    const gpu_u32 tg = _pick_tg((gpu_u32)D);
    k_portable_rmsnorm<T><<<(gpu_u32)rows, tg, 0, (gpu_stream_t)stream_ptr>>>(
        (const T*)x, (const T*)w, eps, (T*)y, (gpu_u32)D, (gpu_u32)group, (gpu_u64)stride);
    return GPU_LAUNCH_OK();
}

template <typename TH, typename TZ>
static inline int _launch_gated_norm(
    const void* h, const void* z, const void* w_f32, float eps,
    void* out, int rows, int D, int wmod, int sig, int gf, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) return 0;
    k_portable_gated_norm<TH, TZ><<<((gpu_u32)rows + 3u) / 4u, 128u, 0, (gpu_stream_t)stream_ptr>>>(          // one warp per row, 4 rows per block
        (const TH*)h, (const TZ*)z, (const float*)w_f32, eps, (TZ*)out, (gpu_u32)D, (gpu_u32)rows, (gpu_u32)wmod, sig, gf);
    return GPU_LAUNCH_OK();
}

template <typename T>
static inline int _launch_swiglu(
    const void* g, const void* u, void* y, int N, float limit, void* stream_ptr
) {
    if (N <= 0) return 0;
    const gpu_u32 tg = 256u;
    const gpu_u32 threads = ((gpu_u32)N + 7u) / 8u;
    const gpu_u32 blocks = (threads + tg - 1u) / tg;
    k_portable_swiglu<T><<<blocks, tg, 0, (gpu_stream_t)stream_ptr>>>(
        (const T*)g, (const T*)u, (T*)y, (gpu_u32)N, limit);
    return GPU_LAUNCH_OK();
}

template <typename T>
static inline int _launch_rope(
    const void* x, const void* cs, const void* sn, void* y,
    int rows, int D, int interleaved, void* stream_ptr
) {
    if (rows <= 0 || D <= 0) return 0;
    const gpu_u32 H = (gpu_u32)(D / 2);
    const gpu_u32 tg = 128u;
    const gpu_u32 bx = (H + tg - 1u) / tg;
    const gpu_u32 max_gy = 65535u;
    const T* xp = (const T*)x;
    const float* csp = (const float*)cs;
    const float* snp = (const float*)sn;
    T* yp = (T*)y;
    gpu_u32 rem = (gpu_u32)rows;
    while (rem > 0u) {
        const gpu_u32 chunk = rem > max_gy ? max_gy : rem;
        dim3 grid(bx, chunk, 1u);
        if (interleaved) {
            k_portable_rope<T, true><<<grid, tg, 0, (gpu_stream_t)stream_ptr>>>(
                xp, csp, snp, yp, (gpu_u32)D, H);
        } else {
            k_portable_rope<T, false><<<grid, tg, 0, (gpu_stream_t)stream_ptr>>>(
                xp, csp, snp, yp, (gpu_u32)D, H);
        }
        const int rc = GPU_LAUNCH_OK();
        if (rc != 0) return rc;
        xp += (size_t)chunk * (size_t)D;
        yp += (size_t)chunk * (size_t)D;
        csp += (size_t)chunk * (size_t)H;
        snp += (size_t)chunk * (size_t)H;
        rem -= chunk;
    }
    return 0;
}

// dtype: 0 = fp16, 1 = bf16, 2 = fp32 (instantiates all 18 kernel variants on nvcc & hipcc).
extern "C" int portable_add_rmsnorm_raw(
    int dtype, const void* x, const void* r, const void* w, float eps,
    void* hout, void* nout, int rows, int D, void* stream_ptr
) {
    if (dtype == 0) return _launch_add_rmsnorm<gpu_f16>(x, r, w, eps, hout, nout, rows, D, stream_ptr);
    if (dtype == 1) return _launch_add_rmsnorm<gpu_bf16>(x, r, w, eps, hout, nout, rows, D, stream_ptr);
    if (dtype == 2) return _launch_add_rmsnorm<float>(x, r, w, eps, hout, nout, rows, D, stream_ptr);
    return -2;
}

extern "C" int portable_rmsnorm_raw(
    int dtype, const void* x, const void* w, float eps,
    void* y, int rows, int D, int group, long long stride, void* stream_ptr
) {
    if (dtype == 0) return _launch_rmsnorm<gpu_f16>(x, w, eps, y, rows, D, group, stride, stream_ptr);
    if (dtype == 1) return _launch_rmsnorm<gpu_bf16>(x, w, eps, y, rows, D, group, stride, stream_ptr);
    if (dtype == 2) return _launch_rmsnorm<float>(x, w, eps, y, rows, D, group, stride, stream_ptr);
    return -2;
}

// dtype codes of z / out: 0 f16, 1 bf16, 2 f32; h_f32 != 0: h is fp32 whatever z is (the recurrence output), else h has z's dtype
extern "C" int portable_gated_norm_raw(
    int dtype, int h_f32, const void* h, const void* z, const void* w_f32, float eps,
    void* out, int rows, int D, int wmod, int sig, int gf, void* stream_ptr
) {
    if (dtype == 0) return h_f32 ? _launch_gated_norm<float, gpu_f16>(h, z, w_f32, eps, out, rows, D, wmod, sig, gf, stream_ptr)
                                 : _launch_gated_norm<gpu_f16, gpu_f16>(h, z, w_f32, eps, out, rows, D, wmod, sig, gf, stream_ptr);
    if (dtype == 1) return h_f32 ? _launch_gated_norm<float, gpu_bf16>(h, z, w_f32, eps, out, rows, D, wmod, sig, gf, stream_ptr)
                                 : _launch_gated_norm<gpu_bf16, gpu_bf16>(h, z, w_f32, eps, out, rows, D, wmod, sig, gf, stream_ptr);
    if (dtype == 2) return _launch_gated_norm<float, float>(h, z, w_f32, eps, out, rows, D, wmod, sig, gf, stream_ptr);
    return -2;
}

extern "C" int portable_swiglu_raw(
    int dtype, const void* g, const void* u, void* y, int N, float limit, void* stream_ptr
) {
    if (dtype == 0) return _launch_swiglu<gpu_f16>(g, u, y, N, limit, stream_ptr);
    if (dtype == 1) return _launch_swiglu<gpu_bf16>(g, u, y, N, limit, stream_ptr);
    if (dtype == 2) return _launch_swiglu<float>(g, u, y, N, limit, stream_ptr);
    return -2;
}

extern "C" int portable_rope_raw(
    int dtype, const void* x, const void* cs, const void* sn, void* y,
    int rows, int D, int interleaved, void* stream_ptr
) {
    if (dtype == 0) return _launch_rope<gpu_f16>(x, cs, sn, y, rows, D, interleaved, stream_ptr);
    if (dtype == 1) return _launch_rope<gpu_bf16>(x, cs, sn, y, rows, D, interleaved, stream_ptr);
    if (dtype == 2) return _launch_rope<float>(x, cs, sn, y, rows, D, interleaved, stream_ptr);
    return -2;
}

__global__ void k_portable_moe_group(
    const int* __restrict__ flat, gpu_u32 S, gpu_u32 K, gpu_u32* __restrict__ order, gpu_u32* __restrict__ inv, int* __restrict__ idx, gpu_u32* __restrict__ rows
) {
    __shared__ gpu_u32 cnt[1024];
    __shared__ gpu_u32 cur[1024];
    __shared__ gpu_u32 scan[1024];
    portable_moe_group_core(flat, S, K, order, inv, idx, rows, cnt, cur, scan, GPU_MAKE_CTX_TG());
}

#if !defined(KYOJIN_PORTABLE_GLUE_STANDALONE)

static inline int _portable_dtype_code(at::ScalarType st) {
    if (st == at::kHalf) return 0;
    if (st == at::kBFloat16) return 1;
    if (st == at::kFloat) return 2;
    return -1;
}

static inline const float* _portable_f32(const at::Tensor& t, int64_t n, const char* what) {
    TORCH_CHECK(t.scalar_type() == at::kFloat && t.is_contiguous() && t.numel() == n, what);
    return t.data_ptr<float>();
}

// x [rows, C] fp32 (unit column stride); ring [16, C] fp32 (any row stride); w [C, 4]; dyn [rows, heads, 4] or [rows, heads * 4]; res [rows, C].
// out: (row, head of 128, d) at row * s_row + head * s_head + d, fp32 / fp16 / bf16. pos: int32 / int64 device positions.
// batch: rows = sequences (see k_portable_short_conv), slot = their ring slots, or with ptab their ring addresses; `flags` = PORTABLE_SC_*.
void portable_short_conv(at::Tensor x, at::Tensor ring, at::Tensor w, c10::optional<at::Tensor> dyn, c10::optional<at::Tensor> res, at::Tensor out,
                         at::Tensor pos, c10::optional<at::Tensor> slot, int64_t out_mod, int64_t s_row, int64_t s_head, int64_t s_slot, double inv,
                         double thr, int64_t flags, int64_t seq_t) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kFloat && x.stride(1) == 1, "portable_short_conv: x fp32 [rows, C]");
    const int64_t R = x.size(0), C = x.size(1);
    TORCH_CHECK(C % 128 == 0 && ring.scalar_type() == at::kFloat && ring.size(-2) == PORTABLE_SC_PERIOD && ring.stride(-1) == 1,
                "portable_short_conv: C % 128 == 0, ring fp32 [16, C]");
    _portable_f32(w, C * 4, "portable_short_conv: w fp32 [C, 4] contiguous");
    ScShape s{};
    s.C = (gpu_u32)C; s.Wt = 128u; s.k = 4u; s.rows = (gpu_u32)R; s.dg = (gpu_u32)C;
    s.sx = (gpu_u32)x.stride(0); s.sh = (gpu_u32)ring.stride(-2); s.soh = (gpu_u32)s_head;
    const float* dp = nullptr;
    const float* rp = nullptr;
    gpu_u32 fl = (gpu_u32)flags;
    if (dyn.has_value()) {
        TORCH_CHECK(dyn->scalar_type() == at::kFloat && dyn->stride(-1) == 1 && dyn->size(0) == R, "portable_short_conv: dyn fp32 [rows, heads, 4]");
        const int64_t nh = dyn->numel() / (R > 0 ? R : 1) / 4;
        dp = dyn->data_ptr<float>(); s.sdyn = (gpu_u32)dyn->stride(0); s.dg = (gpu_u32)(C / nh); fl |= PORTABLE_SC_DYN;
    }
    if (res.has_value()) {
        TORCH_CHECK(res->scalar_type() == at::kFloat && res->stride(-1) == 1, "portable_short_conv: res fp32 [rows, C]");
        rp = res->data_ptr<float>(); s.sres = (gpu_u32)res->stride(0); fl |= PORTABLE_SC_ADD;
    }
    TORCH_CHECK(pos.scalar_type() == at::kInt || pos.scalar_type() == at::kLong, "portable_short_conv: pos int32 / int64");
    const void* pp = pos.data_ptr();
    if (pos.scalar_type() == at::kLong) fl |= PORTABLE_SC_POS64;
    const void* sl = nullptr;
    if (slot.has_value()) { sl = slot->data_ptr(); if (slot->scalar_type() == at::kLong) fl |= PORTABLE_SC_SLOT64; }
    if (R == 0) return;
    TORCH_CHECK(R <= 65535, "portable_short_conv: rows <= 65535");
    int st_rows = 1;
    if ((fl & PORTABLE_SC_BATCH) != 0u) {
        st_rows = seq_t > 0 ? (int)seq_t : 1;
        TORCH_CHECK(st_rows >= 1 && st_rows <= 8, "portable_short_conv: batch seq_t must be 1..8");
        TORCH_CHECK(R % st_rows == 0, "portable_short_conv: rows must be divisible by seq_t");
        const int64_t B = R / st_rows;
        TORCH_CHECK(slot.has_value() && slot->numel() == B, "portable_short_conv: slot must have B = rows / seq_t elements");
        TORCH_CHECK(pos.numel() == R || pos.numel() == B, "portable_short_conv: pos must have B or B * seq_t elements");
        if (pos.numel() == R) fl |= PORTABLE_SC_POS_PER_ROW;
        s.rows = (gpu_u32)st_rows;
    }
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid((gpu_u32)(C / 128), (gpu_u32)R);
    float* rg = ring.data_ptr<float>();
    TORCH_CHECK((fl & (PORTABLE_SC_RING | PORTABLE_SC_STORE)) == (PORTABLE_SC_RING | PORTABLE_SC_STORE), "portable_short_conv: a stored ring");
    const bool norm = (fl & (PORTABLE_SC_L2CLIP | PORTABLE_SC_RMS)) != 0u;
    const int dyn_kind = (fl & PORTABLE_SC_DYN) == 0u ? 0 : s.dg == 128u ? 2 : 1;
#define KY_SC(TO, DYN, NORM) k_portable_short_conv<TO, DYN, NORM><<<grid, 128, 0, st>>>(x.data_ptr<float>(), rg, w.data_ptr<float>(), dp, rp, \
        (TO*)out.data_ptr(), pp, sl, s, (gpu_u32)s_row, (gpu_u64)s_slot, (int)out_mod, (float)inv, (float)thr, fl, st_rows)
#define KY_SC_DYN(TO, NORM) if (dyn_kind == 0) { KY_SC(TO, 0, NORM); } else if (dyn_kind == 1) { KY_SC(TO, 1, NORM); } else { KY_SC(TO, 2, NORM); }
#define KY_SC_ANY(TO) if (norm) { KY_SC_DYN(TO, true) } else { KY_SC_DYN(TO, false) }
    switch (_portable_dtype_code(out.scalar_type())) {
        case 0: KY_SC_ANY(gpu_f16); break;
        case 1: KY_SC_ANY(gpu_bf16); break;
        case 2: KY_SC_ANY(float); break;
        default: TORCH_CHECK(false, "portable_short_conv: out fp32 / fp16 / bf16");
    }
#undef KY_SC_ANY
#undef KY_SC_DYN
#undef KY_SC
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_short_conv: kernel launch failed");
}

// x [T, heads, D] fp32 -> y; scale fp32 [D] or [heads, D]
void portable_head_clip(at::Tensor x, c10::optional<at::Tensor> scale, double thr, at::Tensor y) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.scalar_type() == at::kFloat && x.is_contiguous() && y.scalar_type() == at::kFloat
                && y.is_contiguous() && y.numel() == x.numel(), "portable_head_clip: x, y fp32 [T, heads, D] contiguous");
    const int64_t T = x.size(0), NH = x.size(1), D = x.size(2);
    const float* xp = x.data_ptr<float>();
    const float* sp = xp;
    gpu_u32 fl = 0u, ss = 0u;
    if (scale.has_value()) {
        ss = scale->numel() == D ? 0u : (gpu_u32)D;
        sp = _portable_f32(*scale, ss ? NH * D : D, "portable_head_clip: scale fp32 [D] or [heads, D]");
        fl |= PORTABLE_CLIP_SCALE;
    }
    if (T * NH == 0 || D == 0) return;
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    k_portable_head_clip<<<(gpu_u32)(T * NH), _pick_tg((gpu_u32)D), 0, st>>>(xp, sp, xp, y.data_ptr<float>(), (gpu_u32)NH, (gpu_u32)D, ss, (float)thr, fl);
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_head_clip: kernel launch failed");
}

// q [T, heads * D], r [T, heads * DR] fp32 -> yq, yr; tau fp32 [T]; table [DR, EXT] or [EXT, DR] -> ob [T, heads, EXT]
void portable_qr_clip(at::Tensor q, at::Tensor sq, at::Tensor r, at::Tensor sr, int64_t heads, double thr_q, double thr_r,
                      c10::optional<at::Tensor> tau, c10::optional<at::Tensor> table, at::Tensor yq, at::Tensor yr, c10::optional<at::Tensor> ob) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 2 && r.dim() == 2 && heads > 0 && q.size(1) % heads == 0 && r.size(1) % heads == 0 && r.size(0) == q.size(0),
                "portable_qr_clip: q [T, heads * D], r [T, heads * DR]");
    const int64_t T = q.size(0), D = q.size(1) / heads, DR = r.size(1) / heads;
    const float* qp = _portable_f32(q, T * heads * D, "portable_qr_clip: q fp32 contiguous");
    const float* rp = _portable_f32(r, T * heads * DR, "portable_qr_clip: r fp32 contiguous");
    const gpu_u32 ssq = sq.numel() == D ? 0u : (gpu_u32)D, ssr = sr.numel() == DR ? 0u : (gpu_u32)DR;
    const float* sqp = _portable_f32(sq, ssq ? heads * D : D, "portable_qr_clip: sq fp32 [D] or [heads, D]");
    const float* srp = _portable_f32(sr, ssr ? heads * DR : DR, "portable_qr_clip: sr fp32 [DR] or [heads, DR]");
    _portable_f32(yq, T * heads * D, "portable_qr_clip: yq");
    _portable_f32(yr, T * heads * DR, "portable_qr_clip: yr");
    gpu_u32 fl = PORTABLE_CLIP_SCALE, EXT = 0u, s_tr = 0u, s_te = 0u;
    const float* tp = qp;
    if (tau.has_value()) { tp = _portable_f32(*tau, T, "portable_qr_clip: tau fp32 [T]"); fl |= PORTABLE_CLIP_TAU; }
    const void* tb = qp;
    float* obp = yq.data_ptr<float>();
    int dt = 2;
    if (table.has_value()) {
        TORCH_CHECK(table->dim() == 2 && DR <= PORTABLE_CLIP_MAXR && ob.has_value(), "portable_qr_clip: table 2-D, rank <= 64, with ob");
        const int64_t ax = table->size(0) == DR ? 0 : 1;
        TORCH_CHECK(table->size(ax) == DR, "portable_qr_clip: table rank axis");
        EXT = (gpu_u32)table->size(1 - ax);
        s_tr = (gpu_u32)table->stride(ax);
        s_te = (gpu_u32)table->stride(1 - ax);
        dt = _portable_dtype_code(table->scalar_type());
        TORCH_CHECK(dt >= 0 && ob->scalar_type() == at::kFloat && ob->is_contiguous() && ob->numel() == T * heads * (int64_t)EXT, "portable_qr_clip: ob fp32 [T, heads, EXT]");
        tb = table->data_ptr();
        obp = ob->data_ptr<float>();
    }
    if (T == 0) return;
    const c10::cuda::CUDAGuard guard(q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const gpu_u32 rows = (gpu_u32)(T * heads), tg = EXT ? 256u : _pick_tg((gpu_u32)D);
    float* yqp = yq.data_ptr<float>();
    float* yrp = yr.data_ptr<float>();
    if (dt == 0) { k_portable_qr_clip<gpu_f16><<<rows, tg, 0, st>>>(qp, sqp, yqp, rp, srp, yrp, tp, (const gpu_f16*)tb, obp, (gpu_u32)heads, (gpu_u32)D, (gpu_u32)DR, ssq, ssr, (float)thr_q, (float)thr_r, fl, EXT, s_tr, s_te); }
    else if (dt == 1) { k_portable_qr_clip<gpu_bf16><<<rows, tg, 0, st>>>(qp, sqp, yqp, rp, srp, yrp, tp, (const gpu_bf16*)tb, obp, (gpu_u32)heads, (gpu_u32)D, (gpu_u32)DR, ssq, ssr, (float)thr_q, (float)thr_r, fl, EXT, s_tr, s_te); }
    else { k_portable_qr_clip<float><<<rows, tg, 0, st>>>(qp, sqp, yqp, rp, srp, yrp, tp, (const float*)tb, obp, (gpu_u32)heads, (gpu_u32)D, (gpu_u32)DR, ssq, ssr, (float)thr_q, (float)thr_r, fl, EXT, s_tr, s_te); }
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_qr_clip: kernel launch failed");
}

void portable_add_rmsnorm(
    at::Tensor x, at::Tensor r, at::Tensor w, double eps, at::Tensor hout, at::Tensor nout
) {
    TORCH_CHECK(
        x.is_cuda() && r.is_cuda() && w.is_cuda() && hout.is_cuda() && nout.is_cuda(),
        "portable_add_rmsnorm: all tensors must be on GPU");
    TORCH_CHECK(
        x.device() == r.device() && x.device() == w.device()
            && x.device() == hout.device() && x.device() == nout.device(),
        "portable_add_rmsnorm: all tensors must be on the same device");
    TORCH_CHECK(
        x.is_contiguous() && r.is_contiguous() && w.is_contiguous()
            && hout.is_contiguous() && nout.is_contiguous(),
        "portable_add_rmsnorm: all tensors must be contiguous");
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_add_rmsnorm: x must be float16, bfloat16, or float32");
    TORCH_CHECK(
        r.scalar_type() == x.scalar_type() && w.scalar_type() == x.scalar_type()
            && hout.scalar_type() == x.scalar_type() && nout.scalar_type() == x.scalar_type(),
        "portable_add_rmsnorm: dtype mismatch");
    TORCH_CHECK(x.dim() >= 1, "portable_add_rmsnorm: x must have dim >= 1");
    TORCH_CHECK(
        r.sizes() == x.sizes() && hout.sizes() == x.sizes() && nout.sizes() == x.sizes(),
        "portable_add_rmsnorm: shape mismatch");
    const int64_t D = x.size(-1);
    TORCH_CHECK(w.dim() == 1 && w.size(0) == D, "portable_add_rmsnorm: w must have shape [D]");
    if (x.numel() == 0) return;
    const int64_t rows = x.numel() / D;
    TORCH_CHECK(
        D <= std::numeric_limits<int>::max() && rows <= std::numeric_limits<int>::max(),
        "portable_add_rmsnorm: tensor dimensions exceed int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = portable_add_rmsnorm_raw(
        dt, x.data_ptr(), r.data_ptr(), w.data_ptr(), static_cast<float>(eps),
        hout.data_ptr(), nout.data_ptr(), static_cast<int>(rows), static_cast<int>(D),
        static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "portable_add_rmsnorm: kernel launch failed");
}

void portable_rmsnorm(at::Tensor x, at::Tensor w, double eps, at::Tensor y) {
    TORCH_CHECK(x.is_cuda() && w.is_cuda() && y.is_cuda(), "portable_rmsnorm: all tensors must be on GPU");
    TORCH_CHECK(
        x.device() == w.device() && x.device() == y.device(),
        "portable_rmsnorm: all tensors must be on the same device");
    TORCH_CHECK(
        (x.is_contiguous() || (x.dim() == 2 && x.stride(1) == 1)) && w.is_contiguous() && y.is_contiguous(),
        "portable_rmsnorm: x must be contiguous or a 2-D row-strided view, w and y contiguous");
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_rmsnorm: x must be float16, bfloat16, or float32");
    TORCH_CHECK(
        w.scalar_type() == x.scalar_type() && y.scalar_type() == x.scalar_type(),
        "portable_rmsnorm: dtype mismatch");
    TORCH_CHECK(x.dim() >= 1, "portable_rmsnorm: x must have dim >= 1");
    TORCH_CHECK(y.sizes() == x.sizes(), "portable_rmsnorm: shape mismatch");
    TORCH_CHECK(w.dim() == 1 && w.size(0) > 0 && x.size(-1) % w.size(0) == 0, "portable_rmsnorm: w must have shape [D], D dividing x's last size");
    const int64_t D = w.size(0);      // norms over D values: the last axis of x, or its heads
    if (x.numel() == 0) return;
    const bool flat = x.is_contiguous();
    const int64_t group = flat ? 1 : x.size(1) / D, stride = flat ? D : x.stride(0);
    const int64_t rows = x.numel() / D;
    TORCH_CHECK(
        D <= std::numeric_limits<int>::max() && rows <= std::numeric_limits<int>::max(),
        "portable_rmsnorm: tensor dimensions exceed int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = portable_rmsnorm_raw(
        dt, x.data_ptr(), w.data_ptr(), static_cast<float>(eps),
        y.data_ptr(), static_cast<int>(rows), static_cast<int>(D), static_cast<int>(group), static_cast<long long>(stride),
        static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "portable_rmsnorm: kernel launch failed");
}

void portable_gated_rmsnorm(at::Tensor h, at::Tensor z, at::Tensor w, double eps, at::Tensor out, int64_t wmod, int64_t sig, int64_t gf) {
    const char* nm = "portable_gated_rmsnorm";
    TORCH_CHECK(h.is_cuda() && z.is_cuda() && w.is_cuda() && out.is_cuda(), nm, ": all tensors must be on GPU");
    TORCH_CHECK(h.device() == z.device() && h.device() == w.device() && h.device() == out.device(), nm, ": all tensors must be on the same device");
    TORCH_CHECK(h.is_contiguous() && z.is_contiguous() && w.is_contiguous() && out.is_contiguous(), nm, ": all tensors must be contiguous");
    const int dt = _portable_dtype_code(z.scalar_type());
    TORCH_CHECK(dt >= 0, nm, ": z must be float16, bfloat16, or float32");
    const bool h32 = h.scalar_type() == at::kFloat;
    TORCH_CHECK(h.scalar_type() == z.scalar_type() || h32, nm, ": h must have z's dtype or be float32");
    TORCH_CHECK(out.scalar_type() == z.scalar_type(), nm, ": out dtype must match z");
    TORCH_CHECK(w.scalar_type() == at::kFloat, nm, ": w must be float32");
    TORCH_CHECK(h.dim() >= 1 && z.sizes() == h.sizes() && out.sizes() == h.sizes(), nm, ": shape mismatch");
    const int64_t D = h.size(-1);
    TORCH_CHECK(wmod >= 0 && w.numel() == (wmod == 0 ? D : wmod * D), nm, ": w must hold [D] (wmod 0) or [wmod, D]");
    if (h.numel() == 0) return;
    const int64_t rows = h.numel() / D;
    TORCH_CHECK(wmod == 0 || rows % wmod == 0, nm, ": rows must be a multiple of wmod");
    TORCH_CHECK(D <= std::numeric_limits<int>::max() && rows <= std::numeric_limits<int>::max(), nm, ": tensor dimensions exceed int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(h.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = portable_gated_norm_raw(
        dt, h32 ? 1 : 0, h.data_ptr(), z.data_ptr(), w.data_ptr(), static_cast<float>(eps),
        out.data_ptr(), static_cast<int>(rows), static_cast<int>(D), static_cast<int>(wmod), static_cast<int>(sig), static_cast<int>(gf),
        static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, nm, ": kernel launch failed");
}

void portable_swiglu(at::Tensor g, at::Tensor u, at::Tensor y, double limit) {
    TORCH_CHECK(g.is_cuda() && u.is_cuda() && y.is_cuda(), "portable_swiglu: all tensors must be on GPU");
    TORCH_CHECK(
        g.device() == u.device() && g.device() == y.device(),
        "portable_swiglu: all tensors must be on the same device");
    TORCH_CHECK(
        g.is_contiguous() && u.is_contiguous() && y.is_contiguous(),
        "portable_swiglu: all tensors must be contiguous");
    const int dt = _portable_dtype_code(g.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_swiglu: g must be float16, bfloat16, or float32");
    TORCH_CHECK(
        u.scalar_type() == g.scalar_type() && y.scalar_type() == g.scalar_type(),
        "portable_swiglu: dtype mismatch");
    TORCH_CHECK(u.sizes() == g.sizes() && y.sizes() == g.sizes(), "portable_swiglu: shape mismatch");
    const int64_t N = g.numel();
    if (N == 0) return;
    TORCH_CHECK(N <= std::numeric_limits<int>::max(), "portable_swiglu: numel exceeds int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(g.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = portable_swiglu_raw(
        dt, g.data_ptr(), u.data_ptr(), y.data_ptr(), static_cast<int>(N), static_cast<float>(limit),
        static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "portable_swiglu: kernel launch failed");
}


// y [R, K] = fp16(w [R, K] * scale), w bf16 or fp16, any row strides, K a multiple of 8
void portable_swiglu_rows(at::Tensor g, at::Tensor u, at::Tensor y, c10::optional<at::Tensor> y16, double limit) {
    TORCH_CHECK(g.is_cuda() && u.is_cuda() && y.is_cuda() && g.device() == u.device() && g.device() == y.device() && g.dim() == 2 && g.stride(1) == 1 && u.dim() == 2
                && u.stride(1) == 1 && g.sizes() == u.sizes() && g.sizes() == y.sizes() && y.is_contiguous(), "portable_swiglu_rows: [R, C] on one device, y without gaps");
    const int dt = _portable_dtype_code(g.scalar_type());
    TORCH_CHECK(dt >= 0 && u.scalar_type() == g.scalar_type() && y.scalar_type() == g.scalar_type(), "portable_swiglu_rows: one float type");
    TORCH_CHECK(!y16 || (y16->is_cuda() && y16->device() == g.device() && y16->scalar_type() == at::kHalf && y16->sizes() == g.sizes() && y16->is_contiguous()), "portable_swiglu_rows: y16 fp16 [R, C]");
    if (g.numel() == 0) return;
    const int64_t blocks = (g.size(0) * ((g.size(1) + 7) / 8) + 255) / 256;
    TORCH_CHECK(blocks * 256 <= std::numeric_limits<int>::max() && std::max(g.stride(0), u.stride(0)) <= std::numeric_limits<int>::max(), "portable_swiglu_rows: too large");
    gpu_stream_t st = (gpu_stream_t)at::cuda::getCurrentCUDAStream(g.device().index()).stream();
#define KYOJIN_SR(T_) k_portable_swiglu_rows<T_><<<(unsigned)blocks, 256, 0, st>>>((const T_*)g.data_ptr(), (const T_*)u.data_ptr(), (T_*)y.data_ptr(), \
        y16 ? (gpu_f16*)y16->data_ptr() : nullptr, (gpu_u32)g.size(0), (gpu_u32)g.size(1), (gpu_u32)g.stride(0), (gpu_u32)u.stride(0), static_cast<float>(limit))
    if (dt == 0) KYOJIN_SR(gpu_f16); else if (dt == 1) KYOJIN_SR(gpu_bf16); else KYOJIN_SR(float);
#undef KYOJIN_SR
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_swiglu_rows: kernel launch failed");
}


void portable_rows_cast(at::Tensor w, double scale, at::Tensor y) {
    TORCH_CHECK(w.is_cuda() && y.is_cuda() && w.device() == y.device() && w.dim() == 2 && w.sizes() == y.sizes() && w.stride(1) == 1 && y.stride(1) == 1
                && w.size(1) % 8 == 0 && y.scalar_type() == at::kHalf, "portable_rows_cast: [R, K] with K % 8 == 0 on one device, y fp16");
    const int dt = _portable_dtype_code(w.scalar_type());
    TORCH_CHECK(dt == 0 || dt == 1, "portable_rows_cast: w fp16 or bf16");
    if (w.numel() == 0) return;
    const int64_t blocks = (w.numel() / 8 + 255) / 256;
    TORCH_CHECK(blocks * 256 <= std::numeric_limits<int>::max() && w.stride(0) <= std::numeric_limits<int>::max(), "portable_rows_cast: too many elements");
    const at::cuda::OptionalCUDAGuard guard(w.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
#define KYOJIN_RC(T_) k_portable_rows_cast<T_><<<(unsigned)blocks, 256, 0, st>>>((const T_*)w.data_ptr(), (gpu_f16*)y.data_ptr(), (float)scale, \
        (gpu_u32)w.size(0), (gpu_u32)(w.size(1) / 8), (gpu_u32)w.stride(0), (gpu_u32)y.stride(0))
    if (dt == 0) KYOJIN_RC(gpu_f16); else KYOJIN_RC(gpu_bf16);
#undef KYOJIN_RC
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_rows_cast: kernel launch failed");
}


void portable_kda_gates(at::Tensor f, at::Tensor dt, at::Tensor alog, at::Tensor g, int64_t dk, double lb) {
    TORCH_CHECK(f.is_cuda() && dt.is_cuda() && alog.is_cuda() && g.is_cuda(), "portable_kda_gates: all tensors must be on GPU");
    TORCH_CHECK(f.is_contiguous() && dt.is_contiguous() && alog.is_contiguous() && g.is_contiguous(), "portable_kda_gates: contiguous tensors");
    const int d = _portable_dtype_code(f.scalar_type());
    TORCH_CHECK(d >= 0, "portable_kda_gates: f must be float16, bfloat16, or float32");
    TORCH_CHECK(dt.scalar_type() == at::kFloat && alog.scalar_type() == at::kFloat && g.scalar_type() == at::kFloat, "portable_kda_gates: dt, A_log, g are float32");
    TORCH_CHECK(f.dim() == 2 && g.numel() == f.numel() && dk > 0 && f.size(1) % dk == 0 && dt.numel() == f.size(1) && alog.numel() == f.size(1) / dk,
                "portable_kda_gates: shapes");
    const int64_t N = f.numel(), C = f.size(1);
    if (N == 0) return;
    TORCH_CHECK(N <= std::numeric_limits<int>::max(), "portable_kda_gates: numel exceeds int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(f.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    const gpu_u32 tg = 256u, blocks = (((gpu_u32)N + 3u) / 4u + tg - 1u) / tg;
#define KY_KG(T) k_portable_kda_gates<T><<<blocks, tg, 0, st>>>((const T*)f.data_ptr(), dt.data_ptr<float>(), alog.data_ptr<float>(), g.data_ptr<float>(), \
        (gpu_u32)N, (gpu_u32)C, (gpu_u32)dk, (float)lb)
    if (d == 0) { KY_KG(gpu_f16); } else if (d == 1) { KY_KG(gpu_bf16); } else { KY_KG(float); }
#undef KY_KG
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_kda_gates: kernel launch failed");
}

void portable_exl3_rows(at::Tensor packed, at::Tensor ids, at::Tensor cb, at::Tensor signs, at::Tensor y) {
    TORCH_CHECK(packed.is_cuda() && ids.is_cuda() && cb.is_cuda() && signs.is_cuda() && y.is_cuda(), "portable_exl3_rows: all tensors must be on GPU");
    TORCH_CHECK(packed.scalar_type() == at::kShort && ids.scalar_type() == at::kLong && cb.scalar_type() == at::kHalf
                && signs.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat, "portable_exl3_rows: dtypes int16 / int64 / fp16 / fp32 / fp32");
    TORCH_CHECK(packed.is_contiguous() && ids.is_contiguous() && cb.is_contiguous() && signs.is_contiguous() && y.is_contiguous(), "portable_exl3_rows: contiguous");
    TORCH_CHECK(packed.dim() == 2 && signs.dim() == 2 && signs.size(1) == 256 && cb.numel() == 65536, "portable_exl3_rows: shapes");
    const int64_t groups = signs.size(0), n = ids.numel();
    TORCH_CHECK(packed.size(1) % groups == 0, "portable_exl3_rows: row width not a multiple of the group count");
    const int64_t pw = packed.size(1) / groups;
    TORCH_CHECK(((pw - 1) * 16) % 256 == 0 && (pw - 1) * 16 / 256 >= 1 && (pw - 1) * 16 / 256 <= 16, "portable_exl3_rows: not a 256-wide trellis ring");
    TORCH_CHECK(y.numel() == n * groups * 256, "portable_exl3_rows: output size");
    TORCH_CHECK(groups <= 65535 && n <= 65535, "portable_exl3_rows: grid bounds");
    if (n == 0) return;
    const at::cuda::OptionalCUDAGuard guard(packed.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    k_portable_exl3_rows<<<dim3((unsigned)groups, (unsigned)n), 256, 0, (gpu_stream_t)stream>>>(
        (const unsigned short*)packed.data_ptr(), (const gpu_u64*)ids.data_ptr(), (const gpu_f16*)cb.data_ptr(),
        (const float*)signs.data_ptr(), (float*)y.data_ptr(), (gpu_u32)groups, (gpu_u32)pw, (gpu_u32)((pw - 1) * 16 / 256));
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_exl3_rows: kernel launch failed");
}


void portable_qsa_qnorm(at::Tensor q, at::Tensor w, double eps, at::Tensor y) {
    TORCH_CHECK(q.is_cuda() && w.is_cuda() && y.is_cuda(), "portable_qsa_qnorm: all tensors must be on GPU");
    TORCH_CHECK(q.is_contiguous() && w.is_contiguous() && y.is_contiguous(), "portable_qsa_qnorm: contiguous");
    TORCH_CHECK(w.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat && q.dim() == 2 && w.numel() == q.size(1) && y.sizes() == q.sizes(),
                "portable_qsa_qnorm: q [H, D] (fp16/bf16/fp32), w fp32 [D], y fp32 [H, D]");
    const int dt = _portable_dtype_code(q.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_qsa_qnorm: q dtype");
    const at::cuda::OptionalCUDAGuard guard(q.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    const gpu_u32 H = (gpu_u32)q.size(0), D = (gpu_u32)q.size(1), tg = _pick_tg(D);
    if (dt == 0) { k_portable_qsa_qnorm<gpu_f16><<<H, tg, 0, st>>>((const gpu_f16*)q.data_ptr(), (const float*)w.data_ptr(), (float)eps, (float*)y.data_ptr(), D); }
    else if (dt == 1) { k_portable_qsa_qnorm<gpu_bf16><<<H, tg, 0, st>>>((const gpu_bf16*)q.data_ptr(), (const float*)w.data_ptr(), (float)eps, (float*)y.data_ptr(), D); }
    else { k_portable_qsa_qnorm<float><<<H, tg, 0, st>>>((const float*)q.data_ptr(), (const float*)w.data_ptr(), (float)eps, (float*)y.data_ptr(), D); }
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_qsa_qnorm: kernel launch failed");
}

// engram epilogue: x [T, HC, D] (fp16 / bf16 / fp32), kvv [T, (HC + 1) * D] (x's dtype or fp32), fp32 kb / gate / hcs / pg / live -> out like x (D % 4 == 0, D <= 4096)
void portable_engram_epilogue(at::Tensor x, at::Tensor kvv, at::Tensor kb, at::Tensor gate, at::Tensor hcs, at::Tensor pg, at::Tensor live, double eps, int64_t round_x, at::Tensor out) {
    const int64_t T = x.size(0), HC = x.size(1), D = x.size(2);
    const bool kf = kvv.scalar_type() == at::kFloat;
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && D % 4 == 0 && D <= 4096 && x.is_contiguous() && kvv.is_contiguous() && out.is_contiguous() && kvv.numel() == T * (HC + 1) * D
                && (kf || kvv.scalar_type() == x.scalar_type()) && (kf || x.scalar_type() != at::kFloat), "portable_engram_epilogue: layout");
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
#define KJ_ENG(XT, KT) k_portable_engram_epilogue<XT, KT><<<dim3((unsigned)HC, (unsigned)T), 256, 0, st>>>((const XT*)x.data_ptr(), (const KT*)kvv.data_ptr(), (const float*)kb.data_ptr(), \
        (const float*)gate.data_ptr(), (const float*)hcs.data_ptr(), (const float*)pg.data_ptr(), (const float*)live.data_ptr(), (XT*)out.data_ptr(), (gpu_u32)D, (gpu_u32)HC, (float)eps, (gpu_u32)round_x)
    if (x.scalar_type() == at::kHalf) { if (kf) { KJ_ENG(gpu_f16, float); } else { KJ_ENG(gpu_f16, gpu_f16); } }
    else if (x.scalar_type() == at::kBFloat16) { if (kf) { KJ_ENG(gpu_bf16, float); } else { KJ_ENG(gpu_bf16, gpu_bf16); } }
    else { KJ_ENG(float, float); }
#undef KJ_ENG
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_engram_epilogue: kernel launch failed");
}

void portable_qsa_score(at::Tensor q, at::Tensor blk, at::Tensor pos, int64_t ratio, double scale, at::Tensor sc) {
    TORCH_CHECK(q.is_cuda() && blk.is_cuda() && pos.is_cuda() && sc.is_cuda(), "portable_qsa_score: all tensors must be on GPU");
    TORCH_CHECK(q.scalar_type() == at::kFloat && blk.scalar_type() == at::kFloat && sc.scalar_type() == at::kFloat && pos.scalar_type() == at::kLong,
                "portable_qsa_score: q / blk / sc fp32, pos int64");
    TORCH_CHECK(q.is_contiguous() && blk.is_contiguous() && sc.is_contiguous() && pos.is_contiguous() && pos.numel() >= 1 && ratio >= 1, "portable_qsa_score: layout");
    TORCH_CHECK(q.dim() == 2 && blk.dim() == 2 && q.size(1) == blk.size(1) && sc.numel() == blk.size(0), "portable_qsa_score: shapes");
    const at::cuda::OptionalCUDAGuard guard(q.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    const gpu_u32 cap = (gpu_u32)blk.size(0), tg = 256u, wpb = tg / 32u;
    if (cap == 0u) return;
    k_portable_qsa_score<<<(cap + wpb - 1u) / wpb, tg, 0, st>>>((const float*)q.data_ptr(), (const float*)blk.data_ptr(), (const long*)pos.data_ptr(),
        (float*)sc.data_ptr(), (gpu_u32)q.size(0), (gpu_u32)q.size(1), cap, (gpu_u32)ratio, (float)scale);
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_qsa_score: kernel launch failed");
}


void portable_topn_rank(at::Tensor sc, int64_t n, at::Tensor v, at::Tensor idx, at::Tensor ok) {
    TORCH_CHECK(sc.is_cuda() && v.is_cuda() && idx.is_cuda() && ok.is_cuda(), "portable_topn_rank: all tensors must be on GPU");
    TORCH_CHECK(sc.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat && idx.scalar_type() == at::kLong && ok.scalar_type() == at::kByte,
                "portable_topn_rank: dtypes fp32 / fp32 / int64 / uint8");
    TORCH_CHECK(sc.dim() == 2 && sc.is_contiguous() && v.is_contiguous() && idx.is_contiguous() && ok.is_contiguous(), "portable_topn_rank: layout");
    const int64_t R = sc.size(0), P = sc.size(1);
    TORCH_CHECK(P >= 1 && P <= (int64_t)PORTABLE_TOPN_MAXP && n >= 1 && n <= P && R >= 1 && R <= 65535, "portable_topn_rank: bounds");
    TORCH_CHECK(v.numel() == R * n && idx.numel() == R * n && ok.numel() == R * n, "portable_topn_rank: output sizes");
    const at::cuda::OptionalCUDAGuard guard(sc.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    k_portable_topn_rank<<<dim3((unsigned)((P + 31) / 32), (unsigned)R), 256, 0, st>>>(
        (const float*)sc.data_ptr(), (float*)v.data_ptr(), (long*)idx.data_ptr(), (unsigned char*)ok.data_ptr(), (gpu_u32)P, (gpu_u32)n);
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_topn_rank: kernel launch failed");
}

// Radix-select top-n (see portable_topn_sel_core): P <= PORTABLE_TOPN_SEL_MAXP, n <= PORTABLE_TOPN_SEL_MAXN. Same outputs as portable_topn_rank.
void portable_topn_sel(at::Tensor sc, int64_t n, at::Tensor v, at::Tensor idx, at::Tensor ok) {
    TORCH_CHECK(sc.is_cuda() && v.is_cuda() && idx.is_cuda() && ok.is_cuda(), "portable_topn_sel: all tensors must be on GPU");
    TORCH_CHECK(sc.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat && idx.scalar_type() == at::kLong && ok.scalar_type() == at::kByte,
                "portable_topn_sel: dtypes fp32 / fp32 / int64 / uint8");
    TORCH_CHECK(sc.dim() == 2 && sc.is_contiguous() && v.is_contiguous() && idx.is_contiguous() && ok.is_contiguous(), "portable_topn_sel: layout");
    const int64_t R = sc.size(0), P = sc.size(1);
    TORCH_CHECK(P >= 1 && P <= (int64_t)PORTABLE_TOPN_SEL_MAXP && n >= 1 && n <= P && n <= (int64_t)PORTABLE_TOPN_SEL_MAXN && R >= 1 && R <= 65535, "portable_topn_sel: bounds");
    TORCH_CHECK(v.numel() == R * n && idx.numel() == R * n && ok.numel() == R * n, "portable_topn_sel: output sizes");
    const at::cuda::OptionalCUDAGuard guard(sc.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    k_portable_topn_sel<<<dim3(1u, (unsigned)R), 256, 0, st>>>(
        (const float*)sc.data_ptr(), (float*)v.data_ptr(), (long*)idx.data_ptr(), (unsigned char*)ok.data_ptr(), (gpu_u32)P, (gpu_u32)n);
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_topn_sel: kernel launch failed");
}

template <typename T, typename PT>
static inline int _launch_rope_heads(
    const at::Tensor& x, const at::Tensor& pos, at::Tensor& y, int64_t dims, double log_base, int mode, int64_t rot_off, int64_t rest_off,
    int64_t d_base, void* stream
) {
    const int64_t Tn = x.size(0), H = x.size(1), HD = x.size(2);
    const gpu_u32 want = (gpu_u32)(dims / 2) > (gpu_u32)((HD + 3) / 4) ? (gpu_u32)(dims / 2) : (gpu_u32)((HD + 3) / 4);
    gpu_u32 tg = 32u * ((want + 31u) / 32u);
    if (tg < 128u) tg = 128u;
    if (tg < 32u) tg = 32u;
    if (tg > 256u) tg = 256u;
    k_portable_rope_heads<T, PT><<<dim3((gpu_u32)Tn, ((gpu_u32)H + PORTABLE_ROPE_GROUP - 1u) / PORTABLE_ROPE_GROUP, 1u), tg, 0, (gpu_stream_t)stream>>>(
        (const T*)x.data_ptr(), (const PT*)pos.data_ptr(), (T*)y.data_ptr(),
        (gpu_u64)x.stride(0), (gpu_u64)x.stride(1), (gpu_u64)y.stride(0), (gpu_u64)y.stride(1), (float)log_base,
        (gpu_u32)H, (gpu_u32)HD, (gpu_u32)dims, (gpu_u32)mode, (gpu_u32)rot_off, (gpu_u32)rest_off, (gpu_u32)d_base);
    return GPU_LAUNCH_OK();
}

template <typename T>
static inline int _launch_rope_heads_pt(
    const at::Tensor& x, const at::Tensor& pos, at::Tensor& y, int64_t dims, double log_base, int mode, int64_t rot_off, int64_t rest_off,
    int64_t d_base, void* stream
) {
    if (pos.scalar_type() == at::kInt) return _launch_rope_heads<T, int>(x, pos, y, dims, log_base, mode, rot_off, rest_off, d_base, stream);
    return _launch_rope_heads<T, long long>(x, pos, y, dims, log_base, mode, rot_off, rest_off, d_base, stream);
}

// x [T, H, HD] (last dim contiguous, any row / head strides), pos [T] int32 / int64, y same shape (any strides, last dim contiguous).
void portable_rope_heads(at::Tensor x, at::Tensor pos, at::Tensor y, int64_t dims, double log_base, int64_t mode, int64_t rot_off, int64_t rest_off, int64_t d_base) {
    TORCH_CHECK(x.is_cuda() && pos.is_cuda() && y.is_cuda(), "portable_rope_heads: all tensors must be on GPU");
    TORCH_CHECK(x.device() == pos.device() && x.device() == y.device(), "portable_rope_heads: all tensors must be on the same device");
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0 && y.scalar_type() == x.scalar_type(), "portable_rope_heads: x / y must share float16, bfloat16 or float32");
    TORCH_CHECK(pos.scalar_type() == at::kInt || pos.scalar_type() == at::kLong, "portable_rope_heads: pos must be int32 or int64");
    TORCH_CHECK(x.dim() == 3 && y.sizes() == x.sizes() && pos.numel() == x.size(0), "portable_rope_heads: shapes");
    TORCH_CHECK(x.stride(2) == 1 && y.stride(2) == 1 && pos.is_contiguous(), "portable_rope_heads: last dim and pos must be contiguous");
    TORCH_CHECK(dims > 0 && dims % 2 == 0 && dims <= x.size(2) && mode >= 0 && mode <= 2 && d_base > 0, "portable_rope_heads: dims / mode");
    TORCH_CHECK(x.size(1) <= 65535, "portable_rope_heads: too many heads");
    if (x.numel() == 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    void* stream = static_cast<void*>(at::cuda::getCurrentCUDAStream().stream());
    int rc = -2;
    if (dt == 0) rc = _launch_rope_heads_pt<gpu_f16>(x, pos, y, dims, log_base, (int)mode, rot_off, rest_off, d_base, stream);
    else if (dt == 1) rc = _launch_rope_heads_pt<gpu_bf16>(x, pos, y, dims, log_base, (int)mode, rot_off, rest_off, d_base, stream);
    else if (dt == 2) rc = _launch_rope_heads_pt<float>(x, pos, y, dims, log_base, (int)mode, rot_off, rest_off, d_base, stream);
    TORCH_CHECK(rc == 0, "portable_rope_heads: kernel launch failed");
}

template <typename T>
static inline void _launch_tok_pick(const T* sc, int* out, gpu_u32* work, gpu_u32 R, gpu_u32 P, gpu_u32 K, gpu_stream_t st) {
    gpu_u32* cand = work + R * TOK_PICK_WORK;
    k_portable_tok_pick_bound<T><<<dim3(1u, R), 256, 0, st>>>(sc, work, P, K);
    k_portable_tok_pick_keep<T><<<dim3((P + TOK_PICK_SPAN - 1u) / TOK_PICK_SPAN, R), 256, 0, st>>>(sc, work, cand, P, K);
    k_portable_tok_pick_rank<T><<<dim3(1u, R), 256, 0, st>>>(sc, work, cand, out, P, K);
}

// DSA token top-K (see portable_tok_topk_core / portable_tok_pick_*_core): sc [R, P] fp16 / bf16 / fp32 -> out [R, K] int32 key ids ascending, -1 tail. Any P, 1 <= K <= P.
void portable_tok_topk(at::Tensor sc, int64_t K, at::Tensor out) {
    TORCH_CHECK(sc.is_cuda() && out.is_cuda(), "portable_tok_topk: all tensors must be on GPU");
    TORCH_CHECK(out.scalar_type() == at::kInt && sc.dim() == 2 && sc.is_contiguous() && out.is_contiguous(), "portable_tok_topk: layout / dtypes");
    const int64_t R = sc.size(0), P = sc.size(1);
    TORCH_CHECK(P >= 1 && K >= 1 && K <= P && R >= 1 && R <= 65535 && out.numel() == R * K, "portable_tok_topk: bounds");
    const at::cuda::OptionalCUDAGuard guard(sc.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    if (P > TOK_PICK_MIN) {
        auto work_t = at::empty({R * (int64_t)(TOK_PICK_WORK + 2u * TOK_PICK_ROOM((gpu_u32)K))}, sc.options().dtype(at::kInt));
        auto* work = reinterpret_cast<gpu_u32*>(work_t.data_ptr<int>());
        if (sc.scalar_type() == at::kFloat) {
            _launch_tok_pick<float>((const float*)sc.data_ptr(), (int*)out.data_ptr(), work, (gpu_u32)R, (gpu_u32)P, (gpu_u32)K, st);
        } else if (sc.scalar_type() == at::kHalf) {
            _launch_tok_pick<gpu_f16>((const gpu_f16*)sc.data_ptr(), (int*)out.data_ptr(), work, (gpu_u32)R, (gpu_u32)P, (gpu_u32)K, st);
        } else {
            TORCH_CHECK(sc.scalar_type() == at::kBFloat16, "portable_tok_topk: scores fp32 / fp16 / bf16");
            _launch_tok_pick<gpu_bf16>((const gpu_bf16*)sc.data_ptr(), (int*)out.data_ptr(), work, (gpu_u32)R, (gpu_u32)P, (gpu_u32)K, st);
        }
        TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_tok_topk: pick kernel launch failed");
        return;
    }
    const dim3 grid(1u, (unsigned)R);
    if (sc.scalar_type() == at::kFloat) {
        k_portable_tok_topk<float><<<grid, 256, 0, st>>>((const float*)sc.data_ptr(), (int*)out.data_ptr(), (gpu_u32)P, (gpu_u32)K);
    } else if (sc.scalar_type() == at::kHalf) {
        k_portable_tok_topk<gpu_f16><<<grid, 256, 0, st>>>((const gpu_f16*)sc.data_ptr(), (int*)out.data_ptr(), (gpu_u32)P, (gpu_u32)K);
    } else {
        TORCH_CHECK(sc.scalar_type() == at::kBFloat16, "portable_tok_topk: scores fp32 / fp16 / bf16");
        k_portable_tok_topk<gpu_bf16><<<grid, 256, 0, st>>>((const gpu_bf16*)sc.data_ptr(), (int*)out.data_ptr(), (gpu_u32)P, (gpu_u32)K);
    }
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_tok_topk: kernel launch failed");
}


template <typename T, typename PT>
static inline int _launch_rope_norm(const at::Tensor& x, const at::Tensor& pos, const at::Tensor& fh, const at::Tensor& fl, at::Tensor& y,
                                    int64_t NH, int64_t HD, int64_t ROPE, double eps, int norm, int inv, void* stream) {
    const gpu_u32 W = NH >= 4 ? 4u : (gpu_u32)NH;                  // heads per block, one warp each
    const gpu_u32 tg = 32u * W;
    k_portable_rope_norm<T, PT><<<dim3(((gpu_u32)NH + W - 1u) / W, (gpu_u32)x.size(0), 1u), tg, 0, (gpu_stream_t)stream>>>(
        (const T*)x.data_ptr(), (const PT*)pos.data_ptr(), (const float*)fh.data_ptr(), (const float*)fl.data_ptr(), (T*)y.data_ptr(),
        (gpu_u32)NH, (gpu_u32)HD, (gpu_u32)ROPE, (float)eps, (gpu_u32)norm, (gpu_u32)inv);
    return GPU_LAUNCH_OK();
}

template <typename T>
static inline int _launch_rope_norm_pt(const at::Tensor& x, const at::Tensor& pos, const at::Tensor& fh, const at::Tensor& fl, at::Tensor& y,
                                       int64_t NH, int64_t HD, int64_t ROPE, double eps, int norm, int inv, void* stream) {
    if (pos.scalar_type() == at::kInt) return _launch_rope_norm<T, int>(x, pos, fh, fl, y, NH, HD, ROPE, eps, norm, inv, stream);
    return _launch_rope_norm<T, long long>(x, pos, fh, fl, y, NH, HD, ROPE, eps, norm, inv, stream);
}

// x [T, NH * HD] contiguous (fp16 / bf16 / fp32), pos [T] int32 / int64, fh / fl [ROPE / 2] fp32 (hi / lo split of the frequency table), y like x.
void portable_rope_norm(at::Tensor x, at::Tensor pos, at::Tensor fh, at::Tensor fl, at::Tensor y, int64_t NH, int64_t ROPE, double eps, bool norm, bool inverse) {
    TORCH_CHECK(x.is_cuda() && pos.is_cuda() && fh.is_cuda() && fl.is_cuda() && y.is_cuda(), "portable_rope_norm: all tensors must be on GPU");
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0 && y.scalar_type() == x.scalar_type(), "portable_rope_norm: x / y must share float16, bfloat16 or float32");
    TORCH_CHECK(pos.scalar_type() == at::kInt || pos.scalar_type() == at::kLong, "portable_rope_norm: pos must be int32 or int64");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && y.is_contiguous() && y.sizes() == x.sizes() && pos.is_contiguous() && pos.numel() == x.size(0), "portable_rope_norm: shapes");
    TORCH_CHECK(fh.scalar_type() == at::kFloat && fl.scalar_type() == at::kFloat && fh.is_contiguous() && fl.is_contiguous() && fh.numel() == ROPE / 2 && fl.numel() == ROPE / 2, "portable_rope_norm: freq tables");
    TORCH_CHECK(x.size(0) <= 65535 && NH >= 1 && NH <= 2147483647 && x.size(1) % NH == 0 && (x.size(1) / NH) % 4 == 0 && ROPE >= 4 && ROPE % 4 == 0 && ROPE < x.size(1) / NH, "portable_rope_norm: dims");
    if (x.numel() == 0) return;
    const int64_t HD = x.size(1) / NH;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    void* stream = static_cast<void*>(at::cuda::getCurrentCUDAStream().stream());
    int rc = -2;
    if (dt == 0) rc = _launch_rope_norm_pt<gpu_f16>(x, pos, fh, fl, y, NH, HD, ROPE, eps, norm ? 1 : 0, inverse ? 1 : 0, stream);
    else if (dt == 1) rc = _launch_rope_norm_pt<gpu_bf16>(x, pos, fh, fl, y, NH, HD, ROPE, eps, norm ? 1 : 0, inverse ? 1 : 0, stream);
    else if (dt == 2) rc = _launch_rope_norm_pt<float>(x, pos, fh, fl, y, NH, HD, ROPE, eps, norm ? 1 : 0, inverse ? 1 : 0, stream);
    TORCH_CHECK(rc == 0, "portable_rope_norm: kernel launch failed");
}

void portable_rope(at::Tensor x, at::Tensor cs, at::Tensor sn, at::Tensor y, bool interleaved) {
    TORCH_CHECK(
        x.is_cuda() && cs.is_cuda() && sn.is_cuda() && y.is_cuda(),
        "portable_rope: all tensors must be on GPU");
    TORCH_CHECK(
        x.device() == cs.device() && x.device() == sn.device() && x.device() == y.device(),
        "portable_rope: all tensors must be on the same device");
    TORCH_CHECK(
        x.is_contiguous() && cs.is_contiguous() && sn.is_contiguous() && y.is_contiguous(),
        "portable_rope: all tensors must be contiguous");
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_rope: x must be float16, bfloat16, or float32");
    TORCH_CHECK(y.scalar_type() == x.scalar_type(), "portable_rope: y dtype must match x");
    TORCH_CHECK(
        cs.scalar_type() == at::kFloat && sn.scalar_type() == at::kFloat,
        "portable_rope: cs and sn must be float32");
    TORCH_CHECK(x.dim() >= 1, "portable_rope: x must have dim >= 1");
    TORCH_CHECK(y.sizes() == x.sizes(), "portable_rope: shape mismatch");
    const int64_t D = x.size(-1);
    TORCH_CHECK(D > 0 && (D % 2) == 0, "portable_rope: last dim must be positive even");
    if (x.numel() == 0) return;
    const int64_t rows = x.numel() / D;
    const int64_t H = D / 2;
    TORCH_CHECK(
        cs.numel() == rows * H && sn.numel() == rows * H,
        "portable_rope: cs and sn must have rows * (D / 2) elements");
    TORCH_CHECK(
        D <= std::numeric_limits<int>::max() && rows <= std::numeric_limits<int>::max(),
        "portable_rope: tensor dimensions exceed int32 launch bounds");
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = portable_rope_raw(
        dt, x.data_ptr(), cs.data_ptr(), sn.data_ptr(), y.data_ptr(),
        static_cast<int>(rows), static_cast<int>(D), interleaved ? 1 : 0,
        static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "portable_rope: kernel launch failed");
}

// fp32 [rows, H, HD] stream, NeoX rope of the first DIMS features of each head at positions pos[rows] (int32 / int64), angle rows gathered from the [n_pos, DIMS] table.
void portable_rope_pos(at::Tensor x, at::Tensor pos, at::Tensor cs, at::Tensor y, int64_t H, int64_t DIMS) {
    TORCH_CHECK(x.is_cuda() && pos.is_cuda() && cs.is_cuda() && y.is_cuda() && x.is_contiguous() && pos.is_contiguous() && cs.is_contiguous() && y.is_contiguous()
                && x.scalar_type() == at::kFloat && y.scalar_type() == at::kFloat && cs.scalar_type() == at::kFloat && x.sizes() == y.sizes(),
                "portable_rope_pos: fp32 contiguous GPU tensors, y like x");
    TORCH_CHECK(pos.scalar_type() == at::kLong || pos.scalar_type() == at::kInt, "portable_rope_pos: pos must be int32 / int64");
    TORCH_CHECK(x.dim() == 2 && H >= 1 && x.size(1) % H == 0, "portable_rope_pos: x is [rows, H * HD]");
    const int64_t rows = x.size(0), HD = x.size(1) / H;
    TORCH_CHECK(DIMS >= 2 && DIMS % 2 == 0 && DIMS <= HD && cs.dim() == 2 && cs.size(1) == DIMS && pos.numel() == rows, "portable_rope_pos: bounds");
    TORCH_CHECK(rows * H * (DIMS / 2) <= 4000000000LL, "portable_rope_pos: launch bounds");
    if (rows == 0) return;
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto st = (gpu_stream_t)at::cuda::getCurrentCUDAStream().stream();
    const gpu_u32 total = (gpu_u32)(rows * H * (DIMS / 2));
    const gpu_u32 tg = 128u;
    const gpu_u32 grid = (total + tg - 1u) / tg;
    if (pos.scalar_type() == at::kLong) {
        k_portable_rope_pos<long><<<grid, tg, 0, st>>>((const float*)x.data_ptr(), (const long*)pos.data_ptr(), (const float*)cs.data_ptr(), (float*)y.data_ptr(), (gpu_u32)H, (gpu_u32)HD, (gpu_u32)DIMS, total);
    } else {
        k_portable_rope_pos<int><<<grid, tg, 0, st>>>((const float*)x.data_ptr(), (const int*)pos.data_ptr(), (const float*)cs.data_ptr(), (float*)y.data_ptr(), (gpu_u32)H, (gpu_u32)HD, (gpu_u32)DIMS, total);
    }
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_rope_pos: kernel launch failed");
}

#endif  // !defined(KYOJIN_PORTABLE_GLUE_STANDALONE)

#if !defined(KYOJIN_PORTABLE_GLUE_STANDALONE)

// mHC residual (see portable_hc_residual_core): x [R, HC, D] fp16 / bf16 / fp32 stream, post fp32 [R, HC], out [R, D] (x dtype or fp32),
// comb fp32 [R, HC, HC] or None (no-comb form), y like x.
void portable_hc_residual(at::Tensor x, at::Tensor post, at::Tensor out, c10::optional<at::Tensor> comb, at::Tensor y) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 3 && y.is_contiguous() && y.sizes() == x.sizes() && y.scalar_type() == x.scalar_type(),
                "portable_hc_residual: x [R, HC, D] contiguous, y like x");
    const int R = (int)x.size(0), HC = (int)x.size(1), D = (int)x.size(2);
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0 && post.scalar_type() == at::kFloat && post.is_contiguous() && post.numel() == (int64_t)R * HC, "portable_hc_residual: post fp32 [R, HC]");
    const bool of32 = out.scalar_type() == at::kFloat;
    TORCH_CHECK(out.is_contiguous() && out.numel() == (int64_t)R * D && (of32 || out.scalar_type() == x.scalar_type()), "portable_hc_residual: out [R, D] in x dtype or fp32");
    gpu_u32 fl = 0u;
    const float* cp = nullptr;
    if (comb.has_value()) {
        TORCH_CHECK(comb->scalar_type() == at::kFloat && comb->is_contiguous() && comb->numel() == (int64_t)R * HC * HC, "portable_hc_residual: comb fp32 [R, HC, HC]");
        cp = comb->data_ptr<float>();
        fl |= 1u;
    }
    if (R == 0 || D == 0) return;
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const bool wide = (int64_t)R * D >= (1 << 22);   // 4 columns per thread once the stream is big enough to fill the machine, 1 below (more threads)
    const int vec = wide ? 4 : 1;
    const dim3 grid(((D + vec - 1) / vec + 255) / 256, R);
    const float* pp = post.data_ptr<float>();
    TORCH_CHECK(HC == 2 || HC == 4 || HC == 8, "portable_hc_residual: HC must be 2, 4 or 8");
#define KYOJIN_HCRES1(T_, TO_, H_) do { \
        if (wide) { k_portable_hc_residual<T_, TO_, H_, 4><<<grid, 256, 0, st>>>((const T_*)x.data_ptr(), pp, (const TO_*)out.data_ptr(), cp, fl, (T_*)y.data_ptr(), D); } \
        else { k_portable_hc_residual<T_, TO_, H_, 1><<<grid, 256, 0, st>>>((const T_*)x.data_ptr(), pp, (const TO_*)out.data_ptr(), cp, fl, (T_*)y.data_ptr(), D); } \
    } while (0)
#define KYOJIN_HCRES(T_, TO_) do { if (HC == 4) KYOJIN_HCRES1(T_, TO_, 4); else if (HC == 2) KYOJIN_HCRES1(T_, TO_, 2); else KYOJIN_HCRES1(T_, TO_, 8); } while (0)
    if (dt == 0) { if (of32) KYOJIN_HCRES(gpu_f16, float); else KYOJIN_HCRES(gpu_f16, gpu_f16); }
    else if (dt == 1) { if (of32) KYOJIN_HCRES(gpu_bf16, float); else KYOJIN_HCRES(gpu_bf16, gpu_bf16); }
    else { KYOJIN_HCRES(float, float); }
#undef KYOJIN_HCRES
#undef KYOJIN_HCRES1
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_hc_residual: kernel launch failed");
}

// Refusal-direction projection (see portable_project_out_core): y / out [rows, D], r fp32 [K, D].
void portable_project_out(at::Tensor y, at::Tensor r, double w, at::Tensor out) {
    const int dt = _portable_dtype_code(y.scalar_type());
    TORCH_CHECK(y.is_cuda() && r.is_cuda() && out.is_cuda() && y.dim() == 2 && r.dim() == 2 && y.is_contiguous() && r.is_contiguous() && out.is_contiguous() && dt >= 0
                && out.scalar_type() == y.scalar_type() && out.sizes() == y.sizes() && r.scalar_type() == at::kFloat && r.size(1) == y.size(1) && r.size(0) <= PORTABLE_PROJ_MAX_K && y.size(1) <= PORTABLE_PROJ_OWN * 1024,
                "portable_project_out: y / out [rows, D] contiguous GPU tensors of one float dtype, r fp32 [K <= 32, D]");
    const int64_t rows = y.size(0);
    if (y.numel() == 0) return;
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "portable_project_out: too many rows");
    const c10::cuda::CUDAGuard guard(y.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const unsigned tg = portable_project_out_threads((gpu_u32)y.size(1));
#define KYOJIN_PO(T_) k_portable_project_out<T_><<<(unsigned)rows, tg, 0, st>>>((const T_*)y.data_ptr(), r.data_ptr<float>(), (float)w, (T_*)out.data_ptr(), (gpu_u32)y.size(1), (gpu_u32)r.size(0))
    if (dt == 0) { KYOJIN_PO(gpu_f16); } else if (dt == 1) { KYOJIN_PO(gpu_bf16); } else { KYOJIN_PO(float); }
#undef KYOJIN_PO
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_project_out: kernel launch failed");
}

// First stage of a draft head (see portable_sign_scores_core): bits int32 [V / 32 rounded up, D / 32, 32], scale fp32 [V], x [T, D] float, D a multiple of 256, out fp32 [T, V].
void portable_sign_scores(at::Tensor bits, at::Tensor scale, at::Tensor x, at::Tensor out) {
    const int xt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(bits.dim() == 3 && x.dim() == 2 && out.dim() == 2 && xt >= 0 && bits.scalar_type() == at::kInt && scale.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat
                && scale.numel() == out.size(1) && (scale.numel() + 31) / 32 == bits.size(0) && bits.size(2) == 32 && x.size(1) == bits.size(1) * 32 && x.size(1) % 256 == 0
                && x.size(1) <= (int64_t)PORTABLE_SIGN_MAXD && out.size(0) == x.size(0) && bits.is_contiguous() && scale.is_contiguous() && x.is_contiguous() && out.is_contiguous() && bits.is_cuda() && scale.is_cuda() && x.is_cuda() && out.is_cuda(),
                "portable_sign_scores: bits int32 [(V + 31) / 32, D / 32, 32], scale fp32 [V], x [T, D <= 4096] float, D % 256 == 0, out fp32 [T, V], GPU tensors");
    if (out.numel() == 0) { return; }
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const gpu_u32 V = (gpu_u32)scale.numel(), T = (gpu_u32)x.size(0), rows = 256u * PORTABLE_SIGN_ROWS;
    const dim3 grid((V + rows - 1u) / rows, T == 1u ? 1u : (T + PORTABLE_SIGN_GROUP - 1u) / PORTABLE_SIGN_GROUP);
#define KYOJIN_SS_ARGS(TX_) (const gpu_u32*)bits.data_ptr(), scale.data_ptr<float>(), (const TX_*)x.data_ptr(), out.data_ptr<float>(), V, (gpu_u32)x.size(1)
#define KYOJIN_SS(TX_)                                                                    \
    if (T == 1u) { k_portable_sign_scores<TX_><<<grid, 256, 0, st>>>(KYOJIN_SS_ARGS(TX_)); } \
    else { k_portable_sign_scores_group<TX_><<<grid, 256, 0, st>>>(KYOJIN_SS_ARGS(TX_), T); }
    if (xt == 0) { KYOJIN_SS(gpu_f16) } else if (xt == 1) { KYOJIN_SS(gpu_bf16) } else { KYOJIN_SS(float) }
#undef KYOJIN_SS
#undef KYOJIN_SS_ARGS
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_sign_scores: kernel launch failed");
}

// Second stage of the output head (see portable_head_rescore_core): s / out fp32 [T, V], x [T, D] and w [V, D] float tensors, err fp32 [V], lim fp32 [T, 2].
void portable_head_rescore(at::Tensor s, at::Tensor x, at::Tensor w, at::Tensor err, at::Tensor lim, double rel, at::Tensor out) {
    const int xt = _portable_dtype_code(x.scalar_type()), wt = _portable_dtype_code(w.scalar_type());
    TORCH_CHECK(s.dim() == 2 && x.dim() == 2 && w.dim() == 2 && xt >= 0 && wt >= 0 && s.size(0) == x.size(0) && s.size(1) == w.size(0) && x.size(1) == w.size(1)
                && err.numel() == w.size(0) && lim.numel() == 2 * s.size(0) && out.sizes() == s.sizes() && s.scalar_type() == at::kFloat && err.scalar_type() == at::kFloat
                && lim.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat && s.is_contiguous() && x.is_contiguous() && w.is_contiguous()
                && err.is_contiguous() && lim.is_contiguous() && out.is_contiguous() && s.is_cuda() && x.is_cuda() && w.is_cuda() && err.is_cuda() && lim.is_cuda() && out.is_cuda(),
                "portable_head_rescore: s / out [T, V], err [V], lim [T, 2] fp32, x [T, D], w [V, D] float, contiguous GPU tensors");
    if (s.numel() == 0) { return; }
    const c10::cuda::CUDAGuard guard(s.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const gpu_u32 V = (gpu_u32)w.size(0), D = (gpu_u32)w.size(1);
    const dim3 grid((V + 255u) / 256u, (unsigned)s.size(0));
#define KYOJIN_HR(TX_, TW_) k_portable_head_rescore<TX_, TW_><<<grid, 256, 0, st>>>(s.data_ptr<float>(), (const TX_*)x.data_ptr(), (const TW_*)w.data_ptr(), err.data_ptr<float>(), lim.data_ptr<float>(), out.data_ptr<float>(), V, D, (float)rel)
#define KYOJIN_HRW(TX_) do { if (wt == 0) { KYOJIN_HR(TX_, gpu_f16); } else if (wt == 1) { KYOJIN_HR(TX_, gpu_bf16); } else { KYOJIN_HR(TX_, float); } } while (0)
    if (xt == 0) { KYOJIN_HRW(gpu_f16); } else if (xt == 1) { KYOJIN_HRW(gpu_bf16); } else { KYOJIN_HRW(float); }
#undef KYOJIN_HRW
#undef KYOJIN_HR
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_head_rescore: kernel launch failed");
}

// Wide-residual stream write (see portable_stream_write_core): x / out [R, S, D] and u [R, D] in one dtype, wr / rt fp32 [S].
void portable_stream_write(at::Tensor x, at::Tensor u, at::Tensor wr, at::Tensor rt, at::Tensor out) {
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.is_contiguous() && out.is_contiguous() && out.sizes() == x.sizes() && dt >= 0 && u.scalar_type() == x.scalar_type() && out.scalar_type() == x.scalar_type()
                && u.is_contiguous() && u.numel() == x.size(0) * x.size(2) && wr.scalar_type() == at::kFloat && rt.scalar_type() == at::kFloat && wr.numel() == x.size(1) && rt.numel() == x.size(1),
                "portable_stream_write: x / out [R, S, D], u [R, D] contiguous GPU tensors of one dtype, wr / rt fp32 [S]");
    const int64_t N = x.numel(), blocks = (N + 1023) / 1024;   // 4 elements per thread
    if (N == 0) return;
    TORCH_CHECK(blocks <= std::numeric_limits<int>::max(), "portable_stream_write: too many elements");
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
#define KYOJIN_SW(T_) k_portable_stream_write<T_><<<(unsigned)blocks, 256, 0, st>>>((const T_*)x.data_ptr(), (const T_*)u.data_ptr(), wr.data_ptr<float>(), rt.data_ptr<float>(), (T_*)out.data_ptr(), (gpu_u32)x.size(1), (gpu_u32)x.size(2), (gpu_u64)N)
    if (dt == 0) { KYOJIN_SW(gpu_f16); } else if (dt == 1) { KYOJIN_SW(gpu_bf16); } else { KYOJIN_SW(float); }
#undef KYOJIN_SW
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_stream_write: kernel launch failed");
}

// The draft tree of a round (see portable_draft_tree_core): tab fp32 [S, K + A * K], root int64 [1] -> out int64 [4, W], score fp32 [W], anc bool [W, W].
void portable_draft_tree(at::Tensor tab, at::Tensor root, int64_t K, int64_t kids, at::Tensor out, at::Tensor score, at::Tensor anc) {
    const int64_t W = score.numel(), A = K > 0 ? (tab.size(-1) - K) / K : 0;
    TORCH_CHECK(tab.is_cuda() && tab.dim() == 2 && tab.is_contiguous() && tab.scalar_type() == at::kFloat && K > 0 && (A == 1 || A == K) && tab.size(1) == K + A * K
                && root.is_cuda() && root.scalar_type() == at::kLong && root.numel() == 1 && out.scalar_type() == at::kLong && out.numel() == 4 * W && out.is_contiguous()
                && score.scalar_type() == at::kFloat && anc.scalar_type() == at::kBool && anc.numel() == W * W && anc.is_contiguous() && W >= 2 && W <= PORTABLE_TREE_ROWS && kids > 0,
                "portable_draft_tree: tab fp32 [S, K + K | K * K], root int64 [1], out int64 [4, W], score fp32 [W], anc bool [W, W], 2 <= W <= 32");
    const c10::cuda::CUDAGuard guard(tab.device());
    k_portable_draft_tree<<<1, 64, 0, at::cuda::getCurrentCUDAStream()>>>(tab.data_ptr<float>(), (const long*)root.data_ptr(), (long*)out.data_ptr(), score.data_ptr<float>(),
        (unsigned char*)anc.data_ptr(), (gpu_u32)tab.size(0), (gpu_u32)K, (gpu_u32)A, (gpu_u32)kids, (gpu_u32)W);
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_draft_tree: kernel launch failed");
}

// Grouped dynamic causal convolution (see portable_group_conv_core): x / y [R, D], base fp32 [KS, D], dyn [R, SIDES, KS, D / GS], blocks of nb rows.
void portable_group_conv(at::Tensor x, at::Tensor base, at::Tensor dyn, int64_t gs, int64_t nb, int64_t side, at::Tensor y) {
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() && y.is_contiguous() && y.sizes() == x.sizes() && dt >= 0 && y.scalar_type() == x.scalar_type()
                && base.is_cuda() && base.dim() == 2 && base.is_contiguous() && base.scalar_type() == at::kFloat && base.size(1) == x.size(1)
                && dyn.is_cuda() && dyn.dim() == 4 && dyn.is_contiguous() && dyn.scalar_type() == x.scalar_type() && dyn.size(0) == x.size(0) && dyn.size(2) == base.size(0)
                && gs > 0 && gs % 4 == 0 && x.size(1) % gs == 0 && dyn.size(3) == x.size(1) / gs && nb > 0 && side >= 0 && side < dyn.size(1),
                "portable_group_conv: x / y [R, D], base fp32 [KS, D], dyn [R, SIDES, KS, D / gs], gs % 4 == 0, contiguous GPU tensors");
    const int64_t blocks = (x.numel() / 4 + 255) / 256;
    if (blocks == 0) return;
    TORCH_CHECK(x.numel() <= std::numeric_limits<int>::max(), "portable_group_conv: too many elements");
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
#define KYOJIN_GC(T_) k_portable_group_conv<T_><<<(unsigned)blocks, 256, 0, st>>>((const T_*)x.data_ptr(), base.data_ptr<float>(), (const T_*)dyn.data_ptr(), (T_*)y.data_ptr(), \
        (gpu_u32)x.size(0), (gpu_u32)x.size(1), (gpu_u32)base.size(0), (gpu_u32)gs, (gpu_u32)nb, (gpu_u32)dyn.size(1), (gpu_u32)side)
    if (dt == 0) { KYOJIN_GC(gpu_f16); } else if (dt == 1) { KYOJIN_GC(gpu_bf16); } else { KYOJIN_GC(float); }
#undef KYOJIN_GC
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_group_conv: kernel launch failed");
}

// mHC gates finalize (see portable_hc_gates_fin_core): part fp32 [R, NS, PS] (mixes in slots 0 .. M - 1, sum x^2 in slot sq), scale fp32 [3], base fp32 [M] -> pre [R, HC], post [R, HC], comb [R, HC, HC] fp32.
void portable_hc_gates_fin(at::Tensor part, int64_t sq, int64_t K, at::Tensor scale, at::Tensor base, double eps, double hc_eps, double magnitude, int64_t iters, bool outside, int64_t hc,
                           at::Tensor pre, at::Tensor post, at::Tensor comb) {
    TORCH_CHECK(part.is_cuda() && part.dim() == 3 && part.scalar_type() == at::kFloat && part.is_contiguous() && scale.numel() == 3 && scale.scalar_type() == at::kFloat && base.scalar_type() == at::kFloat
                && pre.scalar_type() == at::kFloat && post.scalar_type() == at::kFloat && comb.scalar_type() == at::kFloat, "portable_hc_gates_fin: part fp32 [R, NS, PS], scale / base / outputs fp32");
    const int R = (int)part.size(0), NS = (int)part.size(1), PS = (int)part.size(2);
    const int M = (int)(2 * hc + hc * hc);
    TORCH_CHECK((hc == 2 || hc == 3 || hc == 4 || hc == 8) && iters >= 1 && iters <= 64 && sq >= 0 && sq < PS && PS >= M && base.numel() == M && pre.numel() == (int64_t)R * hc
                && post.numel() == (int64_t)R * hc && comb.numel() == (int64_t)R * hc * hc, "portable_hc_gates_fin: hc in {2, 3, 4, 8}, sizes");
    if (R == 0) return;
    const c10::cuda::CUDAGuard guard(part.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const gpu_u32 tg = hc * hc <= 32 ? 32u : 64u;
#define KYOJIN_HGF(HC_, IT_) k_portable_hc_gates_fin<HC_, IT_><<<R, tg, 0, st>>>(part.data_ptr<float>(), NS, PS, (gpu_u32)sq, (gpu_u32)K, scale.data_ptr<float>(), base.data_ptr<float>(), (float)eps, (float)hc_eps, (float)magnitude, outside ? 1u : 0u, pre.data_ptr<float>(), post.data_ptr<float>(), comb.data_ptr<float>())
    TORCH_CHECK(iters == 20 || iters == 10 || iters == 5 || iters == 3 || iters == 1 || iters == 2 || iters == 4, "portable_hc_gates_fin: iters unsupported");
#define KYOJIN_HGF_I(HC_) do { switch (iters) { case 1: KYOJIN_HGF(HC_, 1); break; case 2: KYOJIN_HGF(HC_, 2); break; case 3: KYOJIN_HGF(HC_, 3); break; case 4: KYOJIN_HGF(HC_, 4); break; case 5: KYOJIN_HGF(HC_, 5); break; case 10: KYOJIN_HGF(HC_, 10); break; default: KYOJIN_HGF(HC_, 20); break; } } while (0)
    if (hc == 2) { KYOJIN_HGF_I(2); } else if (hc == 3) { KYOJIN_HGF_I(3); } else if (hc == 4) { KYOJIN_HGF_I(4); } else { KYOJIN_HGF_I(8); }
#undef KYOJIN_HGF_I
#undef KYOJIN_HGF
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_hc_gates_fin: kernel launch failed");
}

// Grouped (1 + w) RMSNorm of a gated hyper-connection stream (see portable_hc_norm_core): x [R, HC, D] fp16 / bf16 / fp32, nw fp32 [HC, D], n32 fp32 ([R, HC, D], or [R * HC] with
// flags & 1), nf [R, HC * D] in fp16 / bf16 / fp32 (unused with flags & 2); flags & 4: xs [R, HC, D] (x dtype) = x + post * out first (post fp32 [R, HC], out [R, D] in x dtype or fp32).
void portable_hc_norm(at::Tensor x, at::Tensor nw, double eps, c10::optional<at::Tensor> xs, c10::optional<at::Tensor> post, c10::optional<at::Tensor> out, at::Tensor n32,
                      c10::optional<at::Tensor> nf, int64_t flags) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.is_contiguous() && nw.scalar_type() == at::kFloat && nw.is_contiguous() && n32.scalar_type() == at::kFloat && n32.is_contiguous(),
                "portable_hc_norm: x [R, HC, D] contiguous GPU, nw fp32 [HC, D], n32 fp32");
    const int R = (int)x.size(0), HC = (int)x.size(1), D = (int)x.size(2);
    const int dt = _portable_dtype_code(x.scalar_type());
    TORCH_CHECK(dt >= 0 && nw.numel() == (int64_t)HC * D, "portable_hc_norm: dtype / nw shape");
    const bool rs = (flags & 1) != 0, res = (flags & 4) != 0, nonf = (flags & 2) != 0;
    TORCH_CHECK(n32.numel() == (rs ? (int64_t)R * HC : (int64_t)R * HC * D), "portable_hc_norm: n32 size");
    const void* pp = nullptr; const void* op = nullptr; void* xsp = nullptr; void* nfp = nullptr;
    int odt = dt, fdt = dt;
    if (res) {
        TORCH_CHECK(xs.has_value() && post.has_value() && out.has_value() && xs->is_contiguous() && xs->sizes() == x.sizes() && xs->scalar_type() == x.scalar_type(), "portable_hc_norm: xs like x, post, out");
        TORCH_CHECK(post->scalar_type() == at::kFloat && post->is_contiguous() && post->numel() == (int64_t)R * HC && out->is_contiguous() && out->numel() == (int64_t)R * D
                    && (out->scalar_type() == at::kFloat || out->scalar_type() == x.scalar_type()), "portable_hc_norm: post fp32 [R, HC], out [R, D] in x dtype or fp32");
        xsp = xs->data_ptr(); pp = post->data_ptr(); op = out->data_ptr(); odt = out->scalar_type() == at::kFloat ? 2 : dt;
    }
    if (!nonf) {
        TORCH_CHECK(nf.has_value() && nf->is_contiguous() && nf->numel() == (int64_t)R * HC * D && _portable_dtype_code(nf->scalar_type()) >= 0, "portable_hc_norm: nf [R, HC * D]");
        nfp = nf->data_ptr(); fdt = _portable_dtype_code(nf->scalar_type());
    }
    if (R == 0 || D == 0 || HC == 0) return;
    const c10::cuda::CUDAGuard guard(x.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const gpu_u32 tg = _pick_tg((gpu_u32)D);
    const gpu_u32 fl = (gpu_u32)flags, rows = (gpu_u32)R * HC;
#define KYOJIN_HCN(T_, TF_, TO_) k_portable_hc_norm<T_, TF_, TO_><<<rows, tg, 0, st>>>((const T_*)x.data_ptr(), nw.data_ptr<float>(), (float)eps, (T_*)xsp, (const float*)pp, (const TO_*)op, n32.data_ptr<float>(), (TF_*)nfp, HC, D, fl)
#define KYOJIN_HCN_O(T_, TF_) do { if (odt == 2) { KYOJIN_HCN(T_, TF_, float); } else { KYOJIN_HCN(T_, TF_, T_); } } while (0)
#define KYOJIN_HCN_F(T_) do { if (fdt == 0) { KYOJIN_HCN_O(T_, gpu_f16); } else if (fdt == 1) { KYOJIN_HCN_O(T_, gpu_bf16); } else { KYOJIN_HCN_O(T_, float); } } while (0)
    if (dt == 0) { KYOJIN_HCN_F(gpu_f16); } else if (dt == 1) { KYOJIN_HCN_F(gpu_bf16); } else { KYOJIN_HCN_F(float); }
#undef KYOJIN_HCN_F
#undef KYOJIN_HCN_O
#undef KYOJIN_HCN
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_hc_norm: kernel launch failed");
}

// DSA indexer score epilogue (see portable_idx_score_post_core): mm [R, H, W] fp16 / bf16 / fp32, w fp32 [R, H], lim int32 [R] -> out fp32 [R, W].
void portable_idx_score_post(at::Tensor mm, at::Tensor w, at::Tensor lim, int64_t n0, bool zinit, at::Tensor out) {
    TORCH_CHECK(mm.is_cuda() && w.is_cuda() && lim.is_cuda() && out.is_cuda() && mm.is_contiguous() && w.is_contiguous() && lim.is_contiguous() && out.is_contiguous(),
                "portable_idx_score_post: contiguous GPU tensors");
    TORCH_CHECK(mm.dim() == 3 && w.scalar_type() == at::kFloat && lim.scalar_type() == at::kInt && out.scalar_type() == at::kFloat, "portable_idx_score_post: dtypes");
    const int R = (int)mm.size(0), H = (int)mm.size(1), W = (int)mm.size(2);
    TORCH_CHECK(w.numel() == (int64_t)R * H && lim.numel() == R && out.numel() == (int64_t)R * W, "portable_idx_score_post: shapes");
    const int dt = _portable_dtype_code(mm.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_idx_score_post: mm dtype");
    if (R == 0 || W == 0) return;
    const c10::cuda::CUDAGuard guard(mm.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid((W + 255) / 256, R);
    const gpu_u32 z = zinit ? 1u : 0u;
    if (dt == 0) { k_portable_idx_score_post<gpu_f16><<<grid, 256, 0, st>>>((const gpu_f16*)mm.data_ptr(), w.data_ptr<float>(), lim.data_ptr<int>(), (gpu_u32)n0, out.data_ptr<float>(), H, W, z); }
    else if (dt == 1) { k_portable_idx_score_post<gpu_bf16><<<grid, 256, 0, st>>>((const gpu_bf16*)mm.data_ptr(), w.data_ptr<float>(), lim.data_ptr<int>(), (gpu_u32)n0, out.data_ptr<float>(), H, W, z); }
    else { k_portable_idx_score_post<float><<<grid, 256, 0, st>>>((const float*)mm.data_ptr(), w.data_ptr<float>(), lim.data_ptr<int>(), (gpu_u32)n0, out.data_ptr<float>(), H, W, z); }
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_idx_score_post: kernel launch failed");
}

void portable_moe_group(at::Tensor flat, int64_t K, at::Tensor order, at::Tensor inv, at::Tensor idx, at::Tensor rows) {
    TORCH_CHECK(flat.is_cuda() && flat.is_contiguous() && flat.scalar_type() == at::kInt && flat.dim() == 1, "portable_moe_group: flat int32 [S] contiguous (expert ids, E <= 1024)");
    const int64_t S = flat.numel();
    TORCH_CHECK(S < (1LL << 31) && K > 0, "portable_moe_group: S < 2^31, K > 0");
    TORCH_CHECK(order.numel() == S && inv.numel() == S && idx.numel() == S && rows.numel() == S && order.is_contiguous() && inv.is_contiguous() && idx.is_contiguous() && rows.is_contiguous()
                && order.scalar_type() == at::kInt && inv.scalar_type() == at::kInt && rows.scalar_type() == at::kInt && idx.scalar_type() == at::kInt, "portable_moe_group: four int32 [S] outputs");
    if (S == 0) return;
    const c10::cuda::CUDAGuard guard(flat.device());
    auto st = at::cuda::getCurrentCUDAStream();
    k_portable_moe_group<<<1, 1024, 0, st>>>(flat.data_ptr<int>(), (gpu_u32)S, (gpu_u32)K, (gpu_u32*)order.data_ptr(), (gpu_u32*)inv.data_ptr(), idx.data_ptr<int>(), (gpu_u32*)rows.data_ptr());
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_moe_group: kernel launch failed");
}

// Sparse GQA over top-K key ids (see portable_sparse_gqa_core): q [T, Hq, D], k / v [N, Hkv, D] read in place (any strides, unit stride on D), idx int32 [T, K],
// valid bool [T, K], optional sinks fp32 [Hq] and window (pq [T] / pk [N] int64) -> out [T, Hq, D] (q dtype).
void portable_sparse_gqa(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor idx, at::Tensor valid, c10::optional<at::Tensor> sinks, c10::optional<at::Tensor> pq,
                         c10::optional<at::Tensor> pk, int64_t window, double scale, at::Tensor out) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && idx.is_cuda() && valid.is_cuda() && out.is_cuda(), "portable_sparse_gqa: all tensors must be on GPU");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && q.is_contiguous() && out.is_contiguous() && out.sizes() == q.sizes(), "portable_sparse_gqa: q / out [T, Hq, D] contiguous");
    TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() && out.scalar_type() == q.scalar_type() && k.stride(2) == 1 && v.stride(2) == 1,
                "portable_sparse_gqa: q / k / v / out dtype, unit D stride");
    TORCH_CHECK(idx.scalar_type() == at::kInt && idx.is_contiguous() && idx.dim() == 2 && valid.scalar_type() == at::kBool && valid.is_contiguous() && valid.sizes() == idx.sizes(), "portable_sparse_gqa: idx int32 / valid bool [T, K]");
    const int T = (int)q.size(0), Hq = (int)q.size(1), D = (int)q.size(2), Hkv = (int)k.size(1), K = (int)idx.size(1);
    TORCH_CHECK(idx.size(0) == T && v.size(1) == Hkv && k.size(2) == D && v.size(2) == D && Hkv > 0 && Hq % Hkv == 0 && D <= (int)PORTABLE_SGQA_MAXD && K >= 1 && K <= (int)PORTABLE_SGQA_MAXK && T <= 65535 && Hq <= 65535,
                "portable_sparse_gqa: shapes");
    const int dt = _portable_dtype_code(q.scalar_type());
    TORCH_CHECK(dt >= 0, "portable_sparse_gqa: dtype");
    gpu_u32 fl = 0u;
    const float* sp = nullptr;
    const long* pqp = nullptr;
    const long* pkp = nullptr;
    if (sinks.has_value()) { TORCH_CHECK(sinks->scalar_type() == at::kFloat && sinks->is_contiguous() && sinks->numel() == Hq && sinks->is_cuda(), "sinks fp32 [Hq]"); sp = sinks->data_ptr<float>(); fl |= 1u; }
    if (window > 0 && pq.has_value() && pk.has_value()) {
        TORCH_CHECK(pq->scalar_type() == at::kLong && pk->scalar_type() == at::kLong && pq->is_contiguous() && pk->is_contiguous() && pq->numel() == T && pk->is_cuda() && pq->is_cuda(), "pq / pk int64");
        pqp = pq->data_ptr<long>(); pkp = pk->data_ptr<long>(); fl |= 2u;
    }
    if (T == 0) return;
    const c10::cuda::CUDAGuard guard(q.device());
    auto st = at::cuda::getCurrentCUDAStream();
    const dim3 grid(Hq, T);
    const gpu_u32 g = Hq / Hkv;
#define SGQA_LAUNCH(TY) k_portable_sparse_gqa<TY><<<grid, 256, 0, st>>>((const TY*)q.data_ptr(), (const TY*)k.data_ptr(), (const TY*)v.data_ptr(), idx.data_ptr<int>(), (const unsigned char*)valid.data_ptr(), sp, pqp, pkp, (TY*)out.data_ptr(), \
        Hq, g, K, D, (gpu_u64)k.stride(0), (gpu_u64)k.stride(1), (gpu_u64)v.stride(0), (gpu_u64)v.stride(1), (float)scale, (long)window, fl)
    if (dt == 0) { SGQA_LAUNCH(gpu_f16); } else if (dt == 1) { SGQA_LAUNCH(gpu_bf16); } else { SGQA_LAUNCH(float); }
#undef SGQA_LAUNCH
    TORCH_CHECK(GPU_LAUNCH_OK() == 0, "portable_sparse_gqa: kernel launch failed");
}

#endif
