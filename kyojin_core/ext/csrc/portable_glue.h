// SPDX-License-Identifier: MIT
// Single-source portable glue kernels written ONCE in restricted C++14 over `gpu_port.h`.
// Compiled natively as CUDA (nvcc sm_86), ROCm HIP (hipcc gfx1151), and Apple Metal (MSL 3.1).
// ZERO backend #ifdefs inside any kernel body.
#pragma once

#include "gpu_port.h"

// 1. Fused saturating residual-add + RMSNorm (matches ext/mlx/decfuse.py::_ADDNORM_SRC bit-for-bit).
template <typename T>
GPU_INLINE void portable_add_rmsnorm_core(
    GPU_CDEV T* x,
    GPU_CDEV T* r,
    GPU_CDEV T* w,
    float eps,
    GPU_DEV T* hout,
    GPU_DEV T* nout,
    gpu_u32 D,
    GPU_SHM float* part,
    GpuCtx ctx
) {
    const gpu_u64 row_off = static_cast<gpu_u64>(ctx.bid_x) * D;
    float acc = 0.0f;
    for (gpu_u32 i0 = ctx.tid_x * 4u; i0 < D; i0 += ctx.ntg_x * 4u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                const T hv = gpu_sat_from_f32<T>(gpu_to_f32(x[row_off + idx]) + gpu_to_f32(r[row_off + idx]));
                hout[row_off + idx] = hv;
                const float f = gpu_to_f32(hv);
                acc += f * f;
            }
        }
    }
    const float sumsq = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    const float inv = gpu_rsqrt(sumsq / static_cast<float>(D) + eps);
    for (gpu_u32 i0 = ctx.tid_x * 4u; i0 < D; i0 += ctx.ntg_x * 4u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                const T hv = gpu_sat_from_f32<T>(gpu_to_f32(x[row_off + idx]) + gpu_to_f32(r[row_off + idx]));
                const T nx = gpu_from_f32<T>(gpu_to_f32(hv) * inv);
                nout[row_off + idx] = gpu_mul_t<T>(w[idx], nx);
            }
        }
    }
}

// 1b. h = x + r, n = RMSNorm(h) * w (POST: h = x + RMSNorm(r) * v), the bits of 1 (of 2 followed by 1), D % 4 == 0. Every value is loaded once and stays in
// registers between the passes: IT groups of 4 a thread, IT = ceil(D / (4 * threads of the block)). part: 64 slots, a row of them per sum.
template <typename T, gpu_u32 IT, bool POST>
GPU_INLINE void portable_add_rmsnorm_held_core(
    GPU_CDEV T* x, GPU_CDEV T* r, GPU_CDEV T* v, GPU_CDEV T* w, float eps_r, float eps_h, GPU_DEV T* hout, GPU_DEV T* nout, gpu_u32 D, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u64 row = static_cast<gpu_u64>(ctx.bid_x) * D;
    const gpu_u32 step = ctx.ntg_x * 4u;
    T a[IT][4], b[IT][4], c[IT][4], h[IT][4];
    float acc = 0.0f;
    #pragma unroll
    for (gpu_u32 t = 0u; t < IT; ++t) {
        const gpu_u32 i = ctx.tid_x * 4u + t * step;
        if (i < D) {
            gpu_load4<T>(r + row + i, a[t]);
            gpu_load4<T>(x + row + i, h[t]);
            gpu_load4<T>(w + i, b[t]);
            if (POST) {
                gpu_load4<T>(v + i, c[t]);
                #pragma unroll
                for (gpu_u32 k = 0u; k < 4u; ++k) { const float f = gpu_to_f32(a[t][k]); acc += f * f; }
            }
        }
    }
    const float inv_r = POST ? gpu_rsqrt(gpu_block_sum(acc, part, ctx.lane, ctx.sg) / static_cast<float>(D) + eps_r) : 0.0f;
    acc = 0.0f;
    #pragma unroll
    for (gpu_u32 t = 0u; t < IT; ++t) {
        const gpu_u32 i = ctx.tid_x * 4u + t * step;
        if (i < D) {
            #pragma unroll
            for (gpu_u32 k = 0u; k < 4u; ++k) {
                const T u = POST ? gpu_mul_t<T>(c[t][k], gpu_from_f32<T>(gpu_to_f32(a[t][k]) * inv_r)) : a[t][k];
                h[t][k] = gpu_sat_from_f32<T>(gpu_to_f32(h[t][k]) + gpu_to_f32(u));
                const float f = gpu_to_f32(h[t][k]);
                acc += f * f;
            }
            gpu_store4<T>(hout + row + i, h[t]);
        }
    }
    const float inv = gpu_rsqrt(gpu_block_sum(acc, part + 32u, ctx.lane, ctx.sg) / static_cast<float>(D) + eps_h);
    #pragma unroll
    for (gpu_u32 t = 0u; t < IT; ++t) {
        const gpu_u32 i = ctx.tid_x * 4u + t * step;
        if (i < D) {
            T n[4];
            #pragma unroll
            for (gpu_u32 k = 0u; k < 4u; ++k) { n[k] = gpu_mul_t<T>(b[t][k], gpu_from_f32<T>(gpu_to_f32(h[t][k]) * inv)); }
            gpu_store4<T>(nout + row + i, n);
        }
    }
}

// 2. Plain weighted RMSNorm (matches mx.fast.rms_norm layout and summation tree).
template <typename T>
GPU_INLINE void portable_rmsnorm_core(
    GPU_CDEV T* x,
    GPU_CDEV T* w,
    float eps,
    GPU_DEV T* y,
    gpu_u32 D,
    GPU_SHM float* part,
    GpuCtx ctx
) {
    const gpu_u64 row_off = static_cast<gpu_u64>(ctx.bid_x) * D;
    float acc = 0.0f;
    for (gpu_u32 i0 = ctx.tid_x * 4u; i0 < D; i0 += ctx.ntg_x * 4u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                const float f = gpu_to_f32(x[row_off + idx]);
                acc += f * f;
            }
        }
    }
    const float sumsq = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    const float inv = gpu_rsqrt(sumsq / static_cast<float>(D) + eps);
    for (gpu_u32 i0 = ctx.tid_x * 4u; i0 < D; i0 += ctx.ntg_x * 4u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                const T nx = gpu_from_f32<T>(gpu_to_f32(x[row_off + idx]) * inv);
                y[row_off + idx] = gpu_mul_t<T>(w[idx], nx);
            }
        }
    }
}

// 3. Fused gated RMSNorm, ONE core for every gated per-head norm of a recurrent mixer; one WARP per row (no shared memory, no barrier: rows per block = ntg / 32).
//    h [rows, D] (TH), z [rows, D] (TZ), w fp32 [wmod, D] (row % wmod picks the head's row; wmod = 0: one shared [D] vector), out [rows, D] (TO).
//    sig: 0 = silu(z), 1 = sigmoid(z); gf: 0 = rms(h) * w * gate, 1 = the gate multiplies h before the norm. Lane l reads 4 contiguous values per 128-wide pass.
template <typename TH, typename TZ, typename TO>
GPU_INLINE void portable_gated_norm_core(
    GPU_CDEV TH* h,
    GPU_CDEV TZ* z,
    GPU_CDEV float* w,
    float eps,
    GPU_DEV TO* out,
    gpu_u32 D,
    gpu_u32 rows,
    gpu_u32 wmod,
    int sig,
    int gf,
    GpuCtx ctx
) {
    const gpu_u32 row = ctx.bid_x * (ctx.ntg_x >> 5) + ctx.sg;
    if (row >= rows) return;
    const gpu_u64 row_off = static_cast<gpu_u64>(row) * D;
    GPU_CDEV float* wr = (wmod == 0u) ? w : (w + static_cast<gpu_u64>(row % wmod) * D);
    float acc = 0.0f;
    for (gpu_u32 i0 = ctx.lane * 4u; i0 < D; i0 += 128u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                float f = gpu_to_f32(h[row_off + idx]);
                if (gf != 0) {
                    const float zz = gpu_to_f32(z[row_off + idx]);
                    f = f * (sig != 0 ? gpu_sigmoid(zz) : gpu_silu(zz));
                }
                acc += f * f;
            }
        }
    }
    const float sumsq = gpu_warp_sum(acc);
    const float nrm = gpu_rsqrt(sumsq / static_cast<float>(D) + eps);
    for (gpu_u32 i0 = ctx.lane * 4u; i0 < D; i0 += 128u) {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 idx = i0 + k;
            if (idx < D) {
                const float zz = gpu_to_f32(z[row_off + idx]);
                const float s = sig != 0 ? gpu_sigmoid(zz) : gpu_silu(zz);
                const float hv = gpu_to_f32(h[row_off + idx]);
                const float o = (gf != 0) ? (hv * s) * nrm * wr[idx] : wr[idx] * (hv * nrm) * s;
                out[row_off + idx] = gpu_from_f32<TO>(o);
            }
        }
    }
}

// 4. Fused SwiGLU: y = T(silu(g) * u), 8 consecutive elements per thread (128-bit coalesced fp16/bf16 bandwidth across CUDA / HIP / Metal).
// limit > 0: the clamped form silu(min(g, limit)) * clamp(u, -limit, limit); a NaN stays a NaN.
GPU_INLINE float portable_glu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = g > limit ? limit : g;
        u = u > limit ? limit : (u < -limit ? -limit : u);
    }
    return gpu_silu(g) * u;
}

template <typename T>
GPU_INLINE void portable_swiglu_core(
    GPU_CDEV T* g,
    GPU_CDEV T* u,
    GPU_DEV T* y,
    gpu_u32 N,
    float limit,
    GpuCtx ctx
) {
    const gpu_u32 i0 = ctx.gid_x * 8u;
    if (i0 >= N) { return; }
    if (i0 + 8u <= N) {
        #pragma unroll
        for (gpu_u32 k = 0u; k < 8u; ++k) {
            const float gv = gpu_to_f32(g[i0 + k]);
            const float uv = gpu_to_f32(u[i0 + k]);
            y[i0 + k] = gpu_from_f32<T>(portable_glu(gv, uv, limit));
        }
    } else {
        for (gpu_u32 i = i0; i < N; ++i) {
            const float gv = gpu_to_f32(g[i]);
            const float uv = gpu_to_f32(u[i]);
            y[i] = gpu_from_f32<T>(portable_glu(gv, uv, limit));
        }
    }
}

// 4-rows. The same on rows [R, C] of g / u that lie LG / LU elements apart (columns of one joined product), 8 columns per thread; y and y16 [R, C] have no gaps.
// y16 (may be null): the saturated fp16 copy the next product reads.
template <typename T>
GPU_INLINE void portable_swiglu_rows_core(GPU_CDEV T* g, GPU_CDEV T* u, GPU_DEV T* y, GPU_DEV gpu_f16* y16, gpu_u32 R, gpu_u32 C, gpu_u32 LG, gpu_u32 LU, float limit, GpuCtx ctx) {
    const gpu_u32 K8 = (C + 7u) / 8u, r = ctx.gid_x / K8;
    if (r >= R) { return; }
    const gpu_u32 c0 = (ctx.gid_x - r * K8) * 8u;
    GPU_CDEV T* a = g + (static_cast<gpu_u64>(r) * LG + c0);
    GPU_CDEV T* b = u + (static_cast<gpu_u64>(r) * LU + c0);
    const gpu_u64 o = static_cast<gpu_u64>(r) * C + c0;
    float v[8];
    if (c0 + 8u <= C) {                       // whole groups apart: eight plain loads and stores are joined into vector ones, eight guarded ones are not
        #pragma unroll
        for (gpu_u32 k = 0u; k < 8u; ++k) { v[k] = portable_glu(gpu_to_f32(a[k]), gpu_to_f32(b[k]), limit); }
        #pragma unroll
        for (gpu_u32 k = 0u; k < 8u; ++k) { y[o + k] = gpu_from_f32<T>(v[k]); }
        if (y16) {
            #pragma unroll
            for (gpu_u32 k = 0u; k < 8u; ++k) { y16[o + k] = gpu_sat_from_f32<gpu_f16>(v[k]); }
        }
        return;
    }
    for (gpu_u32 k = 0u; k < C - c0; ++k) {
        const float t = portable_glu(gpu_to_f32(a[k]), gpu_to_f32(b[k]), limit);
        y[o + k] = gpu_from_f32<T>(t);
        if (y16) { y16[o + k] = gpu_sat_from_f32<gpu_f16>(t); }
    }
}

// 4a. y[r, c] = TO(w[r, c] * s): a 16-bit matrix in another format, scaled by a power of two and / or on another row stride (LW, LY elements).
// Rows of K8 groups of 8 columns, one group per thread.
template <typename T, typename TO>
GPU_INLINE void portable_rows_cast_core(GPU_CDEV T* w, GPU_DEV TO* y, float s, gpu_u32 R, gpu_u32 K8, gpu_u32 LW, gpu_u32 LY, GpuCtx ctx) {
    const gpu_u32 r = ctx.gid_x / K8;
    if (r >= R) { return; }
    const gpu_u32 c = (ctx.gid_x - r * K8) * 8u;
    GPU_CDEV T* a = w + (static_cast<gpu_u64>(r) * LW + c);
    GPU_DEV TO* b = y + (static_cast<gpu_u64>(r) * LY + c);
    #pragma unroll
    for (gpu_u32 k = 0u; k < 8u; ++k) { b[k] = gpu_from_f32<TO>(gpu_to_f32(a[k]) * s); }
}

// 4b. KDA decay gates: g = LB * sigmoid(exp(A_log[col / DK]) * (f + dt_bias[col])), fp32, col = i % C (f [T, heads * DK]); 4 consecutive elements per thread.
template <typename T, typename PF, typename PD, typename PA>
GPU_INLINE void portable_kda_gates_core(      // pointer types deduced: Metal passes tiny arrays in the constant address space
    PF f,
    PD dt,
    PA alog,
    GPU_DEV float* g,
    gpu_u32 N,
    gpu_u32 C,
    gpu_u32 DK,
    float LB,
    GpuCtx ctx
) {
    const gpu_u32 i0 = ctx.gid_x * 4u;
    if (i0 >= N) { return; }
    gpu_u32 col = i0 % C;
    if (i0 + 4u <= N && col + 4u <= C && (col % DK) + 4u <= DK) {
        const float ea = gpu_exp(alog[col / DK]);
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const float x = ea * (gpu_to_f32(f[i0 + k]) + dt[col + k]);
            g[i0 + k] = LB / (1.0f + gpu_exp(-x));
        }
    } else {
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const gpu_u32 i = i0 + k;
            if (i < N) {
                const float x = gpu_exp(alog[col / DK]) * (gpu_to_f32(f[i]) + dt[col]);
                g[i] = LB / (1.0f + gpu_exp(-x));
            }
            col = (col + 1u == C) ? 0u : col + 1u;
        }
    }
}

// 5. Rotary embedding (INTERLEAVED=false: NeoX half-split; INTERLEAVED=true: interleaved pairs).
template <typename T, bool INTERLEAVED>
GPU_INLINE void portable_rope_core(
    GPU_CDEV T* x,
    GPU_CDEV float* cs,
    GPU_CDEV float* sn,
    GPU_DEV T* y,
    gpu_u32 D,
    gpu_u32 H,
    GpuCtx ctx
) {
    const gpu_u32 p = ctx.gid_x;
    const gpu_u32 row = ctx.gid_y;
    if (p >= H) { return; }
    const gpu_u64 rbase = static_cast<gpu_u64>(row) * D;
    const gpu_u32 lo = INTERLEAVED ? (2u * p) : p;
    const gpu_u32 hi = INTERLEAVED ? (2u * p + 1u) : (p + H);
    const gpu_u64 fidx = static_cast<gpu_u64>(row) * H + p;
    const float x0 = gpu_to_f32(x[rbase + lo]);
    const float x1 = gpu_to_f32(x[rbase + hi]);
    const float c = cs[fidx];
    const float s = sn[fidx];
    y[rbase + lo] = gpu_from_f32<T>(x0 * c - x1 * s);
    y[rbase + hi] = gpu_from_f32<T>(x0 * s + x1 * c);
}


// 5b. Position-driven rotary over [T, H, HD] heads, one block per (token, PORTABLE_ROPE_GROUP heads), threads over rotary pairs; the angle is computed
// in fp32 from the row's position (no table, capture-safe, no fp64), once for the heads of the block. MODE 0 = interleaved pairs (ROT_OFF + 2p, +1),
// 1 = neox halves (ROT_OFF + p, + HALF), 2 = proportional (halves of the WHOLE head: pairs (p, HD/2 + p), only the first HALF of each half rotates;
// D_BASE = HD). The rest of the head is copied. Strides are in elements (last dim contiguous): any [T, H, HD] view, e.g. a head-major buffer seen as [T, H, HD].
#define PORTABLE_ROPE_GROUP 8u
template <typename T>
GPU_INLINE void portable_rope_heads_core(
    GPU_CDEV T* x,
    float pf,
    GPU_DEV T* y,
    gpu_u64 sx_t, gpu_u64 sx_h, gpu_u64 so_t, gpu_u64 so_h,
    float log_base,
    gpu_u32 H, gpu_u32 HD, gpu_u32 DIMS, gpu_u32 MODE, gpu_u32 ROT_OFF, gpu_u32 REST_OFF, gpu_u32 D_BASE,
    GpuCtx ctx
) {
    const gpu_u32 HALF = DIMS / 2u;
    const gpu_u32 h0 = ctx.bid_y * PORTABLE_ROPE_GROUP;
    const gpu_u32 h1 = h0 + PORTABLE_ROPE_GROUP < H ? h0 + PORTABLE_ROPE_GROUP : H;
    const gpu_u64 src0 = static_cast<gpu_u64>(ctx.bid_x) * sx_t;
    const gpu_u64 dst0 = static_cast<gpu_u64>(ctx.bid_x) * so_t;
    const gpu_u32 hh = HD / 2u;
    if (MODE != 2u || DIMS < HD) {
        const gpu_u32 rem = HD - DIMS;
        const gpu_u32 wm = (sizeof(T) == 2u) ? 3u : ((sizeof(T) == 4u) ? 1u : 0u);   // elements per 8-byte word - 1
        const bool words = MODE != 2u && wm != 0u && ((REST_OFF | rem | sx_t | sx_h | so_t | so_h) & wm) == 0u;
        for (gpu_u32 h = h0; h < h1; ++h) {
            const gpu_u64 src = src0 + static_cast<gpu_u64>(h) * sx_h;
            const gpu_u64 dst = dst0 + static_cast<gpu_u64>(h) * so_h;
            if (MODE == 2u) {
                for (gpu_u32 d = ctx.tid_x; d < HD; d += ctx.ntg_x) {
                    if (d >= HALF && (d < hh || d >= hh + HALF)) { y[dst + d] = x[src + d]; }
                }
            } else if (words) {
                // everything a multiple of 8 bytes: copy the unrotated rest as 8-byte words
                GPU_CDEV gpu_u64* xs = reinterpret_cast<GPU_CDEV gpu_u64*>(x + src + REST_OFF);
                GPU_DEV gpu_u64* ys = reinterpret_cast<GPU_DEV gpu_u64*>(y + dst + REST_OFF);
                const gpu_u32 nw = rem / (wm + 1u);
                for (gpu_u32 d = ctx.tid_x; d < nw; d += ctx.ntg_x) { ys[d] = xs[d]; }
            } else {
                for (gpu_u32 d = ctx.tid_x; d < rem; d += ctx.ntg_x) { y[dst + REST_OFF + d] = x[src + REST_OFF + d]; }
            }
        }
    }
    for (gpu_u32 p = ctx.tid_x; p < HALF; p += ctx.ntg_x) {
        const float inv_f = gpu_exp((-2.0f * static_cast<float>(p) / static_cast<float>(D_BASE)) * log_base);
        const float ang = pf * inv_f;
        // reduce to [-pi, pi] with a 3-part 2*pi (exact products through fma) so a fast-math cos / sin stays accurate at large positions
        const float k = static_cast<float>(static_cast<int>(ang * 0.15915494309189535f + 0.5f));
        float r = gpu_fma(-k, 6.28125f, ang);
        r = gpu_fma(-k, 0.0019353071693331003f, r);
        r = gpu_fma(-k, 1.0253376273028358e-11f, r);
        const float c = gpu_cos(r);
        const float s = gpu_sin(r);
        const gpu_u32 lo = (MODE == 0u) ? (ROT_OFF + 2u * p) : (MODE == 1u ? (ROT_OFF + p) : p);
        const gpu_u32 hi = (MODE == 0u) ? (ROT_OFF + 2u * p + 1u) : (MODE == 1u ? (ROT_OFF + HALF + p) : (hh + p));
        for (gpu_u32 h = h0; h < h1; ++h) {
            const gpu_u64 src = src0 + static_cast<gpu_u64>(h) * sx_h;
            const gpu_u64 dst = dst0 + static_cast<gpu_u64>(h) * so_h;
            const float x0 = gpu_to_f32(x[src + lo]);
            const float x1 = gpu_to_f32(x[src + hi]);
            y[dst + lo] = gpu_from_f32<T>(x0 * c - x1 * s);
            y[dst + hi] = gpu_from_f32<T>(x0 * s + x1 * c);
        }
    }
}


// 5c. Rotary embedding on a [rows, H heads, HD] fp32 stream: NeoX halves over the first DIMS features of each head (the rest passes through), the angle row
// gathered by position from a [n_pos, DIMS] table = [cos(0..DIMS/2) | sin(0..DIMS/2)] per position. One thread per (row, head, pair q < DIMS/2): it writes the
// two features q and q + DIMS/2 and strides over the pass-through tail; every product is rounded alone (gpu_mul_rn), so the result is bitwise t0 * c - t1 * s
// of the torch reference.
template <typename PT>
GPU_INLINE void portable_rope_pos_core(
    GPU_CDEV float* x,
    GPU_CDEV PT* pos,
    GPU_CDEV float* cs,
    GPU_DEV float* y,
    gpu_u32 H,
    gpu_u32 HD,
    gpu_u32 DIMS,
    gpu_u32 total,
    GpuCtx ctx
) {
    const gpu_u32 i = ctx.gid_x;
    if (i >= total) { return; }
    const gpu_u32 hdim = DIMS >> 1;
    const gpu_u32 rh = i / hdim;                         // row * H + head
    const gpu_u32 q = i - rh * hdim;
    const gpu_u32 row = rh / H;
    const gpu_u64 base = static_cast<gpu_u64>(rh) * HD;
    const gpu_u64 trow = static_cast<gpu_u64>(pos[row]) * DIMS;
    const float c = cs[trow + q];
    const float s = cs[trow + hdim + q];
    const float t0 = x[base + q];
    const float t1 = x[base + q + hdim];
    y[base + q] = gpu_mul_rn(t0, c) - gpu_mul_rn(t1, s);
    y[base + q + hdim] = gpu_mul_rn(t0, s) + gpu_mul_rn(t1, c);
    for (gpu_u32 d = DIMS + q; d < HD; d += hdim) { y[base + d] = x[base + d]; }
}

// 5d. rope_head_norm, one warp (32 lanes) per (token, head), a block carries ntg / 32 neighbouring heads (grid x = head group, y = token: neighbouring blocks touch neighbouring
// memory, the other order camps on a few memory channels at 2 KB strides, 3 x slower on gfx11); no barrier, the RMS is a warp sum: optional weight-less RMS over the whole head, then the interleaved rope of its last ROPE features (pairs (ev, od)),
// the leading HD - ROPE features pass through (scaled by the norm). The angle of pair i is pos * f[i] with f = fh[i] + fl[i] (an fp32 hi / lo split of the fp64
// frequency table, yarn included): the product is formed exactly (fma residual), reduced with a 3-part 2*pi so a fast-math cos / sin stays accurate at long positions.
template <typename T, typename PT>
GPU_INLINE void portable_rope_norm_core(
    GPU_CDEV T* x,
    GPU_CDEV PT* pos,
    GPU_CDEV float* fh,
    GPU_CDEV float* fl,
    GPU_DEV T* y,
    gpu_u32 NH, gpu_u32 HD, gpu_u32 ROPE, float eps, gpu_u32 NORM, gpu_u32 INV,
    GpuCtx ctx
) {
    const gpu_u32 head = ctx.bid_x * (ctx.ntg_x / 32u) + ctx.sg;
    if (head >= NH) { return; }
    // everything moves as quads (HD, ROPE multiples of 4): one wide load / store per quad = two rotary pairs (e0, o0, e1, o1)
    const gpu_u64 qbase = (static_cast<gpu_u64>(ctx.bid_y) * NH + head) * (HD / 4u);
    GPU_CDEV gpu_quad<T>* xq = reinterpret_cast<GPU_CDEV gpu_quad<T>*>(x) + qbase;
    GPU_DEV gpu_quad<T>* yq = reinterpret_cast<GPU_DEV gpu_quad<T>*>(y) + qbase;
    const gpu_u32 NQ = HD / 4u;
    const gpu_u32 LQ = (HD - ROPE) / 4u;
    float inv = 1.0f;
    if (NORM != 0u) {
        float acc = 0.0f;
        for (gpu_u32 j = ctx.lane; j < NQ; j += 32u) {
            const gpu_quad<T> v = xq[j];
            const float a = gpu_to_f32(v.a);
            const float b = gpu_to_f32(v.b);
            const float c = gpu_to_f32(v.c);
            const float d = gpu_to_f32(v.d);
            acc += (a * a + b * b) + (c * c + d * d);
        }
        const float ss = gpu_warp_sum(acc);
        inv = gpu_rsqrt(ss / static_cast<float>(HD) + eps);
    }
    const float p = static_cast<float>(pos[ctx.bid_y]);
    for (gpu_u32 j = ctx.lane; j < NQ; j += 32u) {
        const gpu_quad<T> v = xq[j];
        const float e0 = gpu_to_f32(v.a) * inv;
        const float o0 = gpu_to_f32(v.b) * inv;
        const float e1 = gpu_to_f32(v.c) * inv;
        const float o1 = gpu_to_f32(v.d) * inv;
        gpu_quad<T> o;
        if (j < LQ) {
            o.a = gpu_from_f32<T>(e0);
            o.b = gpu_from_f32<T>(o0);
            o.c = gpu_from_f32<T>(e1);
            o.d = gpu_from_f32<T>(o1);
        } else {
            float cc[2];
            float ss2[2];
            for (gpu_u32 u = 0u; u < 2u; ++u) {
                const gpu_u32 i = 2u * (j - LQ) + u;
                const float ah = p * fh[i];
                const float err = gpu_fma(p, fh[i], -ah);
                const float k = static_cast<float>(static_cast<int>(ah * 0.15915494309189535f + 0.5f));
                float r = gpu_fma(-k, 6.28125f, ah);
                r = gpu_fma(-k, 0.0019353071693331003f, r);
                r = gpu_fma(-k, 1.0253376273028358e-11f, r);
                r = r + (err + p * fl[i]);
                cc[u] = gpu_cos(r);
                ss2[u] = (INV != 0u) ? -gpu_sin(r) : gpu_sin(r);
            }
            o.a = gpu_from_f32<T>(e0 * cc[0] - o0 * ss2[0]);
            o.b = gpu_from_f32<T>(e0 * ss2[0] + o0 * cc[0]);
            o.c = gpu_from_f32<T>(e1 * cc[1] - o1 * ss2[1]);
            o.d = gpu_from_f32<T>(e1 * ss2[1] + o1 * cc[1]);
        }
        yq[j] = o;
    }
}

// 9. EXL3 trellis rows (embedding table stored as 256-wide rings): gather + decode in ONE launch, one block (256 threads) per (row, group) ring.
// group = signs[g] * hadamard(mul1_codebook[states] * scale); bitwise the torch chain of weights/exl3_rows.py::decode_rows (same fp32 operand order).
// packed: [n_rows, groups * pw] 16-bit words (word 0 of a ring = its fp16 scale, then (pw-1) stream words); k = bits per value = (pw-1)*16/256.
GPU_INLINE gpu_u32 portable_trellis_sym(GPU_CDEV unsigned short* stream, gpu_u32 sw, gpu_u32 k, gpu_u32 p) {
    const gpu_u32 bit = p * k;
    const gpu_u32 wi = bit >> 4;
    const gpu_u32 w1i = (wi + 1u) % sw;
    const gpu_u32 win = static_cast<gpu_u32>(stream[wi]) | (static_cast<gpu_u32>(stream[w1i]) << 16);
    return (win >> (bit & 15u)) & ((1u << k) - 1u);
}

GPU_INLINE void portable_exl3_rows_core(
    GPU_CDEV unsigned short* packed,
    GPU_CDEV gpu_u64* ids,
    GPU_CDEV gpu_f16* cb,
    GPU_CDEV float* signs,
    GPU_DEV float* y,
    gpu_u32 groups,
    gpu_u32 pw,
    gpu_u32 k,
    GPU_SHM float* sh,
    GpuCtx ctx
) {
    const gpu_u32 i = ctx.tid_x;                         // position in the ring (ntg_x == 256)
    const gpu_u32 g = ctx.bid_x;
    const gpu_u64 r = ctx.bid_y;
    GPU_CDEV unsigned short* ring = packed + (ids[r] * groups + g) * pw;
    GPU_CDEV unsigned short* stream = ring + 1;
    const gpu_u32 sw = pw - 1u;
    const gpu_u32 nj = (15u + k) / k;
    gpu_u32 st = 0u;
    for (gpu_u32 j = 0u; j < nj; ++j) {
        st |= portable_trellis_sym(stream, sw, k, (i + 256u - j) & 255u) << (j * k);
    }
    st &= 0xFFFFu;
    const float scale = gpu_to_f32(((GPU_CDEV gpu_f16*)ring)[0]);
    sh[i] = gpu_to_f32(cb[st]) * scale;
    GPU_BARRIER();
    for (gpu_u32 h = 1u; h < 256u; h <<= 1) {
        const float a = sh[i];
        const float b = sh[i ^ h];
        const float v = ((i & h) == 0u) ? (a + b) : (b - a);
        GPU_BARRIER();
        sh[i] = v;
        GPU_BARRIER();
    }
    y[(r * groups + g) * 256u + i] = (sh[i] * 0.0625f) * signs[g * 256u + i];
}


// 10. QSA indexer, decode row (T = 1): (a) per-head RMS norm of the raw query rows with the (1 + w) scale, fp32 out (one block per head, D threads' worth of
// strided partials); (b) block scores: sc[p] = (sum_h relu(q_h . blk_k[p])) * scale for p < n_valid, -inf above (one warp per pooled block, lanes stride D).
template <typename T>
GPU_INLINE void portable_qsa_qnorm_core(
    GPU_CDEV T* q, GPU_CDEV float* w, float eps, GPU_DEV float* y, gpu_u32 D, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u64 row_off = static_cast<gpu_u64>(ctx.bid_x) * D;
    float acc = 0.0f;
    for (gpu_u32 i = ctx.tid_x; i < D; i += ctx.ntg_x) {
        const float f = gpu_to_f32(q[row_off + i]);
        acc += f * f;
    }
    const float sumsq = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    const float inv = gpu_rsqrt(sumsq / static_cast<float>(D) + eps);
    for (gpu_u32 i = ctx.tid_x; i < D; i += ctx.ntg_x) {
        y[row_off + i] = (gpu_to_f32(q[row_off + i]) * inv) * (1.0f + w[i]);
    }
}

GPU_INLINE void portable_qsa_score_core(
    GPU_CDEV float* q, GPU_CDEV float* blk, GPU_CDEV long* pos, GPU_DEV float* sc,
    gpu_u32 n_head, gpu_u32 D, gpu_u32 cap, gpu_u32 ratio, float scale, GpuCtx ctx
) {
    const gpu_u32 wpb = (ctx.ntg_x + 31u) >> 5;
    const gpu_u32 p = ctx.bid_x * wpb + ctx.sg;
    if (p >= cap) { return; }                                    // a whole warp leaves together (p is warp-uniform)
    const gpu_u32 n_valid = static_cast<gpu_u32>(pos[0] / static_cast<long>(ratio));
    float tot = 0.0f;
    for (gpu_u32 h = 0u; h < n_head; ++h) {
        float acc = 0.0f;
        for (gpu_u32 i = ctx.lane; i < D; i += 32u) {
            acc = gpu_fma(q[h * D + i], blk[static_cast<gpu_u64>(p) * D + i], acc);
        }
        acc = gpu_warp_sum(acc);
        tot += gpu_max(acc, 0.0f);
    }
    if (ctx.lane == 0u) { sc[p] = (p < n_valid) ? tot * scale : -INFINITY; }
}


// 11. Top-n of fp32 score rows by RANK (no sort, no atomics): thread p of row r counts the entries ahead of it (larger score, or equal score and a lower id)
// over the row held in the scratchpad; rank < n selects it and the rank is its output slot. = torch.topk(sorted=True) order for distinct scores, ties to the
// lower id (kpool_topn's contract); ok = isfinite(value). P <= PORTABLE_TOPN_MAXP.
#define PORTABLE_TOPN_MAXP 8192u
GPU_INLINE void portable_topn_rank_core(
    GPU_CDEV float* sc, GPU_DEV float* v, GPU_DEV long* idx, GPU_DEV unsigned char* ok,
    gpu_u32 P, gpu_u32 n, GPU_SHM float* row, GPU_SHM gpu_u32* part, GpuCtx ctx
) {
    // 256 threads = 32 candidates (lane) x 8 slices of the row (slice s counts j = s, s+8, ...): 8x the parallelism of one thread per candidate
    const gpu_u64 r = ctx.bid_y;
    for (gpu_u32 j = ctx.tid_x; j < P; j += ctx.ntg_x) { row[j] = sc[r * P + j]; }
    GPU_BARRIER();
    const gpu_u32 pl = ctx.tid_x & 31u, sl = ctx.tid_x >> 5;
    const gpu_u32 p = ctx.bid_x * 32u + pl;
    const float s = (p < P) ? row[p] : 0.0f;
    gpu_u32 rank = 0u;
    for (gpu_u32 j = sl; j < P; j += 8u) {
        const float o = row[j];
        rank += (o > s || (o == s && j < p)) ? 1u : 0u;
    }
    part[sl * 32u + pl] = rank;
    GPU_BARRIER();
    if (sl == 0u && p < P) {
        gpu_u32 t = 0u;
        for (gpu_u32 k = 0u; k < 8u; ++k) { t += part[k * 32u + pl]; }
        if (t < n) {
            const gpu_u64 o = r * n + t;
            v[o] = s;
            idx[o] = static_cast<long>(p);
            ok[o] = (s > -INFINITY && s < INFINITY) ? 1 : 0;
        }
    }
}

// 11b. Top-n of fp32 score rows by RADIX SELECT (exact, same output as 11): O(P) instead of O(P^2) rank counting, P <= PORTABLE_TOPN_SEL_MAXP (8192: a thread's <= 32 keys stay in registers across the 8 rounds, one read of the row), n <= PORTABLE_TOPN_SEL_MAXN.
// One 256-thread block per row, no atomics: 8 rounds of 4-bit digits find the n-th largest key T (monotone uint32 image of the float, -0 == +0), each round
// counts "digit >= k" for k = 1..15 per thread, warp-sums them and adds the 8 warp totals (double-buffered, one barrier per round). The entries above T and the
// first (need) entries equal to T (lowest ids) are compacted into scratchpad slots by a two-level exclusive scan over blocked id ranges, then ranked among the
// n selected only (n^2 / 256 compares per thread). Output slot = rank = (value desc, id asc) = torch.topk(sorted) order, ties to the lower id.
#define PORTABLE_TOPN_SEL_MAXN 1024u
#define PORTABLE_TOPN_SEL_MAXP 8192u
GPU_INLINE gpu_u32 portable_topn_key(float x) {
    x = (x == 0.0f) ? 0.0f : x;                              // -0 and +0 are one value (ties go to the lower id)
    const gpu_u32 u = gpu_f32_bits(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
GPU_INLINE void portable_topn_sel_core(
    GPU_CDEV float* sc, GPU_DEV float* v, GPU_DEV long* idx, GPU_DEV unsigned char* ok, gpu_u32 P, gpu_u32 n,
    GPU_SHM float* wsum, GPU_SHM gpu_u32* cnt, GPU_SHM gpu_u64* sel, GpuCtx ctx
) {
    const gpu_u64 r = ctx.bid_y;
    GPU_CDEV float* row = sc + r * P;
    const gpu_u32 tid = ctx.tid_x, lane = ctx.lane, sg = ctx.sg;
    const gpu_u32 clen = (P + 255u) >> 8, lo = tid * clen;      // blocked id range of this thread (ties are taken in id order)
    const gpu_u32 hi = (lo + clen < P) ? (lo + clen) : P;
    gpu_u32 kk[32];
    #pragma unroll
    for (gpu_u32 i = 0u; i < 32u; ++i) { kk[i] = (lo + i < hi) ? portable_topn_key(row[lo + i]) : 0u; }
    gpu_u32 prefix = 0u, need = n;
    for (gpu_u32 rd = 0u; rd < 8u; ++rd) {
        const gpu_u32 shift = 28u - 4u * rd;
        float c[15];
        #pragma unroll
        for (int k = 0; k < 15; ++k) { c[k] = 0.0f; }
        #pragma unroll
        for (gpu_u32 i = 0u; i < 32u; ++i) {
            const gpu_u32 key = kk[i];
            if (lo + i < hi && (rd == 0u || (key >> (shift + 4u)) == prefix)) {
                const gpu_u32 d = (key >> shift) & 15u;
                #pragma unroll
                for (int k = 0; k < 15; ++k) { c[k] += (d > static_cast<gpu_u32>(k)) ? 1.0f : 0.0f; }
            }
        }
        #pragma unroll
        for (int k = 0; k < 15; ++k) { c[k] = gpu_warp_sum(c[k]); }
        GPU_SHM float* ws = wsum + (rd & 1u) * 120u;
        if (lane == 0u) {
            #pragma unroll
            for (int k = 0; k < 15; ++k) { ws[sg * 15u + k] = c[k]; }
        }
        GPU_BARRIER();
        gpu_u32 dig = 0u;
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            float t = 0.0f;
            #pragma unroll
            for (gpu_u32 w = 0u; w < 8u; ++w) { t += ws[w * 15u + k]; }
            c[k] = t;
        }
        float gt = c[0];                                          // digit 0 chosen: every candidate with digit >= 1 is above the n-th
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            if (c[k] >= static_cast<float>(need)) { dig = static_cast<gpu_u32>(k) + 1u; gt = (k < 14) ? c[k + 1] : 0.0f; }
        }
        need -= static_cast<gpu_u32>(gt);
        prefix = (prefix << 4) | dig;
    }
    const gpu_u32 T = prefix, G = n - need;                   // T = key of the n-th largest; G entries are strictly above it; `need` ties (lowest ids) complete the n
    gpu_u32 g = 0u, e = 0u;
    #pragma unroll
    for (gpu_u32 i = 0u; i < 32u; ++i) {
        const bool in = lo + i < hi;
        g += (in && kk[i] > T) ? 1u : 0u;
        e += (in && kk[i] == T) ? 1u : 0u;
    }
    cnt[tid] = g; cnt[256u + tid] = e;
    GPU_BARRIER();
    gpu_u32 gb = 0u, eb = 0u;
    for (gpu_u32 l = 0u; l < 31u; ++l) { if (l < lane) { gb += cnt[sg * 32u + l]; eb += cnt[256u + sg * 32u + l]; } }
    if (lane == 31u) { cnt[512u + sg] = gb + g; cnt[520u + sg] = eb + e; }
    GPU_BARRIER();
    for (gpu_u32 w = 0u; w < 8u; ++w) { if (w < sg) { gb += cnt[512u + w]; eb += cnt[520u + w]; } }
    gpu_u32 take = (need > eb) ? (need - eb) : 0u;
    if (take > e) { take = e; }
    gpu_u32 gslot = gb, tslot = G + eb;
    #pragma unroll
    for (gpu_u32 i = 0u; i < 32u; ++i) {
        if (lo + i < hi) {
            const gpu_u32 key = kk[i];
            const gpu_u64 pk = (static_cast<gpu_u64>(key) << 32) | static_cast<gpu_u64>(0xFFFFFFFFu - (lo + i));   // order = (key desc, id asc) in ONE compare
            if (key > T) { sel[gslot] = pk; ++gslot; }
            else if (key == T && take > 0u) { sel[tslot] = pk; ++tslot; --take; }
        }
    }
    GPU_BARRIER();
    for (gpu_u32 s = tid; s < n; s += 256u) {
        const gpu_u64 me = sel[s];
        gpu_u32 rank = 0u;
        #pragma unroll 8
        for (gpu_u32 j = 0u; j < n; ++j) { rank += (sel[j] > me) ? 1u : 0u; }
        const gpu_u32 is = 0xFFFFFFFFu - static_cast<gpu_u32>(me & 0xFFFFFFFFu);
        const gpu_u64 o = r * n + rank;
        const float val = row[is];
        v[o] = val;
        idx[o] = static_cast<long>(is);
        ok[o] = (val > -INFINITY && val < INFINITY) ? 1 : 0;
    }
}

// 11c. DSA token top-K of score rows (the indexer selection): the K best FINITE scores of each row, ties to the LOWER key index, written as key ids in
// ASCENDING key order, then -1 where the row has fewer than K finite scores (= idx_topk.topk(fill="minus1")). One 256-thread block per row, any P, K <= P.
// Same radix select as 11b (8 rounds of 4-bit digits find the K-th key) but the row stays in memory (re-read per round, no register cache), then ONE id-ordered
// compaction: thread t owns the contiguous id range [t * clen, ...), so a block exclusive scan of "selected per thread" gives every thread its output offset.
GPU_INLINE gpu_u32 portable_block_excl_scan(gpu_u32 v, GPU_SHM gpu_u32* cnt, gpu_u32* total, GpuCtx ctx) {
    const gpu_u32 tid = ctx.tid_x, lane = ctx.lane, sg = ctx.sg;
    GPU_BARRIER();
    cnt[tid] = v;
    GPU_BARRIER();
    gpu_u32 b = 0u;
    for (gpu_u32 l = 0u; l < 31u; ++l) { if (l < lane) { b += cnt[sg * 32u + l]; } }
    if (lane == 31u) { cnt[256u + sg] = b + v; }
    GPU_BARRIER();
    gpu_u32 t = 0u;
    for (gpu_u32 w = 0u; w < 8u; ++w) { const gpu_u32 x = cnt[256u + w]; t += x; if (w < sg) { b += x; } }
    *total = t;
    return b;
}
template <typename T>
GPU_INLINE void portable_tok_topk_core(
    GPU_CDEV T* sc, GPU_DEV int* out, gpu_u32 P, gpu_u32 K, GPU_SHM float* wsum, GPU_SHM gpu_u32* cnt, GpuCtx ctx
) {
    const gpu_u64 r = ctx.bid_y;
    GPU_CDEV T* row = sc + r * P;
    GPU_DEV int* orow = out + r * K;
    const gpu_u32 tid = ctx.tid_x, lane = ctx.lane, sg = ctx.sg;
    const gpu_u32 clen = (P + 255u) >> 8, lo = tid * clen;
    const gpu_u32 hi = (lo + clen < P) ? (lo + clen) : P;
    gpu_u32 nf = 0u, tot = 0u;
    for (gpu_u32 i = tid; i < P; i += 256u) { const float x = gpu_to_f32(row[i]); nf += (x > -INFINITY && x < INFINITY) ? 1u : 0u; }
    portable_block_excl_scan(nf, cnt, &tot, ctx);
    const gpu_u32 n = (tot < K) ? tot : K;
    for (gpu_u32 j = n + tid; j < K; j += 256u) { orow[j] = -1; }
    if (n == 0u) { return; }
    gpu_u32 prefix = 0u, need = n;
    const gpu_u32 sb = (sizeof(T) == 2u) ? 12u : 0u;             // fp16 / bf16 -> fp32 leaves the low 13 bits of the key zero (or all ones): key >> 12 decides it, 5 rounds instead of 8
    const gpu_u32 nrd = 8u - sb / 4u;
    for (gpu_u32 rd = 0u; rd < nrd; ++rd) {
        const gpu_u32 shift = 28u - sb - 4u * rd;
        float c[15];
        #pragma unroll
        for (int k = 0; k < 15; ++k) { c[k] = 0.0f; }
        for (gpu_u32 i = tid; i < P; i += 256u) {
            const float x = gpu_to_f32(row[i]);
            const gpu_u32 key = portable_topn_key(x) >> sb;
            if (x > -INFINITY && x < INFINITY && (rd == 0u || (key >> (shift + 4u)) == prefix)) {
                const gpu_u32 d = (key >> shift) & 15u;
                #pragma unroll
                for (int k = 0; k < 15; ++k) { c[k] += (d > static_cast<gpu_u32>(k)) ? 1.0f : 0.0f; }
            }
        }
        #pragma unroll
        for (int k = 0; k < 15; ++k) { c[k] = gpu_warp_sum(c[k]); }
        GPU_SHM float* ws = wsum + (rd & 1u) * 120u;
        if (lane == 0u) {
            #pragma unroll
            for (int k = 0; k < 15; ++k) { ws[sg * 15u + k] = c[k]; }
        }
        GPU_BARRIER();
        gpu_u32 dig = 0u;
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            float t = 0.0f;
            #pragma unroll
            for (gpu_u32 w = 0u; w < 8u; ++w) { t += ws[w * 15u + k]; }
            c[k] = t;
        }
        float gt = c[0];
        #pragma unroll
        for (int k = 0; k < 15; ++k) {
            if (c[k] >= static_cast<float>(need)) { dig = static_cast<gpu_u32>(k) + 1u; gt = (k < 14) ? c[k + 1] : 0.0f; }
        }
        need -= static_cast<gpu_u32>(gt);
        prefix = (prefix << 4) | dig;
    }
    const gpu_u32 Tk = prefix;                                  // key of the n-th largest finite score; `need` entries equal to it (lowest ids) complete the n
    gpu_u32 g = 0u, e = 0u, dummy = 0u;
    for (gpu_u32 i = lo; i < hi; ++i) {
        const float x = gpu_to_f32(row[i]);
        if (x > -INFINITY && x < INFINITY) { const gpu_u32 key = portable_topn_key(x) >> sb; g += (key > Tk) ? 1u : 0u; e += (key == Tk) ? 1u : 0u; }
    }
    const gpu_u32 eb = portable_block_excl_scan(e, cnt, &dummy, ctx);
    gpu_u32 take = (need > eb) ? (need - eb) : 0u;
    if (take > e) { take = e; }
    gpu_u32 o = portable_block_excl_scan(g + take, cnt, &dummy, ctx);
    for (gpu_u32 i = lo; i < hi; ++i) {
        const float x = gpu_to_f32(row[i]);
        if (x > -INFINITY && x < INFINITY) {
            const gpu_u32 key = portable_topn_key(x) >> sb;
            if (key > Tk) { orow[o] = static_cast<int>(i); ++o; }
            else if (key == Tk && take > 0u) { orow[o] = static_cast<int>(i); ++o; --take; }
        }
    }
}

// 5f. The same selection for long rows (P > TOK_PICK_MIN) in three launches: a sample of the row gives a bound a little under its K-th score, blocks of
// TOK_PICK_SPAN keys append the ones from the bound on, one block per row ranks those. A bound that misled (fewer than K kept, or more than the room: a pile
// of equal scores) makes that block rank the whole row. work [R, TOK_PICK_WORK]: the bound (a key; 1 = every finite score), the keys kept.
#define TOK_PICK_MIN 16384u
#define TOK_PICK_SPAN 4096u
#define TOK_PICK_WORK 8u
#define TOK_PICK_POOL 6144u
#define TOK_PICK_ROOM(K) (2u * (K) + 4096u)
template <typename T>
GPU_INLINE gpu_u32 portable_tok_key(T v) {                       // 0: never picked
    const float x = gpu_to_f32(v);
    return (x > -INFINITY && x < INFINITY) ? portable_topn_key(x) : 0u;
}
// the digit of the need-th largest from the 256 counts of its byte; need becomes the rank inside it. Returns the count of all
GPU_INLINE gpu_u32 portable_tok_digit(GPU_SHM gpu_u32* hist, GPU_SHM gpu_u32* cnt, bool first, GPU_THREAD gpu_u32* need, GPU_THREAD gpu_u32* pre, GPU_THREAD gpu_u32* same, GpuCtx ctx) {
    gpu_u32 all = 0u;
    GPU_BARRIER();
    const gpu_u32 bin = 255u - ctx.tid_x, c = hist[bin], b = portable_block_excl_scan(c, cnt, &all, ctx);
    if (first && *need > all) { *need = all; }
    if (b < *need && b + c >= *need) { cnt[0] = bin; cnt[1] = b; cnt[2] = c; }
    GPU_BARRIER();
    if (*need > 0u) { *pre = (*pre << 8) | cnt[0]; *need -= cnt[1]; *same = cnt[2]; }
    hist[ctx.tid_x] = 0u;
    GPU_BARRIER();
    return all;
}
template <typename T>
GPU_INLINE void portable_tok_pick_bound_core(
    GPU_CDEV T* sc, GPU_DEV gpu_u32* work, gpu_u32 P, gpu_u32 K, GPU_SHM gpu_u32* hist, GPU_SHM gpu_u32* cnt, GpuCtx ctx
) {
    const gpu_u32 tid = ctx.tid_x;
    GPU_CDEV T* row = sc + gpu_u64(ctx.bid_y) * P;
    // the smallest sample whose bound, 5 sigma under the K-th score, leaves 5 sigma fewer keys than the room
    gpu_u32 M = 4096u, step = P / M, rank = 0u;
    for (;; M *= 2u) {
        step = P / M;
        const float mu = float(K) / float(step);
        rank = gpu_u32(mu + 5.0f * gpu_sqrt(mu)) + 2u;
        if (M >= 16384u || step < 8u || float(step) * (float(rank) + 5.0f * gpu_sqrt(float(rank))) <= float(TOK_PICK_ROOM(K))) { break; }
    }
    hist[tid] = 0u;
    GPU_BARRIER();
    gpu_u32 pre = 0u, need = rank, same = 0u;
    bool every = false;
    for (gpu_u32 rd = 0u; rd < 3u && !every; ++rd) {
        const gpu_u32 sh = 24u - 8u * rd;
        for (gpu_u32 i0 = tid; i0 < M; i0 += 4096u) {
            gpu_u32 v[16];                                       // the loads of a turn go out together
            #pragma unroll
            for (gpu_u32 j = 0u; j < 16u; ++j) { const gpu_u32 i = i0 + 256u * j; v[j] = portable_tok_key(row[i * step + ((i * 2654435761u) >> 7) % step]); }
            #pragma unroll
            for (gpu_u32 j = 0u; j < 16u; ++j) { if (v[j] != 0u && (rd == 0u || (v[j] >> (sh + 8u)) == pre)) { gpu_shm_atomic_add(&hist[(v[j] >> sh) & 255u], 1u); } }
        }
        const gpu_u32 all = portable_tok_digit(hist, cnt, rd == 0u, &need, &pre, &same, ctx);
        every = rd == 0u && all < rank;
    }
    if (tid == 0u) {
        GPU_DEV gpu_u32* w = work + ctx.bid_y * TOK_PICK_WORK;
        w[0] = (every || pre == 0u) ? 1u : (pre << 8);
        w[1] = 0u;
    }
}
template <typename T>
GPU_INLINE void portable_tok_pick_keep_core(
    GPU_CDEV T* sc, GPU_DEV gpu_u32* work, GPU_DEV gpu_u32* cand, gpu_u32 P, gpu_u32 K, GPU_SHM gpu_u32* cnt, GpuCtx ctx
) {
    const gpu_u32 tid = ctx.tid_x, r = ctx.bid_y, b0 = ctx.bid_x * TOK_PICK_SPAN + tid, room = TOK_PICK_ROOM(K);
    GPU_CDEV T* row = sc + gpu_u64(r) * P;
    GPU_DEV gpu_u32* w = work + r * TOK_PICK_WORK;
    const gpu_u32 lo = w[0];
    gpu_u32 v[16], n = 0u, all = 0u;
    #pragma unroll
    for (gpu_u32 j = 0u; j < 16u; ++j) { const gpu_u32 i = b0 + 256u * j; v[j] = i < P ? portable_tok_key(row[i]) : 0u; }
    #pragma unroll
    for (gpu_u32 j = 0u; j < 16u; ++j) { n += v[j] >= lo ? 1u : 0u; }
    gpu_u32 o = portable_block_excl_scan(n, cnt, &all, ctx);
    if (all == 0u) { return; }
    GPU_BARRIER();
    if (tid == 0u) { cnt[0] = gpu_dev_atomic_add(&w[1], all); }
    GPU_BARRIER();
    o += cnt[0];
    GPU_DEV gpu_u32* c = cand + gpu_u64(r) * room * 2u;
    for (gpu_u32 j = 0u; j < 16u; ++j) {
        if (v[j] >= lo) { if (o < room) { c[2u * o] = v[j]; c[2u * o + 1u] = b0 + 256u * j; } ++o; }
    }
}
template <typename T>
GPU_INLINE void portable_tok_pick_rank_core(
    GPU_CDEV T* sc, GPU_CDEV gpu_u32* work, GPU_CDEV gpu_u32* cand, GPU_DEV int* out, gpu_u32 P, gpu_u32 K,
    GPU_SHM gpu_u32* pool, GPU_SHM gpu_u32* hist, GPU_SHM gpu_u32* cnt, GpuCtx ctx
) {
    const gpu_u32 tid = ctx.tid_x, r = ctx.bid_y, room = TOK_PICK_ROOM(K), lo = work[r * TOK_PICK_WORK], c = work[r * TOK_PICK_WORK + 1u];
    GPU_CDEV T* row = sc + gpu_u64(r) * P;
    GPU_CDEV gpu_u32* cd = cand + gpu_u64(r) * room * 2u;
    GPU_DEV int* o = out + gpu_u64(r) * K;
    const bool good = c <= room && (c >= K || lo <= 1u), held = good && c <= TOK_PICK_POOL;
    const gpu_u32 len = good ? c : P;
    hist[tid] = 0u;
    if (held) { for (gpu_u32 i = tid; i < c; i += 256u) { pool[i] = cd[2u * i]; } }
    GPU_BARRIER();
    // key of the K-th best, then, where more keys equal it than there are places, the last id taken (as 2^32 - 1 - id: the lower id is the better one)
    gpu_u32 Tk = 0u, Ti = 0u, need = K, same = 0u;
    bool every = good && c <= K;
    gpu_u32 kmin = ~0u, kmax = 0u;
    for (gpu_u32 rd = 0u; rd < 8u && !every; ++rd) {
        const gpu_u32 sh = 24u - 8u * (rd & 3u);
        for (gpu_u32 i0 = tid; i0 < len; i0 += 4096u) {
          gpu_u32 key[16];                                       // the loads of a turn go out together
          #pragma unroll
          for (gpu_u32 j = 0u; j < 16u; ++j) { const gpu_u32 i = i0 + 256u * j; key[j] = i >= len ? 0u : (held ? pool[i] : (good ? cd[2u * i] : portable_tok_key(row[i]))); }
          #pragma unroll
          for (gpu_u32 j = 0u; j < 16u; ++j) {
            const gpu_u32 i = i0 + 256u * j, k = key[j];
            if (k == 0u) { continue; }
            if (rd == 0u) { kmin = k < kmin ? k : kmin; kmax = k > kmax ? k : kmax; }
            if (rd < 4u) { if (rd == 0u || (k >> (sh + 8u)) == Tk) { gpu_shm_atomic_add(&hist[(k >> sh) & 255u], 1u); } }
            else if (k == Tk) {
                const gpu_u32 v = ~(good ? cd[2u * i + 1u] : i);
                if (rd == 4u || (v >> (sh + 8u)) == Ti) { gpu_shm_atomic_add(&hist[(v >> sh) & 255u], 1u); }
            }
          }
        }
        const gpu_u32 all = portable_tok_digit(hist, cnt, rd == 0u, &need, rd < 4u ? &Tk : &Ti, &same, ctx);
        if (rd == 0u && all <= K) { every = true; }
        if (rd == 0u && !good && !every) {                       // one pile of equal scores: the first K of them
            gpu_u32 other = 0u;
            for (gpu_u32 l = 16u; l > 0u; l >>= 1) {
                const gpu_u32 a = gpu_shfl_xor_u32(kmin, l), b = gpu_shfl_xor_u32(kmax, l);
                kmin = a < kmin ? a : kmin; kmax = b > kmax ? b : kmax;
            }
            if (ctx.lane == 0u) { cnt[ctx.sg] = kmin; cnt[8u + ctx.sg] = kmax; }
            GPU_BARRIER();
            for (gpu_u32 g = 0u; g < 8u; ++g) { other += (cnt[g] != cnt[8] && cnt[g] != ~0u) || (cnt[8u + g] != cnt[8] && cnt[8u + g] != 0u) ? 1u : 0u; }
            GPU_BARRIER();
            if (other == 0u && cnt[8] != 0u) { every = true; }
        }
        if (rd == 3u && same <= need) { break; }                 // all the keys equal to the K-th are in: Ti stays 0
    }
    // the picked ids in order: a bitmap of 32 x TOK_PICK_POOL keys at a time
    gpu_u32 done = 0u;
    for (gpu_u32 base = 0u; base < P && done < K; base += 32u * TOK_PICK_POOL) {
        const gpu_u32 left = (P - base + 31u) >> 5, words = left < TOK_PICK_POOL ? left : TOK_PICK_POOL, per = (words + 255u) >> 8;
        GPU_BARRIER();
        for (gpu_u32 i = tid; i < words; i += 256u) { pool[i] = 0u; }
        GPU_BARRIER();
        const gpu_u32 i0 = good ? 0u : base, i1 = good ? c : (P - base < 32u * TOK_PICK_POOL ? P : base + 32u * TOK_PICK_POOL);
        for (gpu_u32 i = i0 + tid; i < i1; i += 256u) {
            const gpu_u32 k = good ? cd[2u * i] : portable_tok_key(row[i]), id = good ? cd[2u * i + 1u] : i, x = id - base;
            if (k != 0u && id >= base && x < 32u * TOK_PICK_POOL && (every || k > Tk || (k == Tk && ~id >= Ti))) { gpu_shm_atomic_add(&pool[x >> 5], 1u << (x & 31u)); }
        }
        GPU_BARRIER();
        const gpu_u32 w0 = tid * per, w1 = w0 + per < words ? w0 + per : words;
        gpu_u32 mine = 0u, all = 0u;
        for (gpu_u32 i = w0; i < w1; ++i) { mine += gpu_popc(pool[i]); }
        gpu_u32 at = done + portable_block_excl_scan(mine, cnt, &all, ctx);
        for (gpu_u32 i = w0; i < w1; ++i) { for (gpu_u32 m = pool[i]; m != 0u; m &= m - 1u) { if (at < K) { o[at] = static_cast<int>(base + 32u * i + gpu_ctz(m)); } ++at; } }
        done += all;
    }
    for (gpu_u32 i = tid; i < K; i += 256u) { if (i >= done) { o[i] = -1; } }
}

// Expert grouping of the (token, slot) pairs of a MoE layer, ONE threadgroup of 1024 threads (E <= 1024, S < 2^31): a counting sort by expert id.
//   flat [S] int32 expert ids (pair p = token * K + slot)  ->  order [S] pair per sorted position, inv [S] sorted position per pair,
//   idx [S] expert per sorted position (non-decreasing), rows [S] = order / K (the token of the sorted position).
// The pairs of one expert land in no fixed order (shared atomic cursor): every consumer computes each row independently, so the products are the same.
// Shared: cnt[1024], cur[1024], scan[1024] (gpu_u32).
template <typename PF>
GPU_INLINE void portable_moe_group_core(
    PF flat, gpu_u32 S, gpu_u32 K, GPU_DEV gpu_u32* order, GPU_DEV gpu_u32* inv, GPU_DEV int* idx, GPU_DEV gpu_u32* rows,
    GPU_SHM gpu_u32* cnt, GPU_SHM gpu_u32* cur, GPU_SHM gpu_u32* scan, GpuCtx ctx
) {
    const gpu_u32 t = ctx.tid_x;
    cnt[t] = 0u;
    GPU_BARRIER();
    for (gpu_u32 i = t; i < S; i += 1024u) { gpu_shm_atomic_add(&cnt[(gpu_u32)flat[i]], 1u); }
    GPU_BARRIER();
    const gpu_u32 c = cnt[t];
    scan[t] = c;
    GPU_BARRIER();
    for (gpu_u32 d = 1u; d < 1024u; d <<= 1u) {                    // inclusive Hillis-Steele scan of the counts
        const gpu_u32 v = (t >= d) ? scan[t - d] : 0u;
        GPU_BARRIER();
        scan[t] += v;
        GPU_BARRIER();
    }
    cur[t] = scan[t] - c;                                          // exclusive start of expert t
    GPU_BARRIER();
    for (gpu_u32 i = t; i < S; i += 1024u) {
        const gpu_u32 e = (gpu_u32)flat[i];
        const gpu_u32 p = gpu_shm_atomic_add(&cur[e], 1u);
        order[p] = i; inv[i] = p; idx[p] = (int)e; rows[p] = i / K;
    }
}

// 14a. Wide-residual stream read: r[t, d] = sum_s T(x[t, s, d] * g[s]), every product and partial sum rounded to T in stream order; y = w * T(r * rsqrt(mean(r^2) + eps)).
// x [R, S, D], g [S] and w [D] in T. One block of at least D / 4 threads per row t, 4 elements per thread
// (D <= 4096, D % 4 == 0; the gated sums stay in registers between the two passes; the sum of squares is grouped as in portable_rmsnorm_core).
template <typename T, typename PG>
GPU_INLINE void portable_stream_read_core(
    GPU_CDEV T* x, PG g, GPU_CDEV T* w, float eps, GPU_DEV T* y, gpu_u32 S, gpu_u32 D, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u32 i0 = ctx.tid_x * 4u;
    GPU_CDEV T* xr = x + static_cast<gpu_u64>(ctx.bid_x) * (S * D) + i0;      // 32-bit offsets from here: the loads of the 4 elements merge
    GPU_DEV T* yr = y + static_cast<gpu_u64>(ctx.bid_x) * D + i0;
    float v[4];
    float acc = 0.0f;
    if (i0 < D) {
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            T a = gpu_from_f32<T>(0.0f);
            #pragma unroll
            for (gpu_u32 s = 0u; s < S; ++s) { a = gpu_sat_from_f32<T>(gpu_to_f32(a) + gpu_to_f32(gpu_sat_from_f32<T>(gpu_to_f32(xr[s * D + k]) * gpu_to_f32(g[s])))); }
            v[k] = gpu_to_f32(a);
            acc += v[k] * v[k];
        }
    }
    const float inv = gpu_rsqrt(gpu_block_sum(acc, part, ctx.lane, ctx.sg) / static_cast<float>(D) + eps);
    if (i0 < D) {
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) { yr[k] = gpu_from_f32<T>(gpu_to_f32(w[i0 + k]) * gpu_to_f32(gpu_from_f32<T>(v[k] * inv))); }
    }
}

// 14. Wide-residual stream write: out[t, s, d] = T( T(x[t, s, d] * rt[s]) + u[t, d] * wr[s] ), fp32 math, x * rt rounded to T before the add (never fused into an fma);
// wr / rt fp32 [S] already rounded to T by the caller. x / out [R, S, D], u [R, D]. One thread per 4 consecutive elements (index stepped, one division per thread).
template <typename T, typename PW, typename PR>
GPU_INLINE void portable_stream_write_core(
    GPU_CDEV T* x, GPU_CDEV T* u, PW wr, PR rt, GPU_DEV T* out, gpu_u32 S, gpu_u32 D, gpu_u64 N, GpuCtx ctx
) {
    gpu_u64 i = static_cast<gpu_u64>(ctx.gid_x) * 4u;
    if (i >= N) { return; }
    const gpu_u64 SD = static_cast<gpu_u64>(S) * D;
    gpu_u64 t;
    gpu_u32 r;
    if (N <= 0xFFFFFFFFull) {                                                     // a 64-bit division is a long loop on every card
        const gpu_u32 i32 = static_cast<gpu_u32>(i), t32 = i32 / (S * D);
        t = t32;
        r = i32 - t32 * (S * D);
    } else {
        t = i / SD;
        r = static_cast<gpu_u32>(i - t * SD);
    }
    gpu_u32 s = r / D;
    gpu_u32 d = r - s * D;
    if ((D & 3u) == 0u) {                                                         // the four values are of one stream row
        const float keep = rt[s], up = wr[s];
        GPU_CDEV T* xi = x + i;
        GPU_CDEV T* ui = u + (t * D + d);
        GPU_DEV T* yi = out + i;
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            const float xr = gpu_to_f32(gpu_sat_from_f32<T>(gpu_fmul_rn(gpu_to_f32(xi[k]), keep)));
            yi[k] = gpu_sat_from_f32<T>(gpu_fadd_rn(xr, gpu_fmul_rn(gpu_to_f32(ui[k]), up)));
        }
        return;
    }
    #pragma unroll
    for (gpu_u32 k = 0u; k < 4u; ++k) {
        if (i < N) {
            const float xr = gpu_to_f32(gpu_sat_from_f32<T>(gpu_fmul_rn(gpu_to_f32(x[i]), rt[s])));
            out[i] = gpu_sat_from_f32<T>(gpu_fadd_rn(xr, gpu_fmul_rn(gpu_to_f32(u[t * D + d]), wr[s])));
        }
        ++i;
        if (++d == D) { d = 0u; if (++s == S) { s = 0u; ++t; } }
    }
}

// 14b. Grouped dynamic causal convolution along the rows of a block: y[t, d] = sum_i (base[i, d] + dyn[t, i, d / GS]) * x[t - i, d], the shift staying in its block
// of NB rows; fp32 math, one rounding to T. x / y [R, D], base fp32 [KS, D], dyn [R, SIDES, KS, D / GS] (this launch reads side SIDE). One thread per 4 consecutive
// elements of a row (GS and D multiples of 4).
template <typename T>
GPU_INLINE void portable_group_conv_core(
    GPU_CDEV T* x, GPU_CDEV float* base, GPU_CDEV T* dyn, GPU_DEV T* y, gpu_u32 R, gpu_u32 D, gpu_u32 KS, gpu_u32 GS, gpu_u32 NB, gpu_u32 SIDES, gpu_u32 SIDE, GpuCtx ctx
) {
    const gpu_u32 D4 = D / 4u, r = ctx.gid_x / D4;
    if (r >= R) { return; }
    const gpu_u32 c = (ctx.gid_x - r * D4) * 4u, G = D / GS, t = r % NB;
    GPU_CDEV T* w = dyn + (static_cast<gpu_u64>(r * SIDES + SIDE) * KS * G + c / GS);
    GPU_CDEV T* xr = x + (static_cast<gpu_u64>(r) * D + c);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (gpu_u32 i = 0u; i < KS && i <= t; ++i) {
        const float g = gpu_to_f32(w[i * G]);
        GPU_CDEV float* b = base + (i * D + c);
        GPU_CDEV T* xi = xr - static_cast<gpu_u64>(i) * D;
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) { acc[k] = gpu_fma(b[k] + g, gpu_to_f32(xi[k]), acc[k]); }
    }
    GPU_DEV T* yr = y + (static_cast<gpu_u64>(r) * D + c);
    #pragma unroll
    for (gpu_u32 k = 0u; k < 4u; ++k) { yr[k] = gpu_from_f32<T>(acc[k]); }
}

// 14c. The draft tree of a round (spec/tree.DraftTree.grow, then .cut), best first by the product of the drafter's probabilities. tab fp32 [S, K + A * K]: the K candidate
// tokens of position s, then the probability of each after each of the A candidates before it (A = 1: whatever came before). root [1]: the token under them.
// out [4, W]: per row its token (-1: a row no walk takes), its parent row, its depth, the token to feed; score fp32 [W]; anc [W, W]: row j is on the path of row i.
// Rows depth first, best child first: the likeliest path is rows 0 .. d. One thread grows it (W <= 32 picks), the others only write the mask.
#define PORTABLE_TREE_ROWS 32u
GPU_INLINE void portable_draft_tree_core(
    GPU_CDEV float* tab, long root, GPU_DEV long* out, GPU_DEV float* score, GPU_DEV unsigned char* anc, gpu_u32 S, gpu_u32 K, gpu_u32 A, gpu_u32 KIDS, gpu_u32 W,
    GPU_SHM gpu_u32* words, GpuCtx ctx
) {
    if (ctx.tid_x == 0u) {
        float sc[PORTABLE_TREE_ROWS], bp[PORTABLE_TREE_ROWS];                   // a node's score, the probability of its best child not taken yet (< 0: none)
        gpu_u32 par[PORTABLE_TREE_ROWS], cand[PORTABLE_TREE_ROWS], dep[PORTABLE_TREE_ROWS], bk[PORTABLE_TREE_ROWS], took[PORTABLE_TREE_ROWS];
        const gpu_u32 L = K + A * K;
        gpu_u32 n = 0u, at = 0u;                                                // rows made; the node whose best child is looked up next
        sc[0] = 1.0f; par[0] = 0u; cand[0] = 0u; dep[0] = 0u; took[0] = 0u; bp[0] = 3.0f; bk[0] = 0u;
        n = 1u;
        for (gpu_u32 step = 0u; step < 2u * PORTABLE_TREE_ROWS; ++step) {
            float best = -1.0f;                                                 // the child after (bp, bk) in the order (probability down, candidate up)
            gpu_u32 kb = 0u;
            if (dep[at] < S && took[at] < KIDS) {
                GPU_CDEV float* p = tab + (dep[at] * L + K + (A > 1u ? cand[at] : 0u) * K);
                for (gpu_u32 k = 0u; k < K; ++k) {
                    const float x = p[k];
                    if ((x < bp[at] || (x == bp[at] && k > bk[at])) && x > best) { best = x; kb = k; }
                }
            }
            bp[at] = best; bk[at] = kb; took[at] += 1u;
            if ((step & 1u) == 0u) {                                            // a new row and its parent are looked up in turn: only then the next pick
                if (n >= W) { break; }
                float top = -1.0f;
                gpu_u32 r = 0u;
                for (gpu_u32 i = 0u; i < n; ++i) { if (bp[i] >= 0.0f && sc[i] * bp[i] > top) { top = sc[i] * bp[i]; r = i; } }
                if (top < 0.0f) { break; }
                sc[n] = top; par[n] = r; cand[n] = bk[r]; dep[n] = dep[r] + 1u; took[n] = 0u; bp[n] = 3.0f; bk[n] = 0u;
                at = r;
                ++n;
            } else {
                at = n - 1u;
            }
        }
        gpu_u32 stack[PORTABLE_TREE_ROWS], row[PORTABLE_TREE_ROWS];
        gpu_u32 sp = 1u, m = 0u;
        stack[0] = 0u;
        while (sp > 0u) {
            const gpu_u32 r = stack[--sp];
            const gpu_u32 up = r == 0u ? 0u : row[par[r]];
            const long tok = r == 0u ? root : static_cast<long>(tab[(dep[r] - 1u) * L + cand[r]]);
            row[r] = m;
            words[m] = (r == 0u ? 0u : words[up]) | (1u << m);
            out[m] = tok; out[W + m] = static_cast<long>(up); out[2u * W + m] = static_cast<long>(dep[r]); out[3u * W + m] = tok; score[m] = sc[r];
            ++m;
            for (gpu_u32 c = n; c-- > r + 1u;) { if (par[c] == r) { stack[sp++] = c; } }          // a better child was made first: it is popped first
        }
        for (; m < W; ++m) {
            words[m] = 1u | (1u << m);
            out[m] = -1; out[W + m] = 0; out[2u * W + m] = 1; out[3u * W + m] = root; score[m] = 0.0f;
        }
    }
    GPU_BARRIER();
    for (gpu_u32 i = ctx.tid_x; i < W * W; i += ctx.ntg_x) { anc[i] = static_cast<unsigned char>((words[i / W] >> (i % W)) & 1u); }
}

// 7b. Weighted sum of the K routed slots of a row, then its RMSNorm, in one launch: the bits of the slot sum rounded to T followed by 2.
// y [R * K, D], s fp32 [R, K], w [D], out [R, D]. One block of at least D / 4 threads per row.
template <typename T, gpu_u32 K, typename PS>
GPU_INLINE void portable_slot_sum_norm_core(
    GPU_CDEV T* y, PS s, GPU_CDEV T* w, float eps, GPU_DEV T* out, gpu_u32 D, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u32 i0 = ctx.tid_x * 4u;
    const bool on = i0 < D;
    const gpu_u64 row = static_cast<gpu_u64>(ctx.bid_x);
    float v[4];
    float acc = 0.0f;
    if (on) {
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) { v[k] = 0.0f; }
        for (gpu_u32 j = 0u; j < K; ++j) {
            GPU_CDEV T* yj = y + (row * K + j) * D + i0;
            const float g = s[row * K + j];
            #pragma unroll
            for (gpu_u32 k = 0u; k < 4u; ++k) { v[k] = gpu_fadd_rn(v[k], gpu_fmul_rn(gpu_to_f32(yj[k]), g)); }
        }
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) { v[k] = gpu_to_f32(gpu_from_f32<T>(v[k])); acc += v[k] * v[k]; }
    }
    const float inv = gpu_rsqrt(gpu_block_sum(acc, part, ctx.lane, ctx.sg) / static_cast<float>(D) + eps);
    if (on) {
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) { out[row * D + i0 + k] = gpu_from_f32<T>(gpu_to_f32(w[i0 + k]) * gpu_to_f32(gpu_from_f32<T>(v[k] * inv))); }
    }
}

// 14b. Stream write, then 1 or 2 stream reads of the streams it wrote, in one launch: the bits of 14 followed by 14a. u2 (HAS2): u = T(u1 + u2) first.
// One block of at least D / 4 threads per row; g / w hold the gates [NR, S] and norms [NR, D] of the reads, y0 / y1 [R, D] their rows (y1 unused at NR = 1), part [NR * 32].
template <typename T, gpu_u32 S, gpu_u32 NR, bool HAS2, typename PW, typename PG>
GPU_INLINE void portable_stream_write_read_core(
    GPU_CDEV T* x, GPU_CDEV T* u1, GPU_CDEV T* u2, PW wr, PW rt, PG g, GPU_CDEV T* w, float eps, GPU_DEV T* out, GPU_DEV T* y0, GPU_DEV T* y1, gpu_u32 D,
    GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u32 i0 = ctx.tid_x * 4u;
    const bool on = i0 < D;
    const gpu_u64 row = static_cast<gpu_u64>(ctx.bid_x);
    float v[NR][4];
    float acc[NR];
    #pragma unroll
    for (gpu_u32 r = 0u; r < NR; ++r) { acc[r] = 0.0f; }
    if (on) {
        GPU_CDEV T* xr = x + row * (S * D) + i0;
        GPU_DEV T* xo = out + row * (S * D) + i0;
        #pragma unroll
        for (gpu_u32 k = 0u; k < 4u; ++k) {
            float u = gpu_to_f32(u1[row * D + i0 + k]);
            if (HAS2) { u = gpu_to_f32(gpu_sat_from_f32<T>(u + gpu_to_f32(u2[row * D + i0 + k]))); }
            T a[NR];
            #pragma unroll
            for (gpu_u32 r = 0u; r < NR; ++r) { a[r] = gpu_from_f32<T>(0.0f); }
            #pragma unroll
            for (gpu_u32 s = 0u; s < S; ++s) {
                const float kept = gpu_to_f32(gpu_sat_from_f32<T>(gpu_fmul_rn(gpu_to_f32(xr[s * D + k]), rt[s])));
                const T n = gpu_sat_from_f32<T>(gpu_fadd_rn(kept, gpu_fmul_rn(u, wr[s])));
                xo[s * D + k] = n;
                #pragma unroll
                for (gpu_u32 r = 0u; r < NR; ++r) { a[r] = gpu_sat_from_f32<T>(gpu_to_f32(a[r]) + gpu_to_f32(gpu_sat_from_f32<T>(gpu_to_f32(n) * gpu_to_f32(g[r * S + s])))); }
            }
            #pragma unroll
            for (gpu_u32 r = 0u; r < NR; ++r) { v[r][k] = gpu_to_f32(a[r]); acc[r] += v[r][k] * v[r][k]; }
        }
    }
    #pragma unroll
    for (gpu_u32 r = 0u; r < NR; ++r) {
        // its own slots per read: a thread may still take the first sum when another one clears the slots of the second
        const float inv = gpu_rsqrt(gpu_block_sum(acc[r], part + r * 32u, ctx.lane, ctx.sg) / static_cast<float>(D) + eps);
        if (on) {
            GPU_DEV T* yr = (r == 0u ? y0 : y1) + row * D + i0;
            #pragma unroll
            for (gpu_u32 k = 0u; k < 4u; ++k) { yr[k] = gpu_from_f32<T>(gpu_to_f32(w[r * D + i0 + k]) * gpu_to_f32(gpu_from_f32<T>(v[r][k] * inv))); }
        }
    }
}

// 14c. Gated short conv between its two products: bcx [R, 3 D] = b | c | v, hist fp32 [k - 1, D] oldest first, taps w [D, k] oldest first.
// seq fp32 [k - 1 + R, D] = hist, then b * v ; y [R, D] = c * sum_j seq[t + j] * w[j]. One thread per (channel gid_x, row t); row 0 copies the history.
// Pointers of one session: a launch over several gives each thread those of its row's session.
template <typename T, typename TW, gpu_u32 K>
GPU_INLINE void portable_gated_conv_core(GPU_CDEV T* bcx, GPU_CDEV float* hist, GPU_CDEV TW* w, GPU_DEV T* y, GPU_DEV float* seq, gpu_u32 D, gpu_u32 t, GpuCtx ctx) {
    const gpu_u32 c = ctx.gid_x;
    float acc = 0.0f;
    float now = 0.0f;
    #pragma unroll
    for (gpu_u32 j = 0u; j < K; ++j) {
        const gpu_u32 i = t + j;
        float v;
        if (i + 1u < K) {
            v = hist[i * D + c];
        } else {
            GPU_CDEV T* r = bcx + static_cast<gpu_u64>(i + 1u - K) * (3u * D) + c;
            v = gpu_fmul_rn(gpu_to_f32(r[0]), gpu_to_f32(r[2u * D]));
        }
        acc = gpu_fadd_rn(acc, gpu_fmul_rn(v, gpu_to_f32(w[c * K + j])));
        now = v;
    }
    seq[static_cast<gpu_u64>(t + K - 1u) * D + c] = now;
    if (t == 0u) {
        #pragma unroll
        for (gpu_u32 j = 0u; j + 1u < K; ++j) { seq[j * D + c] = hist[j * D + c]; }
    }
    y[static_cast<gpu_u64>(t) * D + c] = gpu_from_f32<T>(gpu_fmul_rn(gpu_to_f32(bcx[static_cast<gpu_u64>(t) * (3u * D) + D + c]), acc));
}

// 15. Grouped (1 + w) RMSNorm of a gated hyper-connection stream, ONE ROW (token t, stream h) per threadgroup (bid_x = t * HC + h): y = x * rsqrt(mean(x^2) + eps) * (1 + nw[h]),
// fp32 math, the sum over D = gpu_block_sum of 4-wide strided partials. x [R, HC, D] in T, nw fp32 [HC, D]. Writes the fp32 rows y to n32 [R, HC, D] (flags & 1: only the per-row
// rms factor to n32 [R * HC]) and the TF cast of y to nf [R, HC * D] (flags & 2: no nf). flags & 4 (HAS_RES): the rows are first xs = T(fma(post[row], out[t, d], x)) (the no-comb
// hc_residual, stored to xs, saturating cast of portable_hc_residual_core) and the stored values are normalised: the residual write and the norm read share one pass.
template <typename T, typename TF, typename TO>
GPU_INLINE void portable_hc_norm_core(
    GPU_CDEV T* x, GPU_CDEV float* nw, float eps, GPU_DEV T* xs, GPU_CDEV float* post, GPU_CDEV TO* out, GPU_DEV float* n32, GPU_DEV TF* nf,
    gpu_u32 HC, gpu_u32 D, gpu_u32 flags, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u64 row = ctx.bid_x;
    const gpu_u64 t = row / HC;
    const gpu_u32 h = static_cast<gpu_u32>(row - t * HC);
    const gpu_u64 base = row * D;
    const bool res = (flags & 4u) != 0u;
    const bool vec = (D & 3u) == 0u;                 // 4 consecutive columns per access (rows are 16-byte aligned for every dtype)
    const float pj = res ? post[row] : 0.0f;
    const gpu_u32 s0 = ctx.tid_x * 4u;
    const gpu_u32 stp = ctx.ntg_x * 4u;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;   // the first slice of the row stays in registers (a row of D <= 4 * threads is ONE slice)
    float acc = 0.0f;
    for (gpu_u32 i0 = s0; i0 < D; i0 += stp) {
        float f[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (vec) {
            const gpu_quad<T> q = *reinterpret_cast<GPU_CDEV gpu_quad<T>*>(x + base + i0);
            f[0] = gpu_to_f32(q.a); f[1] = gpu_to_f32(q.b); f[2] = gpu_to_f32(q.c); f[3] = gpu_to_f32(q.d);
        } else {
            for (gpu_u32 k = 0u; k < 4u; ++k) { if (i0 + k < D) { f[k] = gpu_to_f32(x[base + i0 + k]); } }
        }
        if (res) {
            gpu_quad<T> w;
            for (gpu_u32 k = 0u; k < 4u; ++k) {
                if (i0 + k < D) {
                    const T v = gpu_sat_from_f32<T>(gpu_fma(pj, gpu_to_f32(out[t * D + i0 + k]), f[k]));
                    f[k] = gpu_to_f32(v);
                    if (vec) { if (k == 0u) { w.a = v; } else if (k == 1u) { w.b = v; } else if (k == 2u) { w.c = v; } else { w.d = v; } }
                    else { xs[base + i0 + k] = v; }
                }
            }
            if (vec) { *reinterpret_cast<GPU_DEV gpu_quad<T>*>(xs + base + i0) = w; }
        }
        if (i0 == s0) { v0 = f[0]; v1 = f[1]; v2 = f[2]; v3 = f[3]; }
        acc += f[0] * f[0] + f[1] * f[1] + f[2] * f[2] + f[3] * f[3];
    }
    const float sumsq = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    const float inv = gpu_rsqrt(sumsq / static_cast<float>(D) + eps);
    if ((flags & 1u) != 0u) {
        if (ctx.tid_x == 0u) { n32[row] = inv; }
    }
    if ((flags & 3u) == 3u) { return; }
    GPU_CDEV T* src = res ? static_cast<GPU_CDEV T*>(xs) : x;
    for (gpu_u32 i0 = s0; i0 < D; i0 += stp) {
        float f[4] = {v0, v1, v2, v3};
        if (i0 != s0) {
            if (vec) {
                const gpu_quad<T> q = *reinterpret_cast<GPU_CDEV gpu_quad<T>*>(src + base + i0);
                f[0] = gpu_to_f32(q.a); f[1] = gpu_to_f32(q.b); f[2] = gpu_to_f32(q.c); f[3] = gpu_to_f32(q.d);
            } else {
                for (gpu_u32 k = 0u; k < 4u; ++k) { if (i0 + k < D) { f[k] = gpu_to_f32(src[base + i0 + k]); } }
            }
        }
        float y[4];
        for (gpu_u32 k = 0u; k < 4u; ++k) { y[k] = (i0 + k < D) ? f[k] * inv * (1.0f + nw[static_cast<gpu_u64>(h) * D + i0 + k]) : 0.0f; }
        if (vec) {
            if ((flags & 1u) == 0u) {
                gpu_quad<float> o; o.a = y[0]; o.b = y[1]; o.c = y[2]; o.d = y[3];
                *reinterpret_cast<GPU_DEV gpu_quad<float>*>(n32 + base + i0) = o;
            }
            if ((flags & 2u) == 0u) {
                gpu_quad<TF> o; o.a = gpu_from_f32<TF>(y[0]); o.b = gpu_from_f32<TF>(y[1]); o.c = gpu_from_f32<TF>(y[2]); o.d = gpu_from_f32<TF>(y[3]);
                *reinterpret_cast<GPU_DEV gpu_quad<TF>*>(nf + base + i0) = o;
            }
        } else {
            for (gpu_u32 k = 0u; k < 4u; ++k) {
                if (i0 + k < D) {
                    if ((flags & 1u) == 0u) { n32[base + i0 + k] = y[k]; }
                    if ((flags & 2u) == 0u) { nf[base + i0 + k] = gpu_from_f32<TF>(y[k]); }
                }
            }
        }
    }
}

// 16. mHC gates epilogue (comb): softmax over the rows of the [HC, HC] comb logits, then ITERS Sinkhorn column / row normalisations, ONE thread per entry e = i * HC + j
// (tid < HC * HC; every thread of the block must call it, it holds barriers). g = the summed mixes (the comb logits at 2 * HC + e), cb = HC * HC floats of block scratch.
// v = logit * fac * s2 + bs; p = exp(v - rowmax) / rowsum + hc_eps; then col: p / (colsum + hc_eps), (ITERS - 1) x { row, col }: sums in ascending index order. Writes comb [HC * HC].
template <gpu_u32 HC, gpu_u32 ITERS>
GPU_INLINE void portable_hc_comb_core(GPU_SHM float* cb, GPU_SHM float* g, float fac, float s2, GPU_CDEV float* bs, float hc_eps, GPU_DEV float* comb, gpu_u32 tid) {
    const gpu_u32 NE = HC * HC;
    const bool on = tid < NE;
    const gpu_u32 i = on ? tid / HC : 0u;
    const gpu_u32 j = on ? tid - i * HC : 0u;
    float v = 0.0f;
    if (on) { v = g[2u * HC + tid] * fac * s2 + bs[2u * HC + tid]; cb[tid] = v; }
    GPU_BARRIER();
    if (on) {
        float m = cb[i * HC];
        for (gpu_u32 q = 1u; q < HC; ++q) { m = gpu_max(m, cb[i * HC + q]); }
        v = gpu_exp(v - m);
    }
    GPU_BARRIER();
    if (on) { cb[tid] = v; }
    GPU_BARRIER();
    if (on) {
        float sm = 0.0f;
        for (gpu_u32 q = 0u; q < HC; ++q) { sm += cb[i * HC + q]; }
        v = v / sm + hc_eps;
    }
    for (gpu_u32 it = 0u; it < ITERS; ++it) {
        if (it > 0u) {
            GPU_BARRIER();
            if (on) { cb[tid] = v; }
            GPU_BARRIER();
            if (on) {
                float rs = 0.0f;
                for (gpu_u32 q = 0u; q < HC; ++q) { rs += cb[i * HC + q]; }
                v = v / (rs + hc_eps);
            }
        }
        GPU_BARRIER();
        if (on) { cb[tid] = v; }
        GPU_BARRIER();
        if (on) {
            float cs = 0.0f;
            for (gpu_u32 q = 0u; q < HC; ++q) { cs += cb[q * HC + j]; }
            v = v / (cs + hc_eps);
        }
    }
    if (on) { comb[tid] = v; }
}

// 17. mHC gates finalize, ONE row (token) per block (bid_x): the NS partials part [R, NS, PS] (slots 0 .. M - 1 = the mixes x @ fn.T, slot SQ = sum x^2, M = 2 * HC + HC * HC) are summed in
// ascending order, fac = rsqrt(sumsq / K + eps) (outside: 1 / (sqrt(sumsq / K) + eps)), pre = sigmoid(g * fac * scale[0] + base) + hc_eps, post = mag * sigmoid(g * fac * scale[1] + base),
// comb = portable_hc_comb_core. g: block scratch [M], cb: [HC * HC]. Needs ntg_x >= HC * HC.
template <gpu_u32 HC, gpu_u32 ITERS>
GPU_INLINE void portable_hc_gates_fin_core(
    GPU_CDEV float* part, gpu_u32 NS, gpu_u32 PS, gpu_u32 SQ, gpu_u32 K, GPU_CDEV float* scale, GPU_CDEV float* bs, float eps, float hc_eps, float mag, gpu_u32 outside,
    GPU_DEV float* pre, GPU_DEV float* post, GPU_DEV float* comb, GPU_SHM float* g, GPU_SHM float* cb, GpuCtx ctx
) {
    const gpu_u32 M = 2u * HC + HC * HC;
    const gpu_u64 row = ctx.bid_x;
    for (gpu_u32 p = ctx.tid_x; p <= M; p += ctx.ntg_x) {
        const gpu_u32 slot = (p == M) ? SQ : p;
        float t = 0.0f;
        for (gpu_u32 q = 0u; q < NS; ++q) { t += part[(row * NS + q) * PS + slot]; }
        g[p] = t;
    }
    GPU_BARRIER();
    const float ms = g[M] / static_cast<float>(K);
    const float fac = outside != 0u ? 1.0f / (gpu_sqrt(ms) + eps) : 1.0f / gpu_sqrt(ms + eps);
    if (ctx.tid_x < HC) {
        const gpu_u32 h = ctx.tid_x;
        pre[row * HC + h] = 1.0f / (1.0f + gpu_exp(-(g[h] * fac * scale[0] + bs[h]))) + hc_eps;
        post[row * HC + h] = mag * (1.0f / (1.0f + gpu_exp(-(g[HC + h] * fac * scale[1] + bs[HC + h]))));
    }
    portable_hc_comb_core<HC, ITERS>(cb, g, fac, scale[2], bs, hc_eps, comb + row * HC * HC, ctx.tid_x);
}

// 13. Hyper-connection residual: y[t, j, d] = T( fma(post[t, j], out[t, d], S) ), S = sum_i comb[t, i, j] * x[t, i, d] (fp32 fma over i ascending)
// when HAS_COMB (flags & 1), else S = x[t, j, d] (the no-comb residual x + post * out). x [R, HC, D] stream in T, post fp32 [R, HC], out [R, D] in TO
// (T or float), HCN = the stream count and VEC = columns per thread (template constants so the register arrays stay in registers), comb fp32
// [R, HC, HC] (read only with flags & 1). One thread per (row, VEC consecutive d): post / comb are read once into registers, the stream columns are
// read once (grid x = ceil(D / VEC), tail columns masked).
template <typename T, int HCN, int VEC, typename PX, typename PP, typename PO, typename PC>
GPU_INLINE void portable_hc_residual_core(
    PX x, PP post, PO out, PC comb, gpu_u32 flags, GPU_DEV T* y, gpu_u32 D, GpuCtx ctx
) {
    const gpu_u32 HC = static_cast<gpu_u32>(HCN);
    const gpu_u32 V = static_cast<gpu_u32>(VEC);
    const gpu_u32 d0 = ctx.gid_x * V;
    const gpu_u64 t = ctx.gid_y;
    if (d0 >= D) { return; }
    float p[HCN];
    #pragma unroll
    for (gpu_u32 j = 0u; j < HC; ++j) { p[j] = post[t * HC + j]; }
    if (VEC == 4 && (D & 3u) == 0u) {
        const gpu_u64 ob = t * D + d0;
        const float o0 = gpu_to_f32(out[ob]), o1 = gpu_to_f32(out[ob + 1u]), o2 = gpu_to_f32(out[ob + 2u]), o3 = gpu_to_f32(out[ob + 3u]);
        if (!(flags & 1u)) {
            #pragma unroll
            for (gpu_u32 j = 0u; j < HC; ++j) {
                const gpu_u64 off = (t * HC + j) * D + d0;
                const gpu_quad<T> xq = *reinterpret_cast<GPU_CDEV gpu_quad<T>*>(x + off);
                const float pj = p[j];
                gpu_quad<T> yq;
                yq.a = gpu_sat_from_f32<T>(gpu_fma(pj, o0, gpu_to_f32(xq.a)));
                yq.b = gpu_sat_from_f32<T>(gpu_fma(pj, o1, gpu_to_f32(xq.b)));
                yq.c = gpu_sat_from_f32<T>(gpu_fma(pj, o2, gpu_to_f32(xq.c)));
                yq.d = gpu_sat_from_f32<T>(gpu_fma(pj, o3, gpu_to_f32(xq.d)));
                *reinterpret_cast<GPU_DEV gpu_quad<T>*>(y + off) = yq;
            }
            return;
        }
        float c[HCN * HCN];
        #pragma unroll
        for (gpu_u32 k = 0u; k < HC * HC; ++k) { c[k] = comb[t * HC * HC + k]; }
        float x0[HCN], x1[HCN], x2[HCN], x3[HCN];
        #pragma unroll
        for (gpu_u32 i = 0u; i < HC; ++i) {
            const gpu_quad<T> xq = *reinterpret_cast<GPU_CDEV gpu_quad<T>*>(x + (t * HC + i) * D + d0);
            x0[i] = gpu_to_f32(xq.a); x1[i] = gpu_to_f32(xq.b); x2[i] = gpu_to_f32(xq.c); x3[i] = gpu_to_f32(xq.d);
        }
        #pragma unroll
        for (gpu_u32 j = 0u; j < HC; ++j) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (gpu_u32 i = 0u; i < HC; ++i) {
                const float cij = c[i * HC + j];
                s0 = gpu_fma(cij, x0[i], s0); s1 = gpu_fma(cij, x1[i], s1);
                s2 = gpu_fma(cij, x2[i], s2); s3 = gpu_fma(cij, x3[i], s3);
            }
            const float pj = p[j];
            gpu_quad<T> yq;
            yq.a = gpu_sat_from_f32<T>(gpu_fma(pj, o0, s0));
            yq.b = gpu_sat_from_f32<T>(gpu_fma(pj, o1, s1));
            yq.c = gpu_sat_from_f32<T>(gpu_fma(pj, o2, s2));
            yq.d = gpu_sat_from_f32<T>(gpu_fma(pj, o3, s3));
            *reinterpret_cast<GPU_DEV gpu_quad<T>*>(y + (t * HC + j) * D + d0) = yq;
        }
        return;
    }
    const gpu_u32 nd = (D - d0 < V) ? (D - d0) : V;
    float c[HCN * HCN];
    if (flags & 1u) {
        for (gpu_u32 k = 0u; k < HC * HC; ++k) { c[k] = comb[t * HC * HC + k]; }
    }
    float o[VEC];
    float xv[HCN * VEC];                             // [i][e]
    for (gpu_u32 e = 0u; e < nd; ++e) { o[e] = gpu_to_f32(out[t * D + d0 + e]); }
    for (gpu_u32 i = 0u; i < HC; ++i) {
        for (gpu_u32 e = 0u; e < nd; ++e) { xv[i * V + e] = gpu_to_f32(x[(t * HC + i) * D + d0 + e]); }
    }
    for (gpu_u32 j = 0u; j < HC; ++j) {
        for (gpu_u32 e = 0u; e < nd; ++e) {
            float s = 0.0f;
            if (flags & 1u) {
                for (gpu_u32 i = 0u; i < HC; ++i) { s = gpu_fma(c[i * HC + j], xv[i * V + e], s); }
            } else {
                s = xv[j * V + e];
            }
            y[(t * HC + j) * D + d0 + e] = gpu_sat_from_f32<T>(gpu_fma(p[j], o[e], s));
        }
    }
}

// 12. DSA indexer score epilogue: out[t, s] = (s + n0 < lim[t]) ? sum_h relu(mm[t, h, s]) * w[t, h] : -inf, fp32 sum over h ascending (zinit = 0: the first term
// starts the sum, so a -0 term survives; 1: the sum starts from +0). mm [R, H, W] = the score GEMM product in the keys dtype, w fp32 [R, H], lim int32 [R].
template <typename T, typename PM, typename PW, typename PL>
GPU_INLINE void portable_idx_score_post_core(
    PM mm, PW w, PL lim, gpu_u32 n0, GPU_DEV float* out, gpu_u32 H, gpu_u32 W, gpu_u32 zinit, GpuCtx ctx
) {
    const gpu_u32 s = ctx.gid_x;
    const gpu_u64 t = ctx.gid_y;
    if (s >= W) { return; }
    float acc = 0.0f;
    for (gpu_u32 h = 0u; h < H; ++h) {
        const float p = gpu_fmul_rn(gpu_max(gpu_to_f32(mm[(t * H + h) * W + s]), 0.0f), w[t * H + h]);   // rounded product: no fma contraction under --use_fast_math
        acc = (zinit == 0u && h == 0u) ? p : gpu_fadd_rn(acc, p);
    }
    out[t * W + s] = (static_cast<int>(s + n0) < lim[t]) ? acc : -INFINITY;
}


// 13. Sparse GQA over the DSA top-K ids ("indexed" layout): one threadgroup per (query head, row). out[t, h, :] = softmax_k(scale * q[t, h] . k[idx[t, k], h / g] (+ one sink
// logit with no value, - inf where !valid / outside the window)) @ v[idx[t, k], h / g], fp32 scores and softmax, fp32 PV sum over k ascending, one rounding to T.
// q / out [T, Hq, D] contiguous; k / v read in place with element strides (key, kv head). A row with no visible key (and no sink) gives 0. K <= PORTABLE_SGQA_MAXK, D <= PORTABLE_SGQA_MAXD.
// flags: 1 sinks, 2 window (pq: query positions, pk: key positions, keep pq - pk[idx] < window).
#define PORTABLE_SGQA_MAXK 4096u
#define PORTABLE_SGQA_MAXD 512u
template <typename T, typename PK, typename PV, typename PI, typename PB, typename PS, typename PQ, typename PP>
GPU_INLINE void portable_sparse_gqa_core(
    GPU_CDEV T* q, PK k, PV v, PI idx, PB valid, PS sinks, PQ pq, PP pk, GPU_DEV T* out,
    gpu_u32 Hq, gpu_u32 g, gpu_u32 K, gpu_u32 D, gpu_u64 ksn, gpu_u64 ksh, gpu_u64 vsn, gpu_u64 vsh, float scale, long window, gpu_u32 flags,
    GPU_SHM float* qs, GPU_SHM float* sc, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u32 h = ctx.bid_x;
    const gpu_u64 t = ctx.bid_y;
    const gpu_u32 hk = h / g;
    const gpu_u32 nw = (ctx.ntg_x + 31u) >> 5;
    for (gpu_u32 i = ctx.tid_x; i < D; i += ctx.ntg_x) { qs[i] = gpu_to_f32(q[(t * Hq + h) * D + i]); }
    GPU_BARRIER();
    const long qp = (flags & 2u) ? pq[t] : 0;
    float lmax = -INFINITY;
    for (gpu_u32 j = ctx.sg; j < K; j += nw) {                       // one key per warp, lane-strided dot, warp sum
        const gpu_u64 key = static_cast<gpu_u64>(idx[t * K + j]);
        bool ok = valid[t * K + j] != 0;
        if (ok && (flags & 2u)) { ok = (qp - pk[key]) < window; }
        float s = -INFINITY;
        if (ok) {
            float acc = 0.0f;
            for (gpu_u32 i = ctx.lane; i < D; i += 32u) { acc = gpu_fma(qs[i], gpu_to_f32(k[key * ksn + hk * ksh + i]), acc); }
            s = gpu_warp_sum(acc) * scale;
        }
        if (ctx.lane == 0u) { sc[j] = s; }
        lmax = gpu_max(lmax, s);
    }
    float sink = -INFINITY;
    if (flags & 1u) { sink = sinks[h]; }
    lmax = gpu_warp_max(lmax);
    if (ctx.lane == 0u) { part[ctx.sg] = lmax; }
    GPU_BARRIER();
    float m = sink;
    for (gpu_u32 w = 0u; w < nw; ++w) { m = gpu_max(m, part[w]); }
    GPU_BARRIER();
    float den = 0.0f;
    for (gpu_u32 j = ctx.tid_x; j < K; j += ctx.ntg_x) {
        const float e = (m == -INFINITY) ? 0.0f : gpu_exp(sc[j] - m);
        sc[j] = e;
        den += e;
    }
    den = gpu_block_sum(den, part, ctx.lane, ctx.sg);
    if (m != -INFINITY && (flags & 1u)) { den += gpu_exp(sink - m); }
    const float inv = (den > 0.0f) ? 1.0f / den : 0.0f;
    for (gpu_u32 d = ctx.tid_x; d < D; d += ctx.ntg_x) {
        float acc = 0.0f;
        for (gpu_u32 j = 0u; j < K; ++j) {
            const float p = sc[j];
            if (p != 0.0f) { acc = gpu_fma(p * inv, gpu_to_f32(v[static_cast<gpu_u64>(idx[t * K + j]) * vsn + hk * vsh + d]), acc); }
        }
        out[(t * Hq + h) * D + d] = gpu_from_f32<T>(acc);
    }
}

// 10. TurboQuant KV fused K+V row write (single-source CUDA / HIP / Metal):
// Sub-warp layout LPK = D / 8 lanes per vector (8 consecutive dims per lane, KPW = 32 / LPK vectors per warp, NWV = 4 warps per block).
// Zero-shuffle 4-bit high-plane packing; shared-memory codebook/midpoints loaded once per block; fused K+V in ONE launch.
// Codes of 2..6 bits (kb, vb): the high plane has 4 bits (2 under 4-bit codes), the low plane what is left.
template <int D, typename TK, typename TV, typename PPos>
GPU_INLINE void portable_tq_write_kv_core(
    GPU_CDEV TK* kx, GPU_CDEV TV* vx, gpu_u64 krow, gpu_u64 vrow, PPos pos,
    GPU_CDEV float* sg, GPU_CDEV float* kcb, GPU_CDEV float* kmid, GPU_CDEV float* vcb, GPU_CDEV float* vmid,
    GPU_DEV int* kw, GPU_DEV gpu_f16* ks, GPU_DEV int* vw, GPU_DEV gpu_f16* vs,
    GPU_DEV gpu_f16* ssk, GPU_DEV gpu_f16* ssv, GPU_DEV gpu_f16* rk, GPU_DEV gpu_f16* rv,
    gpu_u32 n_kv, gpu_u32 T, gpu_u64 cap, gpu_u32 sink, gpu_u32 nrm, int kb, int vb,
    GPU_SHM float* shm_cb, GPU_SHM float* shm_mid, GpuCtx ctx
) {
    const int LPK = D / 8;
    const int KPW = 32 / LPK;
    const gpu_u32 tid = ctx.tid_x;
    if (tid < 64u) {
        shm_cb[tid] = (tid < (1u << kb)) ? kcb[tid] : 0.0f;
        shm_mid[tid] = (tid < ((1u << kb) - 1u)) ? kmid[tid] : INFINITY;
        shm_cb[64u + tid] = (tid < (1u << vb)) ? vcb[tid] : 0.0f;
        shm_mid[64u + tid] = (tid < ((1u << vb) - 1u)) ? vmid[tid] : INFINITY;
    }
    GPU_BARRIER();
    const gpu_u32 lane = ctx.lane;
    const gpu_u32 dl = lane % static_cast<gpu_u32>(LPK);
    const gpu_u32 row0 = (ctx.bid_x * (ctx.ntg_x >> 5) + ctx.sg) * static_cast<gpu_u32>(KPW) + (lane / static_cast<gpu_u32>(LPK));
    const gpu_u32 total = 2u * T * n_kv;
    const bool live = row0 < total;
    const gpu_u32 row = live ? row0 : 0u;
    const gpu_u32 which = row / (T * n_kv);
    const gpu_u32 rem_tn = row - which * (T * n_kv);
    const gpu_u32 t = rem_tn / n_kv;
    const gpu_u32 h = rem_tn - t * n_kv;
    const int bits = which ? vb : kb, hb = bits >= 4 ? 4 : 2, lb = bits - hb;      // bits of the high and of the low plane
    const gpu_u64 xb = static_cast<gpu_u64>(t) * (which ? vrow : krow) + static_cast<gpu_u64>(h) * D + dl * 8u;
    float y[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xv = which ? gpu_to_f32(vx[xb + i]) : gpu_to_f32(kx[xb + i]);
        y[i] = xv * sg[dl * 8u + i];
    }
    #pragma unroll
    for (int hh = 1; hh < 8; hh <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!(i & hh)) { const float a = y[i], b = y[i + hh]; y[i] = a + b; y[i + hh] = a - b; }
        }
    }
    #pragma unroll
    for (int o = 1; o < LPK; o <<= 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = gpu_shfl_xor(y[i], static_cast<gpu_u32>(o));
            y[i] = (dl & static_cast<gpu_u32>(o)) ? (pv - y[i]) : (y[i] + pv);
        }
    }
    const float rs = gpu_rsqrt(static_cast<float>(D));
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { y[i] *= rs; ss += y[i] * y[i]; }
    #pragma unroll
    for (int o = 1; o < LPK; o <<= 1) { ss += gpu_shfl_xor(ss, static_cast<gpu_u32>(o)); }
    const float nrm2 = gpu_max(gpu_sqrt(ss), 1e-12f);
    GPU_SHM float* md = shm_mid + which * 64u;
    GPU_SHM float* cb = shm_cb + which * 64u;
    int code[8];
    float cn = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = y[i] / nrm2;
        int lo = 0;
        for (int st = 1 << (bits - 1); st > 0; st >>= 1) {
            if (md[lo + st - 1] < v) { lo += st; }
        }
        code[i] = lo;
        const float c = cb[lo];
        cn += c * c;
    }
    #pragma unroll
    for (int o = 1; o < LPK; o <<= 1) { cn += gpu_shfl_xor(cn, static_cast<gpu_u32>(o)); }
    cn = gpu_max(gpu_sqrt(cn), 1e-12f);
    const gpu_u64 p = static_cast<gpu_u64>(pos[t]);
    const gpu_u32 g = dl >> 2;
    const gpu_u32 q4 = dl & 3u;
    gpu_u32 hw = 0u, lw = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = code[i];
        const gpu_u32 half2 = ((q4 & 1u) * 8u + static_cast<gpu_u32>(i)) * 2u;
        hw |= hb == 4 ? static_cast<gpu_u32>((c >> lb) & 15) << (4 * i) : static_cast<gpu_u32>((c >> lb) & 3) << half2;
        if (lb == 1) { lw |= static_cast<gpu_u32>(c & 1) << (q4 * 8u + static_cast<gpu_u32>(i)); }
        else if (lb == 2) { lw |= static_cast<gpu_u32>(c & 3) << half2; }
    }
    if (hb == 2) { hw |= gpu_shfl_xor_u32(hw, 1u); }
    if (lb > 0) {
        lw |= gpu_shfl_xor_u32(lw, 1u);
        if (lb == 1) { lw |= gpu_shfl_xor_u32(lw, 2u); }
    }
    if (!live) { return; }
    const gpu_u32 NW = static_cast<gpu_u32>(D / 32 * bits);
    GPU_DEV int* w = which ? vw : kw;
    const gpu_u64 rbase = static_cast<gpu_u64>(h) * cap + p;
    const gpu_u64 gw = rbase * NW + g * static_cast<gpu_u32>(bits);
    if (hb == 4) { w[gw + q4] = static_cast<int>(hw); }
    else if ((q4 & 1u) == 0u) { w[gw + (q4 >> 1)] = static_cast<int>(hw); }
    if (lb == 1 && q4 == 0u) { w[gw + static_cast<gpu_u32>(hb)] = static_cast<int>(lw); }
    if (lb == 2 && (q4 & 1u) == 0u) { w[gw + static_cast<gpu_u32>(hb) + (q4 >> 1)] = static_cast<int>(lw); }
    if (dl == 0u) { (which ? vs : ks)[rbase] = gpu_sat_from_f32<gpu_f16>(nrm2 / cn); }
    if (sink > 0u) {
        const gpu_u64 si = (p < sink) ? p : static_cast<gpu_u64>(sink);
        GPU_DEV gpu_f16* dst_s = (which ? ssv : ssk) + (static_cast<gpu_u64>(h) * (sink + 1u) + si) * D + dl * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dst_s[i] = gpu_sat_from_f32<gpu_f16>(y[i]); }
    }
    if (nrm > 0u) {
        GPU_DEV gpu_f16* dst_r = (which ? rv : rk) + (static_cast<gpu_u64>(h) * nrm + (p % nrm)) * D + dl * 8u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dst_r[i] = gpu_sat_from_f32<gpu_f16>(y[i]); }
    }
}

// 12. Hashed n-gram engram epilogue (after the kv projection), one block per (row t, stream h): x [T, HC, D], kvv [T, HC + 1, D] (the kv projection), kb [HC + 1, D]
//     key = kvv[t, h] + kb[h], value = kvv[t, HC] + kb[HC]; dot = sum_D(rms(x) * rms(key) * gate[h]) / sqrt(D); g = sigmoid(sqrt(max(|dot|, 1e-6)) * sign(dot));
//     out = x + rms(value) * pg * (g + hcs[h]) * live[t]. round_x != 0: rms(x) rounded to the stream dtype first (a 16-bit stream's _rms).
#define PORTABLE_ENGRAM_EPQ 4u         // 4-wide vectors per thread: D <= 256 * 4 * 4 = 4096, D % 4 == 0
template <typename T>
GPU_INLINE void gpe_ld4(GPU_CDEV gpu_quad<T>* p, float* o) {
    const gpu_quad<T> v = *p;
    o[0] = gpu_to_f32(v.a); o[1] = gpu_to_f32(v.b); o[2] = gpu_to_f32(v.c); o[3] = gpu_to_f32(v.d);
}
template <typename XT, typename KT, typename PB, typename PG, typename PH, typename PP, typename PL>
GPU_INLINE void portable_engram_epilogue_core(
    GPU_CDEV XT* x, GPU_CDEV KT* kvv, PB kb, PG gate, PH hcs, PP pg, PL live, GPU_DEV XT* out, gpu_u32 D, gpu_u32 HC, float eps, gpu_u32 round_x,
    GPU_SHM float* p0, GPU_SHM float* p1, GPU_SHM float* p2, GPU_SHM float* p3, GpuCtx ctx
) {
    const gpu_u32 h = ctx.bid_x, t = ctx.bid_y, NQ = D / 4u;
    const gpu_u64 xo = (static_cast<gpu_u64>(t) * HC + h) * NQ, ko = (static_cast<gpu_u64>(t) * (HC + 1u) + h) * NQ, vo = ko + (HC - h) * NQ;
    GPU_CDEV gpu_quad<XT>* xq = reinterpret_cast<GPU_CDEV gpu_quad<XT>*>(x);
    GPU_CDEV gpu_quad<KT>* kq = reinterpret_cast<GPU_CDEV gpu_quad<KT>*>(kvv);
    float xs[4u * PORTABLE_ENGRAM_EPQ], ks[4u * PORTABLE_ENGRAM_EPQ], vs[4u * PORTABLE_ENGRAM_EPQ];   // the row stays in registers
    float ax = 0.0f, ak = 0.0f, av = 0.0f;
    for (gpu_u32 i = 0u; i < PORTABLE_ENGRAM_EPQ; ++i) {
        const gpu_u32 q = ctx.tid_x + i * ctx.ntg_x;
        for (int j = 0; j < 4; ++j) { xs[4u * i + j] = 0.0f; ks[4u * i + j] = 0.0f; vs[4u * i + j] = 0.0f; }
        if (q < NQ) {
            gpe_ld4<XT>(xq + xo + q, xs + 4u * i); gpe_ld4<KT>(kq + ko + q, ks + 4u * i); gpe_ld4<KT>(kq + vo + q, vs + 4u * i);
            for (int j = 0; j < 4; ++j) { ks[4u * i + j] += kb[h * D + 4u * q + j]; vs[4u * i + j] += kb[HC * D + 4u * q + j]; }
        }
        for (int j = 0; j < 4; ++j) { ax += xs[4u * i + j] * xs[4u * i + j]; ak += ks[4u * i + j] * ks[4u * i + j]; av += vs[4u * i + j] * vs[4u * i + j]; }
    }
    const float invd = 1.0f / static_cast<float>(D);
    const float rx = 1.0f / gpu_sqrt(gpu_block_sum(ax, p0, ctx.lane, ctx.sg) * invd + eps);
    const float rk = 1.0f / gpu_sqrt(gpu_block_sum(ak, p1, ctx.lane, ctx.sg) * invd + eps);
    const float rv = 1.0f / gpu_sqrt(gpu_block_sum(av, p2, ctx.lane, ctx.sg) * invd + eps);
    float ad = 0.0f;
    for (gpu_u32 i = 0u; i < PORTABLE_ENGRAM_EPQ; ++i) {
        for (int j = 0; j < 4; ++j) {
            const gpu_u32 e = 4u * (ctx.tid_x + i * ctx.ntg_x) + j;
            float xn = xs[4u * i + j] * rx;
            if (round_x) { xn = gpu_to_f32(gpu_from_f32<XT>(xn)); }
            if (e < D) { ad += xn * (ks[4u * i + j] * rk) * gate[h * D + e]; }
        }
    }
    const float dot = gpu_block_sum(ad, p3, ctx.lane, ctx.sg) * gpu_rsqrt(static_cast<float>(D));
    const float mag = gpu_sqrt(gpu_max(gpu_abs(dot), 1e-6f));
    const float g = gpu_sigmoid(dot < 0.0f ? -mag : mag), lv = live[t];
    for (gpu_u32 i = 0u; i < PORTABLE_ENGRAM_EPQ; ++i) {
        const gpu_u32 q = ctx.tid_x + i * ctx.ntg_x;
        if (q >= NQ) { continue; }
        gpu_quad<XT> o;
        for (int j = 0; j < 4; ++j) {
            const gpu_u32 e = 4u * q + j;
            const XT y = gpu_sat_from_f32<XT>(xs[4u * i + j] + vs[4u * i + j] * rv * pg[e] * (g + hcs[h * D + e]) * lv);
            if (j == 0) { o.a = y; } else if (j == 1) { o.b = y; } else if (j == 2) { o.c = y; } else { o.d = y; }
        }
        reinterpret_cast<GPU_DEV gpu_quad<XT>*>(out)[xo + q] = o;
    }
}

// Refusal-direction projection (ablation hook): out = y - w * R^T (R y), one row per threadgroup, fp32 maths, saturating store in T.
// y / out [rows, D], r fp32 [K, D], K <= PORTABLE_PROJ_MAX_K, D <= PORTABLE_PROJ_OWN * threads per group. The row is read ONCE into registers.
// Element indices inside a row are 32-bit (64-bit ones cost ~10 % on Apple GPUs).
#define PORTABLE_PROJ_MAX_K 32u
#define PORTABLE_PROJ_OWN 32u
// threads of one row's group: PORTABLE_PROJ_OWN elements each, whole warps, 128 .. 1024
#define portable_project_out_threads(D) ((D) <= 4096u ? 128u : (((D) + 1023u) / 1024u) * 32u)
template <typename T>
GPU_INLINE void portable_project_out_core(
    GPU_CDEV T* y, GPU_CDEV float* r, float w, GPU_DEV T* out, gpu_u32 D, gpu_u32 K, GPU_SHM float* part, GpuCtx ctx
) {
    const gpu_u64 row = static_cast<gpu_u64>(ctx.bid_x) * D;
    GPU_CDEV T* yr = y + row;
    GPU_DEV T* orow = out + row;
    float own[PORTABLE_PROJ_OWN];       // this thread's elements of the row
    float sub[PORTABLE_PROJ_OWN];       // sum_k dots[k] * r[k] on those elements
    float rk[PORTABLE_PROJ_OWN];
    #pragma unroll
    for (gpu_u32 n = 0u; n < PORTABLE_PROJ_OWN; ++n) {
        const gpu_u32 i = ctx.tid_x + n * ctx.ntg_x;
        own[n] = i < D ? gpu_to_f32(yr[i]) : 0.0f;
        sub[n] = 0.0f;
    }
    for (gpu_u32 k = 0u; k < K; ++k) {
        float acc = 0.0f;
        #pragma unroll
        for (gpu_u32 n = 0u; n < PORTABLE_PROJ_OWN; ++n) {
            const gpu_u32 i = ctx.tid_x + n * ctx.ntg_x;
            rk[n] = i < D ? r[k * D + i] : 0.0f;
            acc = gpu_fma(own[n], rk[n], acc);
        }
        const float dot = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
        GPU_BARRIER();       // every warp has read part[0] before the next direction clears it
        #pragma unroll
        for (gpu_u32 n = 0u; n < PORTABLE_PROJ_OWN; ++n) { sub[n] = gpu_fma(dot, rk[n], sub[n]); }
    }
    #pragma unroll
    for (gpu_u32 n = 0u; n < PORTABLE_PROJ_OWN; ++n) {
        const gpu_u32 i = ctx.tid_x + n * ctx.ntg_x;
        if (i < D) { orow[i] = gpu_sat_from_f32<T>(gpu_fma(-w, sub[n], own[n])); }
    }
}

// Per-head row clip, ONE body for every backend: v = x * sx (sx null-free: HAS_SC), y = v * min(1, thr / (|v| + 1e-6)) [* tau], or with RMS
// y = x * rsqrt(sum(x^2) / D + thr) [* tau] * sx. The whole block owns one row (fixed reduction order whatever the row count is).
#define PORTABLE_CLIP_RMS 1u
#define PORTABLE_CLIP_SCALE 2u
#define PORTABLE_CLIP_TAU 4u
#define PORTABLE_CLIP_MAXR 64          // widest second row of portable_qr_clip_core (the rel-bias rank)

template <typename T, typename TO, typename PS>
GPU_INLINE void portable_clip_row(GPU_CDEV T* x, PS sx, float tau, GPU_DEV TO* y, gpu_u32 D, float thr, gpu_u32 flags, GPU_SHM float* part, GpuCtx ctx) {
    const bool rms = (flags & PORTABLE_CLIP_RMS) != 0u;
    const bool sc = (flags & PORTABLE_CLIP_SCALE) != 0u;
    float acc = 0.0f;
    for (gpu_u32 i = ctx.tid_x; i < D; i += ctx.ntg_x) {
        float v = gpu_to_f32(x[i]);
        if (sc && !rms) { v *= gpu_to_f32(sx[i]); }
        acc += v * v;
    }
    const float tot = gpu_block_sum(acc, part, ctx.lane, ctx.sg);
    const float mult = rms ? gpu_rsqrt(tot / static_cast<float>(D) + thr) : gpu_min(1.0f, thr / (gpu_sqrt(tot) + 1e-6f));
    for (gpu_u32 i = ctx.tid_x; i < D; i += ctx.ntg_x) {
        float v = gpu_to_f32(x[i]);
        if (sc && !rms) { v *= gpu_to_f32(sx[i]); }
        float o = v * mult;
        if ((flags & PORTABLE_CLIP_TAU) != 0u) { o *= tau; }
        if (sc && rms) { o *= gpu_to_f32(sx[i]); }
        y[i] = gpu_from_f32<TO>(o);
    }
}

// x [rows, D] -> y [rows, D], one block per row (row % NH picks the head's scale row when ss = D; ss = 0: one [D] scale); tau [rows / NH] per token.
template <typename T, typename TO, typename PS, typename PT>
GPU_INLINE void portable_head_clip_core(GPU_CDEV T* x, PS sx, PT tau, GPU_DEV TO* y, gpu_u32 NH, gpu_u32 D, gpu_u32 ss, float thr,
                                        gpu_u32 flags, GPU_SHM float* part, GpuCtx ctx) {
    const gpu_u32 row = ctx.bid_x;
    const gpu_u64 off = static_cast<gpu_u64>(row) * D;
    const float tv = (flags & PORTABLE_CLIP_TAU) != 0u ? tau[row / NH] : 1.0f;
    portable_clip_row<T, TO>(x + off, sx + (row % NH) * ss, tv, y + off, D, thr, flags, part, ctx);
}

// The q and rel clips of one attention in one launch (one block per (token, head)); EXT > 0 also writes the rel-bias table row
// ob[t, h, e] = sum_j yr[t, h, j] * tbl[j * s_tr + e * s_te] from the clipped rel row (DR <= PORTABLE_CLIP_MAXR).
template <typename TT>
GPU_INLINE void portable_qr_clip_core(GPU_CDEV float* q, GPU_CDEV float* sq, GPU_DEV float* yq, GPU_CDEV float* r, GPU_CDEV float* sr, GPU_DEV float* yr,
                                      GPU_CDEV float* tau, GPU_CDEV TT* tbl, GPU_DEV float* ob, gpu_u32 NH, gpu_u32 D, gpu_u32 DR, gpu_u32 ssq,
                                      gpu_u32 ssr, float thr_q, float thr_r, gpu_u32 flags, gpu_u32 EXT, gpu_u32 s_tr, gpu_u32 s_te,
                                      GPU_SHM float* part, GPU_SHM float* rs, GpuCtx ctx) {
    const gpu_u32 row = ctx.bid_x;
    const gpu_u32 h = row % NH;
    const float tv = (flags & PORTABLE_CLIP_TAU) != 0u ? tau[row / NH] : 1.0f;
    const gpu_u64 oq = static_cast<gpu_u64>(row) * D;
    const gpu_u64 orr = static_cast<gpu_u64>(row) * DR;
    portable_clip_row<float, float>(q + oq, sq + h * ssq, tv, yq + oq, D, thr_q, flags, part, ctx);
    GPU_BARRIER();      // every warp has read the q row's sum in part[0] before the rel row writes part again
    portable_clip_row<float, float>(r + orr, sr + h * ssr, tv, yr + orr, DR, thr_r, flags, part, ctx);
    if (EXT == 0u) { return; }
    for (gpu_u32 j = ctx.tid_x; j < DR; j += ctx.ntg_x) { rs[j] = yr[orr + j]; }
    GPU_BARRIER();
    const gpu_u64 ot = static_cast<gpu_u64>(row) * EXT;
    if (s_tr == 1u) {                      // the ranks of an extent are neighbours: four in one read. A loop of its own: one shared loop doubled the time of the other layout on ROCm
        for (gpu_u32 e = ctx.tid_x; e < EXT; e += ctx.ntg_x) {
            float acc = 0.0f;
            gpu_u32 j = 0u;
            for (; j + 4u <= DR; j += 4u) {
                const GpuFour t = gpu_read4(tbl + (static_cast<gpu_u64>(e) * s_te + j));
                #pragma unroll
                for (gpu_u32 i = 0u; i < 4u; ++i) { acc += rs[j + i] * t.v[i]; }
            }
            for (; j < DR; ++j) { acc += rs[j] * gpu_to_f32(tbl[static_cast<gpu_u64>(e) * s_te + j]); }
            ob[ot + e] = acc;
        }
        return;
    }
    for (gpu_u32 e = ctx.tid_x; e < EXT; e += ctx.ntg_x) {
        float acc = 0.0f;
        for (gpu_u32 j = 0u; j < DR; ++j) { acc += rs[j] * gpu_to_f32(tbl[j * s_tr + e * s_te]); }
        ob[ot + e] = acc;
    }
}

// Short causal conv of `k` taps (+ the fused epilogue), ONE body for every backend: one block owns `Wt` channels (a kv head) of one row t.
// w [C, k] oldest tap first; dyn (PORTABLE_SC_DYN) [rows, C / dg, k] with lag 0 = current. y_t = (x_t + sum_lag x_{t-lag} (w + dyn)) * inv.
// History: PORTABLE_SC_RING = hist is a [16, C] ring indexed by position (row p % 16, positions < 0 read zero; STORE writes x_t into `keep`,
// the same ring), else hist is [k - 1, C] oldest first and row 0 writes the shifted history into `keep`. rows + k - 1 <= 16 on a stored ring.
// Batched (B, T) callers slice x/dyn/res/y/ring per session b with s.rows = T (T <= 8) and pass t in [0, T), pos0 = pos[b * T] (or pos[b]).
#define PORTABLE_SC_RING 1u
#define PORTABLE_SC_STORE 2u
#define PORTABLE_SC_DYN 4u
#define PORTABLE_SC_ADD 8u
#define PORTABLE_SC_L2CLIP 16u
#define PORTABLE_SC_RMS 32u
#define PORTABLE_SC_ROUND 64u     // the clip / rms reads the conv value rounded to TO
#define PORTABLE_SC_PERIOD 16

struct ScShape {
    gpu_u32 C, Wt, k, rows, dg;        // channels, channels per block, taps, rows of x, channels per dyn head
    gpu_u32 sx, sh, sdyn, sres, soh;   // row strides of x / hist / dyn / res, head stride of y
};

// x_{t - lag} of channel c: a row of x, else of the history. On a ring both rows always exist: read them, then select. A branch per tap would make
// every tap wait for the one before (one memory latency each).
template <typename T, typename TH>
GPU_INLINE float portable_sc_past(GPU_CDEV T* x, GPU_CDEV TH* hist, ScShape s, gpu_u32 c, int tt, int pos0, int K1, bool ring) {
    if (ring) {
        const float vx = gpu_to_f32(x[static_cast<gpu_u64>(tt > 0 ? tt : 0) * s.sx + c]);
        const float vh = gpu_to_f32(hist[static_cast<gpu_u64>(static_cast<gpu_u32>(pos0 + tt) % static_cast<gpu_u32>(PORTABLE_SC_PERIOD)) * s.sh + c]);
        return tt >= 0 ? vx : (pos0 + tt >= 0 ? vh : 0.0f);
    }
    if (tt >= 0) { return gpu_to_f32(x[static_cast<gpu_u64>(tt) * s.sx + c]); }
    return gpu_to_f32(hist[static_cast<gpu_u64>(K1 + tt) * s.sh + c]);
}

// KT > 0 (the taps as a constant): a thread reads all the operands of its channel before the first store, so the reads are in flight together.
// KT = 0: s.k taps, operands read where they are used.
template <typename T, typename TO, typename TH, typename TW, typename TD, gpu_u32 KT = 0u>
GPU_INLINE void portable_short_conv_core(GPU_CDEV T* x, GPU_CDEV TH* hist, GPU_DEV TH* keep, GPU_CDEV TW* w, GPU_CDEV TD* dyn, GPU_CDEV float* res,
                                         GPU_DEV TO* y, ScShape s, int t, int pos0, float inv, float thr, gpu_u32 flags, GPU_SHM float* part, GpuCtx ctx) {
    const bool ring = (flags & PORTABLE_SC_RING) != 0u;
    const bool norm = (flags & (PORTABLE_SC_L2CLIP | PORTABLE_SC_RMS)) != 0u;
    const bool ahead = KT != 0u;
    const gpu_u32 k = ahead ? KT : s.k;
    const gpu_u32 base = ctx.bid_x * s.Wt;       // bid_x (not gid_x): the tile index on every backend
    const int K1 = static_cast<int>(k) - 1;
    float av[KT != 0u ? KT : 1u], aw[KT != 0u ? KT : 1u], ad[KT != 0u ? KT : 1u];
    float vals[4];                     // the block's values until the head norm is known (Wt <= 4 * block with an epilogue norm)
    float acc2 = 0.0f;
    gpu_u32 n = 0u;
    for (gpu_u32 i = ctx.tid_x; i < s.Wt && base + i < s.C; i += ctx.ntg_x) {
        const gpu_u32 c = base + i;
        float add = 0.0f;
        if (ahead) {
            for (gpu_u32 l = 0u; l < KT; ++l) {
                av[l] = portable_sc_past(x, hist, s, c, t - static_cast<int>(l), pos0, K1, ring);
                aw[l] = gpu_to_f32(w[c * k + KT - 1u - l]);
                if ((flags & PORTABLE_SC_DYN) != 0u) { ad[l] = gpu_to_f32(dyn[static_cast<gpu_u64>(t) * s.sdyn + (c / s.dg) * k + l]); }
            }
        }
        if ((flags & PORTABLE_SC_ADD) != 0u) { add = res[static_cast<gpu_u64>(t) * s.sres + c]; }
        const float xt = ahead ? av[0] : gpu_to_f32(x[static_cast<gpu_u64>(t) * s.sx + c]);
        float acc = 0.0f;
        for (int lag = 0; lag <= K1; ++lag) {
            const float v = ahead ? av[lag] : portable_sc_past(x, hist, s, c, t - lag, pos0, K1, ring);
            acc += v * (ahead ? aw[lag] : gpu_to_f32(w[c * k + static_cast<gpu_u32>(K1 - lag)]));
            if ((flags & PORTABLE_SC_DYN) != 0u) {
                acc += v * (ahead ? ad[lag] : gpu_to_f32(dyn[static_cast<gpu_u64>(t) * s.sdyn + (c / s.dg) * k + static_cast<gpu_u32>(lag)]));
            }
        }
        float o = (xt + acc) * inv;
        if ((flags & PORTABLE_SC_ADD) != 0u) { o += add; }
        if (norm) {
            if ((flags & PORTABLE_SC_ROUND) != 0u) { o = gpu_to_f32(gpu_from_f32<TO>(o)); }
            vals[n++] = o;
            acc2 += o * o;
        } else {
            y[static_cast<gpu_u64>(ctx.bid_x) * s.soh + i] = gpu_from_f32<TO>(o);
        }
        if ((flags & PORTABLE_SC_STORE) != 0u) {
            keep[static_cast<gpu_u64>((pos0 + t) % PORTABLE_SC_PERIOD) * s.sh + c] = gpu_from_f32<TH>(xt);
        } else if (!ring && t == 0) {
            for (int r = 0; r < K1; ++r) {
                const int src = static_cast<int>(s.rows) + r;
                keep[static_cast<gpu_u32>(r) * s.C + c] = src < K1 ? hist[static_cast<gpu_u64>(src) * s.sh + c]
                    : gpu_from_f32<TH>(gpu_to_f32(x[static_cast<gpu_u64>(src - K1) * s.sx + c]));
            }
        }
    }
    if (!norm) { return; }
    const float tot = gpu_block_sum(acc2, part, ctx.lane, ctx.sg);
    const float mult = (flags & PORTABLE_SC_RMS) != 0u ? gpu_rsqrt(tot / static_cast<float>(s.Wt) + thr) : gpu_min(1.0f, thr / (gpu_sqrt(tot) + 1e-6f));
    n = 0u;
    for (gpu_u32 i = ctx.tid_x; i < s.Wt && base + i < s.C; i += ctx.ntg_x) {
        y[static_cast<gpu_u64>(ctx.bid_x) * s.soh + i] = gpu_from_f32<TO>(vals[n++] * mult);
    }
}

// First stage of a draft head (graph/draft_screen.py): s [T, V] = scale[v] * sum_i (bit i of row v ? x[i] : -x[i]), the rows of x against the signs of the head.
// bits: the words of 32 rows together, word w of row v at (v / 32 * D / 32 + w) * 32 + v % 32: a warp reads one run of memory, 8 words ahead of their sums. lut: the 16 signed sums of every 4 columns, made once a block, in fp16 (D = 4096 fills 32 KB); a thread then takes
// PORTABLE_SIGN_ROWS vocab rows, D / 4 table reads each.
#define PORTABLE_SIGN_MAXD 4096u
#define PORTABLE_SIGN_ROWS 4u

template <typename TX>
GPU_INLINE void portable_sign_scores_core(
    GPU_CDEV gpu_u32* bits, GPU_CDEV float* scale, GPU_CDEV TX* x, GPU_DEV float* s, gpu_u32 V, gpu_u32 D, GPU_SHM gpu_f16* lut, GpuCtx ctx
) {
    GPU_CDEV TX* xr = x + static_cast<gpu_u64>(ctx.bid_y) * D;
    GPU_DEV float* o = s + static_cast<gpu_u64>(ctx.bid_y) * V;
    for (gpu_u32 e = ctx.tid_x; e < D * 4u; e += ctx.ntg_x) {
        const gpu_u32 g = (e >> 4) * 4u;
        float t = 0.0f;
        #pragma unroll
        for (gpu_u32 j = 0u; j < 4u; ++j) {
            const float v = gpu_to_f32(xr[g + j]);
            t += ((e >> j) & 1u) != 0u ? v : -v;
        }
        lut[e] = gpu_sat_from_f32<gpu_f16>(t);
    }
    GPU_BARRIER();
    const gpu_u32 base = ctx.bid_x * ctx.ntg_x * PORTABLE_SIGN_ROWS + ctx.tid_x;
    for (gpu_u32 r = 0u; r < PORTABLE_SIGN_ROWS; ++r) {
        const gpu_u32 v = base + r * ctx.ntg_x;
        if (v >= V) { break; }
        float acc = 0.0f;
        GPU_CDEV gpu_u32* row = bits + static_cast<gpu_u64>(v >> 5) * D + (v & 31u);
        for (gpu_u32 w = 0u; w < D / 32u; w += 8u) {
            gpu_u32 word[8];
            #pragma unroll
            for (gpu_u32 k = 0u; k < 8u; ++k) { word[k] = row[(w + k) * 32u]; }
            #pragma unroll
            for (gpu_u32 k = 0u; k < 8u; ++k) {
                #pragma unroll
                for (gpu_u32 j = 0u; j < 8u; ++j) { acc += gpu_to_f32(lut[(w + k) * 128u + j * 16u + ((word[k] >> (4u * j)) & 15u)]); }
            }
        }
        o[v] = scale[v] * acc;
    }
}

// The same product for several rows of x in one block (grid y = ceil(T / PORTABLE_SIGN_GROUP), row t0 = bid_y * that): the words of the head are read
// once for the group of rows. The table holds their signed sums side by side (entry * GROUP + row) in the same memory, so it covers MAXD / GROUP columns
// at a time and the columns are read tile by tile. A row's sums are added in the order of the one-row core: bit-equal. A last group of fewer rows
// repeats its last one and writes its own only. One row alone stays on the one-row core: a narrow table over one tile costs it less.
#define PORTABLE_SIGN_GROUP 4u

template <typename TX>
GPU_INLINE void portable_sign_scores_group_core(
    GPU_CDEV gpu_u32* bits, GPU_CDEV float* scale, GPU_CDEV TX* x, GPU_DEV float* s, gpu_u32 V, gpu_u32 D, gpu_u32 T, GPU_SHM gpu_f16* lut, GpuCtx ctx
) {
    const gpu_u32 t0 = ctx.bid_y * PORTABLE_SIGN_GROUP;
    const gpu_u32 nr = T - t0 < PORTABLE_SIGN_GROUP ? T - t0 : PORTABLE_SIGN_GROUP;
    const gpu_u32 cols = PORTABLE_SIGN_MAXD / PORTABLE_SIGN_GROUP;   // a multiple of 256, as D is: whole runs of 8 words
    const gpu_u32 base = ctx.bid_x * ctx.ntg_x * PORTABLE_SIGN_ROWS + ctx.tid_x;
    float acc[PORTABLE_SIGN_ROWS][PORTABLE_SIGN_GROUP];
    #pragma unroll
    for (gpu_u32 p = 0u; p < PORTABLE_SIGN_ROWS; ++p) {
        #pragma unroll
        for (gpu_u32 r = 0u; r < PORTABLE_SIGN_GROUP; ++r) { acc[p][r] = 0.0f; }
    }
    for (gpu_u32 c0 = 0u; c0 < D; c0 += cols) {
        const gpu_u32 nc = D - c0 < cols ? D - c0 : cols;
        if (c0 != 0u) { GPU_BARRIER(); }   // every thread has read the last tile's table
        for (gpu_u32 e = ctx.tid_x; e < nc * 4u * PORTABLE_SIGN_GROUP; e += ctx.ntg_x) {
            const gpu_u32 r = e % PORTABLE_SIGN_GROUP, n = e / PORTABLE_SIGN_GROUP;
            GPU_CDEV TX* xr = x + static_cast<gpu_u64>(t0 + (r < nr ? r : nr - 1u)) * D + c0 + (n >> 4) * 4u;
            float t = 0.0f;
            #pragma unroll
            for (gpu_u32 j = 0u; j < 4u; ++j) {
                const float v = gpu_to_f32(xr[j]);
                t += ((n >> j) & 1u) != 0u ? v : -v;
            }
            lut[e] = gpu_sat_from_f32<gpu_f16>(t);
        }
        GPU_BARRIER();
        for (gpu_u32 p = 0u; p < PORTABLE_SIGN_ROWS; ++p) {
            const gpu_u32 v = base + p * ctx.ntg_x;
            if (v >= V) { break; }
            GPU_CDEV gpu_u32* row = bits + static_cast<gpu_u64>(v >> 5) * D + (v & 31u) + c0;   // word c0 / 32 of 32 rows together
            for (gpu_u32 w = 0u; w < nc / 32u; w += 8u) {
                gpu_u32 word[8];
                #pragma unroll
                for (gpu_u32 k = 0u; k < 8u; ++k) { word[k] = row[(w + k) * 32u]; }
                #pragma unroll
                for (gpu_u32 k = 0u; k < 8u; ++k) {
                    #pragma unroll
                    for (gpu_u32 j = 0u; j < 8u; ++j) {
                        const gpu_u32 at = ((w + k) * 128u + j * 16u + ((word[k] >> (4u * j)) & 15u)) * PORTABLE_SIGN_GROUP;
                        #pragma unroll
                        for (gpu_u32 r = 0u; r < PORTABLE_SIGN_GROUP; ++r) { acc[p][r] += gpu_to_f32(lut[at + r]); }
                    }
                }
            }
        }
    }
    #pragma unroll
    for (gpu_u32 p = 0u; p < PORTABLE_SIGN_ROWS; ++p) {
        const gpu_u32 v = base + p * ctx.ntg_x;
        if (v >= V) { break; }
        for (gpu_u32 r = 0u; r < nr; ++r) { s[static_cast<gpu_u64>(t0 + r) * V + v] = scale[v] * acc[p][r]; }
    }
}

// Second stage of the output head: s [T, V] fp32 = the logits of a low-bit copy of the head, w [V, D] the stored head, x [T, D] the hidden rows,
// err [V] = the logit error of the copy per unit of |x| (already times the confidence factor), rel = the relative rounding of s.
// lim [T, 2] = (floor, |x|). A vocab row whose upper bound s + err |x| + rel |s| reaches the floor gets its exact product x . w in fp32, any other keeps s.
// No fixed row count: a flat distribution just recomputes more rows, up to the full head. One warp owns 32 vocab rows, a kept row is one warp's dot.
// A NaN score is recomputed. PL: lim's pointer type (Metal keeps a small buffer in the constant address space).
template <typename TX, typename TW, typename PL>
GPU_INLINE void portable_head_rescore_core(
    GPU_CDEV float* s, GPU_CDEV TX* x, GPU_CDEV TW* w, GPU_CDEV float* err, PL lim, GPU_DEV float* out, gpu_u32 V, gpu_u32 D, float rel, GpuCtx ctx
) {
    const gpu_u32 t = ctx.bid_y;
    const gpu_u32 first = ctx.bid_x * ctx.ntg_x + ctx.sg * 32u;
    const gpu_u32 v = first + ctx.lane;
    GPU_CDEV TX* xr = x + static_cast<gpu_u64>(t) * D;
    GPU_CDEV float* sr = s + static_cast<gpu_u64>(t) * V;
    GPU_DEV float* o = out + static_cast<gpu_u64>(t) * V;
    bool live = false;
    if (v < V) {
        const float sv = sr[v];
        live = !(sv + err[v] * lim[2u * t + 1u] + rel * gpu_abs(sv) < lim[2u * t]);
        if (!live) { o[v] = sv; }
    }
    for (;;) {
        const gpu_u32 next = static_cast<gpu_u32>(gpu_warp_max(live ? static_cast<float>(ctx.lane + 1u) : 0.0f));
        if (next == 0u) { break; }
        if (ctx.lane + 1u == next) { live = false; }
        GPU_CDEV TW* wr = w + static_cast<gpu_u64>(first + next - 1u) * D;
        float acc = 0.0f;
        gpu_u32 i = ctx.lane * 8u;
        for (; i + 8u <= D; i += 256u) {
            #pragma unroll
            for (gpu_u32 j = 0u; j < 8u; ++j) { acc = gpu_fma(gpu_to_f32(wr[i + j]), gpu_to_f32(xr[i + j]), acc); }
        }
        for (; i < D; ++i) { acc = gpu_fma(gpu_to_f32(wr[i]), gpu_to_f32(xr[i]), acc); }
        acc = gpu_warp_sum(acc);
        if (ctx.lane == 0u) { o[first + next - 1u] = acc; }
    }
}
