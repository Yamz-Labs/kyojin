# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li (flash-linear-attention, MIT: see LICENSE); exllamav3 changes
# Intra-chunk passes of the GDN and KDA prefill recurrences (BT = 64 rows, 16-row sub-chunks, equal-length sequences):
# the WY representation (I + beta K K^T)^-1 and the products w, u (kg) built from it. Shared block helpers: blocks.py.
#   GDN: gdn_kkt_solve_kernel (kkt + solve in one pass) -> wy_kernel.
#   KDA (per-channel decay): kda_diag_kernel (one program per token: diagonal blocks, fp32) -> off-diagonal blocks
#   (HIP kda_inter_off of the ext, else kda_inter_off_kernel) -> kda_inter_merge_kernel; wy_kernel for the chain path.
#   Off-diagonal and merge are two kernels: one kernel kept 12 fp32 16x16 accumulators live over the K loop
#   (gfx1151: 256 VGPR, ~177 spills); here only two [16, NJ] accumulators are live at a time.

import torch
import triton
import triton.language as tl
from .blocks import exp2, finish_inverse_4x4, fsub_row
from .utils import autotune_cache_kwargs

BT, BC = 64, 16


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BK': BK}, num_warps=num_warps)
        for BK in [32, 64]
        for num_warps in [1, 2, 4]
    ],
    key=['H', 'HV', 'K', 'BC'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def gdn_kkt_solve_kernel(
    k,
    g,
    beta,
    A,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    USE_G: tl.constexpr,
):
    """
    Fused kernel: compute beta * K @ K^T (lower triangular) + solve_tril (I+A)^{-1} in one pass.

    This kernel fuses chunk_scaled_dot_kkt_fwd and solve_tril into a single kernel,
    avoiding the HBM round-trip for the intermediate A matrix.

    Steps:
    1. Compute all 10 lower-triangular [BC, BC] blocks of beta * K @ K^T in registers
    2. Apply gate and beta scaling
    3. Forward substitution on diagonal blocks
    4. Block merge to get full (I+A)^{-1}
    5. Write result to A (output)
    """
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1)
    i_b, i_h = i_bh // HV, i_bh % HV

    bos = i_b * T

    if i_t * BT >= T:
        return

    i_tc0 = i_t * BT
    i_tc1 = i_t * BT + BC
    i_tc2 = i_t * BT + 2 * BC
    i_tc3 = i_t * BT + 3 * BC

    k += (bos * H + i_h // (HV // H)) * K
    A += (bos * HV + i_h) * BT

    o_i = tl.arange(0, BC)
    m_tc0 = (i_tc0 + o_i) < T
    m_tc1 = (i_tc1 + o_i) < T
    m_tc2 = (i_tc2 + o_i) < T
    m_tc3 = (i_tc3 + o_i) < T

    # load beta for each sub-chunk
    p_b0 = beta + bos * HV + i_h + (i_tc0 + o_i) * HV
    p_b1 = beta + bos * HV + i_h + (i_tc1 + o_i) * HV
    p_b2 = beta + bos * HV + i_h + (i_tc2 + o_i) * HV
    p_b3 = beta + bos * HV + i_h + (i_tc3 + o_i) * HV
    b_b0 = tl.load(p_b0, mask=m_tc0, other=0.0).to(tl.float32)
    b_b1 = tl.load(p_b1, mask=m_tc1, other=0.0).to(tl.float32)
    b_b2 = tl.load(p_b2, mask=m_tc2, other=0.0).to(tl.float32)
    b_b3 = tl.load(p_b3, mask=m_tc3, other=0.0).to(tl.float32)

    # load gate if used
    if USE_G:
        p_g0 = g + bos * HV + i_h + (i_tc0 + o_i) * HV
        p_g1 = g + bos * HV + i_h + (i_tc1 + o_i) * HV
        p_g2 = g + bos * HV + i_h + (i_tc2 + o_i) * HV
        p_g3 = g + bos * HV + i_h + (i_tc3 + o_i) * HV

        b_g0 = tl.load(p_g0, mask=m_tc0, other=0.0).to(tl.float32)
        b_g1 = tl.load(p_g1, mask=m_tc1, other=0.0).to(tl.float32)
        b_g2 = tl.load(p_g2, mask=m_tc2, other=0.0).to(tl.float32)
        b_g3 = tl.load(p_g3, mask=m_tc3, other=0.0).to(tl.float32)

    ############################################################################
    # Step 1: compute all 10 lower-triangular [BC, BC] blocks of K @ K^T
    ############################################################################

    # 4 diagonal blocks
    b_A00 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A11 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A22 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A33 = tl.zeros([BC, BC], dtype=tl.float32)

    # 6 off-diagonal blocks
    b_A10 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A20 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A21 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A30 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A31 = tl.zeros([BC, BC], dtype=tl.float32)
    b_A32 = tl.zeros([BC, BC], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        p_k0 = k + (i_tc0 + o_i)[:, None] * (H*K) + o_k[None, :]
        b_k0 = tl.load(p_k0, mask=m_tc0[:, None] & (o_k[None, :] < K), other=0.0)
        # diagonal block 0
        b_A00 += tl.dot(b_k0, tl.trans(b_k0))

        if i_tc1 < T:
            p_k1 = k + (i_tc1 + o_i)[:, None] * (H*K) + o_k[None, :]
            b_k1 = tl.load(p_k1, mask=m_tc1[:, None] & (o_k[None, :] < K), other=0.0)
            # diagonal block 1
            b_A11 += tl.dot(b_k1, tl.trans(b_k1))
            # off-diagonal (1,0)
            b_A10 += tl.dot(b_k1, tl.trans(b_k0))

            if i_tc2 < T:
                p_k2 = k + (i_tc2 + o_i)[:, None] * (H*K) + o_k[None, :]
                b_k2 = tl.load(p_k2, mask=m_tc2[:, None] & (o_k[None, :] < K), other=0.0)
                # diagonal block 2
                b_A22 += tl.dot(b_k2, tl.trans(b_k2))
                # off-diagonal (2,0), (2,1)
                b_A20 += tl.dot(b_k2, tl.trans(b_k0))
                b_A21 += tl.dot(b_k2, tl.trans(b_k1))

                if i_tc3 < T:
                    p_k3 = k + (i_tc3 + o_i)[:, None] * (H*K) + o_k[None, :]
                    b_k3 = tl.load(p_k3, mask=m_tc3[:, None] & (o_k[None, :] < K), other=0.0)
                    # diagonal block 3
                    b_A33 += tl.dot(b_k3, tl.trans(b_k3))
                    # off-diagonal (3,0), (3,1), (3,2)
                    b_A30 += tl.dot(b_k3, tl.trans(b_k0))
                    b_A31 += tl.dot(b_k3, tl.trans(b_k1))
                    b_A32 += tl.dot(b_k3, tl.trans(b_k2))

    ############################################################################
    # Step 2: apply gate and beta scaling
    ############################################################################

    # apply gate, beta scaling, and masking
    # m_d: strictly lower triangular mask for diagonal blocks
    # m_tc: boundary mask to prevent NaN from 0 * inf (IEEE 754) when
    #   out-of-bounds g loads as 0 via boundary_check and exp2(0 - g_inbounds) overflows
    m_d = o_i[:, None] > o_i[None, :]

    if USE_G:
        b_A00 *= tl.where(m_d & m_tc0[:, None] & m_tc0[None, :], exp2(b_g0[:, None] - b_g0[None, :]), 0.)
        b_A11 *= tl.where(m_d & m_tc1[:, None] & m_tc1[None, :], exp2(b_g1[:, None] - b_g1[None, :]), 0.)
        b_A22 *= tl.where(m_d & m_tc2[:, None] & m_tc2[None, :], exp2(b_g2[:, None] - b_g2[None, :]), 0.)
        b_A33 *= tl.where(m_d & m_tc3[:, None] & m_tc3[None, :], exp2(b_g3[:, None] - b_g3[None, :]), 0.)

        b_A10 *= tl.where(m_tc1[:, None] & m_tc0[None, :], exp2(b_g1[:, None] - b_g0[None, :]), 0.)
        b_A20 *= tl.where(m_tc2[:, None] & m_tc0[None, :], exp2(b_g2[:, None] - b_g0[None, :]), 0.)
        b_A21 *= tl.where(m_tc2[:, None] & m_tc1[None, :], exp2(b_g2[:, None] - b_g1[None, :]), 0.)
        b_A30 *= tl.where(m_tc3[:, None] & m_tc0[None, :], exp2(b_g3[:, None] - b_g0[None, :]), 0.)
        b_A31 *= tl.where(m_tc3[:, None] & m_tc1[None, :], exp2(b_g3[:, None] - b_g1[None, :]), 0.)
        b_A32 *= tl.where(m_tc3[:, None] & m_tc2[None, :], exp2(b_g3[:, None] - b_g2[None, :]), 0.)
    else:
        b_A00 = tl.where(m_d, b_A00, 0.)
        b_A11 = tl.where(m_d, b_A11, 0.)
        b_A22 = tl.where(m_d, b_A22, 0.)
        b_A33 = tl.where(m_d, b_A33, 0.)

    # diagonal blocks: scaled by beta
    b_A00 = b_A00 * b_b0[:, None]
    b_A11 = b_A11 * b_b1[:, None]
    b_A22 = b_A22 * b_b2[:, None]
    b_A33 = b_A33 * b_b3[:, None]

    # off-diagonal blocks: full block, scaled by beta
    b_A10 = b_A10 * b_b1[:, None]
    b_A20 = b_A20 * b_b2[:, None]
    b_A21 = b_A21 * b_b2[:, None]
    b_A30 = b_A30 * b_b3[:, None]
    b_A31 = b_A31 * b_b3[:, None]
    b_A32 = b_A32 * b_b3[:, None]

    ############################################################################
    # Step 3: forward substitution on diagonal blocks -> (I + A_diag)^{-1}
    #
    # Same algorithm as solve_tril, but rows are extracted from in-register
    # [BC, BC] tensor via tl.sum(tl.where(mask, tensor, 0), 0) instead of
    # tl.load from HBM.
    ############################################################################

    b_Ai00 = -b_A00
    b_Ai11 = -b_A11
    b_Ai22 = -b_A22
    b_Ai33 = -b_A33

    for i in range(2, min(BC, T - i_tc0)):
        b_Ai00 = fsub_row(tl.sum(tl.where((o_i == i)[:, None], -b_A00, 0.), 0), i, b_Ai00, o_i)
    for i in range(2, min(BC, T - i_tc1)):
        b_Ai11 = fsub_row(tl.sum(tl.where((o_i == i)[:, None], -b_A11, 0.), 0), i, b_Ai11, o_i)
    for i in range(2, min(BC, T - i_tc2)):
        b_Ai22 = fsub_row(tl.sum(tl.where((o_i == i)[:, None], -b_A22, 0.), 0), i, b_Ai22, o_i)
    for i in range(2, min(BC, T - i_tc3)):
        b_Ai33 = fsub_row(tl.sum(tl.where((o_i == i)[:, None], -b_A33, 0.), 0), i, b_Ai33, o_i)

    finish_inverse_4x4(A, i_tc0 + o_i, i_tc1 + o_i, i_tc2 + o_i, i_tc3 + o_i, m_tc0, m_tc1, m_tc2, m_tc3,
                       b_Ai00, b_Ai11, b_Ai22, b_Ai33, b_A10, b_A20, b_A21, b_A30, b_A31, b_A32, HV, BT, BC)


@triton.jit(do_not_specialize=['T', 'sv_t'])
def wy_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    kg,
    T,
    sv_t,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
):
    """per chunk and value head, A = the chunk's inverse: u = A (v beta), w = A (k beta exp2 g). v rows are sv_t apart.
    GDN: USE_G, g the scalar (cumulated) gate. KDA: USE_GK, g the per-channel gate, and kg = k exp2(g_last - g) is stored too."""
    i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // HV, i_bh % HV
    bos = i_b * T
    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_b = beta + bos*HV + i_h + o_t * HV
    b_b = tl.load(p_b, mask=m_t, other=0.0)

    p_A = A + (bos*HV + i_h) * BT + o_t[:, None] * (HV*BT) + o_A[None, :]
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + bos * sv_t + i_h * V + o_t[:, None] * sv_t + o_v[None, :]
        p_u = u + (bos*HV + i_h) * V + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_b[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=USE_GK)
        tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    if USE_G:
        p_g = g + (bos*HV + i_h) + o_t * HV
        b_g = exp2(tl.load(p_g, mask=m_t, other=0.0))

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = k + (bos*H + i_h // (HV // H)) * K + o_t[:, None] * (H*K) + o_k[None, :]
        p_w = w + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = b_k * b_b[:, None]
        if USE_G:
            b_kb *= b_g[:, None]
        if USE_GK:
            gk = g + (bos*HV + i_h) * K
            b_gk = tl.load(gk + o_t[:, None] * (HV*K) + o_k[None, :], mask=m_k, other=0.0).to(tl.float32)
            b_kb *= exp2(b_gk)
            last_idx = min(i_t * BT + BT, T) - 1
            b_gn = tl.load(gk + last_idx * HV*K + o_k, mask=o_k < K, other=0.).to(tl.float32)
            b_kg = b_k * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_gk), 0)
            p_kg = kg + (bos*HV + i_h) * K + o_t[:, None] * (HV*K) + o_k[None, :]
            tl.store(p_kg, b_kg.to(p_kg.dtype.element_ty), mask=m_k)
        b_w = tl.dot(b_A, b_kb.to(b_k.dtype))
        tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


gdn_wy_kernel = triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: False,
})(triton.autotune(
    configs=[
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [1, 2, 3, 4]
    ],
    key=['H', 'HV', 'K', 'V', 'BT', 'BK', 'BV'],
    **autotune_cache_kwargs,
)(wy_kernel))


@triton.autotune(
    configs=[
        triton.Config({'BH': BH}, num_warps=num_warps)
        for BH in [1, 2, 4, 8]
        for num_warps in [1, 2, 4, 8]
    ],
    key=["K", "H", "HV"],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def kda_diag_kernel(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
):
    i_tg, i_hg = tl.program_id(0), tl.program_id(1)

    bos = (i_tg // T) * T
    i_t = i_tg % T

    if i_t >= T:
        return

    i_c = i_t // BT
    i_s = (i_t % BT) // BC
    i_tc = i_c * BT
    i_ts = i_tc + i_s * BC

    G: tl.constexpr = HV // H

    q += bos * H*K
    k += bos * H*K
    g += bos * HV*K
    Aqk += bos * HV*BT
    Akk += bos * HV*BC
    beta += bos * HV

    BK: tl.constexpr = triton.next_power_of_2(K)
    o_hv = i_hg * BH + tl.arange(0, BH)
    o_h = o_hv // G
    o_k = tl.arange(0, BK)
    m_hv = o_hv < HV
    m_k = o_k < K
    m_hk = m_hv[:, None] & m_k[None, :]

    # q/k: [B, T, H, K], manual load via mapped qk head index
    p_qk = o_h[:, None] * K + o_k[None, :]
    b_q = tl.load(q + i_t * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)
    b_k = tl.load(k + i_t * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)

    # g: [B, T, HV, K], beta: [B, T, HV]
    p_g = g + i_t * HV * K + o_hv[:, None] * K + o_k[None, :]
    p_beta = beta + i_t * HV + o_hv
    b_g = tl.load(p_g, mask=m_hk, other=0.0).to(tl.float32)
    b_k = b_k * tl.load(p_beta, mask=m_hv, other=0.0).to(tl.float32)[:, None]

    for j in range(i_ts, min(i_t + 1, min(T, i_ts + BC))):
        b_kj = tl.load(k + j * H * K + p_qk, mask=m_hk, other=0).to(tl.float32)
        p_gj = g + j * HV * K + o_hv[:, None] * K + o_k[None, :]
        b_gj = tl.load(p_gj, mask=m_hk, other=0.0).to(tl.float32)

        b_kgj = tl.where(m_k[None, :], b_kj * exp2(b_g - b_gj), 0.0)
        b_Aqk = tl.sum(b_q * b_kgj, axis=1) * scale
        b_Akk = tl.sum(b_k * b_kgj, axis=1) * tl.where(j < i_t, 1.0, 0.0)

        tl.store(Aqk + i_t * HV * BT + o_hv * BT + j % BT, b_Aqk.to(Aqk.dtype.element_ty), mask=m_hv)
        tl.store(Akk + i_t * HV * BC + o_hv * BC + j - i_ts, b_Akk.to(Akk.dtype.element_ty), mask=m_hv)


@triton.jit
def _off_row(q, k, g, beta, Aqk, Aoff, scale, T, i_tc0, I: tl.constexpr, NJ: tl.constexpr, H: tl.constexpr,
         HV: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr):
    i_tcx = i_tc0 + I * BC
    if i_tcx < T:
        o_i = tl.arange(0, BC)
        o_n = tl.arange(0, NJ)
        o_x = i_tcx + o_i
        m_x = o_x < T
        o_j = i_tc0 + o_n
        m_j = (o_n < I * BC) & (o_j < T)
        b_aq = tl.zeros([BC, NJ], dtype=tl.float32)
        b_ak = tl.zeros([BC, NJ], dtype=tl.float32)
        for i_k in range(tl.cdiv(K, BK)):
            o_k = i_k * BK + tl.arange(0, BK)
            m_k = o_k < K
            m_xk = m_x[:, None] & m_k[None, :]
            m_jk = m_j[:, None] & m_k[None, :]
            b_q = tl.load(q + o_x[:, None] * (H*K) + o_k[None, :], mask=m_xk, other=0.0).to(tl.float32)
            b_k = tl.load(k + o_x[:, None] * (H*K) + o_k[None, :], mask=m_xk, other=0.0).to(tl.float32)
            b_g = tl.load(g + o_x[:, None] * (HV*K) + o_k[None, :], mask=m_xk, other=0.0).to(tl.float32)
            b_gn = tl.load(g + i_tcx * HV*K + o_k, mask=m_k, other=0).to(tl.float32)
            b_kj = tl.load(k + o_j[:, None] * (H*K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gj = tl.load(g + o_j[:, None] * (HV*K) + o_k[None, :], mask=m_jk, other=0.0).to(tl.float32)
            b_gq = tl.where(m_x[:, None], exp2(b_g - b_gn[None, :]), 0)
            b_kgt = tl.trans(tl.where(m_j[:, None], b_kj * exp2(b_gn[None, :] - b_gj), 0))
            b_aq += tl.dot(b_q * b_gq, b_kgt)
            b_ak += tl.dot(b_k * b_gq, b_kgt)
        m_s = m_x[:, None] & (o_n < I * BC)[None, :]
        tl.store(Aqk + o_x[:, None] * (HV*BT) + o_n[None, :], (b_aq * scale).to(Aqk.dtype.element_ty), mask=m_s)
        b_b = tl.load(beta + o_x * HV, mask=m_x, other=0.0).to(tl.float32)
        tl.store(Aoff + o_x[:, None] * (HV*BT) + o_n[None, :], b_ak * b_b[:, None], mask=m_s)


@triton.jit(do_not_specialize=['T'])
def kda_inter_off_kernel(q, k, g, beta, Aqk, Aoff, scale, T, H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr,
                         BT: tl.constexpr, BC: tl.constexpr, BK: tl.constexpr):
    # head-fastest grid: concurrent programs spread over heads (row strides are 16/32 KB -> channel camping)
    i_t, i_bh = tl.program_id(1).to(tl.int64), tl.program_id(0)
    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)
    bos = i_b * T
    i_tc0 = i_t * BT
    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    g += (bos * HV + i_hv) * K
    Aqk += (bos * HV + i_hv) * BT
    Aoff += (bos * HV + i_hv) * BT
    beta += bos * HV + i_hv
    _off_row(q, k, g, beta, Aqk, Aoff, scale, T, i_tc0, 1, 16, H, HV, K, BT, BC, BK)
    _off_row(q, k, g, beta, Aqk, Aoff, scale, T, i_tc0, 2, 32, H, HV, K, BT, BC, BK)
    _off_row(q, k, g, beta, Aqk, Aoff, scale, T, i_tc0, 3, 64, H, HV, K, BT, BC, BK)


@triton.jit(do_not_specialize=['T'])
def kda_inter_merge_kernel(Akkd, Akk, Aoff, T, HV: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    # forward substitution on the four diagonal blocks + block merge; off-diagonal Akk from Aoff
    i_t, i_bh = tl.program_id(1).to(tl.int64), tl.program_id(0)
    i_b, i_hv = i_bh // HV, i_bh % HV
    bos = i_b * T
    i_tc0 = i_t * BT
    Akkd += (bos * HV + i_hv) * BC
    Akk += (bos * HV + i_hv) * BT
    Aoff += (bos * HV + i_hv) * BT
    o_i = tl.arange(0, BC)
    o_c0 = i_tc0 + o_i
    o_c1 = i_tc0 + BC + o_i
    o_c2 = i_tc0 + 2*BC + o_i
    o_c3 = i_tc0 + 3*BC + o_i
    m_c0, m_c1, m_c2, m_c3 = o_c0 < T, o_c1 < T, o_c2 < T, o_c3 < T
    m_A0 = m_c0[:, None] & (o_i[None, :] < BT)
    m_A1 = m_c1[:, None] & (o_i[None, :] < BT)
    m_A2 = m_c2[:, None] & (o_i[None, :] < BT)
    m_A3 = m_c3[:, None] & (o_i[None, :] < BT)
    b_Akk10 = tl.load(Aoff + o_c1[:, None] * (HV*BT) + o_i[None, :], mask=m_A1, other=0.0)
    b_Akk20 = tl.load(Aoff + o_c2[:, None] * (HV*BT) + o_i[None, :], mask=m_A2, other=0.0)
    b_Akk21 = tl.load(Aoff + o_c2[:, None] * (HV*BT) + (o_i + BC)[None, :], mask=m_A2, other=0.0)
    b_Akk30 = tl.load(Aoff + o_c3[:, None] * (HV*BT) + o_i[None, :], mask=m_A3, other=0.0)
    b_Akk31 = tl.load(Aoff + o_c3[:, None] * (HV*BT) + (o_i + BC)[None, :], mask=m_A3, other=0.0)
    b_Akk32 = tl.load(Aoff + o_c3[:, None] * (HV*BT) + (o_i + 2*BC)[None, :], mask=m_A3, other=0.0)
    b_Ai00 = tl.load(Akkd + o_c0[:, None] * (HV*BC) + o_i[None, :], mask=m_A0, other=0.0).to(tl.float32)
    b_Ai11 = tl.load(Akkd + o_c1[:, None] * (HV*BC) + o_i[None, :], mask=m_A1, other=0.0).to(tl.float32)
    b_Ai22 = tl.load(Akkd + o_c2[:, None] * (HV*BC) + o_i[None, :], mask=m_A2, other=0.0).to(tl.float32)
    b_Ai33 = tl.load(Akkd + o_c3[:, None] * (HV*BC) + o_i[None, :], mask=m_A3, other=0.0).to(tl.float32)
    m_A = o_i[:, None] > o_i[None, :]
    b_Ai00 = -tl.where(m_A, b_Ai00, 0)
    b_Ai11 = -tl.where(m_A, b_Ai11, 0)
    b_Ai22 = -tl.where(m_A, b_Ai22, 0)
    b_Ai33 = -tl.where(m_A, b_Ai33, 0)
    for i in range(2, min(BC, T - i_tc0)):
        b_Ai00 = fsub_row(-tl.load(Akkd + (i_tc0 + i) * HV*BC + o_i), i, b_Ai00, o_i)
    for i in range(BC + 2, min(2*BC, T - i_tc0)):
        b_Ai11 = fsub_row(-tl.load(Akkd + (i_tc0 + i) * HV*BC + o_i), i - BC, b_Ai11, o_i)
    for i in range(2*BC + 2, min(3*BC, T - i_tc0)):
        b_Ai22 = fsub_row(-tl.load(Akkd + (i_tc0 + i) * HV*BC + o_i), i - 2*BC, b_Ai22, o_i)
    for i in range(3*BC + 2, min(4*BC, T - i_tc0)):
        b_Ai33 = fsub_row(-tl.load(Akkd + (i_tc0 + i) * HV*BC + o_i), i - 3*BC, b_Ai33, o_i)
    finish_inverse_4x4(Akk, o_c0, o_c1, o_c2, o_c3, m_c0, m_c1, m_c2, m_c3,
                       b_Ai00, b_Ai11, b_Ai22, b_Ai33, b_Akk10, b_Akk20, b_Akk21, b_Akk30, b_Akk31, b_Akk32, HV, BT, BC)


def gdn_inverse(k, g, beta, A):
    """k [B, T, H, K], g (chunk cumsum) / beta [B, T, HV] -> A [B, T, HV, BT] = (I + beta tril(k k^T decay))^-1 per chunk; its upper 16-row blocks are not written"""
    (B, T, H, K), HV = k.shape, beta.shape[2]
    gdn_kkt_solve_kernel[(triton.cdiv(T, BT), B * HV)](k=k, g=g, beta=beta, A=A, T=T, H=H, HV=HV, K=K, BT=BT, BC=BC)
    return A


def gdn_intra(k, v, g, beta):
    """k [B, T, H, K], v [B, T, HV, V], g (chunk cumsum) / beta [B, T, HV] -> w [B, T, HV, K], u (as v), A [B, T, HV, BT]"""
    B, T, H, K, HV, V = *k.shape, beta.shape[2], v.shape[-1]
    NT = triton.cdiv(T, BT)
    A = gdn_inverse(k, g, beta, torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype))
    if not (v.stride(3) == 1 and v.stride(2) == V and (B == 1 or v.stride(0) == T * v.stride(1))):
        v = v.contiguous()
    w = k.new_empty(B, T, HV, K)
    u = k.new_empty(B, T, HV, V, dtype=v.dtype)
    gdn_wy_kernel[(NT, B * HV)](k=k, v=v, beta=beta, w=w, u=u, A=A, g=g, kg=None, T=T, sv_t=v.stride(1), H=H, HV=HV, K=K, V=V,
                                BT=BT, BK=64, BV=64)
    return w, u, A


def _inter_off_ext(q, k, gk, beta, Aqk, K):
    """exllamav3 HIP off-diagonal kernel (kda_inter_off of the compiled ext) when these tensors fit it, else None"""
    if K != 128 or not all(x.is_contiguous() for x in (q, k, gk, beta, Aqk)) \
            or not (q.dtype == k.dtype == beta.dtype == Aqk.dtype == torch.bfloat16 and gk.dtype == torch.float32):
        return None
    try:
        from .. import load_ext
        ext = load_ext()
    except Exception:                                                    # noqa: BLE001
        return None
    return ext if hasattr(ext, "kda_inter_off") else None


def kda_intra(q, k, gk, beta, scale, pinned: bool):
    """q, k [B, T, H, K], gk (chunk cumsum, log2) [B, T, HV, K], beta [B, T, HV] -> (Aqk, Akk^-1), both [B, T, HV, BT].
    pinned: fixed launch of the diagonal kernel (gfx1151 sweep), else its autotune; the bits are the same."""
    B, T, H, K, HV = *k.shape, gk.shape[2]
    Aqk = torch.empty(B, T, HV, BT, device=k.device, dtype=k.dtype)
    Akk = torch.zeros(B, T, HV, BT, device=k.device, dtype=k.dtype)      # only the lower block triangle is written
    Akkd = torch.empty(B, T, HV, BC, device=k.device, dtype=torch.float32)  # diagonal blocks, fp32 for the solve
    if pinned:
        kernel = kda_diag_kernel
        while not isinstance(kernel, triton.runtime.jit.JITFunction):    # under the autotune wrapper
            kernel = kernel.fn
        kernel[(B * T, triton.cdiv(HV, 16))](q, k, gk, beta, Aqk, Akkd, scale, T, H=H, HV=HV, K=K, BT=BT, BC=BC,
                                             BH=16, num_warps=16, num_stages=1)
    else:
        kda_diag_kernel[lambda meta: (B * T, triton.cdiv(HV, meta['BH']))](
            q=q, k=k, g=gk, beta=beta, Aqk=Aqk, Akk=Akkd, scale=scale, T=T, H=H, HV=HV, K=K, BT=BT, BC=BC)
    Aoff = torch.empty(B, T, HV, BT, device=k.device, dtype=torch.float32)
    grid = (B * HV, triton.cdiv(T, BT))
    ext = _inter_off_ext(q, k, gk, beta, Aqk, K)
    if ext is not None:
        ext.kda_inter_off(q, k, gk, beta, Aqk, Aoff, float(scale))
    else:
        kda_inter_off_kernel[grid](q, k, gk, beta, Aqk, Aoff, scale, T, H=H, HV=HV, K=K, BT=BT, BC=BC, BK=16,
                                   num_warps=2, num_stages=1)
    kda_inter_merge_kernel[grid](Akkd, Akk, Aoff, T, HV=HV, BT=BT, BC=BC, num_warps=2, num_stages=1)
    return Aqk, Akk


def kda_wy(k, v, beta, A, gk):
    """(w, u, kg) = (A (k beta exp2 gk), A (v beta), k exp2(gk_last - gk)) per chunk, A = Akk^-1"""
    B, T, H, K, V = *k.shape, v.shape[-1]
    HV = v.shape[2]
    w = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    u = torch.empty_like(v)
    kg = torch.empty(B, T, HV, K, device=k.device, dtype=k.dtype)
    wy_kernel[(triton.cdiv(T, BT), B * HV)](k, v, beta, w, u, A, gk, kg, T, HV * V, H=H, HV=HV, K=K, V=V, BT=BT, BK=64,
                                             BV=64, USE_G=False, USE_GK=True, num_warps=4, num_stages=1)
    return w, u, kg
