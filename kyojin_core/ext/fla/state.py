# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li (flash-linear-attention, MIT: see LICENSE); exllamav3 changes
# Sequential state recurrence over the 64-row chunks, one program per (BV value columns, sequence x value head), equal-length
# sequences. The state [K, V] is held as 64-wide key blocks; the block helpers below are shared by:
#   fwd_state_kernel       GDN (scalar gate g) and the KDA chain path (per-channel gate gk): h per chunk and v_new.
#   kda_fused_state_kernel KDA with the WY products and the output fused in (w, u, kg, h, v_new never leave registers).
# Casts mirror between the two (w, u, kg, v_new, h rounded to the input dtype where the chain stores them).

import torch
import triton
import triton.language as tl
from .blocks import exp2
from .utils import IS_NVIDIA
from .utils import IS_NVIDIA_BLACKWELL
from .utils import autotune_cache_kwargs
from .utils import check_shared_mem

BT = 64
FWD_STATE_NUM_WARPS = [2] if IS_NVIDIA_BLACKWELL else [2, 4]
# the fused KDA kernel (BV, num_warps, num_stages): gfx1151 sweep (T = 255..4096): BV = 128 w8 s2 wins every shape by 20-50 % (one
# program per head computes w once instead of V / BV times). It needs 131 KB of shared memory, more than an ada / ampere gaming card
# has; there BV = 32 w4 s1 is the fastest that fits (RTX 3090, T = 4096: 0.79 ms; 64 w4 s1 1.01, 128 w8 s1 1.45).
KDA_FUSED_CFG = (32, 4, 1) if IS_NVIDIA and not check_shared_mem('ampere') else (128, 8, 2)


@triton.jit
def _h_load(h, o_k, o_v, K: tl.constexpr, V: tl.constexpr):
    return tl.load(h + o_k[:, None] * V + o_v[None, :], mask=(o_k[:, None] < K) & (o_v[None, :] < V), other=0.0).to(tl.float32)


@triton.jit
def _h_store(h, b_h, o_k, o_v, K: tl.constexpr, V: tl.constexpr):
    tl.store(h + o_k[:, None] * V + o_v[None, :], b_h.to(h.dtype.element_ty), mask=(o_k[:, None] < K) & (o_v[None, :] < V))


@triton.jit
def _w_h(w, b_h, o_t, o_k, m_t, K: tl.constexpr, HV: tl.constexpr):
    """[BT, 64] w rows of one key block times that block of the state"""
    b_w = tl.load(w + o_t[:, None] * (HV*K) + o_k[None, :], mask=m_t[:, None] & (o_k < K)[None, :], other=0.0)
    return tl.dot(b_w, b_h.to(b_w.dtype))


@triton.jit
def _gk_last(gk, o_k, K: tl.constexpr):
    return tl.load(gk + o_k, mask=(o_k < K), other=0.).to(tl.float32)


@triton.jit
def _k_update(k, b_v, o_t, o_k, m_t, stride, K: tl.constexpr):
    """k^T v of one key block: [64, BT] @ [BT, BV]"""
    b_k = tl.load(k + o_k[:, None] + o_t[None, :] * stride, mask=(o_k < K)[:, None] & m_t[None, :], other=0.0)
    return tl.dot(b_k, b_v)


@triton.heuristics({
    'USE_G': lambda args: args['g'] is not None,
    'USE_GK': lambda args: args['gk'] is not None,
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BV': BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in FWD_STATE_NUM_WARPS
        for num_stages in ([2, 3, 4] if check_shared_mem('ampere') else [2, 1])
        for BV in ([32, 64] if check_shared_mem('ada') else [32])
    ],
    key=['H', 'HV', 'K', 'V', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def fwd_state_kernel(
    k, v, w, v_new, g, gk, h, h0, ht,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    """v here is u = A (v beta): per chunk, h is stored, v_new = u - w h, h = h exp2(g_last) + k^T (v_new exp2(g_last - g))"""
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_h = i_nh // HV, i_nh % HV
    bos = i_n * T
    NT = tl.cdiv(T, BT)

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([64, BV], dtype=tl.float32)

    # calculate offset
    h += (i_n * NT * HV + i_h).to(tl.int64) * K*V
    v += (bos * HV + i_h).to(tl.int64) * V
    k += (bos * H + i_h // (HV // H)).to(tl.int64) * K
    w += (bos * HV + i_h).to(tl.int64) * K
    v_new += (bos * HV + i_h).to(tl.int64) * V

    if USE_INITIAL_STATE:
        h0 = h0 + i_nh * K*V
    if STORE_FINAL_STATE:
        ht = ht + i_nh * K*V

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    o_k3 = 128 + o_k1
    o_k4 = 192 + o_k1
    if USE_INITIAL_STATE:
        b_h1 += _h_load(h0, o_k1, o_v, K, V)
        if K > 64:
            b_h2 += _h_load(h0, o_k2, o_v, K, V)
        if K > 128:
            b_h3 += _h_load(h0, o_k3, o_v, K, V)
        if K > 192:
            b_h4 += _h_load(h0, o_k4, o_v, K, V)

    # main recurrence
    for i_t in range(NT):
        o_t = i_t * BT + tl.arange(0, BT)
        m_t = o_t < T
        p_h = h + i_t.to(tl.int64) * HV*K*V
        _h_store(p_h, b_h1, o_k1, o_v, K, V)
        if K > 64:
            _h_store(p_h, b_h2, o_k2, o_v, K, V)
        if K > 128:
            _h_store(p_h, b_h3, o_k3, o_v, K, V)
        if K > 192:
            _h_store(p_h, b_h4, o_k4, o_v, K, V)

        b_v = _w_h(w, b_h1, o_t, o_k1, m_t, K, HV)
        if K > 64:
            b_v += _w_h(w, b_h2, o_t, o_k2, m_t, K, HV)
        if K > 128:
            b_v += _w_h(w, b_h3, o_t, o_k3, m_t, K, HV)
        if K > 192:
            b_v += _w_h(w, b_h4, o_t, o_k4, m_t, K, HV)
        p_v = v + o_t[:, None] * (HV*V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        p_v = v_new + o_t[:, None] * (HV*V) + o_v[None, :]
        tl.store(p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :])

        last_idx = min((i_t + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + (bos * HV + last_idx * HV + i_h).to(tl.int64)).to(tl.float32)
            p_g = g + (bos * HV + i_h).to(tl.int64) + o_t * HV
            b_g = tl.load(p_g, mask=m_t, other=0.0).to(tl.float32)
            b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
            b_g_last = exp2(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            p_gk = gk + (bos + last_idx) * HV*K + i_h * K
            b_h1 *= exp2(_gk_last(p_gk, o_k1, K))[:, None]
            if K > 64:
                b_h2 *= exp2(_gk_last(p_gk, o_k2, K))[:, None]
            if K > 128:
                b_h3 *= exp2(_gk_last(p_gk, o_k3, K))[:, None]
            if K > 192:
                b_h4 *= exp2(_gk_last(p_gk, o_k4, K))[:, None]
        b_v = b_v.to(k.dtype.element_ty)

        b_h1 += _k_update(k, b_v, o_t, o_k1, m_t, H*K, K)
        if K > 64:
            b_h2 += _k_update(k, b_v, o_t, o_k2, m_t, H*K, K)
        if K > 128:
            b_h3 += _k_update(k, b_v, o_t, o_k3, m_t, H*K, K)
        if K > 192:
            b_h4 += _k_update(k, b_v, o_t, o_k4, m_t, H*K, K)

    if STORE_FINAL_STATE:
        _h_store(ht, b_h1, o_k1, o_v, K, V)
        if K > 64:
            _h_store(ht, b_h2, o_k2, o_v, K, V)
        if K > 128:
            _h_store(ht, b_h3, o_k3, o_v, K, V)
        if K > 192:
            _h_store(ht, b_h4, o_k4, o_v, K, V)


@triton.jit
def _kda_key_block(q, k, gk, b_A, b_b, b_h, o_t, o_k, m_t, last_idx,
                   H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr):
    """one key block of a chunk: w = A (k beta exp2 g) applied to the state, kg = k exp2(g_last - g), (q exp2 g) h"""
    m_tk = m_t[:, None] & (o_k < K)[None, :]
    b_k = tl.load(k + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_g = tl.load(gk + o_t[:, None] * (HV * K) + o_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    b_kb = b_k * b_b[:, None]
    b_kb *= exp2(b_g)
    b_w = tl.dot(b_A, b_kb.to(b_k.dtype)).to(b_k.dtype)
    b_vn = tl.dot(b_w, b_h.to(b_k.dtype))
    b_gn = _gk_last(gk + last_idx * (HV * K), o_k, K)
    b_kg = (b_k * tl.where(m_t[:, None], exp2(b_gn[None, :] - b_g), 0)).to(b_k.dtype)
    b_q = tl.load(q + o_t[:, None] * (H * K) + o_k[None, :], mask=m_tk, other=0.0)
    b_qg = (b_q * exp2(b_g)).to(b_q.dtype)
    b_o = tl.dot(b_qg, b_h.to(b_k.dtype).to(b_q.dtype))
    return b_vn, b_gn, b_kg, b_o


@triton.heuristics({
    'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
    'STORE_FINAL_STATE': lambda args: args['ht'] is not None,
})
@triton.autotune(
    configs=[triton.Config({'BV': KDA_FUSED_CFG[0]}, num_warps=KDA_FUSED_CFG[1], num_stages=KDA_FUSED_CFG[2])],
    key=['H', 'HV', 'K', 'V', 'BT'],
    **autotune_cache_kwargs,
)
@triton.jit(do_not_specialize=['T'])
def kda_fused_state_kernel(
    q, k, v, gk, beta, Akk, Aqk, o, h0, ht,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)
    bos = (i_n * T).to(tl.int64)
    NT = tl.cdiv(T, BT)

    q += (bos * H + i_h) * K
    k += (bos * H + i_h) * K
    v += (bos * HV + i_hv) * V
    gk += (bos * HV + i_hv) * K
    beta += bos * HV + i_hv
    Akk += (bos * HV + i_hv) * BT
    Aqk += (bos * HV + i_hv) * BT
    o += (bos * HV + i_hv) * V

    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    o_k2 = 64 + o_k1
    o_i = tl.arange(0, BT)
    m_s = o_i[:, None] >= o_i[None, :]

    b_h1 = tl.zeros([64, BV], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([64, BV], dtype=tl.float32)
    if USE_INITIAL_STATE:
        h0 += i_nh * K * V
        b_h1 += _h_load(h0, o_k1, o_v, K, V)
        if K > 64:
            b_h2 += _h_load(h0, o_k2, o_v, K, V)

    for i_t in range(NT):
        o_t = i_t * BT + o_i
        m_t = o_t < T
        last_idx = min((i_t + 1) * BT, T) - 1
        b_b = tl.load(beta + o_t * HV, mask=m_t, other=0.0)
        b_A = tl.load(Akk + o_t[:, None] * (HV * BT) + o_i[None, :], mask=m_t[:, None], other=0.0)

        b_vn, b_gn1, b_kg1, b_o = _kda_key_block(q, k, gk, b_A, b_b, b_h1, o_t, o_k1, m_t, last_idx, H, HV, K)
        if K > 64:
            b_vn2, b_gn2, b_kg2, b_o2 = _kda_key_block(q, k, gk, b_A, b_b, b_h2, o_t, o_k2, m_t, last_idx, H, HV, K)
            b_vn += b_vn2
            b_o += b_o2

        # u = A (v beta); v_new = u - w h
        m_tv = m_t[:, None] & m_v[None, :]
        b_vv = tl.load(v + o_t[:, None] * (HV * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_u = tl.dot(b_A, (b_vv * b_b[:, None]).to(b_vv.dtype)).to(b_vv.dtype)
        b_vn = b_u - b_vn
        b_vs = b_vn.to(b_vv.dtype)
        # o = scale (q exp2 g) h + tril(Aqk) v_new
        b_o *= scale
        b_Aq = tl.load(Aqk + o_t[:, None] * (HV * BT) + o_i[None, :], mask=m_t[:, None], other=0.0)
        b_Aq = tl.where(m_s, b_Aq, 0.).to(b_vv.dtype)
        b_o += tl.dot(b_Aq, b_vs)
        tl.store(o + o_t[:, None] * (HV * V) + o_v[None, :], b_o.to(o.dtype.element_ty), mask=m_tv)

        # state update: h = h exp2(g_last) + kg^T v_new
        b_vk = b_vn.to(k.dtype.element_ty)
        b_h1 *= exp2(b_gn1)[:, None]
        b_h1 += tl.dot(tl.trans(b_kg1), b_vk)
        if K > 64:
            b_h2 *= exp2(b_gn2)[:, None]
            b_h2 += tl.dot(tl.trans(b_kg2), b_vk)

    if STORE_FINAL_STATE:
        ht += i_nh * K * V
        _h_store(ht, b_h1, o_k1, o_v, K, V)
        if K > 64:
            _h_store(ht, b_h2, o_k2, o_v, K, V)


def fwd_state(k, w, u, g=None, gk=None, initial_state=None, output_final_state=False):
    """k [B, T, H, K], w [B, T, HV, K], u [B, T, HV, V] -> (h [B, NT, HV, K, V], v_new (as u), final state [B, HV, K, V] fp32 or None)"""
    B, T, H, K, V, HV = *k.shape, u.shape[-1], u.shape[2]
    assert K <= 256, "current kernel does not support head dimension larger than 256."
    h = k.new_empty(B, triton.cdiv(T, BT), HV, K, V)
    final_state = k.new_zeros(B, HV, K, V, dtype=torch.float32) if output_final_state else None
    v_new = torch.empty_like(u)
    fwd_state_kernel[lambda meta: (triton.cdiv(V, meta['BV']), B * HV)](
        k=k, v=u, w=w, v_new=v_new, g=g, gk=gk, h=h, h0=initial_state, ht=final_state,
        T=T, H=H, HV=HV, K=K, V=V, BT=BT)
    return h, v_new, final_state


def kda_fused_state(q, k, v, gk, beta, Akk, Aqk, scale, initial_state=None, output_final_state=False):
    """K <= 128 -> (o [B, T, HV, V] in v's dtype, final state [B, HV, K, V] fp32 or None)"""
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    assert K <= 128, "fused KDA state kernel supports K <= 128"
    final_state = k.new_zeros(B, HV, K, V, dtype=torch.float32) if output_final_state else None
    o = torch.empty_like(v)
    kda_fused_state_kernel[lambda meta: (triton.cdiv(V, meta['BV']), B * HV)](
        q=q, k=k, v=v, gk=gk, beta=beta, Akk=Akk, Aqk=Aqk, o=o, h0=initial_state, ht=final_state,
        scale=scale, T=T, H=H, HV=HV, K=K, V=V, BT=BT)
    return o, final_state
