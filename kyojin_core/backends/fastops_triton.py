"""Triton kernels for the ERNIE-5.5 small ops (mHC gates / collapse / residual, multi-router top-k, SiTU, latent norm, multimax).
Pure Triton: the same source runs on CUDA and ROCm. No model names, no weights: every kernel is keyed by op + shapes.
Parity oracle = TorchRef (torch_hc_moe_ops.py / torch_ref.py)."""
from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from kyojin_core._env import env_int
from kyojin_core.backends import caps as _caps

from .gemv_triton import _round16, dense_rows
from .glue_triton import situ  # noqa: F401  (the one SiTU kernel; this module is the dense-MLP caller's handle)
from kyojin_core.graph import hc_fused as _HF, hc_mix as _HX
from kyojin_core.graph.block_math import hc_post
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import derived

_BK = 256


# ------------------------------------------------------------------ mHC gates: partial GEMV + sumsq, then sinkhorn epilogue
@triton.jit
def _hc_part_k(x_ptr, fn_ptr, part_ptr, K, M: tl.constexpr, MP: tl.constexpr, BK: tl.constexpr, NCH: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1)
    offs = c * BK + tl.arange(0, BK)
    mk = offs < K
    x = tl.load(x_ptr + t.to(tl.int64) * K + offs, mask=mk, other=0.0).to(tl.float32)
    m = tl.arange(0, MP)
    f = tl.load(fn_ptr + m[:, None] * K + offs[None, :], mask=(m[:, None] < M) & mk[None, :], other=0.0).to(tl.float32)
    acc = tl.sum(f * x[None, :], axis=1)
    base = (t * NCH + c) * (MP + 1)
    tl.store(part_ptr + base + m, acc)
    tl.store(part_ptr + base + MP, tl.sum(x * x, axis=0))


@triton.jit
def _sig(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _ss_k(x_ptr, ss_ptr, K, ss_stride, BK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BK], dtype=tl.float32)
    for k in range(0, K, BK):
        o = k + tl.arange(0, BK)
        v = tl.load(x_ptr + t * K + o, mask=o < K, other=0.0).to(tl.float32)
        acc += v * v
    tl.store(ss_ptr + t * ss_stride, tl.sum(acc, axis=0))


@triton.jit
def _hc_mm_pf_k(x_ptr, fn_ptr, part_ptr, T, K, KS, M: tl.constexpr, MP: tl.constexpr, NP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    """Prefill mHC mix GEMM: part[s, t, :M] = x[t, ks] @ fn[:, ks].T (fp32 accumulate), part[s, t, MP] = sum x^2 over this K split."""
    pm = tl.program_id(0)
    s = tl.program_id(1)
    rt = pm * BM + tl.arange(0, BM)
    tm = rt < T
    rm = tl.arange(0, NP)
    acc = tl.zeros([BM, NP], dtype=tl.float32)
    ssq = tl.zeros([BM], dtype=tl.float32)
    k0 = s * KS
    for k in range(k0, k0 + KS, BK):
        rk = k + tl.arange(0, BK)
        mk = rk < K
        xt = tl.load(x_ptr + rt.to(tl.int64)[:, None] * K + rk[None, :], mask=tm[:, None] & mk[None, :], other=0.0).to(tl.float32)
        ft = tl.load(fn_ptr + rm[None, :] * K + rk[:, None], mask=(rm[None, :] < M) & mk[:, None], other=0.0).to(tl.float16)
        xc = tl.minimum(tl.maximum(xt, -65504.0), 65504.0).to(tl.float16)
        acc = tl.dot(xc, ft, acc)
        ssq += tl.sum(xt * xt, axis=1)
    base = (s * T + rt) * (MP + 1)
    tl.store(part_ptr + base[:, None] + rm[None, :], acc, mask=tm[:, None] & (rm[None, :] < MP))
    tl.store(part_ptr + base + MP, ssq, mask=tm)


def hc_mix_prefill(x2, fn, M, MP, sumsq=True):
    """x2 [T, K] (any float dtype), fn [M, K] -> [T, MP + 1] fp32 (cols :M = x @ fn.T, col MP = sum x^2), deterministic split-K."""
    T, K = x2.shape
    if x2.dtype in (torch.bfloat16, torch.float16):
        part = torch.empty(T, MP + 1, dtype=torch.float32, device=x2.device)
        part[:, :M] = torch.mm(x2, _hc_w_dt(fn, x2.dtype).T).float()
        if M < MP:
            part[:, M:MP].zero_()
        if sumsq:
            _ss_k[(T,)](x2, part[:, MP], K, MP + 1, BK=1024, num_warps=8)
        return part
    splits, BM, BK = 2 if K >= 4096 else 1, 16, 128 if K >= 4096 else 64
    ks = triton.cdiv(triton.cdiv(K, splits), BK) * BK
    ns = triton.cdiv(K, ks)
    part = torch.empty(ns, T, MP + 1, dtype=torch.float32, device=x2.device)
    _hc_mm_pf_k[(triton.cdiv(T, BM), ns)](x2, fn, part, T, K, ks, M=M, MP=MP, NP=max(MP, 16), BM=BM, BK=BK, num_warps=4)
    return part[0] if ns == 1 else part.sum(0)


@triton.jit
def _stream_to(v, ty: tl.constexpr):
    """fp32 v as a residual-stream value of dtype ty: fp16 saturates at +-65504 (an inf in the stream is NaN after the next norm; a NaN stays one),
    bf16 / fp32 are cast unchanged"""
    if ty == tl.float16:
        v = tl.where(v > 65504.0, 65504.0, tl.where(v < -65504.0, -65504.0, v))
    return v.to(ty)


# ------------------------------------------------------------------ fused mHC site: [residual +] gates + collapse + rmsnorm (2 launches decode, 3 prefill)
@triton.jit
def _hc_resid_part_k(
    xp_ptr, post0_ptr, out0_ptr, comb0_ptr, fn_ptr, s_ptr, part_ptr,
    D, K, M: tl.constexpr, MP: tl.constexpr, HC: tl.constexpr, BD: tl.constexpr, NCH: tl.constexpr,
):
    """Fused hc_residual + mHC partial GEMV + sumsq: computes s = post0 * out0 + comb0^T xp, writes s ONCE,
    and dots s with fn in registers (zero re-read of s)."""
    t = tl.program_id(0)
    c = tl.program_id(1)
    t64 = t.to(tl.int64)
    d = c * BD + tl.arange(0, BD)
    dm = d < D
    h = tl.arange(0, HC)
    m = tl.arange(0, MP)
    mm = m < M
    xp = tl.load(xp_ptr + t64 * K + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
    f0 = tl.load(out0_ptr + t64 * D + d, mask=dm, other=0.0).to(tl.float32)
    acc = tl.zeros([MP], dtype=tl.float32)
    ss = 0.0
    for j in tl.static_range(HC):
        cbj = tl.load(comb0_ptr + t * HC * HC + h * HC + j).to(tl.float32)
        pj = tl.load(post0_ptr + t * HC + j).to(tl.float32)
        sv_cast = _stream_to(pj * f0 + tl.sum(cbj[:, None] * xp, axis=0), s_ptr.dtype.element_ty)
        tl.store(s_ptr + t64 * K + j * D + d, sv_cast, mask=dm)
        sv = tl.where(dm, sv_cast.to(tl.float32), 0.0)
        ss += tl.sum(sv * sv, axis=0)
        fj = tl.load(fn_ptr + m.to(tl.int64)[:, None] * K + j * D + d[None, :], mask=mm[:, None] & dm[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(fj * sv[None, :], axis=1)
    base = (t64 * NCH + c) * (MP + 1)
    tl.store(part_ptr + base + m, acc)
    tl.store(part_ptr + base + MP, ss)


@triton.jit
def _mhc_gates(pb, ss, K, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, t, eps, hc_eps, magnitude,
               NCH: tl.constexpr, NCHP: tl.constexpr, HC: tl.constexpr, MP: tl.constexpr,
               ITERS: tl.constexpr, OUTSIDE: tl.constexpr, WRITE_PRE: tl.constexpr):
    """Shared mHC finalize of one token: reduce the split-K partials at `pb` (+ sumsq `ss`) -> pre (returned) / post / Sinkhorn comb (stored)."""
    ch = tl.arange(0, NCHP)
    cm = ch < NCH
    h = tl.arange(0, HC)
    ms = ss / K
    if OUTSIDE:
        fac = 1.0 / (tl.sqrt(ms) + eps)
    else:
        fac = 1.0 / tl.sqrt(ms + eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)
    mp = tl.sum(tl.load(pb + ch[:, None] * (MP + 1) + h[None, :], mask=cm[:, None], other=0.0), axis=0)
    mq = tl.sum(tl.load(pb + ch[:, None] * (MP + 1) + HC + h[None, :], mask=cm[:, None], other=0.0), axis=0)
    pre = _sig(mp * fac * s0 + tl.load(base_ptr + h)) + hc_eps
    post = magnitude * _sig(mq * fac * s1 + tl.load(base_ptr + HC + h))
    if WRITE_PRE:
        tl.store(pre_ptr + t * HC + h, pre)
    tl.store(post_ptr + t * HC + h, post)
    i = tl.arange(0, HC)[:, None]
    j = tl.arange(0, HC)[None, :]
    ij = i * HC + j
    mc = tl.sum(tl.load(pb + ch[:, None, None] * (MP + 1) + 2 * HC + ij[None, :, :], mask=cm[:, None, None], other=0.0), axis=0)
    comb = mc * fac * s2 + tl.load(base_ptr + 2 * HC + ij)
    mx = tl.max(comb, axis=1)
    e = tl.exp(comb - mx[:, None])
    comb = e / tl.sum(e, axis=1)[:, None] + hc_eps
    comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    for _ in tl.static_range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + hc_eps)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + hc_eps)
    tl.store(comb_ptr + t * HC * HC + ij, comb)
    return pre


@triton.jit
def _norm_out(yv, norm_ptr, o_ptr, d, dm, HAS_NORM: tl.constexpr):
    if HAS_NORM:
        yv = yv * tl.load(norm_ptr + d, mask=dm, other=0.0).to(tl.float32)
    tl.store(o_ptr + d, yv.to(o_ptr.dtype.element_ty), mask=dm)


@triton.jit
def _hc_mhc_fin_norm_k(
    part_ptr, x_ptr, scale_ptr, base_ptr, norm_ptr, pre_in_ptr,
    pre_ptr, post_ptr, comb_ptr, out_ptr,
    K, D, eps, hc_eps, magnitude, norm_eps,
    NCH: tl.constexpr, NCHP: tl.constexpr, HC: tl.constexpr, MP: tl.constexpr,
    ITERS: tl.constexpr, OUTSIDE: tl.constexpr, HAS_NORM: tl.constexpr,
    EXT: tl.constexpr, WRITE_PRE: tl.constexpr, BD: tl.constexpr, ONEPASS: tl.constexpr,
):
    """Fused mHC finalize + collapse + RMSNorm: reduces split-K partials -> pre/post/Sinkhorn comb -> collapse sum_h pw[h]*x[h] ->
    RMSNorm [* norm] in ONE launch. ONEPASS (prefill, D <= 8192): x read once, its sumsq taken here; else sumsq from the partials and x chunked."""
    t = tl.program_id(0)
    t64 = t.to(tl.int64)
    h = tl.arange(0, HC)
    xb = x_ptr + t64 * K
    ob = out_ptr + t64 * D
    pb = part_ptr + t64 * NCH * (MP + 1)
    if ONEPASS:
        d = tl.arange(0, BD)
        dm = d < D
        xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
        ss = tl.sum(tl.sum(xv * xv, axis=1), axis=0)
    else:
        ch = tl.arange(0, NCHP)
        ss = tl.sum(tl.load(pb + ch * (MP + 1) + MP, mask=ch < NCH, other=0.0), axis=0)
    pre = _mhc_gates(pb, ss, K, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, t, eps, hc_eps, magnitude,
                     NCH=NCH, NCHP=NCHP, HC=HC, MP=MP, ITERS=ITERS, OUTSIDE=OUTSIDE, WRITE_PRE=WRITE_PRE)

    pw = tl.load(pre_in_ptr + t * HC + h).to(tl.float32) if EXT else pre
    if ONEPASS:
        col = _stream_to(tl.sum(pw[:, None] * xv, axis=0), out_ptr.dtype.element_ty).to(tl.float32)
        inv = tl.math.rsqrt(tl.sum(tl.where(dm, col * col, 0.0), axis=0) / D + norm_eps)
        _norm_out(col * inv, norm_ptr, ob, d, dm, HAS_NORM)
    else:
        ss_col = 0.0
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            dm = d < D
            xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
            col = _stream_to(tl.sum(pw[:, None] * xv, axis=0), out_ptr.dtype.element_ty).to(tl.float32)
            ss_col += tl.sum(tl.where(dm, col * col, 0.0), axis=0)
        inv = tl.math.rsqrt(ss_col / D + norm_eps)
        for d0 in range(0, D, BD):
            d = d0 + tl.arange(0, BD)
            dm = d < D
            xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
            col = _stream_to(tl.sum(pw[:, None] * xv, axis=0), out_ptr.dtype.element_ty).to(tl.float32)
            _norm_out(col * inv, norm_ptr, ob, d, dm, HAS_NORM)


def _mix_part(x, fn, M, MP, sumsq=True):
    """mix partials [T, nch, MP + 1] of x [T, hc, D]: prefill (T >= 32) one GEMM chunk, else one program per (row, _BK keys)"""
    T = x.shape[0]
    K = x.numel() // max(T, 1)
    if T >= 32:
        return hc_mix_prefill(x.view(T, K), fn, M, MP, sumsq=sumsq).view(T, 1, MP + 1), 1
    nch = triton.cdiv(K, _BK)
    part = torch.empty(T, nch, MP + 1, dtype=torch.float32, device=x.device)
    _hc_part_k[(T, nch)](x, fn, part, K, M=M, MP=MP, BK=_BK, NCH=nch, num_warps=4)
    return part, nch


class _MhcKit:
    """graph/hc_fused kit: one program per (row, column chunk), the prefill mix GEMM on the vendor BLAS, then one finalize program per row"""
    float32, floats = torch.float32, (torch.float32, torch.bfloat16, torch.float16)
    widths, gate_widths = (1, 2, 4, 8), (2, 3, 4, 8)

    def on(self, ts, collapse):
        return all(t.is_cuda for t in ts if torch.is_tensor(t))                        # cuda == hip for torch

    def cast(self, a, dtype):
        return a.to(dtype).contiguous()

    def broadcast_to(self, a, shape):
        return a.expand(shape).contiguous()

    @staticmethod
    def _one_pass(s):
        """the finalize holds the whole [hc, D] row in registers and takes the sum of squares itself"""
        return s.collapse and s.H <= 8192 and s.hc <= 4

    def mix(self, s, x2, fn, res, pre):
        s.MP = triton.next_power_of_2(s.M)
        x, stream = x2.view(s.T, s.hc, s.H), None
        if res is not None:
            post0, out0, comb0 = res
            if s.T < 32:
                stream, BD = torch.empty_like(x), max(32, min(128, _BK // s.hc))
                s.nch = triton.cdiv(s.H, BD)
                part = torch.empty(s.T, s.nch, s.MP + 1, dtype=torch.float32, device=x.device)
                _hc_resid_part_k[(s.T, s.nch)](x, post0, out0.contiguous(), comb0, fn, stream, part, s.H, s.K, M=s.M, MP=s.MP, HC=s.hc, BD=BD, NCH=s.nch, num_warps=4)
                return part, stream, None
            from kyojin_core.ext import portable_glue
            x = stream = portable_glue.try_portable_hc_residual(x, post0, out0, comb0, x.dtype)
            if stream is None:
                x = stream = hc_post(get_ops("torch"), x2.view(s.T, s.hc, s.H), post0, out0, comb0)
        part, s.nch = _mix_part(x, fn, s.M, s.MP, sumsq=not self._one_pass(s))
        return part, stream, None

    def finalize(self, s, part, x2, y_raw, base, scale, pre, norm_w):
        T, hc, D, outside = s.T, s.hc, s.H, s.eps_mode == "outside_sqrt"
        if not s.collapse:
            from kyojin_core.ext import portable_glue as _pg
            r = _pg.try_portable_hc_gates_fin(part, s.MP, s.K, scale, base, hc=hc, eps=s.eps, hc_eps=s.hc_eps, magnitude=s.magnitude, iters=s.iters, outside=outside)
            if r is None:
                raise RuntimeError("hc_gates: the portable_hc_gates_fin ext op is not built (or iters outside its contract)")
            return r
        x, ext, one = x2.view(T, hc, D), pre is not None, self._one_pass(s)
        new = lambda *shape: torch.empty(shape, dtype=torch.float32, device=x.device)
        o_pre, post, comb, out = new(T, hc) if ext else None, new(T, hc), new(T, hc, hc), torch.empty(T, D, dtype=x.dtype, device=x.device)
        _hc_mhc_fin_norm_k[(T,)](
            part, x, scale, base, x if norm_w is None else norm_w, pre if ext else x, o_pre if ext else x, post, comb, out,
            s.K, D, float(s.eps), float(s.hc_eps), float(s.magnitude), float(s.norm_eps),
            NCH=s.nch, NCHP=triton.next_power_of_2(s.nch), HC=hc, MP=s.MP, ITERS=int(s.iters), OUTSIDE=outside, HAS_NORM=norm_w is not None, EXT=ext, WRITE_PRE=ext,
            BD=triton.next_power_of_2(D) if one else min(256, triton.next_power_of_2(D)), ONEPASS=one, num_warps=8 if one else 4,
        )
        return o_pre, post, comb, out

    def identity_plan(self, s, fn):
        if s.hc not in (1, 2, 4, 8, 16) or s.H > 16384:
            return None
        return "row" if _hc_onepass(s.T, s.hc, s.H) else "split"

    def identity_row(self, s, x, fn, scale, base, norm):
        post, out = torch.empty(s.T, s.hc, dtype=torch.float32, device=x.device), torch.empty(s.T, s.H, dtype=x.dtype, device=x.device)
        _hyper_conn_row_k[(s.T,)](x, fn, scale, base, norm, post, out, s.H, s.K, float(s.eps), float(s.hc_eps), float(s.magnitude),
                                  HC=s.hc, HP=triton.next_power_of_2(s.hc), BD=triton.next_power_of_2(s.H), num_warps=16)
        return post, out

    def identity_mix(self, s, x, fn):
        s.MP = triton.next_power_of_2(s.M)
        part, s.nch = _mix_part(x, fn, s.M, s.MP)
        return part

    def identity_finalize(self, s, part, x, scale, base, norm):
        post, out = torch.empty(s.T, s.hc, dtype=torch.float32, device=x.device), torch.empty(s.T, s.H, dtype=x.dtype, device=x.device)
        BD = triton.next_power_of_2(s.H)
        one = s.hc * BD <= _HC_FIN_ONE_ELEMS
        _hyper_conn_fin_k[(s.T,)](
            part, x, scale, base, norm, post, out, s.K, s.H, float(s.eps), float(s.hc_eps), float(s.magnitude),
            NCH=s.nch, NCHP=triton.next_power_of_2(s.nch), HC=s.hc, MP=s.MP, BD=BD if one else min(256, BD), ONE=one, num_warps=4,
        )
        return post, out


MHC = _MhcKit()
hyper_connection = functools.partial(_HF.identity_site, MHC)
hc_gates, hc_pre, hc_residual_pre = _HF.bind(MHC)


@triton.jit
def _hyper_conn_fin_k(
    part_ptr, x_ptr, scale_ptr, base_ptr, norm_ptr, post_ptr, out_ptr,
    K, D, eps, hc_eps, magnitude,
    NCH: tl.constexpr, NCHP: tl.constexpr, HC: tl.constexpr, MP: tl.constexpr, BD: tl.constexpr, ONE: tl.constexpr,
):
    """Fused Hy4 hyper_connection finalize: reduce split-K part -> pre/post gates -> collapse sum_h pre[h]*x[h] -> RMSNorm * norm.
    ONE (BD >= D): the [HC, BD] stream row read once into registers; else chunked over D in two passes (zero register spill)."""
    t = tl.program_id(0)
    ch = tl.arange(0, NCHP)
    cm = ch < NCH
    pb = part_ptr + t.to(tl.int64) * NCH * (MP + 1)
    ss = tl.sum(tl.load(pb + ch * (MP + 1) + MP, mask=cm, other=0.0), axis=0)
    fac = 1.0 / tl.sqrt(ss / K + eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    h = tl.arange(0, HC)
    mp = tl.sum(tl.load(pb + ch[:, None] * (MP + 1) + h[None, :], mask=cm[:, None], other=0.0), axis=0)
    mq = tl.sum(tl.load(pb + ch[:, None] * (MP + 1) + HC + h[None, :], mask=cm[:, None], other=0.0), axis=0)
    pre = _sig(mp * fac * s0 + tl.load(base_ptr + h)) + hc_eps
    post = magnitude * _sig(mq * fac * s1 + tl.load(base_ptr + HC + h)) + hc_eps
    tl.store(post_ptr + t * HC + h, post)

    t64 = t.to(tl.int64)
    xb = x_ptr + t64 * HC * D
    ob = out_ptr + t64 * D
    if ONE:                                         # one program = one row: a single read of the row instead of 2 x D / BD dependent chunk loads
        d = tl.arange(0, BD)
        dm = d < D
        xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
        col = tl.sum(pre[:, None] * xv, axis=0)
        inv = tl.math.rsqrt(tl.sum(col * col, axis=0) / D + eps)
        nw = tl.load(norm_ptr + d, mask=dm, other=0.0).to(tl.float32)
        tl.store(ob + d, (col * inv * nw).to(out_ptr.dtype.element_ty), mask=dm)
        return
    ss_col = 0.0
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        dm = d < D
        xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
        col = tl.sum(pre[:, None] * xv, axis=0)
        ss_col += tl.sum(col * col, axis=0)
    inv = tl.math.rsqrt(ss_col / D + eps)
    for d0 in range(0, D, BD):
        d = d0 + tl.arange(0, BD)
        dm = d < D
        xv = tl.load(xb + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
        col = tl.sum(pre[:, None] * xv, axis=0)
        nw = tl.load(norm_ptr + d, mask=dm, other=0.0).to(tl.float32)
        tl.store(ob + d, (col * inv * nw).to(out_ptr.dtype.element_ty), mask=dm)


@triton.jit
def _hyper_conn_row_k(x_ptr, fn_ptr, scale_ptr, base_ptr, norm_ptr, post_ptr, out_ptr, D, K, eps, hc_eps, magnitude,
                      HC: tl.constexpr, HP: tl.constexpr, BD: tl.constexpr):
    """One-pass prefill hyper_connection (port of the V1 hc_fused _k12_row idea): one program per row holds the whole [HC, D] stream row
    in registers; mix dots (fn rows from L2), rms factor, pre/post gates, collapse, RMSNorm * norm, all from ONE read of x."""
    t = tl.program_id(0).to(tl.int64)
    hv = tl.arange(0, HP)
    d = tl.arange(0, BD)
    off = hv[:, None] * D + d[None, :]
    xm = (hv[:, None] < HC) & (d[None, :] < D)
    x = tl.load(x_ptr + t * K + off, mask=xm, other=0.0).to(tl.float32)
    fac = 1.0 / tl.sqrt(tl.sum(tl.sum(x * x, axis=1), axis=0) / K + eps)
    s0 = tl.load(scale_ptr)
    s1 = tl.load(scale_ptr + 1)
    pre = tl.zeros([HP], dtype=tl.float32)
    for o in tl.static_range(2 * HC):
        m = tl.sum(tl.sum(tl.load(fn_ptr + o * K + off, mask=xm, other=0.0).to(tl.float32) * x, axis=1), axis=0)
        if o < HC:
            pre = tl.where(hv == o, _sig(m * fac * s0 + tl.load(base_ptr + o)) + hc_eps, pre)
        else:
            tl.store(post_ptr + t * HC + (o - HC), magnitude * _sig(m * fac * s1 + tl.load(base_ptr + o)) + hc_eps)
    col = tl.sum(x * pre[:, None], axis=0)
    inv = tl.math.rsqrt(tl.sum(col * col, axis=0) / D + eps)
    nw = tl.load(norm_ptr + d, mask=d < D, other=0.0).to(tl.float32)
    tl.store(out_ptr + t * D + d, (col * inv * nw).to(out_ptr.dtype.element_ty), mask=d < D)


def _hc_onepass(T, hc, D):
    """prefill rows (T >= 32) with the row in registers (HC * pow2(D) <= 32768 fp32)"""
    return T >= 32 and hc <= 8 and hc * triton.next_power_of_2(D) <= 32768


_HC_FIN_ONE_ELEMS = 16384                          # decode finalize: the whole [hc, pow2(D)] fp32 row in registers up to this size


# ------------------------------------------------------------------ collapse / residual
@triton.jit
def _hc_collapse_k(x_ptr, pre_ptr, out_ptr, D, HC: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    h = tl.arange(0, HC)
    dm = d < D
    p = tl.load(pre_ptr + t * HC + h).to(tl.float32)
    x = tl.load(x_ptr + t.to(tl.int64) * HC * D + h[:, None] * D + d[None, :], mask=dm[None, :], other=0.0).to(tl.float32)
    tl.store(out_ptr + t.to(tl.int64) * D + d, _stream_to(tl.sum(p[:, None] * x, axis=0), out_ptr.dtype.element_ty), mask=dm)


def hc_collapse(x, pre):
    T, hc, D = x.shape
    x = x.contiguous()
    pre = pre.float().contiguous()
    out = torch.empty(T, D, dtype=x.dtype, device=x.device)
    BD = 1024 if T <= 8 else 512
    _hc_collapse_k[(T, triton.cdiv(D, BD))](x, pre, out, D, HC=hc, BD=BD, num_warps=4)
    return out


# ------------------------------------------------------------------ multi-router top-k
@triton.jit
def _route_k(lg_ptr, bias_ptr, scale_ptr, sel_ptr, w_ptr, E, HAS_BIAS: tl.constexpr, SCALE_T: tl.constexpr, scale_f,
             R: tl.constexpr, EP: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, NORM: tl.constexpr):
    t = tl.program_id(0)
    e = tl.arange(0, EP)
    em = e < E
    sc = tl.zeros([EP], dtype=tl.float32)
    for r in tl.static_range(R):
        lg = tl.load(lg_ptr + t.to(tl.int64) * R * E + r * E + e, mask=em, other=0.0)
        sc += _sig(lg)
    sb = sc
    if HAS_BIAS:
        sb = sc + tl.load(bias_ptr + e, mask=em, other=0.0)
    sb = tl.where(em, sb, float("-inf"))
    kk = tl.arange(0, KP)
    selv = tl.zeros([KP], dtype=tl.int32)
    wv = tl.zeros([KP], dtype=tl.float32)
    for k in tl.static_range(K):
        m = tl.max(sb, axis=0)
        idx = tl.min(tl.where(sb == m, e, EP), axis=0)
        w = tl.sum(tl.where(e == idx, sc, 0.0), axis=0)
        selv = tl.where(kk == k, idx, selv)
        wv = tl.where(kk == k, w, wv)
        sb = tl.where(e == idx, float("-inf"), sb)
    km = kk < K
    if NORM:
        den = tl.sum(wv, axis=0)
        den = tl.where(den != 0.0, den, 1.0)
        wv = wv / den
    if SCALE_T:
        wv = wv * tl.load(scale_ptr + selv, mask=km, other=1.0).to(tl.float32)
    else:
        wv = wv * scale_f
    tl.store(sel_ptr + t * K + kk, selv.to(tl.int64), mask=km)
    tl.store(w_ptr + t * K + kk, wv, mask=km)


def route_multi_topk(logits, *, top_k, norm, scale, bias, n_routers):
    """fp32 logits [T, R * E] -> one launch: sum of sigmoids over routers + bias -> top-k (ties -> lowest id) -> norm -> scale[ids]"""
    T, E = logits.shape[0], logits.shape[1] // n_routers
    logits = logits.contiguous()
    sel = torch.empty(T, top_k, dtype=torch.int64, device=logits.device)
    w = torch.empty(T, top_k, dtype=torch.float32, device=logits.device)
    st = torch.is_tensor(scale)
    _route_k[(T,)](logits, bias.float().contiguous() if bias is not None else logits, scale.float().contiguous() if st else logits, sel, w, E,
                   HAS_BIAS=bias is not None, SCALE_T=st, scale_f=0.0 if st else float(scale), R=n_routers, EP=triton.next_power_of_2(E),
                   K=top_k, KP=triton.next_power_of_2(top_k), NORM=bool(norm), num_warps=4)
    return sel, w


# ------------------------------------------------------------------ latent norm, multimax
@triton.jit
def _lnorm_k(r_ptr, w_ptr, o_ptr, D, eps, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    m = d < D
    r = tl.load(r_ptr + t * D + d, mask=m, other=0.0).to(tl.float32)
    y = (r * tl.rsqrt(tl.sum(r * r, axis=0) / D + eps)).to(o_ptr.dtype.element_ty).to(tl.float32)       # round like the reference (cast, then weight)
    w = tl.load(w_ptr + d, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + t * D + d, (y * w).to(o_ptr.dtype.element_ty), mask=m)


def latent_norm(routed, weight, eps):
    routed = routed.contiguous()
    out = torch.empty_like(routed)
    D = routed.shape[-1]
    _lnorm_k[(routed.shape[0],)](routed, weight.contiguous(), out, D, float(eps), BD=triton.next_power_of_2(D), num_warps=4)
    return out


@triton.jit
def _relu2_k(u_ptr, y_ptr, n, c, inv, BLOCK: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    u = tl.load(u_ptr + o, mask=m, other=0.0).to(tl.float32)
    r = tl.maximum(c * libdevice.tanh(u * inv), 0.0)
    tl.store(y_ptr + o, (r * r).to(y_ptr.dtype.element_ty), mask=m)


def relu2_clamp(u: torch.Tensor, c: float) -> torch.Tensor:
    """relu(c * tanh(u / c)) ** 2 in fp32, stored in u's dtype: one launch. The fp32 bits of the torch ops one by one (the tanh of the device library, which
    torch calls too, and its product by the fp32 reciprocal for a division by a number); gfx11 rounds the square to fp16 once, not through fp32."""
    import numpy as np
    u = u.contiguous()
    y = torch.empty_like(u)
    n, c32 = u.numel(), np.float32(c)
    _relu2_k[(triton.cdiv(n, 1024),)](u, y, n, float(c32), float(np.float32(1) / c32), BLOCK=1024, num_warps=4,
                                         enable_fp_fusion=False)          # contracted, the tanh drifts by an ulp
    return y


@triton.jit
def _mm_k(x_ptr, p_ptr, o_ptr, N, BLOCK: tl.constexpr):
    # p = [r0 r1 r2 r3 t0 t1 t2 t3] fp32
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    x = tl.load(x_ptr + o, mask=m, other=0.0).to(tl.float32)
    r0 = tl.load(p_ptr)
    r1 = tl.load(p_ptr + 1)
    r2 = tl.load(p_ptr + 2)
    r3 = tl.load(p_ptr + 3)
    t0 = tl.load(p_ptr + 4)
    t1 = tl.load(p_ptr + 5)
    t2 = tl.load(p_ptr + 6)
    t3 = tl.load(p_ptr + 7)
    a = tl.maximum(r2 - x, 0.0)
    b = tl.maximum(x - r3, 0.0)
    y = x + t0 * tl.maximum(r0 - x, 0.0) + t1 * tl.maximum(x - r1, 0.0) + t2 * a * a + t3 * b * b
    tl.store(o_ptr + o, y.to(o_ptr.dtype.element_ty), mask=m)


def logit_multimax(x, ranges, ts, fp32=False):
    """x [..., V]; ranges [4], ts [4] scalars (one fused pass instead of 4 ramps x 3 temporaries)."""
    shp = x.shape
    x = x.contiguous()
    p = torch.cat([ranges.float().reshape(4), ts.float().reshape(4)]).contiguous()
    out = torch.empty(shp, dtype=torch.float32 if fp32 else x.dtype, device=x.device)
    N = x.numel()
    _mm_k[(triton.cdiv(N, 4096),)](x, p, out, N, BLOCK=4096, num_warps=4)
    return out


@triton.jit
def _dense_gemv_k(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, K,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    XR: tl.constexpr = 0,
    XC: tl.constexpr = 0,
    IDX: tl.constexpr = False,
    HAS_SCALE: tl.constexpr = False,
    idx_ptr=None, s_ptr=None, X_DIV=1,
):
    """One program per (N block, row). IDX: y[p] = W[idx[p]] @ x[p // X_DIV] over a dense [E, N, K] stack, the
    expert read in place; HAS_SCALE: int8 rows with an fp32 per-row scale [E, N]."""
    pid_n = tl.program_id(0)
    pid_t = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if IDX:
        e = tl.load(idx_ptr + pid_t).to(tl.int64)
        x_row = x_ptr + (pid_t // X_DIV).to(tl.int64) * K
        w_base = w_ptr + e * N * K + offs_n.to(tl.int64)[:, None] * K
    else:
        x_row = x_ptr + pid_t.to(tl.int64) * K
        w_base = w_ptr + offs_n.to(tl.int64)[:, None] * K
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        xv = tl.load(x_row + offs_k, mask=mk, other=0.0).to(tl.float32)
        xv = _round16(xv, XR)  # round the fp32 activation to bf16 on load = the x.to(bf16) cast the caller asked for
        wv = tl.load(w_base + offs_k[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    if HAS_SCALE:
        acc *= tl.load(s_ptr + e * N + offs_n, mask=mask_n, other=0.0)
    acc = _round16(acc, XC)  # round to bf16 then to the output dtype = the caller's .to(bf16).to(dtype)
    tl.store(y_ptr + pid_t.to(tl.int64) * N + offs_n, acc.to(y_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _dense_gemv_mt_k(
    x_ptr, w_ptr, b_ptr, y_ptr,
    N, K,
    T: tl.constexpr,
    TP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    XR: tl.constexpr = 0,
    XC: tl.constexpr = 0,
):
    """_dense_gemv_k for T <= 8 rows in ONE program per BLOCK_N: each weight tile is loaded once for all rows (the per-row grid re-streams it T times);
    row t gets the same fp32 ops on the same tiles as _dense_gemv_k, so rows are bit-identical to it"""
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    rows = tl.arange(0, TP)
    acc = tl.zeros((TP, BLOCK_N), dtype=tl.float32)
    w_base = w_ptr + offs_n.to(tl.int64)[:, None] * K
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mk = offs_k < K
        wv = tl.load(w_base + offs_k[None, :], mask=mask_n[:, None] & mk[None, :], other=0.0).to(tl.float32)
        for t in tl.static_range(T):
            xv = tl.load(x_ptr + t * K + offs_k, mask=mk, other=0.0).to(tl.float32)
            xv = _round16(xv, XR)
            part = tl.sum(wv * xv[None, :], axis=1)
            acc = tl.where(rows[:, None] == t, acc + part[None, :], acc)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
    acc = _round16(acc, XC)
    tl.store(y_ptr + rows.to(tl.int64)[:, None] * N + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=(rows[:, None] < T) & mask_n[None, :])


_AMD = {}


def _amd_gpu(dev) -> bool:
    """device property: an AMD gcn arch name (gfx...; on CUDA devices the field holds the product name), cached per device"""
    a = _AMD.get(dev)
    if a is None:
        a = _AMD[dev] = str(getattr(torch.cuda.get_device_properties(dev), "gcnArchName", "")).startswith("gfx")
    return a

DEC_ROWS = 128                                                     # rows of a batched step the GEMV still serves on a small weight
SMALL_W = 1 << 21                                                  # N * K of a "small" weight: the per-row grid re-reads it from cache


def dense_gemv_ok(T: int, N: int, K: int) -> bool:
    """rows the GEMV beats the tiled GEMM on: T <= 8 on any weight; past them a small weight (SMALL_W), from 17 rows while T * N * K <= caps.small_gemv_work, as T one-row
    programs: a row has the bits it has alone. gfx1151, us, GEMM -> this: fp32 [32, 2048] 17..64 rows 78 -> 19, 128 rows 79 -> 21; [1, 2048] 68 -> 35; [32, 5120] 64 rows 184 -> 34; [256, 2048] 32 rows
    79 -> 26, 64 rows 80 -> 49, 128 rows 106 -> 102; bf16 [64, 2048] 39 -> 22, [512, 2048] 32 rows 55 -> 35; past that it loses ([256, 4096] 64 rows 36 -> 76)"""
    return 1 <= T <= 8 or (8 < T <= DEC_ROWS and N * K <= SMALL_W and (T <= 16 or T * N * K <= _caps.build().small_gemv_work))


def dense_gemv(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, out_dtype: torch.dtype | None = None,
                xround: torch.dtype | None = None) -> torch.Tensor:
    """Portable decode GEMV for T <= 8 on dense bf16/f16/f32 weights [N, K] (past 8 on a small weight: dense_gemv_ok);
    avoids hipBLAS small-M slowdown on ROCm. Every row is bit-identical to that row alone. From 512 columns: one weight row a program (gemv_triton.dense_rows),
    us at 1 / 8 rows against the tiles it replaced: gfx1151 bf16 [2048, 4096] 96 / 192 -> 68 / 83, [8192, 2048] 180 / 214 -> 145 / 161, [512, 3072] 24 / 40 -> 18 / 23,
    fp32 [2048, 512] 53 / 62 -> 21 / 25; RTX 3090 bf16 [2048, 4096] 30 / 113 -> 23 / 41, [8192, 2048] 42 / 113 -> 42 / 72.
    xround: an fp32 x is rounded to bf16/f16 on load inside the kernel (the cast a caller like moe_latent used to launch separately), and the
    result defaults to xround's dtype; same bits as casting x first.
    out_dtype with xround: the result is rounded to xround's dtype then to out_dtype (the inline form of linear(...).to(out_dtype))."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1]).contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    T, K = x2.shape
    N = w.shape[0]
    oshp = (*shp[:-1], N)

    def _fin(y):                                   # a fresh y of the output shape is returned as-is: a reshape of it would be a view (_base != None) that _cat_rows copies
        return y if tuple(y.shape) == oshp else y.reshape(*oshp)

    rd = xround if (xround is not None and x2.dtype != xround and xround in (torch.bfloat16, torch.float16)
                     and x2.dtype in (torch.float32, torch.float16, torch.bfloat16)) else None
    XR = 0 if rd is None else (1 if rd == torch.bfloat16 else 2)
    dt = out_dtype or (rd or x.dtype)
    if K >= 512:
        return _fin(dense_rows(x2, w, None if bias is None else bias.contiguous(), dt, XR, XR if rd is not None and dt != rd else 0))
    has_bias = bias is not None
    b = bias.contiguous() if has_bias else w
    XC = XR if (rd is not None and dt != rd) else 0                # inline .to(rd).to(dt): round the store through rd's dtype first
    y = torch.empty((T, N), dtype=dt, device=w.device)
    tile = dict(HAS_BIAS=has_bias, BLOCK_N=16, BLOCK_K=64, num_warps=4, XR=XR, XC=XC)
    if 2 <= T <= 8:
        _dense_gemv_mt_k[(triton.cdiv(N, 16),)](x2, w, b, y, N, K, T=T, TP=triton.next_power_of_2(T), **tile)
    else:
        _dense_gemv_k[(triton.cdiv(N, 16), T)](x2, w, b, y, N, K, **tile)
    return _fin(y)


def dense_gemv_indexed(x: torch.Tensor, stack: torch.Tensor, idx: torch.Tensor, x_div: int = 1, scale: torch.Tensor | None = None) -> torch.Tensor:
    """fp32 [P, N] = stack[idx[p]] @ x[p // x_div] for a dense [E, N, K] expert stack (decode / verify MoE rows): fixed launch, no host sync.
    `scale` fp32 [E, N]: the stack holds int8 rows (Q8DenseStack)."""
    x2 = x.contiguous()
    w = stack if stack.is_contiguous() else stack.contiguous()
    ix = idx.reshape(-1).contiguous()
    P, N, K = int(ix.shape[0]), int(w.shape[1]), int(w.shape[2])
    if K >= 2048:
        bn, bk = 4, 512
    elif K >= 512:
        bn, bk = 8, 128
    else:
        bn, bk = 16, 64
    y = torch.empty((P, N), dtype=torch.float32, device=w.device)
    if P:
        sc = scale.contiguous() if scale is not None else y
        _dense_gemv_k[(triton.cdiv(N, bn), P)](x2, w, y, y, N, K, HAS_BIAS=False, BLOCK_N=bn, BLOCK_K=bk, IDX=True, HAS_SCALE=scale is not None,
                                               idx_ptr=ix, s_ptr=sc, X_DIV=int(x_div), num_warps=4)
    return y


# ------------------------------------------------------------------ hc_gated_mix (Qwen4Exp gated hyper-connection)
_HC_U16 = {}


def _hc_w_dt(w, dt):
    """the weight as a contiguous `dt` tensor: the same object `w` when it already is, else its copy, cast once per weight (the caches below key on the
    copy's address, so it must not be a per-call temporary)"""
    if w.is_contiguous() and w.dtype == dt:
        return w
    return derived(_HC_U16, w, ("w_dt", dt), lambda: w.to(dt).contiguous())


def _hc_up16(u):
    """fp16 copy of the hc up weight for the WMMA f16 kernel, once per weight: None when a value overflows fp16 (values below fp16's normal range keep
    an absolute error <= 2^-25)"""
    if u.dtype == torch.float16:
        return u.contiguous()
    return derived(_HC_U16, u, "u16", lambda: u.half().contiguous() if bool(torch.isfinite(u).all()) and float(u.abs().max()) < 65504.0 else None)


def _hc_f16_exact(w):
    """every value of the (bf16) weight w round-trips through fp16 (fp16 subnormals included: the fp16 GEMM keeps them), checked once per weight;
    False while capturing an unchecked weight (no host sync inside a capture)"""
    return bool(derived(_HC_U16, w, "f16x", lambda: bool((w.to(torch.float16).to(w.dtype) == w).all()), eager=True))


def _hc_nw1(n_c):
    """1 + norm weight in fp32, flat [HC * D] (the combine's nv), once per weight"""
    return derived(_HC_U16, n_c, "nw1", lambda: (1.0 + n_c.float()).reshape(-1).contiguous())


@triton.jit
def _hc_up_mix_k(
    mix_raw_ptr, up_ptr, n32_ptr, out_ptr,
    D, R, inv_hc,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Lean low-VGPR fused silu(mix_raw / HC) -> up GEMV [HC*D, R] -> sigmoid * normed -> mean(dim=1) -> out [T, D]."""
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs_d < D
    acc_out = tl.zeros((BLOCK_D,), dtype=tl.float32)
    m_base = mix_raw_ptr + pid_t * R
    for h in tl.static_range(HC):
        dot = tl.zeros((BLOCK_D,), dtype=tl.float32)
        row_ids = (h * D + offs_d).to(tl.int64)
        for r0 in range(0, R, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            mr = offs_r < R
            mv_raw = tl.load(m_base + offs_r, mask=mr, other=0.0).to(tl.float32) * inv_hc
            mv = (mv_raw * tl.sigmoid(mv_raw)).to(out_ptr.dtype.element_ty).to(tl.float32)
            wv = tl.load(up_ptr + row_ids[:, None] * R + offs_r[None, :], mask=md[:, None] & mr[None, :], other=0.0).to(tl.float32)
            dot += tl.sum(wv * mv[None, :], axis=1)
        nv = tl.load(n32_ptr + (pid_t * HC + h) * D + offs_d, mask=md, other=0.0).to(tl.float32)
        acc_out += tl.sigmoid(dot) * nv
    tl.store(out_ptr + pid_t * D + offs_d, (acc_out * inv_hc).to(out_ptr.dtype.element_ty), mask=md)


@triton.jit
def _hc_combine_k(
    up_g_ptr, n_ptr, out_ptr,
    D, inv_hc,
    HC: tl.constexpr,
    BLOCK_D: tl.constexpr,
    x_ptr=None, rs_ptr=None,
    STREAM: tl.constexpr = False,
):
    """Single-launch epilogue for prefill: mean_h(sigmoid(up_g[t, h, d]) * n32[t, h, d]) -> out[t, d]. n_ptr = the fp32 normed rows n32, or
    (STREAM) 1 + norm weight, the normed rows then recomputed from the stream x and the per-row rms factor rs (bitwise the same values)."""
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1).to(tl.int64)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    md = offs_d < D
    D64 = tl.cast(D, tl.int64)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    base = pid_t * HC * D64
    for h in tl.static_range(HC):
        idx = base + h * D64 + offs_d
        ug = tl.load(up_g_ptr + idx, mask=md, other=0.0).to(tl.float32)
        if STREAM:
            xv = tl.load(x_ptr + idx, mask=md, other=0.0).to(tl.float32)
            rs = tl.load(rs_ptr + pid_t * HC + h)
            nv = 1.0 + tl.load(n_ptr + h * D64 + offs_d, mask=md, other=0.0).to(tl.float32)
            acc += tl.sigmoid(ug) * (xv * rs * nv)
        else:
            nv = tl.load(n_ptr + idx, mask=md, other=0.0).to(tl.float32)
            acc += tl.sigmoid(ug) * nv
    tl.store(out_ptr + pid_t * D64 + offs_d, (acc * inv_hc).to(out_ptr.dtype.element_ty), mask=md)


@triton.jit
def _hc_read_k(x_ptr, nw_ptr, down_ptr, inject_ptr, p_ptr, rs_ptr, xp_ptr, post_ptr, res_ptr, T, R, D, N, npn, eps, x_lim, w_lim,
               HC: tl.constexpr, HCP: tl.constexpr, HAS_INJ: tl.constexpr, HAS_RES: tl.constexpr, EVEN: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """The read side of the prompt rows' gated mix in ONE pass over the stream, one stream h per block: rs[t, h] = rsqrt(mean(x^2) + eps) and
    p[h, t, n] = rs * sum_d w16(x[t, h, d] * nw[h, d]) * [down | inject][n, h * D + d] (N = R + HC, or R), fp32 accumulate; the reader adds the HC partial sums (_hc_parts_k).
    HAS_RES: x is first written, x = sat(post[t, h] * res[t, d] + xp[t, h, d]), and the stored values are read. No normed copy, and the weights of one stream stay in the cache."""
    pid = tl.program_id(0)
    npm = tl.cdiv(T, BM)
    h = pid // (npm * npn)
    q = pid % (npm * npn)
    pn = q % npn
    D64 = tl.cast(D, tl.int64)
    h64 = h.to(tl.int64)
    rows = (q // npn) * BM + tl.arange(0, BM)
    mr = rows < T
    r64 = rows.to(tl.int64)
    cols = pn * BN + tl.arange(0, BN)
    mc = cols < R
    hs = tl.arange(0, HCP)
    mi = hs < HC
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    ai = tl.zeros((BM, HCP), dtype=tl.float32)
    ss = tl.zeros((BM,), dtype=tl.float32)
    x_off = (r64[:, None] * HC + h64) * D64 + kk[None, :]
    w_off = cols[None, :].to(tl.int64) * (HC * D64) + h64 * D64 + kk[:, None]
    i_off = hs[None, :].to(tl.int64) * (HC * D64) + h64 * D64 + kk[:, None]
    if HAS_RES:
        post = tl.load(post_ptr + r64 * HC + h64, mask=mr, other=0.0)
    for k0 in range(0, D, BK):
        if EVEN:
            mk = kk < BK
        else:
            mk = k0 + kk < D
        mx = mr[:, None] & mk[None, :]
        if HAS_RES:
            rv = tl.load(res_ptr + r64[:, None] * D64 + kk[None, :] + k0, mask=mx, other=0.0).to(tl.float32)
            xf = tl.math.fma(tl.broadcast_to(post[:, None], (BM, BK)), rv, tl.load(xp_ptr + x_off + k0, mask=mx, other=0.0).to(tl.float32))      # one rounding: hc_residual's bits
            xs = tl.minimum(tl.maximum(xf, -x_lim), x_lim).to(x_ptr.dtype.element_ty)
            if pn == 0:
                tl.store(x_ptr + x_off + k0, xs, mask=mx)
            xf = xs.to(tl.float32)
        else:
            xf = tl.load(x_ptr + x_off + k0, mask=mx, other=0.0).to(tl.float32)
        ss += tl.sum(xf * xf, axis=1)
        nv = tl.load(nw_ptr + h64 * D64 + k0 + kk, mask=mk, other=0.0)
        a = tl.minimum(tl.maximum(xf * nv[None, :], -w_lim), w_lim).to(down_ptr.dtype.element_ty)
        acc = tl.dot(a, tl.load(down_ptr + w_off + k0, mask=mk[:, None] & mc[None, :], other=0.0), acc)
        if HAS_INJ:
            if pn == 0:
                ai = tl.dot(a, tl.load(inject_ptr + i_off + k0, mask=mk[:, None] & mi[None, :], other=0.0), ai)
    rs = tl.rsqrt(ss / D + eps)
    p = p_ptr + (h64 * T + r64[:, None]) * N
    tl.store(p + cols[None, :], acc * rs[:, None], mask=mr[:, None] & mc[None, :])
    if pn == 0:
        tl.store(rs_ptr + r64 * HC + h64, rs, mask=mr)
        if HAS_INJ:
            tl.store(p + R + hs[None, :], ai * rs[:, None], mask=mr[:, None] & mi[None, :])


@triton.jit
def _hc_parts_k(p_ptr, mv_ptr, inj_ptr, T, R, N, inv_hc, C: tl.constexpr, HC: tl.constexpr, HCP: tl.constexpr, HAS_INJ: tl.constexpr, BR: tl.constexpr):
    """mix = silu(sum / HC) -> mv [T, R] (the up projection's operand) and, HAS_INJ, the inject gate 2 * sigmoid(sum / HC) -> inj [T, HC], from the partial sums [C, T, N] of the joint
    projection (N = R + HC with an inject gate, else R): one launch adds them up and applies both epilogues"""
    r0 = tl.program_id(0) * BR
    t = tl.program_id(1).to(tl.int64)
    T64, N64 = tl.cast(T, tl.int64), tl.cast(N, tl.int64)
    ks = r0 + tl.arange(0, BR)
    m = ks < R
    a = tl.zeros((BR,), dtype=tl.float32)
    for c in tl.static_range(C):
        a += tl.load(p_ptr + (c * T64 + t) * N64 + ks, mask=m, other=0.0)
    a = a * inv_hc
    tl.store(mv_ptr + t * R + ks, (a * tl.sigmoid(a)).to(mv_ptr.dtype.element_ty), mask=m)
    if HAS_INJ:
        if r0 == 0:
            hs = tl.arange(0, HCP)
            mi = hs < HC
            g = tl.zeros((HCP,), dtype=tl.float32)
            for c in tl.static_range(C):
                g += tl.load(p_ptr + (c * T64 + t) * N64 + R + hs, mask=mi, other=0.0)
            tl.store(inj_ptr + t * HC + hs, (2.0 * tl.sigmoid(g * inv_hc)).to(inj_ptr.dtype.element_ty), mask=mi)


@triton.jit
def _hc_up_streams_k(
    mv_ptr, up_ptr, x_ptr, rs_ptr, nw_ptr, out_ptr,
    T, D, R, inv_hc,
    HC: tl.constexpr,
    HCP: tl.constexpr,
    EVEN_K: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
):
    """Prefill tail of hc_gated_mix in ONE launch over [BM rows, BD columns] tiles, the HC streams of a tile side by side in one product (mv is read once for all of them): up projection
    (mv [T, R] x up[h * D + d, :], fp32 accumulate) -> sigmoid * normed stream (x * rs * (1 + n), recomputed from the stream) -> mean over the streams -> out [T, D].
    up_g never reaches memory (the GEMM + combine pair wrote and read it back: 4 B per stream element)."""
    pid = tl.program_id(0)
    npd = tl.cdiv(D, BD)
    pd = pid % npd
    rows = (pid // npd) * BM + tl.arange(0, BM)
    mr = rows < T
    r64 = rows.to(tl.int64)
    c = tl.arange(0, HCP * BD)
    h = c // BD
    d = pd * BD + c % BD
    mc = (d < D) & (h < HC)
    row = h.to(tl.int64) * D + d
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, HCP * BD), dtype=tl.float32)
    for k0 in range(0, R, BK):
        if EVEN_K:
            mk = kk < BK
        else:
            mk = k0 + kk < R
        a = tl.load(mv_ptr + r64[:, None] * R + kk[None, :] + k0, mask=mr[:, None] & mk[None, :], other=0.0)
        b = tl.load(up_ptr + row[None, :] * R + kk[:, None] + k0, mask=mk[:, None] & mc[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
    mo = mr[:, None] & mc[None, :]
    xv = tl.load(x_ptr + r64[:, None] * (HC * tl.cast(D, tl.int64)) + row[None, :], mask=mo, other=0.0).to(tl.float32)
    rs = tl.load(rs_ptr + r64[:, None] * HC + h[None, :], mask=mo, other=0.0)
    nv = tl.load(nw_ptr + row, mask=mc, other=0.0)
    y = tl.sum(tl.reshape(tl.sigmoid(acc) * (xv * rs * nv[None, :]), (BM, HCP, BD)), axis=1)
    offs_d = pd * BD + tl.arange(0, BD)
    tl.store(out_ptr + r64[:, None] * D + offs_d[None, :], (y * inv_hc).to(out_ptr.dtype.element_ty), mask=mr[:, None] & (offs_d < D)[None, :])


def _hc_pf_on():
    """prefill rows take the one-pass read (_hc_read_k) and the grouped up projection (_hc_up_streams_k), else the WMMA pair / vendor GEMM + combine pair"""
    return _caps.build().hc_prefill_fused


def _hc_pf_tiles(T):
    """(read tile, up tile) by row count: few rows need many small blocks to fill the card, many rows large tiles (fewer bytes from the cache per product).
    rtx 3090, D 2048, 4 streams, rank 256, residual + mix, GEMMs + epilogue -> now: 32 rows 104 -> 89 us, 512 rows 154 -> 130, 2048 rows 486 -> 418, 8192 rows 1778 -> 1598"""
    read = (32, 64, 4, 3) if T <= 256 else (64, 128, 8, 2) if T <= 1024 else (128, 128, 8, 2)
    up = (64, 16, 64, 4, 3) if T <= 256 else (64, 32, 32, 4, 3)
    return dict(zip(("BM", "BN", "num_warps", "num_stages"), read), BK=64), dict(zip(("BM", "BD", "BK", "num_warps", "num_stages"), up))


def _hc_lim(dt):
    return 65504.0 if dt == torch.float16 else 3.3e38


def _hc_read(s, x, nw, eps, res=None):
    """(silu mix [T, R], inject gate [T, HC] or None, rms factors [T * HC]) of the prefill rows; res = (xp, post, out): x = xp + post * out is written in the same pass"""
    c = _hc_pf_tiles(s.T)[0]
    N, npn = s.R + (s.hc if s.inj else 0), triton.cdiv(s.R, c["BN"])
    p = torch.empty((s.hc, s.T, N), dtype=torch.float32, device=x.device)
    rs = torch.empty((s.T * s.hc,), dtype=torch.float32, device=x.device)
    xp, post, out = (x, rs, x) if res is None else (res[0].contiguous(), res[1].reshape(s.T, s.hc).float().contiguous(), res[2].contiguous())
    _hc_read_k[(npn * triton.cdiv(s.T, c["BM"]) * s.hc,)](x, nw, s.down, s.inject if s.inj else s.down, p, rs, xp, post, out, s.T, s.R, s.D, N, npn, eps, _hc_lim(x.dtype), _hc_lim(s.dt),
                                                         HC=s.hc, HCP=max(16, triton.next_power_of_2(s.hc)), HAS_INJ=s.inj, HAS_RES=res is not None, EVEN=s.D % c["BK"] == 0, **c)
    return (*_hc_parts(s, p, s.dt, s.dtype), rs)


def _hc_parts(s, p, mv_dtype, inj_dtype):
    """(silu mix, inject gate or None) from the partial sums p [C, T, R (+ HC)]"""
    mv = torch.empty((s.T, s.R), dtype=mv_dtype, device=p.device)
    inj = torch.empty((s.T, s.hc), dtype=inj_dtype, device=p.device) if s.inj else None
    _hc_parts_k[(triton.cdiv(s.R, 64), s.T)](p, mv, mv if inj is None else inj, s.T, s.R, p.shape[2], 1.0 / s.hc, C=p.shape[0], HC=s.hc, HCP=triton.next_power_of_2(s.hc),
                                             HAS_INJ=s.inj, BR=64, num_warps=2)
    return mv, inj


def _hc_up_streams(s, x, mv, rs, nw):
    c = _hc_pf_tiles(s.T)[1]
    mixed = torch.empty((s.T, s.D), dtype=x.dtype, device=x.device)
    _hc_up_streams_k[(triton.cdiv(s.D, c["BD"]) * triton.cdiv(s.T, c["BM"]),)](mv, s.up, x, rs, nw, mixed, s.T, s.D, s.R, 1.0 / s.hc, HC=s.hc, HCP=triton.next_power_of_2(s.hc),
                                                                            EVEN_K=s.R % c["BK"] == 0, **c)
    return mixed


_HC_Q8 = {}


def _hc_q8_weights(down, up, inject, groups=None):
    """absmax int8 copies of one gated hyper-connection site's mixers (down rows + inject rows, up rows) + fp32 scales, built once per weight tensor
    (V1 gr_mix_q8: these mixers are ~22% of decode weight bytes). groups = (down k, up ranks) per scale (the ext's hc_q8_group_sizes, V1 EXL3_GR_GS=1
    layout: 2-3x lower weight error than one scale per row at +~3% bytes); None = one scale per row. None while a graph capture is recording an
    uncached site (the quantize kernels must run eagerly first)."""
    def q(w, g):
        w = w.float()
        if g is None:
            sc = (w.abs().amax(dim=1).clamp_min(1e-12) / 127.0)
            return torch.round(w / sc[:, None]).clamp_(-127, 127).to(torch.int8).contiguous(), sc.contiguous()
        n, k = w.shape
        wg = w.reshape(n, k // g, g)
        sc = wg.abs().amax(dim=2).clamp_min(1e-12) / 127.0                                   # [n, k / g]
        return torch.round(wg / sc[:, :, None]).clamp_(-127, 127).to(torch.int8).reshape(n, k).contiguous(), sc.contiguous()

    def make():
        dm = down if inject is None else torch.cat([down, inject.to(down.dtype)], dim=0)
        return (*q(dm, groups and groups[0]), *q(up, groups and groups[1]))
    return derived(_HC_Q8, (down, up) if inject is None else (down, up, inject), groups, make, eager=True)


_HC_DEC_MAX = 32    # rows the int8 decode kernel serves in 8-row blocks (batched decode, spec verify); more rows take the prefill GEMM path
_HC_DEC_CUT = 12    # the same where the cut 16-bit products serve the site (_hc_cut_mm); 8 up to rank 64. gfx1151, GPU time of a site, int8 / cut, us: K 8192 rank 256
#                     16 rows 100/68, 32 rows 192/73; K 12288 rank 256 9 rows 92/100, 16 rows 141/102, 32 rows 269/109; K 8192 rank 128 12 rows 45/52, 16 rows 56/53,
#                     32 rows 112/58; K 4096 rank 64 9 rows 16/11, 32 rows 46/15; fp32 weights, K 8192 rank 256 16 rows 133/67, 32 rows 201/74
_HC_CUT16 = 256             # rows up to which fp16 weights take the cut products, not the one-block-per-32-rows down kernel (hc_down_hip)


def _hc_cut_mm(w, dt):
    """the 16-bit projections of a site run as wd_mm launches with their long rows cut (wdtype_mm.wdmm_cuts): few output columns leave the vendor GEMM on a few blocks"""
    if dt not in (torch.bfloat16, torch.float16) or not _caps.build().hip_mm:
        return False
    from kyojin_core.backends.wdtype_mm import available
    return available(w.device)


def _hc_dec_max(x, down, up, inject):
    if x.shape[0] <= 8 or x.shape[0] > _HC_DEC_MAX or not _hc_cut_mm(down, _hc_proj_dtype(x, down, up, inject, False)):
        return _HC_DEC_MAX
    return 8 if down.shape[0] <= 64 else _HC_DEC_CUT


def _hc_q8_dec(x, down, up, inject, use_combine):
    """(kernel, int8 weights) of the int8 decode path of one gated hyper-connection site, or None (dtype / shape / ext / capture miss).
    The one predicate of the decode path: _hc_norm_bufs and hc_gated_mix both read it, so the norm buffers always match the path taken."""
    T, hc_n, D = x.shape
    w_dt = down.dtype if down.dtype in (torch.bfloat16, torch.float16) else x.dtype
    d_c = _hc_w_dt(down, w_dt)
    u_c = _hc_w_dt(up, w_dt)
    R = d_c.shape[0]
    if not (d_c.dtype in (torch.bfloat16, torch.float16) and u_c.dtype == d_c.dtype and hc_n == 4 and R % 64 == 0 and R <= 512 and (hc_n * D) % 512 == 0
            and D % 2 == 0 and (not use_combine or inject is not None)):
        return None
    from kyojin_core.ext import portable_glue as _pg
    _qfn, _qgs = _pg._ext_fn("hc_gated_mix_dec_q8"), _pg._ext_fn("hc_q8_group_sizes")
    if _qfn is None:                                                        # no int8 copies where the kernel is not built (CUDA ext)
        return None
    _groups = tuple(_qgs()) if _qgs is not None else None                  # an ext without group scales reads one scale per row
    if _groups is not None and ((hc_n * D) % _groups[0] or R % _groups[1]):
        _groups = None
    qw = _hc_q8_weights(d_c, u_c, inject if use_combine else None, _groups)
    return None if qw is None else (_qfn, qw)


def _hc_proj_dtype(x, down, up, inject, dec):
    """the 16-bit dtype of the projection operands (nf, down, up, inject): the weight dtype, except that a prefill (dec False) under the fp16 stream takes
    fp16 when every weight is exactly fp16-representable (TorchRef.linear's rule: bf16 would round nf / mix to 8 bits). One rule for the norm launch's
    nf buffer and the GEMMs that read it (they must agree: F.linear refuses bf16 x fp16)."""
    w_dt = down.dtype if down.dtype in (torch.bfloat16, torch.float16) else x.dtype
    if not dec and x.dtype == torch.float16 and w_dt == torch.bfloat16 and all(_hc_f16_exact(w) for w in (down, up, inject) if w is not None):
        w_dt = torch.float16
    return w_dt


def _hc_dec_fn():
    from kyojin_core.ext import portable_glue as _pg
    return _pg._ext_fn("hc_gated_mix_dec")


def _hc_decode_rows() -> int:
    """rows up to which the 16-bit decode kernel is taken: KYOJIN_HC_DECODE_ROWS, else the build's (caps.hc_decode_rows); one launch holds 8 (TORCH_CHECK in hc_mix_core)"""
    return min(8, env_int("KYOJIN_HC_DECODE_ROWS", _caps.build().hc_decode_rows, lo=1))


class _MixKit:
    """graph/hc_mix kit over the Triton / ext / WMMA kernels and the vendor GEMM"""
    any_format, lanes, min_gates, weights = False, 1, 0, _HC_U16

    @property
    def g(self):
        from kyojin_core.ext import portable_glue
        return portable_glue.LAUNCH

    def stream(self, like, dtype):
        return torch.empty(like.shape, dtype=dtype, device=like.device)

    def plan(self, s, x):
        """T <= 8 always decodes, 8 < T <= _hc_dec_max() only through the int8 kernel (the prefill GEMMs cost ~20x there), 9..16 rows as two blocks of the 16-bit
        kernel on a card that serves 8 rows per launch"""
        s.q8 = _hc_q8_dec(x, s.down, s.up, s.inject, s.inj) if s.T <= _hc_dec_max(x, s.down, s.up, s.inject) else None
        rows = _hc_decode_rows()
        w_dt = s.down.dtype if s.down.dtype in (torch.bfloat16, torch.float16) else x.dtype
        s.dec = (s.q8 is None and s.T <= (16 if rows >= 8 else rows) and w_dt in (torch.bfloat16, torch.float16) and 8 <= s.R <= 512 and s.R % 8 == 0
                 and s.K % 8 == 0 and _hc_dec_fn() is not None)
        s.few = s.T <= 8 or s.q8 is not None or s.dec
        s.dt = _hc_proj_dtype(x, s.down, s.up, s.inject, s.few)
        s.down, s.up = _hc_w_dt(s.down, s.dt), _hc_w_dt(s.up, s.dt)
        s.wmma = s.in_kernel = False
        if not s.few:
            s.inject, s.nf_dtype = _hc_w_dt(s.inject, s.dt) if s.inj else None, s.dt
            s.wmma = s.inj and s.dt == torch.float16 and not _hc_pf_on() and not (s.T <= _HC_CUT16 and _hc_cut_mm(s.down, s.dt))
            if s.wmma and x.dtype == torch.float16:             # the down projection reads the raw stream and normalises in-kernel: no nf copy
                from kyojin_core.ext.hc_fn import hc_down_hip as _hd
                s.in_kernel = _hd.ok_stream(x, _HX.cat(self, s), s.hc, s.R)
                if s.in_kernel:
                    s.nf_dtype = False

    def nw(self, s):
        return s.norm.reshape(s.hc, s.D).contiguous()

    def linear(self, s, v, w):
        if s.few:
            return dense_gemv(v, w, out_dtype=torch.float32)
        v = v.to(s.dt)
        y = None
        if s.T <= _HC_CUT16 and _hc_cut_mm(w, s.dt):
            from kyojin_core.backends.wdtype_mm import hip_mm
            y = hip_mm(v, w)
        return torch.nn.functional.linear(v, w) if y is None else y

    def silu(self, s, raw):                                  # fp32: the reader rounds it to its own operand dtype
        return torch.nn.functional.silu(raw.float() * (1.0 / s.hc))

    def gate(self, s, raw):
        return (2.0 * torch.sigmoid(raw.float() * (1.0 / s.hc))).to(s.dtype)

    def split(self, s, raw):
        return self.silu(s, raw[:, :s.R]), self.gate(s, raw[:, s.R:])

    def norm_down(self, s, x, eps, res=None):
        return None

    def read(self, s, x, eps, res):
        nw = _hc_nw1(self.nw(s))
        if _hc_pf_on():
            return _hc_read(s, x, nw, eps, res) if s.dt in (torch.bfloat16, torch.float16) else None
        return None

    def whole(self, s, x, n, nf):
        if not s.few or s.q8 is None and not s.dec:
            return None
        mixed = torch.empty((s.T, s.D), dtype=x.dtype, device=x.device)
        raw = torch.empty((s.T, s.R), dtype=torch.float32, device=x.device)
        inj = torch.empty((s.T, s.hc), dtype=torch.float32, device=x.device) if s.inj else raw[:0]      # stays fp32: hc_residual reads post in fp32
        fn, qw = s.q8 or (_hc_dec_fn(), (s.down, s.up, _hc_w_dt(s.inject, s.down.dtype) if s.inj else s.down[:0]))
        for a in range(0, s.T, 8):                           # rows are independent: 8-row blocks = the kernels' widest row tile
            b = min(a + 8, s.T)
            fn(n[a:b], *qw, raw[a:b], mixed[a:b], inj[a:b] if s.inj else inj, s.inj)
        return (mixed, inj) if s.inj else mixed

    def down(self, s, x, n, nf):
        if s.few:
            return self.linear(s, nf, s.down), None          # raw: _hc_up_mix_k applies the silu
        if s.wmma:
            # gfx11.5: [down; inject] projection with the silu / 2 sigmoid epilogue in one WMMA kernel: the skinny hipBLASLt GEMM (N = rank + hc,
            # K = hc * D) runs at ~12 TFLOPS, and its fp32 copy plus the silu / sigmoid launches go away
            from kyojin_core.ext.hc_fn import hc_down_hip as _hd
            wcat, hit = _HX.cat(self, s), None
            if s.in_kernel:
                hit = _hd.hc_down_stream(x, wcat, s.hc, s.R, n, _hc_nw1(self.nw(s)))
            elif _hd.ok(nf, wcat, s.hc, s.R):
                hit = _hd.hc_down(nf, wcat, s.hc, s.R)
            if hit is not None:
                return hit[0], hit[1].to(x.dtype)
        if s.T <= _HC_CUT16 and s.joint == s.inj and _hc_cut_mm(s.down, s.dt):
            from kyojin_core.backends.wdtype_mm import hip_mm
            p = hip_mm(nf.to(s.dt), _HX.cat(self, s) if s.inj else s.down, parts=True)
            if p is not None:
                return _hc_parts(s, p, torch.float16 if self.up16(s, x) is not None else s.dt, torch.float32 if s.dtype == torch.float16 else s.dtype)   # fp32: as `whole`
        return None

    def up16(self, s, x):
        """the fp16 up weight of the WMMA pair kernel, None where it does not serve the site"""
        u16 = _hc_up16(s.up) if s.rs_only and x.dtype == torch.float16 else None
        if u16 is None:
            return None
        from kyojin_core.ext.hc_fn import hc_up_mix_hip as _hum
        return u16 if _hum.ok_site(u16, x, s.hc) else None

    def up(self, s, mix, x, n):
        if s.few:
            mixed = torch.empty((s.T, s.D), dtype=x.dtype, device=x.device)
            _hc_up_mix_k[(triton.cdiv(s.D, 16), s.T)](mix, s.up, n, mixed, s.D, s.R, 1.0 / s.hc, HC=s.hc, BLOCK_D=16, BLOCK_R=64, num_warps=4)
            return mixed
        if s.rs_only and mix.dtype == s.dt and _hc_pf_on():
            return _hc_up_streams(s, x, mix, n, _hc_nw1(self.nw(s)))
        u16 = self.up16(s, x)
        if u16 is not None:                                  # gfx11.5: up projection + stream combine in one WMMA kernel, g never written
            from kyojin_core.ext.hc_fn import hc_up_mix_hip as _hum
            mv = mix.half()
            if _hum.ok(mv, u16, x, s.hc):
                return _hum.hc_up_mix(mv, u16, x, n, _hc_nw1(self.nw(s)), 1.0 / s.hc)
        return None

    def combine(self, s, up_g, x, n):
        mixed = torch.empty((s.T, s.D), dtype=x.dtype, device=x.device)
        rows = dict(x_ptr=x, rs_ptr=n, STREAM=True) if s.rs_only else {}
        _hc_combine_k[(triton.cdiv(s.D, 256), s.T)](up_g, self.nw(s) if s.rs_only else n, mixed, s.D, 1.0 / s.hc, HC=s.hc, BLOCK_D=256, num_warps=4, **rows)
        return mixed


MIX = _MixKit()
hc_gated_mix = functools.partial(_HX.gated_mix, MIX)
hc_residual_gated_mix = functools.partial(_HX.residual_gated_mix, MIX)


# ------------------------------------------------------------------ y fp32 [M, N] = x [M, K] @ w [N, K]^T for 16-bit x / w: exact products, fp32 accumulate and result
@triton.jit
def _mm_f16_f32_k(a_ptr, b_ptr, c_ptr, M, N, K, sam, sbn, scm, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    g = pid // (GM * npn)
    fm = g * GM
    gs = min(npm - fm, GM)
    pm = fm + (pid % gs)
    pn = (pid % (GM * npn)) // gs
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = a_ptr + rm[:, None].to(tl.int64) * sam + rk[None, :]
    b = b_ptr + rn[None, :].to(tl.int64) * sbn + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        am = (rm[:, None] < M) & (rk[None, :] + k0 < K)
        bm = (rn[None, :] < N) & (rk[:, None] + k0 < K)
        acc += tl.dot(tl.load(a, mask=am, other=0.0), tl.load(b, mask=bm, other=0.0))
        a += BK
        b += BK
    tl.store(c_ptr + rm[:, None].to(tl.int64) * scm + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def mm_f16_f32(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [M, K], w [N, K], both fp16 (or both bf16) -> fp32 [M, N]: the products are exact in fp32, so this is an fp32 GEMM of the 16-bit
    operands up to the summation order (many-row router logits on the 16-bit stream)"""
    assert x.dtype == w.dtype and x.dim() == 2 and w.dim() == 2 and x.shape[1] == w.shape[1]
    xc, wc = x.contiguous(), w.contiguous()
    M, K = xc.shape
    N = wc.shape[0]
    y = torch.empty((M, N), dtype=torch.float32, device=x.device)
    BK, nw = 64, 8
    BM, BN, ns = 128, 128, 2
    if triton.cdiv(M, 64) * triton.cdiv(N, BN) >= 2 * _n_sm(x.device):
        # enough 64-row tiles to fill the device: 64 x 128 tiles with a 3-stage pipeline and 4 warps (gfx1151: M=8192
        # K=2048 N=256 router 1.48 -> 0.90 ms, -39 %, bitwise equal to the 128 x 128 config; all configs tested give the
        # same fp32 logits: exact 16-bit products, fixed accumulation)
        BM, BN, ns, nw = 64, 128, 3, 4
    elif 2 * triton.cdiv(M, BM) * triton.cdiv(N, BN) < _n_sm(x.device):            # 128 x 128 tiles fill under half the device (1024 rows x 256
        BM, BN, ns = 64, 64, 3                                                      # experts: 16 tiles): 64 x 64 (rtx 3090: 69 -> 24 us)
    _mm_f16_f32_k[(triton.cdiv(M, BM) * triton.cdiv(N, BN),)](xc, wc, y, M, N, K, xc.stride(0), wc.stride(0), y.stride(0),
                                                             BM=BM, BN=BN, BK=BK, GM=8, num_warps=nw, num_stages=ns)
    return y


_N_SM = {}


def _n_sm(dev) -> int:
    n = _N_SM.get(dev)
    if n is None:
        n = _N_SM[dev] = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return n


def mm_f16_f32w(x: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
    """x [M, K] fp16, w32 [N, K] fp32 -> fp32 [M, N] = x @ w32.T on the fp16 units (~22-bit weights, mm_f16_f32's fp32 accumulation): one mm_f16_f32 on the transient
    fp16 pair stack (graph/weight_cache.f16_pair), then hi + lo / 2**11"""
    from kyojin_core.graph.weight_cache import F16_LO_SHIFT, f16_pair
    n = w32.shape[0]
    y = mm_f16_f32(x, f16_pair(w32))
    return torch.add(y[:, :n], y[:, n:], alpha=1.0 / F16_LO_SHIFT)


# ------------------------------------------------------------------ GGUF Q8_0 dequant into the transposed [K, N] fp16 layout (NN prefill GEMM)
@triton.jit
def _dq8_t_k(p8, p16, dst, N, K, BN: tl.constexpr, BK: tl.constexpr):
    pn, pk = tl.program_id(0), tl.program_id(1)
    rn = pn * BN + tl.arange(0, BN)
    rk = pk * BK + tl.arange(0, BK)
    m = (rn[:, None] < N) & (rk[None, :] < K)
    off = rn.to(tl.int64)[:, None] * ((K // 32) * 34) + (rk // 32)[None, :] * 34          # byte offset of each weight's 34-byte block
    s = tl.load(p16 + off // 2, mask=m, other=0.0).to(tl.float32)                       # block scale (fp16, first 2 bytes)
    q = tl.load(p8 + off + 2 + (rk % 32)[None, :], mask=m, other=0).to(tl.float32)
    tl.store(dst + rk.to(tl.int64)[None, :] * N + rn[:, None], (s * q).to(tl.float16), mask=m)


def fq_dequant_q8_0_t(packed: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """packed Q8_0 rows [N, K/32, 34] uint8 -> out [K, N] fp16 = the dequantized weight, transposed (same values as fq_dequant_q8_0: fp32
    scale x int8, rounded once to fp16), so the prefill GEMM runs x @ out in the NN layout with no transpose pass"""
    N, kb = int(packed.shape[0]), int(packed.shape[1])
    K = kb * 32
    assert packed.dtype == torch.uint8 and packed.is_contiguous() and tuple(out.shape) == (K, N) and out.dtype == torch.float16 and out.is_contiguous()
    BN, BK = 64, 64
    _dq8_t_k[(triton.cdiv(N, BN), triton.cdiv(K, BK))](packed.view(torch.int8), packed.view(torch.float16), out, N, K, BN=BN, BK=BK)
    return out


# ------------------------------------------------------------------ router scoring + top-k for many rows: one program per row, fp32
@triton.jit
def _route_topk_k(l_ptr, b_ptr, sel_ptr, w_ptr, w16_ptr, E, scale, eps, HAS_B: tl.constexpr, SIG: tl.constexpr, NORM: tl.constexpr,
                  SCORED: tl.constexpr, CLAMP: tl.constexpr, K: tl.constexpr, BE: tl.constexpr, BK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BE)
    m = i < E
    x = tl.load(l_ptr + r * E + i, mask=m, other=float("-inf")).to(tl.float32)
    if SCORED:                                                              # l_ptr holds the scores already
        sc = x
    elif SIG:
        sc = 1.0 / (1.0 + tl.exp(-x))
    else:
        e = tl.exp(x - tl.max(x, 0))
        sc = e / tl.sum(e, 0)
    sc = tl.where(m, sc, 0.0)
    key = sc
    if HAS_B:
        key = sc + tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32)
    key = tl.where(m, key, float("-inf"))
    key = tl.where(key != key, float("inf"), key)                          # NaN sorts first (torch topk / sort): else key == mx is never true and the id falls to BE = E, out of range
    j = tl.arange(0, BK)
    ws = tl.zeros((BK,), dtype=tl.float32)
    ids = tl.zeros((BK,), dtype=tl.int64)
    for kk in tl.static_range(K):
        mx = tl.max(key, 0)
        idx = tl.min(tl.where(key == mx, i, BE), 0)                       # ties -> lowest expert id
        hit = i == idx
        ws = tl.where(j == kk, tl.sum(tl.where(hit, sc, 0.0), 0), ws)
        ids = tl.where(j == kk, idx.to(tl.int64), ids)
        key = tl.where(hit, float("-inf"), key)
    if NORM:
        sw = tl.sum(tl.where(j < K, ws, 0.0), 0)
        if CLAMP:
            ws = ws / tl.maximum(sw, eps)                                  # sigmoid_stable: / clamp_min(sum, eps)
        else:
            ws = ws / (sw + eps)
    tl.store(sel_ptr + r * K + j, ids, mask=j < K)
    tl.store(w_ptr + r * K + j, ws * scale, mask=j < K)
    tl.store(w16_ptr + r * K + j, (ws * scale).to(tl.float16), mask=j < K)        # the fp16 twin the experts kernels read (same RN rounding as .to(float16))


def route_topk(logits: torch.Tensor, top_k: int, score: str, norm: bool, scale: float, bias=None, eps: float = 1e-20):
    """fp32 logits [T, E] -> (sel int64 [T, top_k], w fp32 [T, top_k]) for score softmax / sigmoid / sigmoid_stable: selection on score
    (+ bias) in descending order, ties -> lowest expert id (= the stable descending sort), weights from the unbiased score, normalised by
    (sum + eps) when norm (sigmoid_stable: by clamp_min(sum, eps)), times the float scale. softmax / sigmoid: the torch reference with
    topk(sorted=False) up to the order of the k pairs; sigmoid_stable: the torch reference's pair order"""
    T, E = logits.shape
    stable = score == "sigmoid_stable"
    lc = torch.sigmoid(logits.float()) if stable else logits.contiguous().float()     # stable: torch's sigmoid values -> keys and ids exactly the reference's
    sel = torch.empty((T, top_k), dtype=torch.int64, device=logits.device)
    w = torch.empty((T, top_k), dtype=torch.float32, device=logits.device)
    b = bias.contiguous().float() if bias is not None else lc
    w16 = torch.empty((T, top_k), dtype=torch.float16, device=logits.device)
    _route_topk_k[(T,)](lc, b, sel, w, w16, E, float(scale), float(eps), HAS_B=bias is not None, SIG=score == "sigmoid", NORM=bool(norm),
                        SCORED=stable, CLAMP=stable, K=int(top_k), BE=triton.next_power_of_2(E), BK=triton.next_power_of_2(int(top_k)),
                        num_warps=route_topk_warps(score))
    w._f16 = (w16, w._version)                                                        # twin read by exl3_kernels.half_w (stale once w is written)
    return sel, w


def route_topk_warps(score: str) -> int:
    """warps per row program of _route_topk_k: 1 for the sigmoid scores (its k max / min / where steps are exact and the k-pair norm sum keeps
    its order, so sel / w are bitwise the 4-warp ones: gfx1151 hy4 E 512 top 16 6.7 -> 3.8 us at 1 row, 79 -> 41 us at 2048 rows); softmax
    keeps 4: its sum over the E exps changes order with the warp count (not bitwise)"""
    return 4 if score == "softmax" else 1


# ------------------------------------------------------------------ MoE combine: [R * K, H] fp32 pair outputs -> [R, H] in the stream dtype, torch's order
@triton.jit
def _slot_sum_k(x_ptr, y_ptr, H, K: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    m = h < H
    base = x_ptr + r * K * H + h
    a0 = tl.zeros([BH], tl.float32)
    a1 = tl.zeros([BH], tl.float32)
    a2 = tl.zeros([BH], tl.float32)
    a3 = tl.zeros([BH], tl.float32)
    for k in tl.static_range(0, K, 4):                     # slot k into accumulator k % 4, then ((a0 + a1) + a2) + a3: the order of torch's sum(1)
        a0 = a0 + tl.load(base + k * H, mask=m)
        if k + 1 < K:
            a1 = a1 + tl.load(base + (k + 1) * H, mask=m)
        if k + 2 < K:
            a2 = a2 + tl.load(base + (k + 2) * H, mask=m)
        if k + 3 < K:
            a3 = a3 + tl.load(base + (k + 3) * H, mask=m)
    tl.store(y_ptr + r * H + h, (((a0 + a1) + a2) + a3).to(y_ptr.dtype.element_ty), mask=m)


_SLOT_SUM_BH, _SLOT_SUM_NW = 512, 8                 # gfx1151 [4096 x 16, 1536]: 1.80 ms = 231 GB/s (torch sum + cast 2.02 ms)


def slot_sum(x: torch.Tensor, R: int, K: int, out_dtype: torch.dtype) -> torch.Tensor:
    """x [R * K, H] fp32 (row r * K + k = slot k of row r) -> [R, H] out_dtype == x.view(R, K, H).sum(1).to(out_dtype), bit for bit, in one pass
    (no fp32 [R, H] intermediate, no cast kernel). The slot order reproduces torch's reduction of a strided dim (4 interleaved accumulators, checked
    bitwise on gfx1151 for K 4 to 16, H 1536 / 2048, fp32 and fp16 out); other cases (CPU, non-contiguous) take the torch expression."""
    H = int(x.shape[-1])
    if not (x.is_cuda and x.dtype == torch.float32 and x.is_contiguous() and K >= 4 and R > 0
            and out_dtype in (torch.float16, torch.bfloat16, torch.float32) and x.numel() == R * K * H):
        return x.view(R, K, H).sum(1).to(out_dtype)
    y = torch.empty((R, H), dtype=out_dtype, device=x.device)
    _slot_sum_k[(R, triton.cdiv(H, _SLOT_SUM_BH))](x, y, H, K=int(K), BH=_SLOT_SUM_BH, num_warps=_SLOT_SUM_NW)
    return y


@triton.jit
def _weighted_slots_k(x_ptr, w_ptr, y_ptr, H, K: tl.constexpr, BH: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    m = h < H
    a0 = tl.zeros([BH], tl.float32)
    a1 = tl.zeros([BH], tl.float32)
    a2 = tl.zeros([BH], tl.float32)
    a3 = tl.zeros([BH], tl.float32)
    for k in tl.static_range(0, K):                        # the order of _slot_sum_k
        v = tl.load(x_ptr + (r * K + k) * H + h, mask=m).to(tl.float32) * tl.load(w_ptr + r * K + k)
        if k % 4 == 0:
            a0 = a0 + v
        if k % 4 == 1:
            a1 = a1 + v
        if k % 4 == 2:
            a2 = a2 + v
        if k % 4 == 3:
            a3 = a3 + v
    tl.store(y_ptr + r * H + h, (((a0 + a1) + a2) + a3).to(y_ptr.dtype.element_ty), mask=m)


# Rows from which one launch beats multiply, sum and cast, by matrix unit. us, fp16 in and out, K x H 8 x 2048, 1 | 8 | 128 | 1024 rows:
#   sm_86 45/27 | 46/27 | 59/27 | 395/47      gfx11 15-19/20 | 12-13/11 | 55/13 | 1545/640 (fp32 in: 10/12 at 8 rows, 41/13 at 128)
WEIGHTED_SLOTS_FROM = {"tensor_core": 1, "wmma": 9}


def weighted_slots(x, w, out_dtype):
    """x [R, K, H] * w [R, K] fp32, summed over K in fp32 and rounded to out_dtype, in one launch; None where x or w is not laid out for it, or the launches
    apart are as fast. The sum may use fused multiply-adds: the last bit of about 3 values in 10000 differs"""
    floats = (torch.float16, torch.bfloat16, torch.float32)
    if not (x.is_cuda and x.dim() == 3 and 4 <= x.shape[1] <= 32 and x.numel() and x.is_contiguous() and x.dtype in floats and out_dtype in floats
            and w.dtype == torch.float32 and w.is_contiguous() and w.shape == x.shape[:2]
            and x.shape[0] >= WEIGHTED_SLOTS_FROM.get(_caps.of(x.device).matrix_unit, 1 << 30)):
        return None
    R, K, H = x.shape
    y = torch.empty((R, H), dtype=out_dtype, device=x.device)
    _weighted_slots_k[(R, triton.cdiv(H, _SLOT_SUM_BH))](x, w, y, H, K=K, BH=_SLOT_SUM_BH, num_warps=_SLOT_SUM_NW)
    return y


# ------------------------------------------------------------------ wide residual (3 fp streams): read = sigmoid-weighted sum + RMSNorm, write = retention + gated add
@triton.jit
def _stream_read_k(x_ptr, l_ptr, n_ptr, o_ptr, D, eps, S: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    m = d < D
    acc = tl.zeros((BD,), dtype=tl.float32)
    for k in tl.static_range(S):
        f = (1.0 / (1.0 + tl.exp(-tl.load(l_ptr + k).to(tl.float32)))).to(x_ptr.dtype.element_ty).to(tl.float32)     # gate cast to the stream dtype
        acc += f * tl.load(x_ptr + (t * S + k) * D + d, mask=m, other=0.0).to(tl.float32)
    r = _stream_to(acc, x_ptr.dtype.element_ty).to(tl.float32)                                                        # the weighted sum is rounded to the stream dtype
    inv = tl.rsqrt(tl.sum(r * r, axis=0) / D + eps)
    w = tl.load(n_ptr + d, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + t * D + d, (r * inv * w).to(o_ptr.dtype.element_ty), mask=m)


def stream_read(x, logit, norm, eps):
    T, S, D = x.shape
    out = torch.empty((T, D), dtype=x.dtype, device=x.device)
    _stream_read_k[(T,)](x, logit, norm, out, D, float(eps), S=S, BD=triton.next_power_of_2(D), num_warps=4)
    return out


@triton.jit
def _stream_write_read_k(x, u1, u2, up, keep, l0, n0, l1, n1, out, y0, y1, D, eps, S: tl.constexpr, BD: tl.constexpr, HAS2: tl.constexpr, READS: tl.constexpr):
    """portable_stream_write_core over u1 (+ u2, rounded), then _stream_read_k of the rows just made, once or twice: the same roundings in the same order"""
    ty = x.dtype.element_ty
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BD)
    m = d < D
    u = tl.load(u1 + t * D + d, mask=m, other=0.0).to(tl.float32)
    if HAS2:
        u = _stream_to(u + tl.load(u2 + t * D + d, mask=m, other=0.0).to(tl.float32), ty).to(tl.float32)
    a = tl.zeros((BD,), dtype=tl.float32)
    b = tl.zeros((BD,), dtype=tl.float32)
    for k in tl.static_range(S):
        at = (t * S + k) * D + d
        kept = _stream_to(tl.load(x + at, mask=m, other=0.0).to(tl.float32) * tl.load(keep + k), ty).to(tl.float32)
        n = _stream_to(kept + u * tl.load(up + k), ty)
        tl.store(out + at, n, mask=m)
        a += (1.0 / (1.0 + tl.exp(-tl.load(l0 + k).to(tl.float32)))).to(ty).to(tl.float32) * n.to(tl.float32)
        if READS == 2:
            b += (1.0 / (1.0 + tl.exp(-tl.load(l1 + k).to(tl.float32)))).to(ty).to(tl.float32) * n.to(tl.float32)
    r = _stream_to(a, ty).to(tl.float32)
    w = tl.load(n0 + d, mask=m, other=0.0).to(tl.float32)
    tl.store(y0 + t * D + d, (r * tl.rsqrt(tl.sum(r * r, axis=0) / D + eps) * w).to(ty), mask=m)
    if READS == 2:
        r = _stream_to(b, ty).to(tl.float32)
        w = tl.load(n1 + d, mask=m, other=0.0).to(tl.float32)
        tl.store(y1 + t * D + d, (r * tl.rsqrt(tl.sum(r * r, axis=0) / D + eps) * w).to(ty), mask=m)


def stream_write_read_wins(rows: int, reads: int, add: bool, dev) -> bool:
    """gfx11, one read and no sum: two launches 32 us, this one 36 at 8 and 64 rows of 3072 columns; 85 / 39 at 512 rows"""
    return _caps.of(dev).matrix_unit != "wmma" or rows > 128 or (reads == 2 and add)


STREAM_WR_MAX_D = 4096                               # past it a row leaves the registers of a program: gfx1151 8192 columns, 128 rows, 2 reads 67 -> 93 us


def stream_write_read(x, u, u2, up, keep, reads, eps):
    """write of u (+ u2) into the streams x [T, S, D] and the 1 or 2 reads after it, reads = [(logit [S], norm [D])]. gfx1151, us, D 4096, launches apart -> this one:
    sum + write + 2 reads 56 -> 34 at 1 to 128 rows, 625 -> 407 at 1024 rows; write + 1 read 35 -> 35 and 447 -> 330.
    sm_86, D 3072, 1 | 64 | 512 | 2048 rows: 59 -> 20 | 46 -> 16 | 76 -> 41 | 279 -> 154; write + 1 read 47 -> 19 | 35 -> 19 | 45 -> 34 | 170 -> 123"""
    T, S, D = x.shape
    (l0, n0), (l1, n1) = reads[0], reads[-1]
    out, y0 = torch.empty_like(x), torch.empty((T, D), dtype=x.dtype, device=x.device)
    y1 = torch.empty_like(y0) if len(reads) == 2 else y0
    _stream_write_read_k[(T,)](x, u, u if u2 is None else u2, up, keep, l0, n0, l1, n1, out, y0, y1, D, float(eps), S=S, BD=triton.next_power_of_2(D),
                               HAS2=u2 is not None, READS=len(reads), num_warps=4)
    return (out, y0, y1)[:1 + len(reads)]
