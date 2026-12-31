# SPDX-License-Identifier: MIT
"""Gated DeltaProduct (n_hh Householder updates per token) in Triton: conv + SiLU, the delta-rule scan, the gated RMSNorm. CUDA and ROCm, capture-safe
(static grids, no host sync, state updated in place). Parity oracle = graph/rec_rows.gdp_rows (gdn n_hh / gate_first, spec gdn doc).

Layout (checkpoint): mixed [T, C] = q [n_k dk] | k [n_k, n_hh, dk] | v [n_v, n_hh, dv] before the depthwise causal conv; a_raw [T, n_v] (decay),
b_raw [T, n_v n_hh] (beta, head-major); S [n_v, dk, dv] fp32 and hist [conv_k - 1, C] are the session state (in place).
Per token: S *= exp(g); for j < n_hh: S += beta_j k_j (v_j - S^T k_j)^T; out = S^T q / sqrt(dk).  Columns of S (dv) are independent, so the scan
grid is (n_v, dv / BV): 96 programs on the Nano instead of 24."""
from __future__ import annotations

import math

from kyojin_core.backends.kda_triton import _softplus, session_offsets, session_tables
from kyojin_core.ext.fla.cumsum import chunk_local_cumsum
from kyojin_core.ext.fla.delta_loop import BT, delta_fused
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.graph.rec_rows import ProductStages

import torch
import triton
import triton.language as tl

OPERAND, RCP_LN2 = torch.float16, 1.0 / math.log(2.0)                                 # operand type of the chunked rule's products: q and k are unit vectors


@triton.jit
def _ext(m_ptr, h_ptr, idx, c, ok, C, CK: tl.constexpr):
    """row `idx` of the extended window [hist (CK - 1 rows); mixed]"""
    xh = tl.load(h_ptr + idx * C + c, mask=ok & (idx < CK - 1), other=0.0).to(tl.float32)
    xm = tl.load(m_ptr + (idx - (CK - 1)) * C + c, mask=ok & (idx >= CK - 1), other=0.0).to(tl.float32)
    return xh + xm


@triton.jit
def _past(m_ptr, h_ptr, idx, c, ok, C, CK: tl.constexpr):
    """_ext for a row before the current one, rounded to the history's dtype: fp32 rows over a 16-bit history read the same past inside one call as across calls"""
    x = _ext(m_ptr, h_ptr, idx, c, ok, C, CK)
    if h_ptr.dtype.element_ty != m_ptr.dtype.element_ty:
        x = x.to(h_ptr.dtype.element_ty).to(tl.float32)
    return x


@triton.jit
def _conv_row(m_ptr, h_ptr, w_ptr, y_ptr, hr_ptr, t, c, ok, C, CK: tl.constexpr, REC: tl.constexpr):
    """output row t: conv + SiLU with every product and partial sum rounded to the stream dtype, as the reference; REC (verify call) also
    stores the history after row t (rewind target)"""
    dt = m_ptr.dtype.element_ty
    x = _past(m_ptr, h_ptr, t, c, ok, C, CK) if CK > 1 else _ext(m_ptr, h_ptr, t, c, ok, C, CK)
    acc = (x * tl.load(w_ptr + c * CK, mask=ok, other=0.0).to(dt).to(tl.float32)).to(dt).to(tl.float32)
    for j in tl.static_range(1, CK):
        x = _past(m_ptr, h_ptr, t + j, c, ok, C, CK) if j < CK - 1 else _ext(m_ptr, h_ptr, t + j, c, ok, C, CK)
        p = (x * tl.load(w_ptr + c * CK + j, mask=ok, other=0.0).to(dt).to(tl.float32)).to(dt).to(tl.float32)
        acc = (acc + p).to(dt).to(tl.float32)
    tl.store(y_ptr + t * C + c, (acc / (1.0 + tl.exp(-acc))).to(dt), mask=ok)
    if REC:
        for j in tl.static_range(CK - 1):
            tl.store(hr_ptr + (t * (CK - 1) + j) * C + c, _ext(m_ptr, h_ptr, t + 1 + j, c, ok, C, CK).to(dt), mask=ok)


@triton.jit
def _hist_rows(m_ptr, h_ptr, c, ok, T, C, CK: tl.constexpr):
    """new history = the last CK - 1 rows of the extended window (ascending: a store never overwrites a row a later one still reads; T >= 1)"""
    dt = m_ptr.dtype.element_ty
    for j in tl.static_range(CK - 1):
        tl.store(h_ptr + j * C + c, _ext(m_ptr, h_ptr, T + j, c, ok, C, CK).to(dt), mask=ok)


@triton.jit
def _conv_silu_k(m_ptr, h_ptr, w_ptr, y_ptr, hr_ptr, T, C, CK: tl.constexpr, BC: tl.constexpr, REC: tl.constexpr, ht_ptr=None, MS: tl.constexpr = False,
                 H16: tl.constexpr = False, HBF: tl.constexpr = False, PAR: tl.constexpr = False, BT: tl.constexpr = 1, hrt_ptr=None):
    """conv + SiLU of the rows of one channel block, then the history rewrite. PAR (prefill): the token loop split over the grid, program_id(1) = block
    of BT rows (the rows are independent: the same per-element arithmetic, bit-identical); the history rewrite is _hist_k, launched after (a block of
    rows must read the OLD history). MS: N sessions in one launch; with REC, hrt_ptr holds the record buffer of each."""
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    ok = c < C
    dt = m_ptr.dtype.element_ty
    if MS:                                                                              # N sessions in one launch: session n = program_id(1), its history from the pointer table
        n = tl.program_id(1).to(tl.int64)
        m_ptr += n * T * C
        y_ptr += n * T * C
        if H16:                                                                         # the history keeps the stream dtype (fp16 / bf16) while m_ptr is fp32
            h_ptr = tl.load(ht_ptr + n).to(tl.pointer_type(tl.float16))
        elif HBF:
            h_ptr = tl.load(ht_ptr + n).to(tl.pointer_type(tl.bfloat16))
        else:
            h_ptr = tl.load(ht_ptr + n).to(tl.pointer_type(dt))
        h_ptr = tl.multiple_of(h_ptr, 16)                                               # the solo launch sees a 16-byte aligned argument: without the hint the scan reduces in another order (fp32 rounding)
        if REC:                                                                         # the records keep the history's dtype
            if H16:
                hr_ptr = tl.load(hrt_ptr + n).to(tl.pointer_type(tl.float16))
            elif HBF:
                hr_ptr = tl.load(hrt_ptr + n).to(tl.pointer_type(tl.bfloat16))
            else:
                hr_ptr = tl.load(hrt_ptr + n).to(tl.pointer_type(dt))
            hr_ptr = tl.multiple_of(hr_ptr, 16)
    if PAR:
        for tt in range(0, BT):
            t = tl.program_id(1) * BT + tt
            _conv_row(m_ptr, h_ptr, w_ptr, y_ptr, hr_ptr, t, c, ok & (t < T), C, CK, REC)
    else:
        for t in range(0, T):
            _conv_row(m_ptr, h_ptr, w_ptr, y_ptr, hr_ptr, t, c, ok, C, CK, REC)
        _hist_rows(m_ptr, h_ptr, c, ok, T, C, CK)


@triton.jit
def _hist_k(m_ptr, h_ptr, T, C, CK: tl.constexpr, BC: tl.constexpr):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    _hist_rows(m_ptr, h_ptr, c, c < C, T, C, CK)


@triton.jit
def _reflect(S, k, v, bt):
    """one Householder update S += beta k (v - S^T k)^T"""
    sk = tl.sum(S * k[:, None], axis=0)
    return S + k[:, None] * ((v - sk) * bt)[None, :]


@triton.jit
def _scan_k(y_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, s_ptr, o_ptr, sr_ptr, T, C, qscale, lb, rep,
            NK: tl.constexpr, NV: tl.constexpr, NHH: tl.constexpr, DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, REC: tl.constexpr,
            st_ptr=None, MS: tl.constexpr = False, qn_ptr=None, kn_ptr=None, PRE: tl.constexpr = False, srt_ptr=None):
    """the serial state recurrence, grid (value head, value block[, session]). PRE: q / k norms, exp(decay) (in a_ptr) and sigmoid(beta) (in b_ptr)
    come prepared by _pre_k, so only the recurrence stays in the serial loop"""
    h = tl.program_id(0)
    vb = tl.program_id(1)
    if MS:                                                                              # session n = program_id(2): its rows and its S from the pointer table
        n = tl.program_id(2).to(tl.int64)
        y_ptr += n * T * C
        a_ptr += n * T * NV
        b_ptr += n * T * NV * NHH
        o_ptr += n * T * NV * DV
        s_ptr = tl.load(st_ptr + n).to(tl.pointer_type(tl.float32))
        s_ptr = tl.multiple_of(s_ptr, 16)
        if REC:
            sr_ptr = tl.load(srt_ptr + n).to(tl.pointer_type(tl.float32))
            sr_ptr = tl.multiple_of(sr_ptr, 16)
    kh = h // rep
    dk = tl.arange(0, DK)
    dv = vb * BV + tl.arange(0, BV)
    sp = s_ptr + h * DK * DV + dk[:, None] * DV + dv[None, :]
    S = tl.load(sp)
    if not PRE:
        al = -tl.exp(tl.load(alog_ptr + h).to(tl.float32))
        db = tl.load(dtb_ptr + h).to(tl.float32)
    for t in range(0, T):
        row = y_ptr + t * C
        if PRE:
            S = S * tl.load(a_ptr + t * NV + h)
            q = tl.load(qn_ptr + (t * NK + kh) * DK + dk)
        else:
            a = tl.load(a_ptr + t * NV + h).to(tl.float32) + db
            S = S * tl.exp(tl.maximum(al * _softplus(a), lb))
            q = tl.load(row + kh * DK + dk).to(tl.float32)
            q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * qscale
        for j in tl.static_range(NHH):
            if PRE:
                k = tl.load(kn_ptr + ((t * NK + kh) * NHH + j) * DK + dk)
            else:
                k = tl.load(row + NK * DK + (kh * NHH + j) * DK + dk).to(tl.float32)
                k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
            v = tl.load(row + NK * DK + NK * NHH * DK + (h * NHH + j) * DV + dv).to(tl.float32)
            if PRE:
                bt = tl.load(b_ptr + (t * NV + h) * NHH + j)
            else:
                bt = tl.load(b_ptr + t * NV * NHH + h * NHH + j).to(tl.float32)
                bt = 1.0 / (1.0 + tl.exp(-bt))
            S = _reflect(S, k, v, bt)
        o = tl.sum(S * q[:, None], axis=0)
        tl.store(o_ptr + t * NV * DV + h * DV + dv, o)
        if REC:                                                                          # verify call: S after row t (rewind target)
            tl.store(sr_ptr + t * NV * DK * DV + h * DK * DV + dk[:, None] * DV + dv[None, :], S)
    tl.store(sp, S)


@triton.jit
def _pre_k(y_ptr, a_ptr, b_ptr, alog_ptr, dtb_ptr, qn_ptr, kn_ptr, ge_ptr, bt_ptr, C, qscale, lb,
           NK: tl.constexpr, NV: tl.constexpr, NHH: tl.constexpr, DK: tl.constexpr):
    """the row-independent part of _scan_k hoisted out of the serial loop (same expressions, so the same bits): q / k L2 norms, exp(decay), sigmoid(beta).
    grid (T, NK + NV): programs < NK do the q and k vectors of one key head, the others the decay and betas of one value head"""
    t = tl.program_id(0)
    i = tl.program_id(1)
    dk = tl.arange(0, DK)
    row = y_ptr + t * C
    if i < NK:
        q = tl.load(row + i * DK + dk).to(tl.float32)
        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * qscale
        tl.store(qn_ptr + (t * NK + i) * DK + dk, q)
        for j in tl.static_range(NHH):
            k = tl.load(row + NK * DK + (i * NHH + j) * DK + dk).to(tl.float32)
            k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
            tl.store(kn_ptr + ((t * NK + i) * NHH + j) * DK + dk, k)
    else:
        h = i - NK
        al = -tl.exp(tl.load(alog_ptr + h).to(tl.float32))
        db = tl.load(dtb_ptr + h).to(tl.float32)
        a = tl.load(a_ptr + t * NV + h).to(tl.float32) + db
        tl.store(ge_ptr + t * NV + h, tl.exp(tl.maximum(al * _softplus(a), lb)))
        for j in tl.static_range(NHH):
            bt = tl.load(b_ptr + t * NV * NHH + h * NHH + j).to(tl.float32)
            tl.store(bt_ptr + (t * NV + h) * NHH + j, 1.0 / (1.0 + tl.exp(-bt)))


@triton.jit
def _prompt_front_k(m_ptr, h_ptr, w_ptr, q_ptr, k_ptr, v_ptr, T, C, NK: tl.constexpr, NHH: tl.constexpr, DK: tl.constexpr, CK: tl.constexpr, W: tl.constexpr,
                    BS: tl.constexpr, BR: tl.constexpr):
    """the front of a prompt in one launch: conv + SiLU with the roundings of _conv_row, then q and k over their L2 norms (k on the step axis of
    ext/fla/delta_loop: chunks of BS steps = W rows x NHH) and the v rows as they are. grid (C / DK, rows / BR), BR >= CK - 1"""
    dt = m_ptr.dtype.element_ty
    i = tl.program_id(0)
    c = i * DK + tl.arange(0, DK)
    t = tl.program_id(1) * BR + tl.arange(0, BR)
    ok = c < C
    m = (t < T)[:, None] & ok[None, :]
    acc = tl.zeros([BR, DK], tl.float32)
    for j in tl.static_range(CK):
        u = (t + j - (CK - 1))[:, None]
        x = tl.load(m_ptr + u.to(tl.int64) * C + c[None, :], mask=m & (u >= 0), other=0.0).to(tl.float32)
        if tl.program_id(1) == 0:
            x += tl.load(h_ptr + (u + CK - 1) * C + c[None, :], mask=m & (u < 0), other=0.0).to(tl.float32)
        x = (x * tl.load(w_ptr + c * CK + j, mask=ok, other=0.0).to(dt).to(tl.float32)[None, :]).to(dt).to(tl.float32)
        acc = (acc + x).to(dt).to(tl.float32)
    y = (acc / (1.0 + tl.exp(-acc))).to(dt)
    t = t.to(tl.int64)[:, None]
    if i < NK * (1 + NHH):
        f = y.to(tl.float32)
        f = f * tl.rsqrt(tl.sum(f * f, axis=1) + 1e-6)[:, None]
        if i < NK:
            tl.store(q_ptr + t * (NK * DK) + c[None, :], f.to(q_ptr.dtype.element_ty), mask=m)
        else:
            st = t // W * BS + t % W * NHH + (i - NK) % NHH
            tl.store(k_ptr + (st * NK + (i - NK) // NHH) * DK + tl.arange(0, DK)[None, :], f.to(k_ptr.dtype.element_ty), mask=m)
    else:
        tl.store(v_ptr + t * (C - NK * (1 + NHH) * DK) + (c - NK * (1 + NHH) * DK)[None, :], y, mask=m)


@triton.jit
def _step_gates_k(a_ptr, b_ptr, alog_ptr, dtb_ptr, g_ptr, bt_ptr, T, lb, NV: tl.constexpr, NHH: tl.constexpr, W: tl.constexpr, BS: tl.constexpr, BR: tl.constexpr):
    """on the same axis: the log decay on the first step of a row (0 on the others) and sigmoid(beta). grid (rows / BR, NV)"""
    t = tl.program_id(0) * BR + tl.arange(0, BR)
    h = tl.program_id(1)
    m = t < T
    a = tl.load(a_ptr + t * NV + h, mask=m, other=0.0).to(tl.float32) + tl.load(dtb_ptr + h).to(tl.float32)
    g = tl.maximum(-tl.exp(tl.load(alog_ptr + h).to(tl.float32)) * _softplus(a), lb)
    st = t // W * BS + t % W * NHH
    for j in tl.static_range(NHH):
        bt = tl.load(b_ptr + (t * NV + h) * NHH + j, mask=m, other=0.0).to(tl.float32)
        tl.store(g_ptr + (st + j) * NV + h, g if j == 0 else 0.0 * bt, mask=m)
        tl.store(bt_ptr + (st + j) * NV + h, 1.0 / (1.0 + tl.exp(-bt)), mask=m)


@triton.jit
def _gnorm_k(o_ptr, z_ptr, w_ptr, y_ptr, eps, NW_PER_HEAD: tl.constexpr, GATE_FIRST: tl.constexpr, SIGMOID: tl.constexpr, DV: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)                      # one (token, head) row of DV values
    hd = tl.program_id(1)
    nh = tl.num_programs(1)
    d = tl.arange(0, DV)
    off = (r * nh + hd) * DV + d
    o = tl.load(o_ptr + off)
    z = tl.load(z_ptr + off).to(tl.float32)
    gate = tl.where(z > 0, 1.0 / (1.0 + tl.exp(-z)), tl.exp(z) / (1.0 + tl.exp(z))) if SIGMOID else z / (1.0 + tl.exp(-z))
    wn = tl.load(w_ptr + (hd * DV if NW_PER_HEAD else 0) + d).to(tl.float32)
    if GATE_FIRST:
        o = o * gate
        o = o * tl.rsqrt(tl.sum(o * o, axis=0) / DV + eps) * wn
    else:
        o = o * tl.rsqrt(tl.sum(o * o, axis=0) / DV + eps) * wn * gate
    tl.store(y_ptr + off, o.to(y_ptr.dtype.element_ty))


def scan_warps() -> int:
    """num_warps of the delta-product scan (KYOJIN_GDP_SCAN_WARPS = 1 | 2 | 4, default 4 = the exact reference). Fewer warps cut the scan (4 -> 1: 216 -> 106 ms
    on Nano prefill) but change the fp32 reduction tree of `tl.sum(S * k)`: the logits move by rounding noise and a greedy near tie can flip (r3b, spec OFF).
    Opt-in: a value other than 4 needs tools/logit_margin.py to show every flip is a near tie, and the 4 reference prompts to hold ON == OFF."""
    v = _flags.value("gdp_scan_warps")
    return int(v) if v in ("1", "2", "4") else 4


def supported(mixed, *, dk, dv, conv_k, n_hh) -> bool:
    p2 = lambda n: n > 0 and n & (n - 1) == 0
    return bool(mixed.is_cuda and mixed.dtype in (torch.float32, torch.bfloat16, torch.float16) and p2(dk) and p2(dv) and 1 <= n_hh <= 8 and 2 <= conv_k <= 8 and dv >= 16)


def _wmma_rule(x, dk, dv, n_hh) -> bool:
    """the delta op on matrix instructions (ext/fla/hip/linattn_delta.hip) takes these prompt rows; its steps need no empty ones"""
    from kyojin_core.ext.fla.hip.linattn_delta_hip import takes
    return takes(x.device, dk, dv, n_hh)


class Kernels(ProductStages):
    """the launches behind graph/rec_rows.ProductStages; states are written in place. N sessions: the same programs, each session's state address read
    from a pointer table"""
    ops = "torch"

    def portable(self, *a, **kw):
        from kyojin_core.ext import portable_glue
        return portable_glue.try_portable_gated_norm(*a, **kw)

    def norm_launch(self, out, z, w, eps, dtype, *, wmod, sigmoid_gate, gate_first):
        """fp32 gate rows of a half stream (the fused decode projection), or no native ext"""
        y, heads = torch.empty(out.shape, dtype=dtype, device=out.device), wmod or 1
        _gnorm_k[(out.shape[0] // heads, heads)](out, z, w, y, float(eps), NW_PER_HEAD=bool(wmod), GATE_FIRST=gate_first, SIGMOID=sigmoid_gate, DV=out.shape[1], num_warps=1)
        return y

    def gather(self, p, hists, Ss, T, **kw):
        """the decode rows may be fp32 while a history created by a prefill call keeps the stream dtype: the conv kernel reads it as such (H16 / HBF)"""
        hdt, dt = hists[0].dtype, p[0].dtype
        if hdt != dt and not (dt == torch.float32 and hdt in (torch.float16, torch.bfloat16)):
            return None
        tabs = session_tables(hists, Ss) if hists[0].is_contiguous() and Ss[0].is_contiguous() and Ss[0].device == p[0].device else None
        return tabs and ((tabs[0], hdt), tabs[1])

    def verify(self, p, hists, Ss, recs, T, **kw):
        """`sessions` of verify rows: the history and the state after every row go to each session's record buffers (recs: (history, S) of each), in the
        same launches. None: records the pointer tables cannot name"""
        hrs, srs = zip(*recs)
        if not 1 < T <= 8 or hists[0].data_ptr() % 64 or any(r.dtype != hists[0].dtype or not r.is_contiguous() for r in hrs) \
                or any(r.dtype != Ss[0].dtype or not r.is_contiguous() for r in srs):
            return None
        st = self.gather(p, hists, Ss, T)
        if st is None:
            return None
        rec = tuple(session_offsets(list(bufs)) for bufs in (hrs, srs))
        if None in rec:
            return None
        y, _, _ = self._run(p, *st, rec, T, len(Ss), kw)
        return y, hists, Ss

    def arena_tables(self, p, A):
        """`gather` over the slot arena (A: graph/arena.ArenaStates): the address tables computed on the device from the slot table, so one capture
        serves any set of sessions. None = this history dtype is not read by the one launch"""
        hdt, dt = A.t["hist"].dtype, p[0].dtype
        if hdt != dt and not (dt == torch.float32 and hdt in (torch.float16, torch.bfloat16)):
            return None
        return (A.addresses("hist"), hdt), A.addresses("S")

    def scatter(self, hist, S, hists, Ss):
        return hists, Ss

    def front(self, p, hist, rec, T, N, *, conv, conv_k, **geo):
        mixed = p[0].contiguous()
        C, nc = mixed.shape[1], triton.cdiv(mixed.shape[1], 256)
        taps, kw = conv.reshape(C, conv_k).contiguous(), dict(CK=conv_k, BC=256, num_warps=4)
        if T >= 64 and not rec and not isinstance(hist, tuple) and mixed.dtype != torch.float32:       # fp16 products: an fp32 stream keeps the exact rows
            seq = self.prompt_front(p, mixed, hist, taps, T, C, conv_k, **geo)
            _hist_k[(nc,)](mixed, hist, T, C, **kw)
            return seq, hist
        y = torch.empty_like(mixed)
        if isinstance(hist, tuple):                     # rec: the address tables of verify()
            tab, hdt = hist
            _conv_silu_k[(nc, N)](mixed, y, taps, y, y, T, C, REC=bool(rec), ht_ptr=tab, MS=True, H16=(hdt == torch.float16 and mixed.dtype != hdt),
                                  HBF=(hdt == torch.bfloat16 and mixed.dtype != hdt), hrt_ptr=rec[0] if rec else None, **kw)
        elif T >= 64:               # prefill rows: the token loop over the grid (bit-identical to the serial kernel)
            _conv_silu_k[(nc, triton.cdiv(T, 16))](mixed, hist, taps, y, rec[0] if rec else y, T, C, BT=16, REC=bool(rec), PAR=True, **kw)
            _hist_k[(nc,)](mixed, hist, T, C, **kw)
        else:
            _conv_silu_k[(nc,)](mixed, hist, taps, y, rec[0] if rec else y, T, C, REC=bool(rec), **kw)
        return (y, p[2].contiguous(), p[3].contiguous()), hist

    def prompt_front(self, p, mixed, hist, taps, T, C, conv_k, *, n_k, n_v, dk, dv, n_hh, A_log, dt_bias, lower_bound=None, **_):
        """the rows of the chunked rule: q [T, n_k, dk], k, g, beta on its step axis, v [T, n_v, n_hh, dv]"""
        W, BS = (1, n_hh) if _wmma_rule(mixed, dk, dv, n_hh) else (BT // n_hh, BT)
        nc, dev = triton.cdiv(T, W), mixed.device
        q, k = (torch.empty((n, n_k, dk), dtype=OPERAND, device=dev) for n in (T, nc * BS))
        g, bt = (torch.empty((nc * BS, n_v), dtype=torch.float32, device=dev) for _ in "gb")
        v = torch.empty((T, n_v, n_hh, dv), dtype=mixed.dtype, device=dev)
        for x in (k, g, bt):                                                                # the empty steps
            x[(nc - 1) * BS + (T - (nc - 1) * W) * n_hh:].zero_()
            if W * n_hh < BS:
                x.view(nc, BS, -1)[:, W * n_hh:].zero_()
        ax = dict(NHH=n_hh, W=W, BS=BS, num_warps=4)
        _prompt_front_k[(triton.cdiv(C, dk), triton.cdiv(T, 8))](mixed, hist, taps, q, k, v, T, C, NK=n_k, DK=dk, CK=conv_k, BR=8, **ax)
        _step_gates_k[(triton.cdiv(T, 64), n_v)](p[2].contiguous(), p[3].contiguous(), A_log.contiguous(), dt_bias.contiguous(), g, bt, T,
                                                 float("-inf") if lower_bound is None else float(lower_bound), NV=n_v, BR=64, **ax)
        return q, k, v, g, bt

    def rule(self, seq, S, rec, T, N, *, n_k, n_v, dk, dv, n_hh, A_log, dt_bias, lower_bound=None, **_):
        if len(seq) == 5:
            return self.prompt_rule(*seq, S, dk, dv, n_hh)
        y, a, b = seq
        lb = float("-inf") if lower_bound is None else float(lower_bound)
        C, dev, BV, gates = y.shape[1], y.device, min(dv, 16), (A_log.contiguous(), dt_bias.contiguous())
        o = torch.empty((y.shape[0], n_v * dv), dtype=torch.float32, device=dev)
        geo = dict(NK=n_k, NV=n_v, NHH=n_hh, DK=dk, num_warps=scan_warps())
        scan = lambda grid, y, a, b, S, o, sr, T, **kw: _scan_k[(n_v, dv // BV, *grid)](y, a, b, *gates, S, o, sr, T, C, float(dk) ** -0.5, lb, n_v // n_k, DV=dv, BV=BV,
                                                                                        **geo, **kw)
        if S.dtype == torch.int64:     # the pointer table of gather()
            scan((N,), y, a, b, o, o, o, T, REC=bool(rec), st_ptr=S, MS=True, srt_ptr=rec[1] if rec else None)
        elif not rec and T >= 64:   # prompt rows of an fp32 stream (the chunked rule's fp16 products are for half streams): norms / decay / beta in parallel, exact serial updates
            for t0 in range(0, T, 2048):                                                    # bounds the side buffers (the state S carries across the blocks)
                sl = slice(t0, min(t0 + 2048, T))
                tb = sl.stop - t0
                qn, kn, ge, bt = (torch.empty((tb, *s), dtype=torch.float32, device=dev) for s in ((n_k, dk), (n_k, n_hh, dk), (n_v,), (n_v, n_hh)))
                _pre_k[(tb, n_k + n_v)](y[sl], a[sl], b[sl], *gates, qn, kn, ge, bt, C, float(dk) ** -0.5, lb, **geo)
                scan((), y[sl], ge, bt, S, o[sl], o, tb, REC=False, qn_ptr=qn, kn_ptr=kn, PRE=True)
        else:
            scan((), y, a, b, S, o, rec[1] if rec else o, T, REC=bool(rec))
        return o, S

    @staticmethod
    def prompt_rule(q, k, v, g, bt, S, dk, dv, hh):
        """prompt rows: the chunked rule over the T x hh steps, S advanced in place -> (o [T, n_v dv] fp32, S)"""
        T, scale, q, k, v, g, bt = q.shape[0], float(dk) ** -0.5, *(t[None] for t in (q, k, v, g, bt))
        if _wmma_rule(v, dk, dv, hh):
            from kyojin_core.ext.fla.hip.linattn_delta_hip import chunk_delta
            o, new = chunk_delta(v, q, k, g, bt, scale, S[None], True, steps=hh, o_dtype=torch.float32)
            S.copy_(new[0])
            return o.view(T, -1), S
        o, W, g = [], BT // hh, chunk_local_cumsum(g, BT, RCP_LN2)
        for c in range(0, triton.cdiv(T, W), 96):                                           # bounds the side buffers (the state S carries across the calls)
            rows, steps = slice(c * W, (c + 96) * W), slice(c * BT, (c + 96) * BT)
            out, new = delta_fused(q[:, rows], k[:, steps], v[:, rows], g[:, steps], bt[:, steps], scale, S[None], True, torch.float32, hh=hh)
            o.append(out)
            S.copy_(new[0])
        return (o[0] if len(o) == 1 else torch.cat(o, 1)).view(T, -1), S


KERNELS = Kernels()
