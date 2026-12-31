"""Triton kernels that fuse the small launch-bound decode nodes of the ERNIE-5.5 graph: rmsnorm (plain / per-group / split), rope_head_norm,
vha_postmix, group_linear (fp16 / bf16 / f32 / fp8-e4m3fn weights read in place), hyper_head tail (collapse + rms * norm), lm_head epilogue
(slice + cast + softcap). Pure Triton, same source on CUDA and ROCm. Keyed by op + shapes only. Oracle = TorchRef."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.gemv_triton import _fp8


def _p2(n):
    return 1 << max(0, (int(n) - 1).bit_length())


def _warps(block):
    return 1 if block <= 128 else 2 if block <= 512 else 4 if block <= 2048 else 8


# ------------------------------------------------------------------ rmsnorm: rows [R, N]; first S features normalised (weight [S] or none), rest copied
@triton.jit
def _rms_k(x_ptr, w_ptr, y_ptr, N, S, eps, HAS_W: tl.constexpr, BLOCK: tl.constexpr, RNE16: tl.constexpr = False):
    r = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    xr = tl.load(x_ptr + r * N + j, mask=j < N, other=0.0)
    x = xr.to(tl.float32)
    ms = tl.sum(tl.where(j < S, x * x, 0.0), axis=0) / S
    y = x * tl.rsqrt(ms + eps)
    if HAS_W:
        y = y * tl.load(w_ptr + j, mask=j < S, other=1.0).to(tl.float32)
    y = tl.where(j < S, y, x)
    if RNE16:
        # fp16 store = torch's .half(): round to nearest, ties to EVEN, on fp32 first (the gfx11 fp32 -> fp16 convert splits exact ties
        # differently, 1 ulp on ~6e-5 of values); the rounded value is then exact in fp16. Normal range: on the bits (11-bit significand);
        # fp16 subnormals (|y| < 2^-14): the fp32 add rounds to the 2^-24 grid at 0.75 (RNE in hardware).
        u = y.to(tl.uint32, bitcast=True)
        rn = ((u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000).to(tl.float32, bitcast=True)
        y = tl.where(tl.abs(y) < 6.103515625e-05, (y + 0.75) - 0.75, rn)
    tl.store(y_ptr + r * N + j, y.to(y_ptr.dtype.element_ty), mask=j < N)


def rmsnorm(x, eps, weight=None, split=None, out_dtype=None):
    """semantics of TorchRef.rmsnorm; result dtype = promote(x, weight) like the reference (out_dtype: store that dtype instead, the same
    fp32 values rounded once in the kernel = bitwise the reference followed by .to(out_dtype))"""
    shp = x.shape
    n = shp[-1]
    s = n if split is None else split
    if weight is not None and split is None and weight.shape[-1] != n:       # per-group (head) weight: rows are the groups
        s = n = weight.shape[-1]
    odt = x.dtype if weight is None else torch.promote_types(x.dtype, weight.dtype)
    if out_dtype is not None:
        odt = out_dtype
    x2 = x.reshape(-1, n).contiguous()
    y = torch.empty(x2.shape, dtype=odt, device=x.device)
    blk = _p2(n)
    _rms_k[(x2.shape[0],)](x2, weight if weight is not None else x2, y, n, s, eps, HAS_W=weight is not None, BLOCK=blk, num_warps=_warps(blk),
                           RNE16=out_dtype is not None and out_dtype == torch.float16)
    return y.reshape(shp)


# ------------------------------------------------------------------ sigmoid_gate: y = x * sigmoid(g), fp32 math, x's dtype (TorchRef.sigmoid_gate, round_sigmoid=False)
@triton.jit
def _sig_gate_k(x_ptr, g_ptr, y_ptr, n, BLOCK: tl.constexpr, ROW: tl.constexpr = False, N=1):
    """ROW: g holds one gate per N elements of x"""
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    if ROW:
        g = tl.load(g_ptr + i // N, mask=m, other=0.0).to(tl.float32)
    else:
        g = tl.load(g_ptr + i, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + i, (x * (1.0 / (1.0 + tl.exp(-g)))).to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _add_f32_k(a_ptr, b_ptr, y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(y_ptr + i, tl.load(a_ptr + i, mask=m, other=0.0).to(tl.float32) + tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32), mask=m)


def add_f32(a, b):
    """a + b for two same-shape float tensors whose promoted type is fp32 (e.g. an fp32 routed-MoE sum + a 16-bit shared expert): both widened on
    load, one fp32 add, one launch (torch: a cast launch then the add). Same values bit for bit (the widening is exact, the add is the same IEEE op)."""
    ac, bc = a.contiguous(), b.contiguous()
    y = torch.empty(ac.shape, dtype=torch.float32, device=ac.device)
    n = ac.numel()
    _add_f32_k[(triton.cdiv(n, 1024),)](ac, bc, y, n, BLOCK=1024, num_warps=4)
    return y


def sigmoid_gate(x, g):
    """g the shape of x, or a per-row gate x.shape[:-1] + (1,) (broadcast along the last dim)"""
    xc, gc = x.contiguous(), g.contiguous()
    y = torch.empty_like(xc)
    n = xc.numel()
    _sig_gate_k[(triton.cdiv(n, 4096),)](xc, gc, y, n, BLOCK=4096, ROW=gc.shape != xc.shape, N=xc.shape[-1], num_warps=4)
    return y


@triton.jit
def _sig_gate_hd_k(x_ptr, g_ptr, y_ptr, HD, sx_t, sx_h, D: tl.constexpr, BLOCK: tl.constexpr):
    """_sig_gate_k with x an [T, H, D] view of any row / head strides (a head-major attention output): y / g [T, H * D] contiguous, same maths"""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < HD
    x = tl.load(x_ptr + t * sx_t + (c // D).to(tl.int64) * sx_h + c % D, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + t * HD + c, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + t * HD + c, (x * (1.0 / (1.0 + tl.exp(-g)))).to(y_ptr.dtype.element_ty), mask=m)


def sigmoid_gate_hd(x, g):
    """x [T, H, D] (last dim contiguous, any row / head strides), g [T, H * D] -> x * sigmoid(g) as [T, H * D] in x's dtype"""
    T, H, D = x.shape
    gc = g.contiguous()
    y = torch.empty(T, H * D, dtype=x.dtype, device=x.device)
    _sig_gate_hd_k[(T, triton.cdiv(H * D, 4096))](x, gc, y, H * D, x.stride(0), x.stride(1), D=D, BLOCK=4096, num_warps=4)
    return y


# ------------------------------------------------------------------ hi / lo fp16 split of an fp32 tensor: h = fp16(x), l = fp16(x - fp32(h)) (one read, two writes; torch: to / float / sub / to = 4 passes)
@triton.jit
def _split_hl_k(x_ptr, h_ptr, l_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0)
    h = x.to(tl.float16)
    tl.store(h_ptr + i, h, mask=m)
    tl.store(l_ptr + i, (x - h.to(tl.float32)).to(tl.float16), mask=m)


def split_hl(x):
    xc = x.contiguous()
    h = torch.empty(xc.shape, dtype=torch.float16, device=xc.device)
    l = torch.empty_like(h)
    n = xc.numel()
    _split_hl_k[(triton.cdiv(n, 4096),)](xc, h, l, n, BLOCK=4096, num_warps=4)
    return h, l


# ------------------------------------------------------------------ rope_head_norm: per (token, head): optional weight-less RMS, interleaved rope on the last rope_dim (ext.portable_glue.rope_head_norm)
@triton.jit
def _rope_k3(x_ptr, pos_ptr, f_ptr, y_ptr, HD, ROPE, eps, NH, NORM: tl.constexpr, INV: tl.constexpr, BL: tl.constexpr, R2: tl.constexpr, HB: tl.constexpr):
    """BACKEND-ONLY rocm, head_dim >= 512 and T > 192 (portable_rope_norm core): gfx1151 us bf16 [512,16x512] 21.0 here vs 31-35 for the core (0.6-0.7 x; 0.3 x at 128-wide heads before the warp-per-head layout); [128,16x512] the core is 1.3 x faster."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    base = (t * NH + h) * HD                                         # [HB]
    L = HD - ROPE
    j = tl.arange(0, BL)
    i = tl.arange(0, R2)
    lead = tl.load(x_ptr + base[:, None] + j[None, :], mask=(j < L)[None, :], other=0.0).to(tl.float32)
    ev = tl.load(x_ptr + base[:, None] + L + 2 * i[None, :]).to(tl.float32)
    od = tl.load(x_ptr + base[:, None] + L + 2 * i[None, :] + 1).to(tl.float32)
    if NORM:
        ms = (tl.sum(lead * lead, axis=1) + tl.sum(ev * ev, axis=1) + tl.sum(od * od, axis=1)) / HD
        r = tl.rsqrt(ms + eps)
        lead, ev, od = lead * r[:, None], ev * r[:, None], od * r[:, None]
    p = tl.load(pos_ptr + t).to(tl.float64)
    ang = p * tl.load(f_ptr + i)
    k = tl.floor(ang * (1.0 / 6.283185307179586) + 0.5)
    rr = (ang - k * 6.283185307179586).to(tl.float32)
    c = tl.cos(rr)[None, :]
    s = tl.sin(rr)[None, :]
    if INV:
        s = -s
    tl.store(y_ptr + base[:, None] + j[None, :], lead.to(y_ptr.dtype.element_ty), mask=(j < L)[None, :])
    tl.store(y_ptr + base[:, None] + L + 2 * i[None, :], (ev * c - od * s).to(y_ptr.dtype.element_ty))
    tl.store(y_ptr + base[:, None] + L + 2 * i[None, :] + 1, (ev * s + od * c).to(y_ptr.dtype.element_ty))


_HIP = bool(getattr(torch.version, "hip", None))


def rope_head_norm(x, pos, freqs, *, n_head, head_dim, rope_dim, eps, norm, inverse):
    from kyojin_core.ext import portable_glue
    T, x2 = x.shape[0], x.contiguous()
    if _HIP and head_dim >= 512 and T > 192 and n_head % 8 == 0:
        y = torch.empty_like(x2)
        _rope_k3[(T, n_head // 8)](x2, pos.contiguous(), freqs, y, head_dim, rope_dim, eps, n_head, NORM=bool(norm), INV=bool(inverse),
                                   BL=_p2(head_dim - rope_dim), R2=rope_dim // 2, HB=8, num_warps=4)
        return y
    return portable_glue.rope_head_norm(x2, pos, freqs, n_head=n_head, rope_dim=rope_dim, eps=eps, norm=norm, inverse=inverse)


# ------------------------------------------------------------------ vha_postmix: out[t, h, :] = sum_g mix[h, g] o[t, g, :], mix = I + V U^T (cached)
@triton.jit
def _vha_k(o_ptr, m_ptr, y_ptr, D, H: tl.constexpr, BD: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    h = tl.arange(0, H)
    g = tl.arange(0, H)
    d = c * BD + tl.arange(0, BD)
    m = tl.load(m_ptr + h[:, None] * H + g[None, :])
    o = tl.load(o_ptr + t * H * D + g[:, None] * D + d[None, :], mask=d[None, :] < D, other=0.0)
    acc = tl.dot(m, o, input_precision="ieee")
    tl.store(y_ptr + t * H * D + h[:, None] * D + d[None, :], acc.to(y_ptr.dtype.element_ty), mask=d[None, :] < D)


def mix_heads(mix, o):
    """mix [H, H] x heads o [T, H, D] of the same 16-bit dtype, H a power of two in 16..128; None outside (fp32: the ieee dot loses to torch)"""
    T, H, D = o.shape
    if not (16 <= H <= 128 and H & (H - 1) == 0 and o.dtype in (torch.float16, torch.bfloat16)):
        return None
    o = o.contiguous()
    y = torch.empty_like(o)
    bd = min(512 if T >= 256 else 256, _p2(D))     # box (gfx1151, H64): tile 128 / 4 warps ran 34-49 GB/s (5.9 ms at T2048 D512); 16 warps + a 256 (T<256) / 512 tile 190-270 GB/s, same bits
    _vha_k[(T, triton.cdiv(D, bd))](o, mix.contiguous(), y, D, H=H, BD=bd, num_warps=16)
    return y


# ------------------------------------------------------------------ group_linear: y[t, g, r] = sum_k x[t, g, k] w[g, r, k]; weight read in place (fp8 e4m3fn decoded by bit ops)
@triton.jit
def _glin_k(x_ptr, w_ptr, y_ptr, sc_ptr, SK, T, K, R, FP8: tl.constexpr, SCALED: tl.constexpr, F32: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    g = tl.program_id(2)
    G = tl.num_programs(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    xb = x_ptr + m[:, None].to(tl.int64) * (G * K) + g * K
    wb = w_ptr + (g * R + n[None, :]).to(tl.int64) * K
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(xb + k[None, :], mask=(m[:, None] < T) & (k[None, :] < K), other=0.0)
        w = tl.load(wb + k[:, None], mask=(n[None, :] < R) & (k[:, None] < K), other=0)
        if FP8:
            wf = _fp8(w)
            if SCALED:                            # block-scaled fp8 (128 x 128 grid, BK == 128): w * scale in fp32 then rounded to the activation dtype, as the reference dequant
                sv = tl.load(sc_ptr + ((g * R + n) // 128) * SK + k0 // 128, mask=n < R, other=0.0)
                wf = wf * sv[None, :]
            w = wf.to(tl.float16 if F32 else a.dtype)
        else:
            w = w.to(tl.float16 if F32 else a.dtype)
        if F32:                                   # fp32 activations on tensor cores: hi + lo fp16 split (weights are exact in fp16), fp32 accumulation
            ah = a.to(tl.float16)
            al = (a - ah.to(tl.float32)).to(tl.float16)
            acc = tl.dot(ah, w, acc)
            acc = tl.dot(al, w, acc)
        else:
            acc = tl.dot(a, w, acc)
    tl.store(y_ptr + m[:, None].to(tl.int64) * (G * R) + g * R + n[None, :], acc.to(y_ptr.dtype.element_ty), mask=(m[:, None] < T) & (n[None, :] < R))


def group_linear_ok(x, groups, weight):
    sc = getattr(weight, "fp8_scale", None)
    if sc is not None:                                         # block-scaled fp8 (o_a): 128 x 128 scale grid applied in the tile (decode rows take gemv_triton first); any T
        return (weight.dtype == getattr(torch, "float8_e4m3fn", None) and sc.dim() == 2 and weight.dim() == 2 and weight.shape[0] % groups == 0
                and x.dtype in (torch.float32, torch.float16, torch.bfloat16) and x.shape[-1] == groups * weight.shape[1] and weight.shape[1] % 128 == 0
                and sc.shape[0] == -(-weight.shape[0] // 128) and sc.shape[1] == weight.shape[1] // 128 and sc.dtype == torch.float32)
    fp8 = weight.dtype == getattr(torch, "float8_e4m3fn", None)
    wok = fp8 or weight.dtype == torch.float16 or (weight.dtype == torch.bfloat16 and x.dtype != torch.float32)     # f32 x: the hi / lo split needs fp16-exact weights
    return (x.dtype in (torch.float32, torch.float16, torch.bfloat16) and wok and x.shape[0] <= 16
            and weight.dim() == 2 and weight.shape[0] % groups == 0 and x.shape[-1] == groups * weight.shape[1])


def group_linear(x, *, groups, weight):
    T = x.shape[0]
    R = weight.shape[0] // groups
    K = weight.shape[1]
    fp8 = weight.dtype == getattr(torch, "float8_e4m3fn", None)
    w = weight.contiguous()
    if fp8:
        w = w.view(torch.uint8)
    x2 = x.contiguous()
    y = torch.empty(T, groups * R, dtype=x.dtype, device=x.device)
    bm = 16 if T <= 16 else 64
    bn = 32 if T <= 16 else 64
    f32 = x.dtype == torch.float32
    bk = 128
    sc = getattr(weight, "fp8_scale", None)
    scaled = sc is not None
    scc = sc.contiguous() if scaled else x2
    _glin_k[(triton.cdiv(T, bm), triton.cdiv(R, bn), groups)](x2, w, y, scc, sc.shape[1] if scaled else 1, T, K, R, FP8=fp8, SCALED=scaled, F32=f32, BM=bm, BN=bn, BK=bk, num_warps=4 if bm == 16 else 8)
    return y


# ------------------------------------------------------------------ hyper_head tail: rms(sum_i pre[i] x[i]) * norm  (x [T, hc, D])
@triton.jit
def _hh_k(x_ptr, pre_ptr, nw_ptr, y_ptr, D, eps, HC: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(HC):
        p = tl.load(pre_ptr + t * HC + i).to(tl.float32)
        acc += p * tl.load(x_ptr + (t * HC + i) * D + j, mask=j < D, other=0.0).to(tl.float32)
    ms = tl.sum(acc * acc, axis=0) / D
    y = acc * tl.rsqrt(ms + eps) * tl.load(nw_ptr + j, mask=j < D, other=1.0).to(tl.float32)
    tl.store(y_ptr + t * D + j, y.to(y_ptr.dtype.element_ty), mask=j < D)


def hyper_head_tail(x, pre, norm, eps):
    T, hc, D = x.shape
    odt = torch.promote_types(torch.promote_types(x.dtype, pre.dtype), norm.dtype)
    y = torch.empty(T, D, dtype=odt, device=x.device)
    blk = _p2(D)
    _hh_k[(T,)](x.contiguous(), pre.contiguous(), norm, y, D, eps, HC=hc, BLOCK=blk, num_warps=_warps(blk))
    return y


# ------------------------------------------------------------------ lm_head epilogue: [T, Vp] any float -> [T, V] fp32 (+ softcap * tanh(y / softcap))
@triton.jit
def _cap_k(y_ptr, o_ptr, Vp, V, cap, CAP: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    j = c * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(y_ptr + t * Vp + j, mask=j < V, other=0.0).to(tl.float32)
    if CAP:
        z = tl.minimum(tl.maximum(y / cap, -20.0), 20.0)
        e = tl.exp(2.0 * z)
        y = cap * (e - 1.0) / (e + 1.0)
    tl.store(o_ptr + t * V + j, y, mask=j < V)


def head_epilogue(y, vocab, softcap):
    T, Vp = y.shape
    V = min(vocab, Vp)
    out = torch.empty(T, V, dtype=torch.float32, device=y.device)
    _cap_k[(T, triton.cdiv(V, 4096))](y.contiguous(), out, Vp, V, float(softcap or 1.0), CAP=bool(softcap), BLOCK=4096, num_warps=8)
    return out


# ------------------------------------------------------------------ PLE n-gram tail (prefill): out = x + gv + silu(causal dilated depthwise conv over [hist; nv])
@triton.jit
def _ple_conv_tail_k(x_ptr, gv_ptr, nv_ptr, h_ptr, w_ptr, y_ptr, T, C, ST, DIL, K: tl.constexpr, BC: tl.constexpr, BT: tl.constexpr):
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    t0 = tl.program_id(1) * BT
    mc = c < C
    C64 = tl.cast(C, tl.int64)
    for i in range(BT):
        t = t0 + i
        if t < T:
            acc = tl.zeros((BC,), dtype=tl.float32)
            for j in tl.static_range(K):
                r = t + j * DIL                                  # row of seq = [hist (ST rows); nv]
                w = tl.load(w_ptr + c * K + j, mask=mc, other=0.0).to(tl.float32)
                if r < ST:
                    v = tl.load(h_ptr + r * C64 + c, mask=mc, other=0.0).to(tl.float32)
                else:
                    v = tl.load(nv_ptr + (r - ST) * C64 + c, mask=mc, other=0.0).to(tl.float32)
                acc += w * v
            o = t * C64 + c
            xv = tl.load(x_ptr + o, mask=mc, other=0.0).to(tl.float32)
            gv = tl.load(gv_ptr + o, mask=mc, other=0.0).to(tl.float32)
            tl.store(y_ptr + o, (xv + gv + acc / (1.0 + tl.exp(-acc))).to(y_ptr.dtype.element_ty), mask=mc)


def ple_conv_tail(x, gv, nv, hist, w, dil):
    """x [T, C] (the stream rows), gv / nv [T, C], hist [ST, C] = the conv state before this chunk, w [C, K]: x + gv + silu(conv_dil([hist; nv]))
    in x's dtype (fp32 math). hist is not written."""
    T, C = nv.shape
    K = w.shape[1]
    ST = hist.shape[0]
    assert ST == (K - 1) * dil and x.shape == gv.shape == (T, C)
    xc, gc, nc, hc, wc = x.contiguous(), gv.contiguous(), nv.contiguous(), hist.contiguous(), w.contiguous()
    y = torch.empty((T, C), dtype=x.dtype, device=x.device)
    _ple_conv_tail_k[(triton.cdiv(C, 256), triton.cdiv(T, 32))](xc, gc, nc, hc, wc, y, T, C, ST, int(dil), K=K, BC=256, BT=32, num_warps=4)
    return y


# ------------------------------------------------------------------ PLE mul1 trellis rows: int16 [R, 1 + W] (fp16 scale + W words) -> fp32 [R, row_dim]
@triton.jit
def _ple_trellis_k(p_ptr, cb_ptr, hb_ptr, y_ptr, NH, PW, RD: tl.constexpr, KB: tl.constexpr, BR: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BR)
    mi = i < RD
    base = p_ptr + r * PW
    acc = tl.zeros((BR,), dtype=tl.int32)
    for m in tl.static_range(16):
        b = ((i - m // KB + RD) % RD) * KB + m % KB            # source bit of output i, trellis bit m (the reference's src_b)
        w = tl.load(base + 1 + b // 16, mask=mi, other=0).to(tl.int32) & 0xFFFF
        acc |= ((w >> (b % 16)) & 1) << m
    sc = tl.load(base).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    v = tl.load(cb_ptr + acc, mask=mi, other=0.0).to(tl.float32)
    hb = tl.load(hb_ptr + (r % NH) * RD + i, mask=mi, other=0.0)
    tl.store(y_ptr + r * RD + i, v * sc + hb, mask=mi)


def ple_trellis_rows(packed, cb, hb, n_heads, row_dim):
    """packed int16 [R, 1 + W] (R = T * n_heads, column 0 = the fp16 row scale bits, then W uint16 words of row_dim * K trellis bits), cb fp16 [65536]
    codebook, hb fp32 [n_heads * row_dim] head bias -> fp32 [R, row_dim] (cb[bits] * scale + bias)"""
    R, PW = packed.shape
    K = (PW - 1) * 16 // row_dim
    y = torch.empty((R, row_dim), dtype=torch.float32, device=packed.device)
    _ple_trellis_k[(R,)](packed.contiguous(), cb.contiguous(), hb.reshape(-1).contiguous().float(), y, int(n_heads), PW, RD=row_dim, KB=K,
                         BR=_p2(row_dim), num_warps=4)
    return y
