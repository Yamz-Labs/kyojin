"""Small fused glue ops for the common CUDA backend (device-neutral Triton): one launch instead of a chain of torch elementwise / cast kernels.
Every op keeps the rounding points of the torch chain it replaces (fp32 math, the same fp16 / bf16 casts); where the torch chain rounds a product
before an add, the CUDA build uses mul.rn (no fma contraction) so the result is bit-identical; reductions (norm mean, attention, gemv) differ
from the torch kernels only in summation order."""

import torch
import triton
import triton.language as tl

from kyojin_core.graph.poshint import host_bounds

_IS_CUDA = torch.version.hip is None


@triton.jit
def _mul(a, b, RN: tl.constexpr):
    """a * b rounded on its own (no fma contraction with a following add) on CUDA; plain multiply elsewhere"""
    if RN:
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)
    else:
        return a * b


# ---------------------------------------------------------------------------------------------------------------- CUDA math library twins (bit-exact vs nvcc code)
if _IS_CUDA:
    from triton.language.extra.cuda import libdevice as _ld

    @triton.jit
    def _fexp(x):
        return _ld.fast_expf(x)                                            # __expf (the served fused_op_2 uses it)

    @triton.jit
    def _log1p(x):
        return _ld.log1p(x)

    @triton.jit
    def _aexp(x):
        return _ld.exp(x)                                                  # expf (accurate), what std::exp compiles to in torch kernels

    @triton.jit
    def _div(a, b):
        return _ld.div_rn(a, b)
else:
    @triton.jit
    def _fexp(x):
        return tl.exp(x)

    @triton.jit
    def _log1p(x):
        return tl.log(1.0 + x)

    @triton.jit
    def _aexp(x):
        return tl.exp(x)

    @triton.jit
    def _div(a, b):
        return a / b


# ---------------------------------------------------------------------------------------------------------------- rope (neox, first `dims` of each head): ext.portable_glue.rope_pos
_CS = {}
_FLOOR = [1 << 17]                                                     # positions every table covers (raised by reserve_positions)


def reserve_positions(n):
    """size every rope table for positions < n NOW, and every later one at creation. A CUDA graph captures the table's pointer: a table
    grown after the capture (a long prefill reallocates it) left the captured steps reading the old 128K table past its end (Q27 RTX at
    244K: garbage / NaN logits in graph mode, eager right). graph_decode.reserve calls this before the graphs are captured."""
    n = int(n)
    if n <= _FLOOR[0]:
        return
    _FLOOR[0] = n
    for (dims, base, dev) in list(_CS):
        rope_table(dims, base, n, torch.device(dev))                   # grows by doubling: a step-by-step floor never reallocates per token


def table_key():
    """(rows, pointer) of every rope table: part of the captured-graph key (graph_decode._state_caps), so a regrown table recaptures"""
    return tuple((k, int(t.shape[0]), int(t.data_ptr())) for k, t in sorted(_CS.items(), key=lambda kv: str(kv[0])))


def rope_table(dims, base, n, device):
    """cos / sin table [n, dims] fp32 = [cos | sin] per position, computed exactly as the torch reference (fp64 angle, cos / sin, -> fp32)"""
    k = (dims, float(base), str(device))
    t = _CS.get(k)
    if t is None or t.shape[0] < n:
        n = max(n, _FLOOR[0], 0 if t is None else 2 * t.shape[0])
        th = torch.arange(n, device=device).double()[:, None] * (base ** (-2.0 * torch.arange(dims // 2, dtype=torch.float64, device=device) / dims))[None, :]
        t = _CS[k] = torch.cat([th.cos().float(), th.sin().float()], 1).contiguous()
    return t


def _rope_need(pos, T: int) -> int:
    if T <= 1 or torch.cuda.is_current_stream_capturing():
        return 0
    lo, hi = host_bounds(pos)
    if lo < 0:
        raise ValueError(f"negative rope position {lo}")
    return hi + 1


def rope_neox_first(x, pos, dims, base, head_dim):
    """x [T, H*hd] fp32: rotate the first `dims` features of each head (neox halves) at positions pos [T]; the rest passes through.
    The table covers 128K positions (grown on a prefill that goes past it; a T == 1 call never syncs: the host sizes it first, graph_decode.ensure_positions)"""
    T = x.shape[0]
    x = x.float().contiguous()
    H = x.shape[1] // head_dim
    need = _rope_need(pos, T)
    cs = rope_table(dims, base, need, x.device)
    from kyojin_core.ext import portable_glue
    return portable_glue.rope_pos(x, pos, cs, H, dims)


# ---------------------------------------------------------------------------------------------------------------- per-head rmsnorm
@triton.jit
def _hnorm_k(x_ptr, w_ptr, y_ptr, eps, HD: tl.constexpr, RN: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, HD)
    x = tl.load(x_ptr + r * HD + d).to(tl.float32)
    ms = tl.sum(x * x, 0) * (1.0 / HD)
    y = _mul(x, tl.rsqrt(ms + eps), RN)
    tl.store(y_ptr + r * HD + d, _mul(y, tl.load(w_ptr + d), RN))


def head_rmsnorm(x, w, eps):
    """x [..., H*hd] fp32 / fp16 / bf16 (read as fp32, like x.float()), w [hd] fp32: (x * rsqrt(mean(x^2) + eps)) * w per head -> fp32"""
    sh = x.shape
    hd = w.shape[-1]
    x = x.contiguous()
    y = torch.empty(sh, dtype=torch.float32, device=x.device)
    _hnorm_k[(x.numel() // hd,)](x, w, y, float(eps), HD=hd, RN=_IS_CUDA)
    return y


@triton.jit
def _mul_rn(a, b, RN: tl.constexpr):
    """a * b rounded on its own on both cards, as gpu_mul_rn of ext/csrc/gpu_port.h"""
    if RN:
        return _mul(a, b, RN)
    else:
        return tl.inline_asm_elementwise("v_mul_f32_e64 $0, $1, $2", "=v,v,v", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _qk_norm_rope_k(q_ptr, k_ptr, wq_ptr, wk_ptr, pos_ptr, cs_ptr, yq_ptr, yk_ptr, eps, HQ, HK, HD: tl.constexpr, RN: tl.constexpr, N16: tl.constexpr):
    """one program per (head, row), the q heads then the k heads: _hnorm_k, then portable_rope_pos over the whole head, the same rounding points.
    N16: the norms go through fp16, as the 16-bit stream of the executor stores them between the two nodes"""
    HALF: tl.constexpr = HD // 2
    h, r = tl.program_id(0), tl.program_id(1).to(tl.int64)
    d, i = tl.arange(0, HD), tl.arange(0, HALF)
    if h < HQ:
        at = (r * HQ + h) * HD
        x = tl.load(q_ptr + at + d).to(tl.float32)
        x0, x1 = tl.load(q_ptr + at + i).to(tl.float32), tl.load(q_ptr + at + HALF + i).to(tl.float32)
        w0, w1 = tl.load(wq_ptr + i), tl.load(wq_ptr + HALF + i)
    else:
        at = (r * HK + h - HQ) * HD
        x = tl.load(k_ptr + at + d).to(tl.float32)
        x0, x1 = tl.load(k_ptr + at + i).to(tl.float32), tl.load(k_ptr + at + HALF + i).to(tl.float32)
        w0, w1 = tl.load(wk_ptr + i), tl.load(wk_ptr + HALF + i)
    n = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / HD) + eps)
    t0, t1 = _mul_rn(_mul(x0, n, RN), w0, RN), _mul_rn(_mul(x1, n, RN), w1, RN)      # opaque on AMD: v_fma_mixlo_f16 would skip the fp32 rounding before the fp16 one
    if N16:
        t0, t1 = t0.to(tl.float16).to(tl.float32), t1.to(tl.float16).to(tl.float32)
    row = tl.load(pos_ptr + r).to(tl.int64) * HD
    c, s = tl.load(cs_ptr + row + i), tl.load(cs_ptr + row + HALF + i)
    a = _mul_rn(t0, c, RN) - _mul_rn(t1, s, RN)
    b = _mul_rn(t0, s, RN) + _mul_rn(t1, c, RN)
    if h < HQ:
        tl.store(yq_ptr + at + i, a)
        tl.store(yq_ptr + at + HALF + i, b)
    else:
        tl.store(yk_ptr + at + i, a)
        tl.store(yk_ptr + at + HALF + i, b)


def qk_norm_rope(q, k, wq, wk, pos, eps, base, head_dim, norm16=False):
    """q [T, H * hd], k [T, KV * hd] of one dtype: head_rmsnorm (norm16: rounded to fp16) then rope_neox_first over the whole head of both, in one launch -> fp32 q, k"""
    T, dev = q.shape[0], q.device
    q, k = q.contiguous(), k.contiguous()
    HQ, HK = q.shape[1] // head_dim, k.shape[1] // head_dim
    need = _rope_need(pos, T)
    cs = rope_table(head_dim, base, need, dev)
    yq, yk = (torch.empty(t.shape, dtype=torch.float32, device=dev) for t in (q, k))
    _qk_norm_rope_k[(HQ + HK, T)](q, k, wq, wk, pos, cs, yq, yk, float(eps), HQ, HK, HD=head_dim, RN=_IS_CUDA, N16=bool(norm16))
    return yq, yk


# ---------------------------------------------------------------------------------------------------------------- decode attention (T == 1, static KV)
# Device-neutral implementations live in kyojin_core.backends.triton_gqa (shared with ROCm); re-export here for CUDA callers.
from kyojin_core.backends.triton_gqa import (  # noqa: E402,F401
    attn_decode_static,
    attn_split_for,
)


# ---------------------------------------------------------------------------------------------------------------- sigmoid gate
@triton.jit
def _sat16(y):
    """fp16, saturated as the cast a product makes of its own fp32 rows"""
    return tl.minimum(tl.maximum(y, -65504.0), 65504.0).to(tl.float16)


@triton.jit
def _sgate_k(x_ptr, g_ptr, y_ptr, y16_ptr, n, BLOCK: tl.constexpr, SIDE: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    x = tl.load(x_ptr + i, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + i, mask=m, other=0.0)
    sg = _div(1.0, 1.0 + _aexp(-g.to(tl.float32))).to(g.dtype).to(tl.float32)   # torch sigmoid: 1 / (1 + expf(-x)) in fp32, rounded to g's dtype
    y = x * sg
    tl.store(y_ptr + i, y.to(y_ptr.dtype.element_ty), mask=m)
    if SIDE:
        tl.store(y16_ptr + i, _sat16(y), mask=m)


# BACKEND-ONLY: round_sigmoid=True gate that also writes the fp16 copy the o_proj reads; max abs diff vs block_math.sigmoid_gate(round_sigmoid=True) 0.0 (fp32 x, [T, 4096]), speedup for the gate alone (fp32 g / bf16 g) T 1: 0.66x / 1.20x, T 8: 0.65x / 1.19x, T 512: 1.46x / 2.65x, RTX 3090; the fp16 cast launch it saves is not counted
def sigmoid_gate(x, g):
    """x * sigmoid(g) with torch's rounding points (sigmoid rounded to g's dtype), in x's dtype. Returns (y, its fp16 copy for the next linear: fp32 x only, else None)"""
    x, g = x.contiguous(), g.contiguous()
    side = x.dtype == torch.float32
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    y16 = torch.empty(x.shape, dtype=torch.float16, device=x.device) if side else None
    n = x.numel()
    _sgate_k[(triton.cdiv(n, 1024),)](x, g, y, y16 if side else y, n, BLOCK=1024, SIDE=side)
    return y, y16


# ---------------------------------------------------------------------------------------------------------------- small fp16 gemv, two fp32 outputs
# ---------------------------------------------------------------------------------------------------------------- rmsnorm with an fp16 side output
# 16 warps (was 4): one program owns a whole decode row, more warps = more loads in flight; RTX 3090 C 5120: add_rmsw2 5.1 -> 4.0 us,
# rmsw2 3.7 -> 2.9 us. The sum order differs from 4 warps (fp32 ulp); Q27 teacher-forced decode vs an fp64-norm reference: KL 5.41e-4 at
# 16 warps vs 5.36e-4 at 4 warps (same distance: that decode is ulp-sensitive, tools/decode_kl.py DKL_EXACT_RMS). 16 warps = -0.13 ms/token but 16-prompt Q27 spec acceptance 0.492 vs 0.511 (-2.3% tok/s): back to 4 (tools/bench_add_rmsw2.py sweeps it).
_RMS_WARPS = 4
@triton.jit
def _rmsw2_k(X, W, OUT, OUT16, C, eps, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < C
    x = tl.load(X + t * C + c, mask=m, other=0.0).to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / C + eps)
    y = y * tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    tl.store(OUT + t * C + c, y, mask=m)
    tl.debug_barrier()                                                     # the fp16 copy is cast from a reload (an fp16 store fed by y changes the reduction
    c2 = tl.arange(0, BLOCK)                                               # layout further); the order can still differ from rmsw by an ulp
    y2 = tl.load(OUT + t * C + c2, mask=c2 < C, other=0.0)
    tl.store(OUT16 + t * C + c2, _sat16(y2), mask=c2 < C)


def rmsw2(x, w, eps, num_warps=_RMS_WARPS):
    """weighted rms norm that also writes the fp16 copy the next linear reads. Within 1 fp32 ulp of the portable rmsnorm core
    (reduction order; RTX 3090, C 2048 T 1), tests/backends/test_cuda_add_norm_half.py.
    x [T, C] fp16 / bf16 / fp32, w [C] fp32 -> (y fp32, y fp16); a lower-precision x is widened in the kernel (no cast launch)"""
    x = x.contiguous()
    T, C = x.shape
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    y16 = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    _rmsw2_k[(T,)](x, w, y, y16, C, float(eps), BLOCK=triton.next_power_of_2(C), num_warps=int(num_warps))
    return y, y16


# ---------------------------------------------------------------------------------------------------------------- residual add + the next rmsnorm
@triton.jit
def _add_rmsw2_k(A, B, R, W, OUT, OUT16, C, eps, BLOCK: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < C
    r = tl.load(A + t * C + c, mask=m, other=0.0).to(tl.float32) + tl.load(B + t * C + c, mask=m, other=0.0).to(tl.float32)
    w = tl.load(W + c, mask=m, other=0.0)
    tl.store(R + t * C + c, r, mask=m)
    y = r * tl.rsqrt(tl.sum(r * r, 0) / C + eps)                           # one pass in registers: same block layout and reduction tree as _rmsw2_k on a reload of the sum
    y = y * w                                                              # (bit-identical at the same warp count; other counts change the tree)
    tl.store(OUT + t * C + c, y, mask=m)
    tl.store(OUT16 + t * C + c, _sat16(y), mask=m)


def add_rmsw2(a, b, w, eps, num_warps=_RMS_WARPS):
    """r = a + b (fp32, exact torch promotion) and rmsw2(r, w, eps) in one launch. a [T, C] fp32, b [T, C] fp16 / bf16 / fp32 -> (r, y fp32, y fp16)"""
    a, b = a.contiguous(), b.contiguous()
    T, C = a.shape
    r = torch.empty(a.shape, dtype=torch.float32, device=a.device)
    y = torch.empty_like(r)
    y16 = torch.empty(a.shape, dtype=torch.float16, device=a.device)
    _add_rmsw2_k[(T,)](a, b, r, w, y, y16, C, float(eps), BLOCK=triton.next_power_of_2(C), num_warps=int(num_warps))
    return r, y, y16


# ---------------------------------------------------------------------------------------------------------------- 16-bit residual stream: rmsnorm (+ the add before it) stored in fp16
@triton.jit
def _rms16_k(A, B, R, V, W, OUT16, C, eps_b, eps, BLOCK: tl.constexpr, ADD: tl.constexpr, POST: tl.constexpr, WIDE: tl.constexpr):
    t = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < C
    x = tl.load(A + t * C + c, mask=m, other=0.0).to(tl.float32)
    if ADD:
        b = tl.load(B + t * C + c, mask=m, other=0.0).to(tl.float32)
        if POST:                                                                  # rounded as its own launch stores it
            b = _sat16(b * tl.rsqrt(tl.sum(b * b, 0) / C + eps_b) * tl.load(V + c, mask=m, other=0.0)).to(tl.float32)
        x = x + b
        if WIDE:
            tl.store(R + t * C + c, x, mask=m)
        else:
            h = _sat16(x)                                                         # the stored residual: the norm reads it rounded, as the next layer does
            tl.store(R + t * C + c, h, mask=m)
            x = h.to(tl.float32)
    y = x * tl.rsqrt(tl.sum(x * x, 0) / C + eps)
    tl.store(OUT16 + t * C + c, _sat16(y * tl.load(W + c, mask=m, other=0.0)), mask=m)


def rms16(x, w, eps, b=None, post=None, num_warps=_RMS_WARPS):
    """weighted rms norm of fp16 or fp32 rows stored straight in fp16 (no fp32 temporary, no cast launch); with b [T, C] fp16 the residual r = x + b in the
    dtype of x (fp16: saturating) and its norm in one launch; with post = (v, eps_b) too, r = x + rms norm of b: the bits of the launches run apart.
    w, v [C] fp32 -> (r | None, y fp16)"""
    x = x.contiguous()
    T, C = x.shape
    y = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    r = None
    if b is not None:
        b, r = b.contiguous(), torch.empty_like(x)
    v, eps_b = post or (w, 0.0)
    _rms16_k[(T,)](x, x if b is None else b, y if r is None else r, v, w, y, C, float(eps_b), float(eps), BLOCK=triton.next_power_of_2(C), ADD=b is not None,
                   POST=post is not None, WIDE=x.dtype == torch.float32, num_warps=int(num_warps))
    return r, y


@triton.jit
def _cast_pair(i, a_ptr, b_ptr, ya_ptr, yb_ptr, na, nb):
    """elements i of the concatenation [a, b], each written to bf16 (round to nearest even as torch)"""
    ma = i < na
    tl.store(ya_ptr + i, tl.load(a_ptr + i, mask=ma, other=0.0).to(tl.float32).to(tl.bfloat16), mask=ma)
    j = i - na
    mb = (j >= 0) & (j < nb)
    tl.store(yb_ptr + j, tl.load(b_ptr + j, mask=mb, other=0.0).to(tl.float32).to(tl.bfloat16), mask=mb)


@triton.jit
def _cast2_k(a_ptr, b_ptr, ya_ptr, yb_ptr, na, nb, BLOCK: tl.constexpr):
    _cast_pair(tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK), a_ptr, b_ptr, ya_ptr, yb_ptr, na, nb)


@triton.jit
def _gdn_g(y, dtb_ptr, alog_ptr, h):
    x = y + tl.load(dtb_ptr + h).to(tl.float32)
    sp = tl.where(x > 20.0, x, _log1p(_fexp(x)))
    return -sp * _fexp(tl.load(alog_ptr + h).to(tl.float32))


@triton.jit
def _gdn_ba_k(x_ptr, w_ptr, dtb_ptr, alog_ptr, beta_ptr, g_ptr, a_ptr, b_ptr, ya_ptr, yb_ptr, T, N, N0, beta_scale, na, nb,
              K: tl.constexpr, BK: tl.constexpr, TP: tl.constexpr, CB: tl.constexpr):
    r = tl.program_id(0)
    if r < N:                                                              # one weight row, up to 16 input rows (the second grid axis: the next 16)
        t = tl.program_id(1) * TP + tl.arange(0, TP)
        tm = t < T
        acc = tl.zeros([TP, BK], tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            xv = tl.load(x_ptr + t[:, None].to(tl.int64) * K + kk[None, :], mask=tm[:, None], other=0.0).to(tl.float32)
            acc += xv * tl.load(w_ptr + r.to(tl.int64) * K + kk).to(tl.float32)[None, :]
        y = tl.sum(acc, 1).to(tl.float16).to(tl.float32)                   # the fp16 b / a linear output, then .float()
        if r < N0:                                                         # the served gated_delta_net_fused_op_2 element (same ops and rounding)
            beta = _div(1.0, 1.0 + _fexp(-y)) * beta_scale
            tl.store(beta_ptr + t * N0 + r, beta.to(tl.bfloat16), mask=tm)
        else:
            tl.store(g_ptr + t * (N - N0) + r - N0, _gdn_g(y, dtb_ptr, alog_ptr, r - N0), mask=tm)
    else:
        if CB > 0:                                                         # programs past the weight rows: _cast2_k blocks (a then b -> bf16)
            _cast_pair((r - N).to(tl.int64) * CB + tl.arange(0, CB), a_ptr, b_ptr, ya_ptr, yb_ptr, na, nb)


def gdn_ba_gate(x, w, n0, dt_bias, a_log, beta_scale=1.0, cast=None):
    """b = x @ Wb.T, a = x @ Wa.T (fp16 linears, w = [Wb; Wa]) then beta = sigmoid(b) * scale (bf16), g = -softplus(a + dt_bias) * exp(a_log)
    (fp32): the b / a linears + gated_delta_net_fused_op_2 in one launch. x [K] or [T, K] fp16 (a spec verify, the users of a batched step), same bits per row.
    Returns (beta [.., n0], g [.., n1]); cast = (a, b) adds cast2_bf16(a, b) to the launch and its two outputs to the result."""
    N, K = w.shape
    lead = x.shape[:-1]
    T = x.numel() // K
    beta = torch.empty(*lead, n0, dtype=torch.bfloat16, device=x.device)
    g = torch.empty(*lead, N - n0, dtype=torch.float32, device=x.device)
    a, b = (t.contiguous() for t in cast) if cast else (None, None)
    ya, yb = (torch.empty(t.shape, dtype=torch.bfloat16, device=t.device) for t in (a, b)) if cast else (None, None)
    na, nb = (a.numel(), b.numel()) if cast else (0, 0)
    TP = min(16, triton.next_power_of_2(T))
    assert cast is None or T <= TP, "gdn_ba_gate: the casts ride with up to 16 rows"
    _gdn_ba_k[(N + triton.cdiv(na + nb, 2048), triton.cdiv(T, TP))](x.contiguous(), w, dt_bias, a_log, beta, g, a, b, ya, yb, T, N, n0, float(beta_scale), na, nb,
                                                 K=K, BK=1024, TP=TP, CB=2048 if cast else 0)
    return (beta, g, ya, yb) if cast else (beta, g)


# ---------------------------------------------------------------------------------------------------------------- per-head [a | b] split
@triton.jit
def _split_k(x_ptr, a_ptr, b_ptr, H, HD: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)                                      # row t * H + h
    d = tl.arange(0, HD)
    tl.store(a_ptr + r * HD + d, tl.load(x_ptr + r * 2 * HD + d))
    tl.store(b_ptr + r * HD + d, tl.load(x_ptr + r * 2 * HD + HD + d))


def split_halves(x, n_head, head_dim):
    """x [T, H * 2 * hd] (per head [a | b]) -> a, b [T, H * hd] contiguous copies in one launch"""
    x = x.contiguous()
    T = x.shape[0]
    a = torch.empty(T, n_head * head_dim, dtype=x.dtype, device=x.device)
    b = torch.empty_like(a)
    _split_k[(T * n_head,)](x, a, b, n_head, HD=head_dim)
    return a, b


from kyojin_core.backends.triton_gqa import (  # noqa: E402,F401
    attn_static_splitk,
)


# ---------------------------------------------------------------------------------------------------------------- two casts to bf16 in one launch
def cast2_bf16(a, b):
    """a.to(bf16), b.to(bf16) (contiguous, round to nearest even as torch) in one launch"""
    a, b = a.contiguous(), b.contiguous()
    ya = torch.empty(a.shape, dtype=torch.bfloat16, device=a.device)
    yb = torch.empty(b.shape, dtype=torch.bfloat16, device=b.device)
    na, nb = a.numel(), b.numel()
    _cast2_k[(triton.cdiv(na + nb, 2048),)](a, b, ya, yb, na, nb, BLOCK=2048)
    return ya, yb


@triton.jit
def _cast2t_k(a_ptr, b_ptr, ya_ptr, yb_ptr, T, C, na, nb, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ma = i < na                                                         # i = the [B, C, T] output index; read a [B, T, C] at (bb, t, c)
    bb = i // (C * T)
    r = i - bb * (C * T)
    c = r // T
    t = r - c * T
    tl.store(ya_ptr + i, tl.load(a_ptr + bb * (T * C) + t * C + c, mask=ma, other=0.0).to(tl.float32).to(tl.bfloat16), mask=ma)
    j = i - na
    mb = (j >= 0) & (j < nb)
    tl.store(yb_ptr + j, tl.load(b_ptr + j, mask=mb, other=0.0).to(tl.float32).to(tl.bfloat16), mask=mb)


def cast2t_bf16(a, b):
    """a [B, T, C] -> a.transpose(1, 2).to(bf16) as a CONTIGUOUS [B, C, T], and b.to(bf16) (contiguous), in one launch (round to nearest even
    as torch). The short-row conv input (contiguous bf16 [B, C, T], ext.gdn_fn.conv1d) and the gated-norm gate of a GDN layer: one pass
    instead of the cast + contiguous copies of the conv input and the gate cast (3 launches per layer per verify step)."""
    a, b = a.contiguous(), b.contiguous()
    B, T, C = a.shape
    ya = torch.empty((B, C, T), dtype=torch.bfloat16, device=a.device)
    yb = torch.empty(b.shape, dtype=torch.bfloat16, device=b.device)
    na, nb = a.numel(), b.numel()
    _cast2t_k[(triton.cdiv(na + nb, 1024),)](a, b, ya, yb, T, C, na, nb, BLOCK=1024)
    return ya, yb


@triton.jit(do_not_specialize=["T"])
def _gdn_gate_from_ba_k(ba_ptr, dtb_ptr, alog_ptr, beta_ptr, g_ptr, bscale, T,
                        HV: tl.constexpr, BH: tl.constexpr, BT: tl.constexpr):
    pid_t = tl.program_id(0)
    ot = pid_t * BT + tl.arange(0, BT)
    oh = tl.arange(0, BH)
    mt = ot < T
    mh = oh < HV
    m = mt[:, None] & mh[None, :]
    base = ot[:, None] * (2 * HV) + oh[None, :]
    b_val = tl.load(ba_ptr + base, mask=m, other=0.0).to(tl.float32)
    a_val = tl.load(ba_ptr + base + HV, mask=m, other=0.0).to(tl.float32)
    beta = (1.0 / (1.0 + _fexp(-b_val))) * bscale
    x = a_val + tl.load(dtb_ptr + oh, mask=mh, other=0.0).to(tl.float32)[None, :]
    sp = tl.where(x > 20.0, x, _log1p(_fexp(x)))
    g = -sp * _fexp(tl.load(alog_ptr + oh, mask=mh, other=0.0).to(tl.float32)[None, :])
    out_off = ot[:, None] * HV + oh[None, :]
    tl.store(beta_ptr + out_off, beta.to(tl.bfloat16), mask=m)
    tl.store(g_ptr + out_off, g, mask=m)


def gdn_gate_from_ba(ba, hv, dt_bias, a_log, beta_scale=1.0):
    """Compute GDN (beta [bf16], g [fp32]) directly from joint fp16 ba [..., 2*hv] projection without fp32 intermediate copies."""
    T = ba.numel() // (2 * hv)
    ba2 = ba.reshape(T, 2 * hv).contiguous()
    beta = torch.empty(T, hv, dtype=torch.bfloat16, device=ba.device)
    g = torch.empty(T, hv, dtype=torch.float32, device=ba.device)
    BH = triton.next_power_of_2(hv)
    BT = 32 if BH <= 64 else 16
    _gdn_gate_from_ba_k[(triton.cdiv(T, BT),)](
        ba2, dt_bias, a_log, beta, g, float(beta_scale), T, HV=hv, BH=BH, BT=BT, num_warps=4,
    )
    return beta.view(*ba.shape[:-1], hv), g.view(*ba.shape[:-1], hv)
