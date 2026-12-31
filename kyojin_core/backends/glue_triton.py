"""Triton kernels that fold the launch-bound GLUE of one decode step into single launches (HIP and CUDA, no CUDA-only calls). Keyed by shapes only.

  moe_combine   routed experts: weighted accumulation of every (token, expert) output, replaces per expert `where / index / mul / to / index_add_`
  situ          SiTU of the concatenated gate / up rows of all selected experts (one pass instead of ~9 elementwise launches per expert)
  seg_bounds    window / pool row ranges (lo, hi, phi) of the split-K attention, replaces ~15 tiny arange / clamp / cast launches
  mla_kv_prep   MLA decode: interleaved rope of the key tail + latent copy + append into the KV buffer (replaces rope_heads + cat + copy)

Callers: torch_ref.TorchRef.moe_experts, attn_kernels.AttnKernels. The torch paths stay as the reference.
Rounding: the combine kernel reproduces the reference exactly (product rounded to the output dtype, sequential accumulation in ascending expert order, each step
rounded to the output dtype); SiTU and rope compute in fp32 and round once (the reference rounds every primitive)."""
from __future__ import annotations

import torch

import triton
import triton.language as tl

from kyojin_core.backends import caps

MAX_FUSED_ROWS = 256         # decode / verify rows only: prefill is not launch-bound
FORCE = False                # tests: allow CPU tensors (the Triton shim runs the kernels)


def on(flag, *ts):
    """tensors must live on a GPU (cuda == hip for torch)"""
    return all(caps.on_accel(t) or FORCE for t in ts if torch.is_tensor(t))


# ------------------------------------------------------------------ routed experts
@triton.jit
def _combine_k(ys_ptr, w_ptr, tab_ptr, o_ptr, D, K, TK, BD: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BD + tl.arange(0, BD)
    m = c < D
    acc = tl.zeros([BD], dtype=tl.float32)
    for j in range(K):
        p = tl.load(tab_ptr + t * K + j).to(tl.int64)                  # row of ys (expert-sorted pair order), ascending expert id inside a token
        wi = tl.load(tab_ptr + TK + t * K + j)                          # t * K + slot
        y = tl.load(ys_ptr + p * D + c, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + wi).to(tl.float32)
        prod = (y * w).to(o_ptr.dtype.element_ty).to(tl.float32)        # (y * w).to(out.dtype)
        acc = (acc + prod).to(o_ptr.dtype.element_ty).to(tl.float32)     # index_add_ in the output dtype
    tl.store(o_ptr + t.to(tl.int64) * D + c, acc.to(o_ptr.dtype.element_ty), mask=m)


def moe_combine(ys, w, tab, T, K, out_dtype):
    """ys [P, D] expert-sorted pair outputs, w [T, K] weights, tab int32 [2, T, K] (ys row, flat weight index) -> out [T, D] (zeros + sum over the K pairs, in order)"""
    ys, w = ys.contiguous(), w.contiguous()
    D = ys.shape[-1]
    out = torch.empty(T, D, dtype=out_dtype, device=ys.device)
    BD = min(1024, triton.next_power_of_2(D))
    _combine_k[(T, triton.cdiv(D, BD))](ys, w, tab, out, D, K, T * K, BD=BD, num_warps=4)
    return out


# ------------------------------------------------------------------ SiTU
@triton.jit
def _tanh(x):
    e = tl.exp(-2.0 * tl.abs(x))
    r = (1.0 - e) / (1.0 + e)
    return tl.where(x < 0, -r, r)


@triton.jit
def _clip_l2(y, thr):
    """one row (held in registers) clipped to L2 norm thr: y * clamp(thr / (|y| + 1e-6), 0, 1)"""
    n = tl.sqrt(tl.sum(y * y, 0)) + 1e-6
    return y * tl.minimum(tl.maximum(thr / n, 0.0), 1.0)


@triton.jit
def _rms(x, n, eps):
    """one row of n channels (held in registers, masked lanes zero) over its rms: x * rsqrt(sum(x^2) / n + eps)"""
    return x * tl.rsqrt(tl.sum(x * x, 0) / n + eps)


@triton.jit
def _situ_k(g_ptr, u_ptr, o_ptr, N, beta, lb, LB: tl.constexpr, BLOCK: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    g = tl.load(g_ptr + o, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + o, mask=m, other=0.0).to(tl.float32)
    act = beta * _tanh(g / beta) * (1.0 / (1.0 + tl.exp(-g)))
    if LB:
        u = lb * _tanh(u / lb)
    tl.store(o_ptr + o, (act * u).to(o_ptr.dtype.element_ty), mask=m)


def situ(gate, up, beta, linear_beta, block=1024):
    """SiTU(gate) * clip(up) in one pass: beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) if lb > 0 else u). The routed experts' rows
    (block 1024) and the dense MLP (block 2048); gate / up of one shape, any row stride (made contiguous)."""
    gate, up = gate.contiguous(), up.contiguous()
    out = torch.empty_like(gate)
    N = gate.numel()
    _situ_k[(triton.cdiv(N, block),)](gate, up, out, N, float(beta), float(linear_beta), LB=linear_beta > 0, BLOCK=block, num_warps=4)
    return out


# ------------------------------------------------------------------ attention row ranges
@triton.jit
def _bounds_k(o_ptr, T, n, kbase, W, ratio, npool, BT: tl.constexpr, POOL: tl.constexpr):
    t = tl.arange(0, BT)
    m = t < T
    p = n + t
    lo = p - W + 1 - kbase
    lo = tl.where(lo > 0, lo, 0)
    tl.store(o_ptr + t, lo.to(tl.int32), mask=m)
    tl.store(o_ptr + T + t, (p - kbase + 1).to(tl.int32), mask=m)
    if POOL:
        ph = (p + 1) // ratio
        tl.store(o_ptr + 2 * T + t, tl.where(ph < npool, ph, npool).to(tl.int32), mask=m)
        tl.store(o_ptr + 3 * T + t, (t * 0).to(tl.int32), mask=m)


def seg_bounds(T, n, kbase, W, ratio, npool, device):
    """rows p = n + t (t < T): lo = max(p - W + 1 - kbase, 0), hi = p - kbase + 1 and, when ratio and npool, phi = min((p + 1) // ratio, npool) plus a zero lo for the pool segment
    -> (lo, hi, phi, zeros) int32 [T] each (phi / zeros None without a pool). ONE launch."""
    pool = bool(ratio) and bool(npool)
    buf = torch.empty(4, T, dtype=torch.int32, device=device)
    _bounds_k[(1,)](buf, T, int(n), int(kbase), int(W), int(ratio) if pool else 1, int(npool), BT=triton.next_power_of_2(max(T, 2)), POOL=pool, num_warps=1)
    return buf[0], buf[1], (buf[2] if pool else None), (buf[3] if pool else None)


# ------------------------------------------------------------------ MLA decode: key rope + latent copy + cache append
@triton.jit
def _kvprep_k(kva_ptr, cos_ptr, sin_ptr, k_ptr, R, P, ld_kva, BD: tl.constexpr, BP: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    for c0 in range(0, R, BD):
        c = c0 + tl.arange(0, BD)
        mc = c < R
        v = tl.load(kva_ptr + t * ld_kva + c, mask=mc, other=0.0)
        tl.store(k_ptr + t * (R + P) + c, v.to(k_ptr.dtype.element_ty), mask=mc)
    i = tl.arange(0, BP)
    mi = i < P // 2
    a = tl.load(kva_ptr + t * ld_kva + R + 2 * i, mask=mi, other=0.0).to(tl.float32)
    b = tl.load(kva_ptr + t * ld_kva + R + 2 * i + 1, mask=mi, other=0.0).to(tl.float32)
    cs = tl.load(cos_ptr + t * (P // 2) + i, mask=mi, other=0.0).to(tl.float32)
    sn = tl.load(sin_ptr + t * (P // 2) + i, mask=mi, other=0.0).to(tl.float32)
    tl.store(k_ptr + t * (R + P) + R + 2 * i, (a * cs - b * sn).to(k_ptr.dtype.element_ty), mask=mi)
    tl.store(k_ptr + t * (R + P) + R + 2 * i + 1, (a * sn + b * cs).to(k_ptr.dtype.element_ty), mask=mi)


_FREQ = {}


def rope_cos_sin(pos, dims, base):
    """cos / sin [T, dims // 2] of pos * base ** (-2 i / dims), fp64 angle then fp32 (same expression as TorchRef.rope_heads)"""
    key = (dims, float(base), pos.device)
    f = _FREQ.get(key)
    if f is None:
        f = _FREQ[key] = (base ** (-2.0 * torch.arange(dims // 2, dtype=torch.float64, device=pos.device) / dims))[None, :]
    th = pos.double()[:, None] * f
    return th.cos().float(), th.sin().float()


def mla_kv_prep(kva, pos, k_out, R, P, base):
    """kva [T, R + P] = [normed latent | un-roped key pe]; k_out [T, R + P] (a contiguous slice of the KV buffer) <- [latent | rope_norm(pe)] in k_out's dtype"""
    T = kva.shape[0]
    cos, sin = rope_cos_sin(pos, P, base)
    _kvprep_k[(T,)](kva, cos, sin, k_out, R, P, kva.stride(0), BD=min(1024, triton.next_power_of_2(R)), BP=triton.next_power_of_2(max(P // 2, 1)), num_warps=4)
    return k_out
