"""Gathered sparse latent attention for the masked MLA prefill (port of the Kyojin 1.x DSA two-pass latent kernels, dsa_triton.py
_dsa_lat2p_stats / _dsa_lat2p_pv): each row reads ONLY its selected keys, so the cost follows the indexer's top-k, not the context.

triton_seg_prefill.seg_prefill walks every key of the row range and masks per row (cost ~ context); on GLM-5.3 at 8K that kernel is a
third of a prefill chunk. Here the per-row allow mask (causal AND indexer selection) becomes ascending key indices [T, K] (-1 padded) + a
per-row count, then:
  pass 1 (stats): QK over the row's keys -> exact row max and sum of exp (scores kept in fp32 when STORE);
  pass 2 (pv):    P V with the final max, no rescale; V IS the latent key (absorbed MLA, NoPE: P == 0).
One block for every MLA + kpool-indexer model (GLM-5.3 NoPE, Hy4 with rope columns and sinks): q is the head-major [absorbed latent | rope]
[H, T, D_c + P], the pool the latent cache rows [N, D_c + P] (latent then rope, as attn_mla stores them), QK over all D_c + P columns, PV over
the D_c latent columns, optional per-head sink logit in the softmax (unscaled, no value). fp16 or bf16; D_c a power of two, (D_c + P) % DC == 0."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.backends.triton_row_ops import qk, softmax_step
from kyojin_core.graph.mla_forward import ListKernel


@triton.jit
def _lat2p_stats_kernel(q, pool, idx, cnt, sink, ml, sbuf, R, zero, row0,
                        H: tl.constexpr, D: tl.constexpr, K_pad: tl.constexpr, scale: tl.constexpr,
                        BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr, DC: tl.constexpr, HAS_SINK: tl.constexpr):
    pid = tl.program_id(0)
    h_blocks = tl.cdiv(H, BLOCK_H)
    row = row0 + pid // h_blocks
    offs_h = (pid % h_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid_h = offs_h < H
    offs_d = tl.arange(0, DC)
    q_row = q + (offs_h * R + row)[:, None] * D
    m_state = tl.full((BLOCK_H,), -float("inf"), tl.float32)
    l = tl.zeros((BLOCK_H,), tl.float32)
    n_end = tl.load(cnt + row)
    for n0 in tl.range(0, n_end, BLOCK_N, num_stages=1):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        ids = tl.load(idx + row * K_pad + offs_n, mask=offs_n < n_end, other=-1)
        in_range = ids >= 0
        # n0 * zero keeps the q load inside the loop (register pressure)
        scores = qk(q_row + n0 * zero, pool, tl.where(in_range, ids, 0), in_range, D, tl.zeros((BLOCK_H, BLOCK_N), tl.float32), valid_h[:, None],
                    pool, 0, D, 0, DC, True, False)
        scores = scores * scale
        scores = tl.where(in_range[None, :], scores, -float("inf"))
        tl.store(sbuf + ((row - row0) * H + offs_h)[:, None] * K_pad + offs_n[None, :], scores, mask=valid_h[:, None] & (offs_n < n_end)[None, :])
        m_state, l, _, _ = softmax_step(m_state, l, scores, False)
    if HAS_SINK:                                                   # the sink joins the denominator only (no value row)
        sk = tl.load(sink + offs_h, mask=valid_h, other=0.0).to(tl.float32)
        m_f = tl.maximum(m_state, sk)
        # not sink_join: the where() keeps l * exp() un-fused (no FMA), which this kernel's output bits depend on
        l = tl.where(m_state == -float("inf"), 0.0, l * tl.exp(m_state - m_f)) + tl.exp(sk - m_f)
        m_state = m_f
    tl.store(ml + offs_h * R + row, m_state, mask=valid_h)
    tl.store(ml + (H + offs_h) * R + row, l, mask=valid_h)


@triton.jit
def _lat2p_pv_kernel(pool, idx, cnt, ml, sbuf, out, R, row0,
                     H: tl.constexpr, D: tl.constexpr, D_c: tl.constexpr, K_pad: tl.constexpr,
                     BLOCK_H: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    h_blocks = tl.cdiv(H, BLOCK_H)
    row = row0 + pid // h_blocks
    offs_h = (pid % h_blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
    valid_h = offs_h < H
    offs_o = tl.arange(0, D_c)
    m = tl.load(ml + offs_h * R + row, mask=valid_h, other=0.0)
    l = tl.load(ml + (H + offs_h) * R + row, mask=valid_h, other=0.0)
    m_exp = tl.where(m == -float("inf"), 0.0, m)
    acc = tl.zeros((BLOCK_H, D_c), tl.float32)
    n_end = tl.load(cnt + row)
    for n0 in tl.range(0, n_end, BLOCK_N, num_stages=1):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        ids = tl.load(idx + row * K_pad + offs_n, mask=offs_n < n_end, other=-1)
        in_range = ids >= 0
        k_row = pool + tl.where(in_range, ids, 0)[:, None] * D
        scores = tl.load(sbuf + ((row - row0) * H + offs_h)[:, None] * K_pad + offs_n[None, :],
                         mask=valid_h[:, None] & (offs_n < n_end)[None, :], other=-float("inf"))
        p = tl.where(in_range[None, :], tl.exp(scores - m_exp[:, None]), 0.0)
        vc = tl.load(k_row + offs_o[None, :], mask=in_range[:, None], other=0.0)
        acc = tl.dot(p.to(vc.dtype), vc, acc=acc)
    denom = tl.where(l == 0.0, 1.0, l)
    tl.store(out + (offs_h * R + row)[:, None] * D_c + offs_o[None, :], (acc / denom[:, None]).to(out.dtype.element_ty), mask=valid_h[:, None])


@triton.jit
def _compact_kernel(am, am_rs, idx, cnt, n, K_pad, BLOCK: tl.constexpr, STORE: tl.constexpr):
    """row t: the allowed keys of [0, n + 1 + t) in ascending order (block-wise prefix sum), and their count"""
    t = tl.program_id(0)
    hi = n + 1 + t
    base = 0
    for c0 in range(0, hi, BLOCK):
        offs = c0 + tl.arange(0, BLOCK)
        ai = (tl.load(am + t.to(tl.int64) * am_rs + offs, mask=offs < hi, other=0) != 0).to(tl.int32)
        if STORE:
            cs = tl.cumsum(ai, 0)
            tl.store(idx + t.to(tl.int64) * K_pad + base + cs - 1, offs, mask=ai != 0)
        base += tl.sum(ai, 0)
    if not STORE:
        tl.store(cnt + t, base)


_CFG = (32, 64, 4, 16, 4, 64)                                      # (BH, BN1, NW1, BN2, NW2, DC)


def latent_attn(q_hm, pool, idx, cnt, scale: float, d_c: int | None = None, sinks=None):
    """q_hm [H, T, D] contiguous, pool [N, D] contiguous (same dtype, fp16 / bf16; D = D_c + P), idx [T, K] int32, cnt [T] int32,
    sinks [H] or None -> [H, T, D_c] in q's dtype (D_c = d_c or D)"""
    H, T, D = q_hm.shape
    D_c = int(d_c or D)
    K = idx.shape[1]
    bh, bn1, nw1, bn2, nw2, dc = _CFG
    out = torch.empty((H, T, D_c), dtype=q_hm.dtype, device=q_hm.device)
    ml = torch.empty((2, H, T), dtype=torch.float32, device=q_hm.device)
    rs = max(1, min(T, (512 << 20) // (H * K * 4)))      # rows whose fp32 scores are kept at once
    sbuf = torch.empty((rs, H, K), dtype=torch.float32, device=q_hm.device)
    sk = sinks.float().contiguous() if sinks is not None else ml
    hb = triton.cdiv(H, bh)
    for r0 in range(0, T, rs):
        nr = min(rs, T - r0)
        _lat2p_stats_kernel[(nr * hb,)](q_hm, pool, idx, cnt, sk, ml, sbuf, T, 0, r0, H=H, D=D, K_pad=K, scale=scale,
                                        BLOCK_H=bh, BLOCK_N=bn1, DC=dc, HAS_SINK=sinks is not None, num_warps=nw1, num_stages=1)
        _lat2p_pv_kernel[(nr * hb,)](pool, idx, cnt, ml, sbuf, out, T, r0, H=H, D=D, D_c=D_c, K_pad=K, BLOCK_H=bh, BLOCK_N=bn2,
                                     num_warps=nw2, num_stages=1)
    return out


class TritonLists(ListKernel):
    """latent_attn behind graph/mla_forward.select_prefill; the lists come from two passes of a per-row prefix-sum compaction, no [T, N] temporaries"""
    def visible(self, m, n, T, ref):
        """the mask itself (rows may broadcast with stride 0): the compaction kernel applies the causal bound"""
        m = m[:, :n + T].to(ref.device)
        if not m.is_cuda:
            return super().visible(m, n, T, ref)
        m = m.view(torch.uint8) if m.dtype == torch.bool else m
        return m if m.stride(1) == 1 else m.contiguous()

    def count(self, rows, n):
        if not rows.is_cuda:
            return super().count(rows, n)
        T = rows.shape[0]
        cnt = torch.empty(T, dtype=torch.int32, device=rows.device)
        _compact_kernel[(T,)](rows, rows.stride(0), cnt, cnt, n, 0, BLOCK=1024, STORE=False, num_warps=4)
        return cnt

    def place(self, rows, cnt, n, W):
        if not rows.is_cuda:
            return super().place(rows, cnt, n, W)
        T = rows.shape[0]
        idx = torch.full((T, W), -1, dtype=torch.int32, device=rows.device)
        _compact_kernel[(T,)](rows, rows.stride(0), idx, cnt, n, W, BLOCK=1024, STORE=True, num_warps=4)
        return idx

    def attend(self, q, pool, ids, cnt, scale, R, sinks):
        return latent_attn(q, pool, ids, cnt, scale, R, sinks)


class HipLists(TritonLists):
    """the gfx11 WMMA kernel (fp16) and its strided batched GEMMs, which read q / k_b / v_b in place"""
    def cast(self, x):
        from .rocm.kernels import dsa_lat_gather_pf as hk
        return hk.f16(x)

    def absorb_q(self, s):
        from .rocm.kernels import bmm_nt_wmma as bk
        T, H = s.q.shape[:2]
        out = torch.empty((H, T, s.ck.shape[-1]), dtype=torch.float16, device=s.q.device)
        return out if bk.bmm_nt(s.q.transpose(0, 1), s.k_b, out, tail=s.P) else None

    def absorb_v(self, s, o_lat):
        from .rocm.kernels import bmm_nt_wmma as bk
        T, H = s.q.shape[:2]
        out = torch.empty((T, H, s.v_b.shape[1]), dtype=s.q.dtype, device=s.q.device)
        return out.reshape(T, -1) if bk.bmm_nt(o_lat, s.v_b, out.transpose(0, 1)) else None

    def attend(self, q, pool, ids, cnt, scale, R, sinks):
        from .rocm.kernels import dsa_lat_gather_pf as hk
        from .triton_dsa_ops import dsa_lat_gather_pf_stored
        H, T, D = q.shape                                # the measured pick is asked here: only the lists say how many keys a row reads
        o = None
        if dsa_lat_gather_pf_stored(q.device, H, D, R, T, q.dtype, sinks is not None, ids.shape[1]) != "triton":
            o = hk.latent_attn(q, pool, ids, cnt, scale, R, sinks)
        return super().attend(q, pool, ids, cnt, scale, R, sinks) if o is None else o


def list_kernel(o, s, sinks, dt):
    """the kernel of the step s (operands in dt, fp16 / bf16), None when the shape is not covered"""
    H, D, R = s.k_b.shape[0], s.ck.shape[-1], s.k_b.shape[1]
    if dt not in (torch.float16, torch.bfloat16) or R & (R - 1) or D % _CFG[5] or D != R + s.P:
        return None
    if s.ck.is_cuda and getattr(torch.version, "hip", None):
        from .triton_dsa_ops import _hip_covers
        if _hip_covers(H, D, R, s.ck.device):
            return HipLists(o, torch.float16)
    return TritonLists(o, dt)
