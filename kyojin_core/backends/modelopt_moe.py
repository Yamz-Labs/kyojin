# SPDX-License-Identifier: MIT
"""Triton kernels of the routed experts on ModelOpt stacks, NVFP4 (u8 nibbles + e4m3fn block scales + outer factor) and MXFP8 (e4m3fn + ue8m0 block scales),
on CUDA (sm_86+) and ROCm (gfx1151+), and the torch port of graph/packed_experts (the op itself).
- decode / verify rows: 2-launch fused GEMV (gate_up + act -> down), no host sync, graph capturable
- prompt rows: the grouped kernels on the stored bytes; one dequant launch per expert -> bf16 GEMM in the shared expert pass without a matrix unit"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.moe_common import act_gu, block_row_dot, block_scale_f32, e4m3fn_to_f32, fp4_to_f32, scratch_buf, tanh_f32
from kyojin_core.backends.expert_decode import TorchExpertPass
from kyojin_core.backends import fp4_rows, mxfp4_moe
from kyojin_core.backends.prompt_rows import ExpertRows, PromptExperts
from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph.grouped_experts import RowKernels
from kyojin_core.graph.moe_block import DECODE_ROWS
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.formats import NVFP4_FMT


@triton.jit
def _gu_gemv_kernel(X_ptr, SEL_ptr, W_ptr, S_ptr, FAC_ptr, H_ptr, topk, FF, NB, s_xt, s_we, s_wn, s_se, s_sn, s_ht, beta, lb, clamp,
                    BLOCK_N: tl.constexpr, INTERLEAVED: tl.constexpr, HAS_FAC: tl.constexpr, ACT_MODE: tl.constexpr, FP4: tl.constexpr):
    ts = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rn < FF
    e = tl.load(SEL_ptr + ts).to(tl.int64)
    fac = tl.load(FAC_ptr + e).to(tl.float32) if HAS_FAC else 1.0
    rg = (2 * rn) if INTERLEAVED else rn
    ru = (2 * rn + 1) if INTERLEAVED else (rn + FF)
    w_g = e * s_we + rg[:, None].to(tl.int64) * s_wn
    w_u = e * s_we + ru[:, None].to(tl.int64) * s_wn
    s_g = e * s_se + rg.to(tl.int64) * s_sn
    s_u = e * s_se + ru.to(tl.int64) * s_sn
    x_base = (ts // topk).to(tl.int64) * s_xt
    g = tl.zeros((BLOCK_N,), dtype=tl.float32)
    u = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for b in range(0, NB):
        g += block_row_dot(X_ptr, W_ptr, x_base, w_g, b, rm, FP4) * block_scale_f32(S_ptr, s_g + b, rm, FP4)
        u += block_row_dot(X_ptr, W_ptr, x_base, w_u, b, rm, FP4) * block_scale_f32(S_ptr, s_u + b, rm, FP4)
    g, u = g * fac, u * fac
    if ACT_MODE == 2:  # geglu (tanh approx)
        h = 0.5 * g * (1.0 + tanh_f32(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u
    else:  # situ (0) | swiglu (1): swiglu_clamp caps g BEFORE the silu, unlike act_gu's own limit
        if ACT_MODE == 1:
            g = tl.where(clamp > 0.0, tl.minimum(g, clamp), g)
            u = tl.where(clamp > 0.0, tl.maximum(tl.minimum(u, clamp), -clamp), u)
        h = act_gu(g, u, beta, lb, 0.0, ACT_MODE == 0)
    tl.store(H_ptr + ts.to(tl.int64) * s_ht + rn, h, mask=rm)


@triton.jit
def _dn_gemv_kernel(H_ptr, SEL_ptr, WT_ptr, W_ptr, S_ptr, FAC_ptr, Y_ptr, D, NB, s_ht, s_we, s_wn, s_se, s_sn, s_yt,
                    BLOCK_N: tl.constexpr, HAS_FAC: tl.constexpr, FP4: tl.constexpr):
    ts = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rn < D
    e = tl.load(SEL_ptr + ts).to(tl.int64)
    wt = tl.load(WT_ptr + ts).to(tl.float32)
    fac = tl.load(FAC_ptr + e).to(tl.float32) if HAS_FAC else 1.0
    w_base = e * s_we + rn[:, None].to(tl.int64) * s_wn
    s_base = e * s_se + rn.to(tl.int64) * s_sn
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for b in range(0, NB):
        acc += block_row_dot(H_ptr, W_ptr, ts.to(tl.int64) * s_ht, w_base, b, rm, FP4) * block_scale_f32(S_ptr, s_base + b, rm, FP4)
    tl.store(Y_ptr + ts.to(tl.int64) * s_yt + rn, acc * (fac * wt), mask=rm)


@triton.jit
def _dequant_kernel(W_ptr, S_ptr, OUT_ptr, fac_e, N, s_wn, s_sn, s_on, BLOCK_N: tl.constexpr, OUT_BF16: tl.constexpr, FP4: tl.constexpr):
    """one expert: W [N, NB * 8 (FP4) | NB * 32] u8 + S [N, NB] u8 -> OUT [N, NB * 16 (FP4) | NB * 32] bf16/fp16"""
    b = tl.program_id(0)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = rn < N
    out_dt = tl.bfloat16 if OUT_BF16 else tl.float16
    sc = block_scale_f32(S_ptr, rn[:, None].to(tl.int64) * s_sn + b, rm[:, None], FP4) * fac_e
    w_base = rn[:, None].to(tl.int64) * s_wn
    o_base = rn[:, None].to(tl.int64) * s_on
    if FP4:
        j = tl.arange(0, 8)[None, :]
        by = tl.load(W_ptr + w_base + b * 8 + j, mask=rm[:, None], other=0).to(tl.int32)
        tl.store(OUT_ptr + o_base + b * 16 + 2 * j, (fp4_to_f32(by & 0xF) * sc).to(out_dt), mask=rm[:, None])
        tl.store(OUT_ptr + o_base + b * 16 + 2 * j + 1, (fp4_to_f32((by >> 4) & 0xF) * sc).to(out_dt), mask=rm[:, None])
    else:
        j = tl.arange(0, 32)[None, :]
        by = tl.load(W_ptr + w_base + b * 32 + j, mask=rm[:, None], other=0).to(tl.int32)
        tl.store(OUT_ptr + o_base + b * 32 + j, (e4m3fn_to_f32(by) * sc).to(out_dt), mask=rm[:, None])


def dequant_modelopt_expert(w_e: torch.Tensor, s_e: torch.Tensor, mode: str, out: torch.Tensor, fac: float = 1.0) -> torch.Tensor:
    """Dequantize a single ModelOpt expert matrix into `out` [N, K] (bf16 or fp16); `fac` applies to NVFP4 only."""
    N, K = out.shape
    assert out.dtype in (torch.bfloat16, torch.float16) and out.stride(1) == 1
    assert w_e.stride(1) == 1 and s_e.stride(1) == 1
    if N == 0 or K == 0:
        return out
    fp4 = mode == NVFP4_FMT
    NB = K // (16 if fp4 else 32)
    assert w_e.shape == (N, NB * (8 if fp4 else 32)) and s_e.shape == (N, NB)
    _dequant_kernel[(NB, triton.cdiv(N, 32))](w_e, s_e, out, float(fac) if fp4 else 1.0, N, w_e.stride(0), s_e.stride(0), out.stride(0),
                                              BLOCK_N=32, OUT_BF16=(out.dtype == torch.bfloat16), FP4=fp4, num_warps=4)
    return out


def _factor(m, dummy):
    """(HAS_FAC, FAC pointer) of a stack: without a factor the pointer is a dummy the kernel never reads"""
    return (False, dummy) if m.factor is None else (True, m.factor)


def _row_up(c, x, ids, h):
    """gate | up + activation of every pair on the nvfp4 / mxfp8 stacks"""
    gu, (has, fac) = c.gate_up, _factor(c.gate_up, x)
    _gu_gemv_kernel[(c.T * c.k, triton.cdiv(c.ff, 16))](
        x, ids, gu.q, gu.scales, fac, h, c.k, c.ff, gu.n_in // gu.group_size,
        x.stride(0), *gu.q.stride()[:2], *gu.scales.stride()[:2], h.stride(0), c.beta, c.linear_beta, c.limit,
        BLOCK_N=16, INTERLEAVED=c.interleaved, HAS_FAC=has, ACT_MODE={"situ": 0, "geglu": 2}.get(c.act, 1), FP4=gu.mode == NVFP4_FMT, num_warps=4)


def _row_down(c, h, ids, wt, y):
    dn, D, (has, fac) = c.down, c.down.n_out, _factor(c.down, h)
    _dn_gemv_kernel[(c.T * c.k, triton.cdiv(D, 16))](
        h, ids, wt, dn.q, dn.scales, fac, y, D, c.ff // dn.group_size,
        h.stride(0), *dn.q.stride()[:2], *dn.scales.stride()[:2], y.stride(0),
        BLOCK_N=16, HAS_FAC=has, FP4=dn.mode == NVFP4_FMT, num_warps=4)


class GemvRows(RowKernels):
    """two GEMV launches over fp32 rows, no host sync; the hidden and result rows live in the backend's scratch buffers (stable addresses in a captured graph)"""
    weighted = True

    def __init__(self, sc, up, down):
        self.sc, self.up, self.dn = sc, up, down

    def _buf(self, c, name, n):
        return scratch_buf(self.sc, c.x.device, (name, c.T * c.k, n), (c.T * c.k, n), torch.float32)

    def gate_up(self, c, ids):
        h = self._buf(c, "dec_h", c.ff)
        self.up(c, c.x.float().contiguous(), ids.contiguous(), h)       # int32 / int64 ids both load as int64 in the kernels: no cast copy
        return h

    def down(self, c, ids, h):
        y = self._buf(c, "dec_y", c.down.n_out)
        self.dn(c, h, ids.contiguous(), c.w.reshape(-1).float().contiguous(), y)
        return y

    def total(self, y):
        from kyojin_core.backends.fastops_triton import slot_sum
        return slot_sum(y.reshape(-1, y.shape[-1]), *y.shape[:2], torch.float32)             # the bits of y.sum(1)


def prompt_kernels(c) -> list:
    """the stored-byte prompt product of a gated fp4 layer (backends/prompt_rows), [] without a matrix unit or for stacks it does not read"""
    gu, dn = c.gate_up, c.down
    if c.relu2 or c.w is None or not all(m.mode in fp4_rows.EXPERT_SCALE and fp4_rows._scales_fit(m) for m in (gu, dn)):
        return []
    up = ExpertRows.packed(gu, c.ff, *((1, 2) if c.interleaved else (c.ff, 1)))
    g = PromptExperts.of(gu.n_expert, up, ExpertRows.packed(dn, dn.n_out), c.act, c.x.device, limit=c.limit, beta=c.beta, linear_beta=c.linear_beta)
    return [] if g is None else [g]


class TorchPacked(PX.ExpertKernels):
    """CUDA / ROCm port of graph/packed_experts; `be` = the backend object (its scratch buffers, its grouped prompt kernel), None: buffers die with the call"""

    def __init__(self, be=None):
        self.o, self.be, self.sc = get_ops("torch"), be, {} if be is None else be.__dict__.setdefault("_packed_sc", {})

    def by_row(self, c):
        g = fp4_rows.ExpertRows.of(self.sc, c)
        if g is not None:
            return g
        # by input: GemvRows reads a down stack by output
        if c.down.by_input or c.T > (mxfp4_moe.PAIR_ROWS if c.relu2 else DECODE_ROWS) or c.relu2 != (c.gate_up.mode == "mxfp4"):
            return None
        return GemvRows(self.sc, *((mxfp4_moe.row_up, mxfp4_moe.row_down) if c.relu2 else (_row_up, _row_down)))

    def grouped(self, c):
        return PX.shape(c), mxfp4_moe.kernels(c) if c.relu2 and c.gate_up.mode == "mxfp4" else prompt_kernels(c)

    def fused(self, c):
        gu, dn, be = c.gate_up, c.down, self.be
        K = getattr(be, "K", None)
        E, D, FF = dn.shape
        if (getattr(K, "wmma_prefill", False) and c.act == "situ" and gu.mode == dn.mode == NVFP4_FMT and gu.shape == (E, 2 * FF, D)
                and K.prefill_takes(D, FF, c.k)):
            # the nibbles + e4m3 scale planes read in place (no per-expert dequant + 2 GEMM loop)
            return K.moe_experts_prefill(c.x, c.sel.to(torch.int32).contiguous(), c.w, gu.q, dn.q, gu.factor, dn.factor, c.beta, c.linear_beta,
                                         False, so=be.so, fmt=2, gsc=gu.scales, dsc=dn.scales, inter=c.interleaved)
        return super().fused(c)

    def per_expert(self, c):
        mats, dt = {"gate_up": c.gate_up, "down": c.down}, torch.bfloat16
        if c.relu2 or "mxfp4" in (c.gate_up.mode, c.down.mode):
            raise ValueError(f"{c.gate_up.mode} experts: unsupported activation {c.act!r}")

        def fill(role, ids, ids_t, out):
            m = mats[role]
            for j, e in enumerate(ids):
                dequant_modelopt_expert(m.q[e], m.scales[e], m.mode, out[j], m.factor_host[e])

        return TorchExpertPass(c.gate_up.n_expert, {r: m.shape[1:] for r, m in mats.items()}, fill, lambda s, _, gu: PX.hidden(self.o, gu, c).to(dt),
                               dtype=dt, scratch=self.sc)

    def finish(self, c, y):
        return y.to(c.x.dtype)
