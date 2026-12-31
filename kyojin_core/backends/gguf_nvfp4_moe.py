# SPDX-License-Identifier: MIT
"""Format-driven prefill MoE (T > 8) for raw GGUF NVFP4 (type 40) and Q8_0 stacked experts on CUDA/ROCm.
Groups tokens by active expert, dequantises each active expert once into reusable fp16 scratch via
a portable Triton kernel (GGUF NVFP4) or native `fq_dequant_q8_0` (Q8_0), and runs the shared expert pass
(graph/expert_pass.py)."""
from __future__ import annotations


import torch
import triton
import triton.language as tl

from kyojin_core.graph.grouped_experts import run as run_grouped
from kyojin_core.graph.moe_plan import FMT_GGUF_NVFP4, FMT_GGUF_Q8_0, FMT_MODELOPT_NVFP4, GGUF_NV_BLK as _NV_BLK, RawCall, grouped_prefill_shapes, raw_fmt  # noqa: F401
from kyojin_core.graph.ops import get_ops
from kyojin_core import determinism as _det
from .expert_decode import TorchExpertPass
from .moe_common import act_gu, sat16
from .moe_sort import PaddedGrouped



@triton.jit
def _dequant_gguf_nvfp4_kernel(
    RAW, OUT, scale_e, N, NB, s_raw_n, s_out_n, EIDX, s_raw_e, s_out_e,
    BLOCK_N: tl.constexpr, OUT_BF16: tl.constexpr, HAS_IDX: tl.constexpr,
):
    """Dequantise raw GGUF NVFP4 [N, NB * 36] uint8 -> [N, NB * 64] bf16/fp16 (HAS_IDX: program_id(2) = slot k dequantises
    stacked expert EIDX[k] of RAW [E, N, NB * 36] into OUT[k], every listed expert in one launch).
    Matches GGUF type 40 / moe_gguf_experts_cuda.cu bit-for-bit:
      - bytes 0..3: 4 UE4M3 scales for the four 16-value sub-blocks
      - bytes 4 + 8*g + i (i=0..7): low nibble = val 16*g + i, high nibble = val 16*g + i + 8.
    """
    b = tl.program_id(0)
    n0 = tl.program_id(1) * BLOCK_N
    rn = n0 + tl.arange(0, BLOCK_N)
    rm = rn < N
    base = rn[:, None].to(tl.int64) * s_raw_n + b * 36
    obase = rn[:, None].to(tl.int64) * s_out_n + b * 64
    if HAS_IDX:
        k = tl.program_id(2)
        base += tl.load(EIDX + k).to(tl.int64) * s_raw_e
        obase += k.to(tl.int64) * s_out_e
    i8 = tl.arange(0, 8)[None, :]
    out_dt = tl.bfloat16 if OUT_BF16 else tl.float16

    for g in tl.static_range(4):
        sb = tl.load(RAW + base + g, mask=rm[:, None], other=0).to(tl.int32)
        # UE4M3 (bit 7 ignored) -> fp16 bits ((sb & 0x7f) << 7) * 2^8
        s_u16 = ((sb & 0x7F) << 7).to(tl.uint16)
        sc = s_u16.to(tl.float16, bitcast=True).to(tl.float32) * (256.0 * scale_e)

        by = tl.load(RAW + base + 4 + 8 * g + i8, mask=rm[:, None], other=0).to(tl.int32)
        lo = by & 0xF
        hi = (by >> 4) & 0xF

        lo_u16 = (((lo & 7) << 9) | ((lo & 8) << 12)).to(tl.uint16)
        hi_u16 = (((hi & 7) << 9) | ((hi & 8) << 12)).to(tl.uint16)
        v_lo = lo_u16.to(tl.float16, bitcast=True).to(tl.float32) * (16384.0 * sc)
        v_hi = hi_u16.to(tl.float16, bitcast=True).to(tl.float32) * (16384.0 * sc)

        tl.store(OUT + obase + 16 * g + i8, v_lo.to(out_dt), mask=rm[:, None])
        tl.store(OUT + obase + 16 * g + 8 + i8, v_hi.to(out_dt), mask=rm[:, None])


def dequant_gguf_nvfp4_experts(raw: torch.Tensor, eidx: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Dequantise the listed experts of stacked raw GGUF NVFP4 raw [E, N, (K // 64) * 36] uint8 in one launch:
    out[k] = dequant(raw[eidx[k]]) for k < len(eidx), out [>= len(eidx), N, K] bf16/fp16 (each expert decodes on its own: same bits for any id list)."""
    _E, N, rb = raw.shape
    NB = rb // _NV_BLK
    n = eidx.numel()
    assert rb == NB * _NV_BLK and out.shape[0] >= n and out.shape[1:] == (N, NB * 64) and out.dtype in (torch.float16, torch.bfloat16)
    assert raw.stride(2) == 1 and out.stride(2) == 1 and eidx.dtype == torch.int32
    if n == 0 or N == 0 or NB == 0:
        return out
    BLOCK_N = 32
    _dequant_gguf_nvfp4_kernel[(NB, triton.cdiv(N, BLOCK_N), n)](
        raw, out, 1.0, N, NB, raw.stride(1), out.stride(1), eidx, raw.stride(0), out.stride(0),
        BLOCK_N=BLOCK_N, OUT_BF16=(out.dtype == torch.bfloat16), HAS_IDX=True, num_warps=4,
    )
    return out


@triton.jit
def _situ_act_kernel(GU, S, e, H, R, FF, s_gu_n, s_h_n, beta, inv_beta, lb, inv_lb, ROWE, a,
                     HAS_S: tl.constexpr, LB: tl.constexpr, CLAMP: tl.constexpr, BLOCK: tl.constexpr, ROW_E: tl.constexpr = False):
    """h[r, j] = beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) | u), g / u = fp32(gu[r, j] / gu[r, FF + j]) (* S[e]); the same fp32 ops in
    the same order as the unfused torch chain (libdevice tanh / exp, round-to-nearest division) -> H (gemm dtype, clamped to fp16 range if CLAMP)"""
    r = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = j < FF
    g = tl.load(GU + r.to(tl.int64) * s_gu_n + j, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + r.to(tl.int64) * s_gu_n + FF + j, mask=m, other=0.0).to(tl.float32)
    if HAS_S:
        if ROW_E:                                                  # rows of several experts: row r belongs to expert ROWE[a + r]
            e = tl.load(ROWE + a + r)
        s = tl.load(S + e)
        g = g * s
        u = u * s
    sig = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-g))
    h = (beta * libdevice.tanh(g * inv_beta)) * sig            # torch divides by a CPU scalar as a multiply by its fp32 reciprocal
    if LB:
        h = h * (lb * libdevice.tanh(u * inv_lb))
    else:
        h = h * u
    if CLAMP:
        h = tl.minimum(tl.maximum(h, -65504.0), 65504.0)
    tl.store(H + r.to(tl.int64) * s_h_n + j, h.to(H.dtype.element_ty), mask=m)


try:
    from triton.language.extra import libdevice  # noqa: E402  (resolved at kernel compile time)
except ImportError:                                # pragma: no cover  (older Triton / ROCm without cuda extra)
    try:
        from triton.language.extra.cuda import libdevice  # type: ignore  # noqa: E402
    except ImportError:
        libdevice = None  # type: ignore  # noqa: E402


def _dequant_q8_0_f16(raw_e: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Dequantise one Q8_0 expert matrix raw_e [N, (K // 32) * 34] uint8 -> out [N, K] fp16."""
    N, K = out.shape
    try:
        from kyojin_core.backends.foreign_quant_kernels import _get_ext
        ext = _get_ext()
        if ext is not None and hasattr(ext, "fq_dequant_q8_0"):
            ext.fq_dequant_q8_0(raw_e.reshape(N, K // 32, 34).contiguous(), out)
            return out
    except Exception:  # noqa: BLE001
        pass
    b = raw_e.reshape(N, K // 32, 34)
    d = b[:, :, :2].contiguous().view(torch.float16).float()
    q = b[:, :, 2:].contiguous().view(torch.int8).float()
    out.copy_((d * q).reshape(N, K).to(torch.float16))
    return out


def _inv32(v: float) -> float:
    """1 / v rounded as torch's CUDA true-divide by a CPU scalar computes it (fp32 opmath)"""
    import numpy as np
    return float(np.float32(1.0) / np.float32(v))


_BATCH_MB = 256.0     # bf16 weight scratch (gate_up + down) of one batched chunk of experts, MiB


def moe_prefill_gguf(x, sel, wt, gu, dn, s_gu, s_dn, beta: float, lb: float, q8: bool = False, scratch: dict | None = None) -> torch.Tensor:
    """Prefill of stacked raw GGUF NVFP4 / Q8_0 experts (concat gate_up [E, 2*FF, rb], down [E, D, rb]) by the shared expert pass. NVFP4: chunks of
    experts in bf16 (same exponent range as fp32: no overflow before the per-expert s_gu / s_dn scales), one decode launch per matrix; Q8_0: one expert at
    a time in saturated fp16. Returns [T, D] fp32."""
    E, n2, _rb_gu = gu.shape
    FF, D = n2 // 2, dn.shape[1]
    if sel.shape[0] == 0:
        return torch.empty((0, D), dtype=torch.float32, device=x.device)
    sg, sd = (None if s is None else s.detach().float().reshape(-1).contiguous() for s in (s_gu, s_dn))
    raw = {"gate_up": gu, "down": dn}
    dt = torch.float16 if q8 else torch.bfloat16
    bf = min(1024, triton.next_power_of_2(FF))

    def fill(role, ids, ids_t, out):
        if not q8:
            return dequant_gguf_nvfp4_experts(raw[role], ids_t, out)
        for j, e in enumerate(ids):
            _dequant_q8_0_f16(raw[role][e], out[j])

    def act(s, c, guo):
        rows = c.hi - c.lo
        h = torch.empty((rows, FF), dtype=dt, device=guo.device)
        _situ_act_kernel[(rows, triton.cdiv(FF, bf))](guo, sg if sg is not None else s.w, 0, h, rows, FF, guo.stride(0), h.stride(0),
                                                      float(beta), _inv32(beta), float(lb), _inv32(lb) if lb > 0.0 else 0.0, s.ids, c.lo,
                                                      HAS_S=sg is not None, LB=lb > 0.0, CLAMP=q8, BLOCK=bf, ROW_E=True, num_warps=4)
        return h

    cap = 1 if q8 else max(1, int(_BATCH_MB * (1 << 20)) // ((n2 * D + D * FF) * 2))
    return TorchExpertPass(E, {"gate_up": (n2, D), "down": (D, FF)}, fill, act, dtype=dt, cap=cap, down_scale=sd, scratch=scratch,
                           saturate=q8).run(x, sel, wt)


@triton.jit
def _down_combine_kernel(YE, S, ROWE, WS, INV, OUT, D, s_ye_n, K: tl.constexpr, HAS_S: tl.constexpr, BLOCK: tl.constexpr):
    """OUT[t, :] = sum over slots j < K in slot order of (fp32(YE[r, :]) (* S[ROWE[r]])) * WS[r], r = INV[t * K + j] (the sorted row of the
    slot): the down scale, routing weight, un-sort and determinism.slot_sum with the same fp32 ops in the
    same order, without the [T * K, D] fp32 round trip"""
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for j in tl.static_range(K):
        r = tl.load(INV + t * K + j).to(tl.int64)
        y = tl.load(YE + r * s_ye_n + c, mask=m, other=0.0).to(tl.float32)
        if HAS_S:
            y = y * tl.load(S + tl.load(ROWE + r))
        # mul.rn: the weighted slot value is rounded to fp32 before the slot add, as when it is stored (no mul + add contraction to an FMA)
        y = tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=r,r,r", [y, tl.load(WS + r) + tl.zeros_like(y)],
                                      dtype=tl.float32, is_pure=True, pack=1)
        if j == 0:
            acc = y
        else:
            acc = acc + y
    tl.store(OUT + t * D + c, acc, mask=m)


def down_combine_launch(s, scale):
    """the combine of a finished expert pass (graph/expert_pass.Slots) in one launch: scale, routing weight, un-sort and slot sum"""
    inv = torch.empty_like(s.order)
    inv[s.order] = torch.arange(s.order.numel(), device=s.order.device)
    D = s.out.shape[1]
    out = torch.empty((s.T, D), dtype=torch.float32, device=s.out.device)
    _down_combine_kernel[(s.T, triton.cdiv(D, 1024))](s.out, scale if scale is not None else s.w, s.ids, s.w, inv, out, D, s.out.stride(0),
                                                      K=s.k, HAS_S=scale is not None, BLOCK=1024, num_warps=4)
    return out


# ---- Shared expert-grouped Triton prefill (CUDA + ROCm, zero host sync, in-tile dequant) ----



@triton.jit
def _tile_gguf_nvfp4(w_ptr, row_off, nm, kb, BN: tl.constexpr):
    """Decode one K-step (64 values = 1 GGUF NVFP4 36-byte block) for BN rows -> [BN, 64] fp16.
    Matches GGUF type 40 / moe_gguf_experts_pf.hip bit-for-bit:
      - bytes 0..3: 4 UE4M3 scale bytes (bit 7 ignored)
      - bytes 4 + 8*g + i (g=0..3, i=0..7): low nibble -> 16*g + i, high nibble -> 16*g + 8 + i.
    """
    blk = w_ptr + row_off + kb * 36
    s_raw = tl.load(blk[:, None] + tl.arange(0, 4)[None, :], mask=nm[:, None], other=0).to(tl.int32)
    sc = ((s_raw & 0x7F) << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    b_raw = tl.load(blk[:, None] + 4 + tl.arange(0, 32)[None, :], mask=nm[:, None], other=0).to(tl.int32)
    b3 = tl.reshape(b_raw, (BN, 4, 8))
    sh = (tl.arange(0, 2) * 4)[None, None, :, None]
    nib = (b3[:, :, None, :] >> sh) & 0xF
    u16 = (((nib & 7) << 9) | ((nib & 8) << 12)).to(tl.uint16)
    val = u16.to(tl.float16, bitcast=True).to(tl.float32) * (16384.0 * sc[:, :, None, None])
    return tl.reshape(val.to(tl.float16), (BN, 64))


@triton.jit
def _tile_q8_0(w_ptr, row_off, nm, kb, BN: tl.constexpr):
    """Decode one K-step (32 values = 1 GGUF Q8_0 34-byte block: fp16 d + 32 int8) for BN rows -> [BN, 32] fp16."""
    blk = w_ptr + row_off + kb * 34
    b0 = tl.load(blk, mask=nm, other=0).to(tl.int32)
    b1 = tl.load(blk + 1, mask=nm, other=0).to(tl.int32)
    d = (b0 | (b1 << 8)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    q_u8 = tl.load(blk[:, None] + 2 + tl.arange(0, 32)[None, :], mask=nm[:, None], other=0).to(tl.int32)
    q = ((q_u8 ^ 128) - 128).to(tl.float32)
    return (q * d[:, None]).to(tl.float16)


@triton.jit
def _tile_modelopt_nvfp4(w_ptr, s_ptr, w_row_off, s_row_off, nm, kb, RB, SB, BN: tl.constexpr):
    """Decode one K-step (64 values = 32 nibble bytes + 4 e4m3fn scale bytes) for BN rows -> [BN, 64] fp16.
    Matches ModelOpt NVFP4 / moe_gguf_experts_pf.hip FMT 2 bit-for-bit:
      - byte j holds value 2*j (low nibble) and value 2*j + 1 (high nibble).
    """
    s_col = kb * 4 + tl.arange(0, 4)
    s_raw = tl.load(
        s_ptr + s_row_off[:, None] + s_col[None, :],
        mask=nm[:, None] & (s_col[None, :] < SB),
        other=0,
    ).to(tl.int32)
    sc = ((s_raw & 0x7F) << 7).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0
    w_col = kb * 32 + tl.arange(0, 32)
    b_raw = tl.load(
        w_ptr + w_row_off[:, None] + w_col[None, :],
        mask=nm[:, None] & (w_col[None, :] < RB),
        other=0,
    ).to(tl.int32)
    b3 = tl.reshape(b_raw, (BN, 4, 8))
    sh = (tl.arange(0, 2) * 4)[None, None, None, :]
    nib = (b3[:, :, :, None] >> sh) & 0xF
    u16 = (((nib & 7) << 9) | ((nib & 8) << 12)).to(tl.uint16)
    val = u16.to(tl.float16, bitcast=True).to(tl.float32) * (16384.0 * sc[:, :, None, None])
    return tl.reshape(val.to(tl.float16), (BN, 64))


@triton.jit
def _gu_gguf_grouped_kernel(
    x_ptr, te_ptr, rm_ptr, gu_ptr, gsc_ptr, s_ptr, h_ptr,
    D, FF, RB_GU, SB_GU, s_gu_e, s_gu_n, s_gsc_e, s_gsc_n,
    beta, lb, limit,
    KSLOT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FMT: tl.constexpr, INTER: tl.constexpr, HAS_S: tl.constexpr,
    IS_SITU: tl.constexpr,
):
    """Expert-grouped gate_up GEMM with in-tile weight decode + fused SiTU / SwiGLU epilogue -> h [nt*BM, FF] fp16."""
    pn = tl.program_id(0)
    tile = tl.program_id(1)
    e = tl.load(te_ptr + tile)
    if e >= 0:
        e64 = e.to(tl.int64)
        r = tl.arange(0, BM)
        p = tl.load(rm_ptr + tile * BM + r)
        rv = p >= 0
        tok = tl.where(rv, p // KSLOT, 0).to(tl.int64)
        u = pn * BN + tl.arange(0, BN)
        um = u < FF
        u_safe = tl.where(um, u, 0).to(tl.int64)
        if INTER:
            g_row = 2 * u_safe
            u_row = 2 * u_safe + 1
        else:
            g_row = u_safe
            u_row = FF + u_safe
        g_off = e64 * s_gu_e + g_row * s_gu_n
        u_off = e64 * s_gu_e + u_row * s_gu_n
        gs_off = e64 * s_gsc_e + g_row * s_gsc_n
        us_off = e64 * s_gsc_e + u_row * s_gsc_n
        kk = tl.arange(0, BK)
        acc_g = tl.zeros((BM, BN), dtype=tl.float32)
        acc_u = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            k = k0 + kk
            km = k < D
            kb = k0 // BK
            a = tl.load(x_ptr + tok[:, None] * D + k[None, :], mask=rv[:, None] & km[None, :], other=0.0)
            if FMT == 0:
                wg = _tile_gguf_nvfp4(gu_ptr, g_off, um, kb, BN)
                wu = _tile_gguf_nvfp4(gu_ptr, u_off, um, kb, BN)
            elif FMT == 1:
                wg = _tile_q8_0(gu_ptr, g_off, um, kb, BN)
                wu = _tile_q8_0(gu_ptr, u_off, um, kb, BN)
            else:
                wg = _tile_modelopt_nvfp4(gu_ptr, gsc_ptr, g_off, gs_off, um, kb, RB_GU, SB_GU, BN)
                wu = _tile_modelopt_nvfp4(gu_ptr, gsc_ptr, u_off, us_off, um, kb, RB_GU, SB_GU, BN)
            acc_g = tl.dot(a, tl.trans(wg), acc_g)
            acc_u = tl.dot(a, tl.trans(wu), acc_u)
        if HAS_S:
            sg = tl.load(s_ptr + e64).to(tl.float32)
            acc_g = acc_g * sg
            acc_u = acc_u * sg
        h = sat16(act_gu(acc_g, acc_u, beta, lb, limit, IS_SITU))
        row = (tile * BM + r).to(tl.int64)
        tl.store(h_ptr + row[:, None] * FF + u[None, :], h, mask=rv[:, None] & um[None, :])


@triton.jit
def _dn_gguf_grouped_kernel(
    h_ptr, te_ptr, rm_ptr, wt_ptr, dn_ptr, dsc_ptr, s_ptr, y_ptr,
    D, FF, RB_DN, SB_DN, s_dn_e, s_dn_n, s_dsc_e, s_dsc_n,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    FMT: tl.constexpr, HAS_S: tl.constexpr,
):
    """Expert-grouped down GEMM with in-tile weight decode + per-expert scale * router weight -> Y [T*K, D] fp32."""
    pn = tl.program_id(0)
    tile = tl.program_id(1)
    e = tl.load(te_ptr + tile)
    if e >= 0:
        e64 = e.to(tl.int64)
        r = tl.arange(0, BM)
        p = tl.load(rm_ptr + tile * BM + r)
        rv = p >= 0
        row = (tile * BM + r).to(tl.int64)
        n = pn * BN + tl.arange(0, BN)
        nm = n < D
        n_safe = tl.where(nm, n, 0).to(tl.int64)
        d_off = e64 * s_dn_e + n_safe * s_dn_n
        ds_off = e64 * s_dsc_e + n_safe * s_dsc_n
        kk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, FF, BK):
            k = k0 + kk
            km = k < FF
            kb = k0 // BK
            a = tl.load(h_ptr + row[:, None] * FF + k[None, :], mask=rv[:, None] & km[None, :], other=0.0)
            if FMT == 0:
                wd = _tile_gguf_nvfp4(dn_ptr, d_off, nm, kb, BN)
            elif FMT == 1:
                wd = _tile_q8_0(dn_ptr, d_off, nm, kb, BN)
            else:
                wd = _tile_modelopt_nvfp4(dn_ptr, dsc_ptr, d_off, ds_off, nm, kb, RB_DN, SB_DN, BN)
            acc = tl.dot(a, tl.trans(wd), acc)
        wv = tl.load(wt_ptr + tl.where(rv, p, 0), mask=rv, other=0.0).to(tl.float32)
        if HAS_S:
            wv = wv * tl.load(s_ptr + e64).to(tl.float32)
        y = acc * wv[:, None]
        pr = tl.where(rv, p, 0).to(tl.int64)
        tl.store(y_ptr + pr[:, None] * D + n[None, :], y, mask=rv[:, None] & nm[None, :])


def choose_tile_gguf(T: int, K: int, E: int, fmt: int = FMT_GGUF_NVFP4) -> int:
    """Row tile BM from the mean routed pairs per expert r = T*K/E (measured on RTX 3090, 128 experts, top-8, 2304 / 1152)."""
    r = (T * K) / max(E, 1)
    if fmt == FMT_GGUF_Q8_0:
        return 64
    if fmt == FMT_GGUF_NVFP4 and r >= 120:
        return 128
    return 16 if r <= 24 else 32 if r <= 48 else 64


class RawTriton(PaddedGrouped):
    """2 grouped GEMM launches, the weight tile dequantised in registers, on CUDA and ROCm"""

    def __init__(self, c: RawCall, tile: int | None, BN: int, num_warps: int, num_stages: int):
        self.o = get_ops("torch")
        self.E, self.FF, self.D, *self.geom = grouped_prefill_shapes(c.fmt, c.x, c.gate_up, c.down, c.gsc, c.dsc)
        self.tile = choose_tile_gguf(c.T, c.k, self.E, c.fmt) if tile is None else int(tile)
        if self.tile not in (16, 32, 64, 128) or BN not in (16, 32, 64, 128):
            raise ValueError(f"moe_prefill_gguf_triton: BM={self.tile}, BN={BN} must be in (16, 32, 64, 128)")
        self.kw = dict(BM=self.tile, BN=BN, BK=self.geom[2], FMT=c.fmt, num_warps=num_warps, num_stages=num_stages)

    @staticmethod
    def _stack(w, sc):
        """(weight, scale plane, strides of both); a format without a scale plane passes its weight as an unread pointer"""
        w = w if w.stride(2) == 1 else w.contiguous()
        if sc is None:
            return w, w, (*w.stride()[:2], 0, 0)
        sc = sc if sc.stride(2) == 1 else sc.contiguous()
        return w, sc, (*w.stride()[:2], *sc.stride()[:2])

    def rows(self, c, t):
        self.wf = c.w.reshape(-1).float().contiguous()
        return super().rows(c, t)

    def _factor(self, s):
        return self.wf if s is None else s.detach().float().reshape(-1).contiguous()

    def gate_up(self, c, t, x):
        w, sc, strides = self._stack(c.gate_up, c.gsc if c.fmt == FMT_MODELOPT_NVFP4 else None)
        rb, _, _, sb, _ = self.geom
        h = torch.empty((t.n * self.tile, self.FF), dtype=torch.float16, device=x.device)
        situ = c.beta > 0.0
        _gu_gguf_grouped_kernel[(triton.cdiv(self.FF, self.kw["BN"]), t.n)](
            x, self.te, self.rowmap, w, sc, self._factor(c.s_gate_up), h, self.D, self.FF, rb, sb, *strides, c.beta if situ else 1.0, max(c.lb, 0.0), c.limit,
            KSLOT=c.k, INTER=c.inter, HAS_S=c.s_gate_up is not None, IS_SITU=situ, **self.kw)
        return h

    def down(self, c, t, h):
        w, sc, strides = self._stack(c.down, c.dsc if c.fmt == FMT_MODELOPT_NVFP4 else None)
        _, rb, _, _, sb = self.geom
        y = torch.empty((c.T * c.k, self.D), dtype=torch.float32, device=h.device)
        _dn_gguf_grouped_kernel[(triton.cdiv(self.D, self.kw["BN"]), t.n)](
            h, self.te, self.rowmap, self.wf, w, sc, self._factor(c.s_down), y, self.D, self.FF, rb, sb, *strides, HAS_S=c.s_down is not None, **self.kw)
        return y

    def slots(self, c, t, y):
        return _det.slot_sum(y.view(c.T, c.k, self.D))


def moe_prefill_gguf_triton(
    x: torch.Tensor,
    sel: torch.Tensor,
    wt: torch.Tensor,
    gu: torch.Tensor,
    dn: torch.Tensor,
    s_gu: torch.Tensor | None,
    s_dn: torch.Tensor | None,
    beta: float,
    lb: float,
    q8: bool = False,
    *,
    fmt: int | None = None,
    gsc: torch.Tensor | None = None,
    dsc: torch.Tensor | None = None,
    inter: bool = False,
    limit: float = 0.0,
    tile: int | None = None,
    BN: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Shared portable Triton expert-grouped MoE prefill for CUDA and ROCm.
    Matches the exact contract of moe_gguf_experts_pf.hip:
      - fmt=0: GGUF NVFP4 (type 40, 36B / 64 values)
      - fmt=1: GGUF Q8_0 (type 8, 34B / 32 values)
      - fmt=2: ModelOpt NVFP4 (nibbles [E, N, K//2] + e4m3fn scale planes gsc / dsc [E, N, K//16])
      - inter: False = concat [gate; up], True = interleaved [g0, u0, g1, u1, ...]
      - s_gu / s_dn: optional [E] fp32 per-expert output scales
      - beta > 0: SiTU softcap (beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) if lb > 0 else u))
      - beta <= 0: SwiGLU (silu(g) * u, optionally clamped by `limit > 0`)
    2 grouped GEMM launches (in-tile weight dequant, zero host sync) + deterministic slot_sum -> [*x.shape[:-1], D] fp32.
    """
    x2 = x.reshape(-1, x.shape[-1])
    c = RawCall(x2, sel.reshape(x2.shape[0], sel.shape[-1]), wt, gu, dn, s_gu, s_dn, float(beta), float(lb), raw_fmt(q8, fmt), gsc, dsc, bool(inter), float(limit))
    g = RawTriton(c, tile, BN, num_warps, num_stages)
    if c.T == 0:
        return torch.empty((*x.shape[:-1], g.D), dtype=torch.float32, device=x.device)
    return run_grouped(g, c).view(*x.shape[:-1], g.D)


# ---- the same stacks on the matrix unit (backends/prompt_rows) ----

_RAW_FMT = {FMT_GGUF_NVFP4: "nvfp4_gguf", FMT_GGUF_Q8_0: "q8_0"}


def raw_prompt(c: RawCall):
    """the stored-byte prompt product of raw ggml stacks, None without a matrix unit or for rows it does not read"""
    from .prompt_rows import ExpertRows, PromptExperts
    if c.fmt not in _RAW_FMT or c.gate_up.stride(2) != 1 or c.down.stride(2) != 1:
        return None

    def rows(m, n, k, s, step=1, up=0):
        r = int(m.stride(1))
        return ExpertRows(_RAW_FMT[c.fmt], n, k, r * step, qs=m, eq=int(m.stride(0)), uq=r * up, fac=0 if s is None else s.detach().float().reshape(-1).contiguous())

    E, FF, D, *_ = grouped_prefill_shapes(c.fmt, c.x, c.gate_up, c.down, None, None)
    gu = rows(c.gate_up, FF, D, c.s_gate_up, *((2, 1) if c.inter else (1, FF)))
    return PromptExperts.of(E, gu, rows(c.down, D, FF, c.s_down), "situ" if c.beta > 0.0 else "swiglu", c.x.device, limit=c.limit, beta=max(c.beta, 0.0), linear_beta=max(c.lb, 0.0))


def moe_prefill_raw(x, sel, wt, gu, dn, s_gu, s_dn, beta: float, lb: float, q8: bool = False, *, inter: bool = False, limit: float = 0.0):
    """moe_prefill_gguf_triton's contract for the ggml formats on that kernel -> [T, D] fp32, None = not taken"""
    c = RawCall(x, sel, wt, gu, dn, s_gu, s_dn, float(beta), float(lb), raw_fmt(q8), inter=bool(inter), limit=float(limit))
    g = raw_prompt(c)
    if g is None or c.T == 0:
        return None
    return run_grouped(g, c)
