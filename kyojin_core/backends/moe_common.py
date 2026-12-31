"""Helpers shared by every torch / triton MoE variant (one copy): capture-aware scratch buffers and the fp32 tanh / fp16-saturate
triton primitives of the expert activation."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from kyojin_core.backends.expert_decode import scratch_buf  # noqa: F401


@triton.jit
def tanh_f32(z):
    """portable fp32 tanh from core triton ops only (cuda + rocm, no libdevice)"""
    t = tl.exp(-2.0 * tl.abs(z))
    r = (1.0 - t) / (1.0 + t)
    return tl.where(z < 0, -r, r)


@triton.jit
def sat16(v):
    """fp32 -> fp16, saturated at +-65504 (the served fp16 projection contract)"""
    return tl.minimum(tl.maximum(v, -65504.0), 65504.0).to(tl.float16)


@triton.jit
def sat16_f32(v):
    """fp32 -> fp16-rounded saturated fp32"""
    return sat16(v).to(tl.float32)


@triton.jit
def act_gu(g, u, beta, lb, limit, IS_SITU: tl.constexpr, SILU_F16: tl.constexpr = False):
    """the one expert activation on fp32 g, u -> fp32 act(g) * u (caller saturates / rounds); `lb > 0` and `limit > 0` switch the optional caps.
    SiTU: beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) | u). SwiGLU: silu(g) capped at limit, u in +-limit (the served per-expert
    contract); SILU_F16 rounds silu(g) to fp16 first (the exl3 projection contract)."""
    sig = 1.0 / (1.0 + tl.exp(-g))
    if IS_SITU:
        a = beta * tanh_f32(g / beta) * sig
        if lb > 0:
            u = lb * tanh_f32(u / lb)
    else:
        a = g * sig
        if SILU_F16:
            a = sat16_f32(a)
        if limit > 0:
            a = tl.minimum(a, limit)
            u = tl.minimum(tl.maximum(u, -limit), limit)
    return a * u


@triton.jit
def fp4_to_f32(nib):
    """exact FP4 E2M1 nibble (int32 in 0..15) -> float32 (integer bit-decode, identical on cuda and rocm)"""
    u16 = (((nib & 7) << 9) | ((nib & 8) << 12)).to(tl.uint16)
    return u16.to(tl.float16, bitcast=True).to(tl.float32) * 16384.0


@triton.jit
def e8m0_to_f32(sb):
    """UE8M0 scale byte (int32 in 0..255) -> 2^(sb - 127); byte 0 decodes to 0.0"""
    return (sb << 23).to(tl.uint32).to(tl.float32, bitcast=True)


@triton.jit
def e8m0_scale(sb):
    """e8m0_to_f32 with byte 0 -> 2^-127 (the MX block-scale contract of the ModelOpt MXFP8 path)"""
    return tl.where(sb == 0, 2.0 ** -127, e8m0_to_f32(sb))


@triton.jit
def e4m3fn_to_f32(sb):
    """Exact IEEE FP8 E4M3FN byte (int32 in 0..255) -> float32 without hardware FP8 ops."""
    exp = (sb >> 3) & 0xF
    man = sb & 0x7
    norm_val = (((sb & 0x80) << 24) | ((exp + 120) << 23) | (man << 20)).to(tl.uint32).to(tl.float32, bitcast=True)
    sub_mag = man.to(tl.float32) * (1.0 / 512.0)
    return tl.where(exp != 0, norm_val, tl.where((sb & 0x80) != 0, -sub_mag, sub_mag))


@triton.jit
def block_scale_f32(S_ptr, i, rm, FP4: tl.constexpr):
    """block-scale bytes at i -> fp32: e4m3fn (NVFP4) or ue8m0 (MXFP8)"""
    sb = tl.load(S_ptr + i, mask=rm, other=0).to(tl.int32)
    if FP4:
        s = e4m3fn_to_f32(sb)
    else:
        s = e8m0_scale(sb)
    return s


@triton.jit
def block_row_dot(X_ptr, W_ptr, x_base, w_base, b, rm, FP4: tl.constexpr):
    """unscaled dot of scale block b: fp32 x . packed weight rows -> [BLOCK_N]"""
    if FP4:
        j = tl.arange(0, 8)[None, :]
        wb = tl.load(W_ptr + w_base + b * 8 + j, mask=rm[:, None], other=0).to(tl.int32)
        xe = tl.load(X_ptr + x_base + b * 16 + 2 * j).to(tl.float32)
        xo = tl.load(X_ptr + x_base + b * 16 + 2 * j + 1).to(tl.float32)
        p = fp4_to_f32(wb & 0xF) * xe + fp4_to_f32((wb >> 4) & 0xF) * xo
    else:
        j = tl.arange(0, 32)[None, :]
        wb = tl.load(W_ptr + w_base + b * 32 + j, mask=rm[:, None], other=0).to(tl.int32)
        p = e4m3fn_to_f32(wb) * tl.load(X_ptr + x_base + b * 32 + j).to(tl.float32)
    return tl.sum(p, axis=1)
