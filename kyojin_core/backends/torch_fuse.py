"""Fusion mixin for the small launch-bound ERNIE-5.5 decode nodes (rmsnorm, rope_head_norm, vha_postmix, group_linear, hyper_head tail), chosen by op +
shapes + device (no model names). Anything outside what a kernel handles, CPU tensors or a missing Triton goes to the next class (torch reference).

    class Fast(TorchFuse, TorchFastOps, Exl3Mixin, TorchRef): ...
"""
from __future__ import annotations


import torch

from kyojin_core.graph.group_linear import group_gemm
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import OpKit
from kyojin_core.graph import block_math as _BM
from kyojin_core.weights.fake_quant import block_scaled

try:
    from . import fuse_triton as fuse_kernels
except Exception:                                   # no triton (Mac, CPU box)
    fuse_kernels = None

try:
    from . import gemv_triton as gemv_kernels
except Exception:
    gemv_kernels = None


_FLOATS = (torch.float32, torch.float16, torch.bfloat16)


def _on(*ts):
    return fuse_kernels is not None and all(t.is_cuda for t in ts if torch.is_tensor(t))


def _sg_ok(x, g):
    if not (_on(x, g) and x.dtype in _FLOATS and g.dtype in _FLOATS):
        return False
    if x.dim() == 3 and g.dim() == 2:
        return x.stride(2) == 1 and g.shape[0] == x.shape[0] and x.shape[1] * x.shape[2] == g.shape[1]
    return x.shape == g.shape or (g.dim() == x.dim() and g.shape[-1] == 1 and g.shape[:-1] == x.shape[:-1])          # per-row gate [..., 1]


def _sg_fast(x, g):
    return fuse_kernels.sigmoid_gate_hd(x, g) if x.dim() == 3 and g.dim() == 2 else fuse_kernels.sigmoid_gate(x, g)


class _FuseKit(OpKit):
    rope_limits = dict(step=4, least=4, rest=1, pow2=True)

    def rope_on(self, x, pos):
        from kyojin_core.ext import portable_glue
        return _on(x, pos) and x.dtype in _FLOATS and portable_glue._ext_fn("portable_rope_norm") is not None

    def rope_launch(self, x, pos, *, base, yarn, **kw):
        return fuse_kernels.rope_head_norm(x, pos, self.freqs(kw["rope_dim"], base, yarn, x), **kw)


class TorchFuse:
    swa_kit = _FuseKit("torch")                    # rope_head_norm itself: graph/swa_block.SwaBlocks of the reference class below

    def sigmoid_gate(self, x, g, *, round_sigmoid=False):
        hd = x.dim() == 3 and g.dim() == 2 and g.shape[0] == x.shape[0] and x.shape[1] * x.shape[2] == g.shape[1]     # a head-major attention output [T, H, D] view (attn_kernels.pf_head_major)
        fused = hd and x.stride(2) == 1 and _sg_ok(x, g)
        if hd and not fused:
            x = x.reshape(g.shape)
        return _BM.dispatch_sigmoid_gate(x, g, round_sigmoid, fast=_sg_fast, ok=_sg_ok,
                                         fallback=lambda a, b, r: super(TorchFuse, self).sigmoid_gate(a, b, round_sigmoid=r))

    def rmsnorm(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0, out16=False):
        """out16 (graph executor, a 16-bit stream it casts back anyway): the fused kernel stores fp16 itself instead of fp32 + a copy pass"""
        if weight is not None and weight_offset:
            weight = self._norm_weight(x, weight, weight_offset)
        if head_dim is not None and weight is None and x.shape[-1] != head_dim:
            return super().rmsnorm(x, eps=eps, weight=weight, split=split, head_dim=head_dim, scale=scale)
        if _on(x, weight) and x.dtype in _FLOATS and (weight is None or weight.dtype in _FLOATS) and x.shape[-1] <= 16384:
            n = x.shape[-1]
            if split is not None:
                ok = weight is None or weight.shape[-1] == split
            else:
                ok = weight is None or (weight.dim() == 1 and n % weight.shape[-1] == 0)
            if ok and (split is not None or weight is None or weight.shape[-1] == n or weight.shape[-1] <= 4096):
                y = fuse_kernels.rmsnorm(x, eps, weight, split, out_dtype=torch.float16 if out16 and scale == 1.0 and x.dtype == torch.float16 else None)
                return y if scale == 1.0 else y * float(scale)
        return super().rmsnorm(x, eps=eps, weight=weight, split=split, head_dim=head_dim, scale=scale)

    def mix_heads(self, mix, heads):
        y = fuse_kernels.mix_heads(mix, heads) if _on(mix, heads) else None
        return super().mix_heads(mix, heads) if y is None else y

    def group_launch(self, x, weight, groups):
        """a decode row on the skinny GEMV; prompt rows: fp8 block weights and 16-bit weights on the half GEMM units, else the fused grouped kernel"""
        if not (torch.is_tensor(weight) and x.is_cuda and weight.is_cuda):
            return None
        o, on, sc = get_ops("torch"), _on(x, weight), getattr(weight, "fp8_scale", None)
        if on and gemv_kernels is not None and gemv_kernels.gemv_ok(x, weight, groups):
            return gemv_kernels.gemv(x, weight, groups)
        if x.dim() != 2:
            return None
        f32, long = x.dtype == torch.float32, x.shape[0] > 16
        blocks = sc is not None and weight.dim() == 2 and weight.shape[0] % (128 * groups) == 0 and weight.shape[1] % 128 == 0
        if blocks and x.shape[0] >= 128 and weight.dtype == getattr(torch, "float8_e4m3fn", None) and x.dtype in _FLOATS:
            dt = torch.float16 if f32 else x.dtype
            return group_gemm(o, x.to(dt), block_scaled(weight.to(dt), sc.to(dt)), groups)
        if blocks and f32 and long:
            if on and fuse_kernels.group_linear_ok(x, groups, weight):
                return fuse_kernels.group_linear(x.half(), groups=groups, weight=weight)
            wq = block_scaled(weight.float(), sc).half()                    # fp16 hi + lo split on the tensor cores
            return sum(group_gemm(o, h, wq, groups).float() for h in fuse_kernels.split_hl(x))
        if (sc is None and f32 and long and weight.dim() == 2 and weight.dtype in (torch.bfloat16, torch.float16) and weight.shape[0] % groups == 0
                and x.shape[-1] == groups * weight.shape[1]):
            return group_gemm(o, x.to(weight.dtype), weight, groups)
        return fuse_kernels.group_linear(x, groups=groups, weight=weight) if on and fuse_kernels.group_linear_ok(x, groups, weight) else None

    @classmethod
    def _stream_sum_norm(cls, x, pre, eps, norm):
        if _on(x, pre, norm) and x.dim() == 3 and x.dtype in _FLOATS and norm.dtype in _FLOATS and norm.shape[-1] == x.shape[-1] and x.shape[1] <= 16:
            return fuse_kernels.hyper_head_tail(x, pre, norm, eps)
        return super()._stream_sum_norm(x, pre, eps, norm)
