"""Fast-op mixin for the ERNIE-5.5 small ops, chosen by op + shapes + device (no model names). Falls back to the next class in the MRO
(the torch reference) when the tensors are not on a GPU, Triton is missing, or a shape is outside what the kernel handles.

    class TorchFastRef(TorchFastOps, TorchRef): ...
"""
from __future__ import annotations

import sys

import torch

from kyojin_core.backends.torch_ref import TorchRouter
from kyojin_core.graph.hc_fused import FusedHcBlocks
from kyojin_core.graph.logits_op import route_entry
from kyojin_core.graph.stored_linear import stream_linear
from kyojin_core.graph import stream_ops as SO
from kyojin_core.ext import portable_glue


try:
    from . import fastops_triton as fastops_kernels
except Exception:                                   # no triton (Mac, CPU box)
    fastops_kernels = None


def _on(*ts):
    return fastops_kernels is not None and all(t.is_cuda for t in ts if torch.is_tensor(t))   # cuda == hip for torch


from .common import is_pow2 as _pow2


class MultiRouter(TorchRouter):
    """sigmoid routers with a per-expert scale: the logits, then the sum + top-k + weights in one launch"""

    def logits(self, c):
        x, w = c.x.float() if c.x.dtype == torch.float16 else c.x, c.router
        if not (c.n_routers and torch.is_tensor(w) and torch.is_tensor(c.scale) and c.score == "sigmoid" and _on(x, w) and c.top_k <= 64 and w.shape[0] % c.n_routers == 0):
            return None
        for product in (self._cut, self._rows, self._stored):
            try:
                if (y := product(x, w)) is not None:
                    return y
            except Exception:                                    # no kernel for this device / dtype: the next product
                pass
        return super().logits(c)

    @staticmethod
    def _cut(x, w):                                              # few output columns on matrix units: every row count of a step
        from .wdtype_mm import cut_mm
        return cut_mm(x, w)

    @staticmethod
    def _rows(x, w):                                             # decode rows: a 16-bit router read in place
        from . import gemv_triton as gv
        return gv.gemv(x, w, 1, torch.float32) if gv.gemv_ok(x, w, 1) else None

    @staticmethod
    def _stored(x, w):
        if torch.version.hip:                                    # the bf16 WMMA product first (torch.mm(out_dtype=) is a slow fallback there)
            from .wdtype_mm import hip_mm
            if (y := hip_mm(x, w)) is not None:
                return y
        return torch.mm(x, w.t(), out_dtype=torch.float32) if x.dtype == w.dtype and x.dtype in (torch.bfloat16, torch.float16) else None

    def epilogue(self, c, lg):
        return fastops_kernels.route_multi_topk(lg, top_k=c.top_k, norm=c.norm, scale=c.scale, bias=c.bias, n_routers=c.n_routers)


class TorchFastOps(FusedHcBlocks):
    # hc_pre_norm / hc_residual_pre_norm (+ _ext): graph.hc_fused.FusedHcBlocks over the one-program-per-row kernels, at every pass size
    decode_rows, glue = sys.maxsize, portable_glue.LAUNCH

    def mhc_kit(self):
        return None if fastops_kernels is None else fastops_kernels.MHC

    def hc_collapse(self, x, pre=None, *, hc):
        if pre is not None and _on(x, pre) and x.dim() == 3 and _pow2(hc) and x.dtype in (torch.float32, torch.bfloat16, torch.float16):
            return fastops_kernels.hc_collapse(x, pre)
        return super().hc_collapse(x, pre, hc=hc)

    moe_route = route_entry(MultiRouter)

    def stream_read(self, x, *, eps, logit, norm):
        if _on(x, logit, norm) and x.dim() == 3 and x.is_contiguous() and x.dtype in (torch.float32, torch.bfloat16, torch.float16) and logit.numel() == x.shape[1] and norm.numel() == x.shape[2]:
            return fastops_kernels.stream_read(x, logit.contiguous(), norm.contiguous(), eps)
        return super().stream_read(x, eps=eps, logit=logit, norm=norm)

    def stream_write_read(self, x, u, u2=None, *, eps, max_forget, write, retention, logit, norm, logit2=None, norm2=None):
        """write + 1 or 2 reads in one launch (graph/fuse_stream), the bits of the launches it replaces, else those (an fp32 stream: the compiler of a CUDA card
        folds its multiply-add, other bits)"""
        reads = [(g, n) for g, n in ((logit, norm), (logit2, norm2)) if g is not None]
        us = [v for v in (u, u2) if v is not None]
        if (_on(x, *us, *(v for r in reads for v in r)) and x.dim() == 3 and x.numel() and x.shape[2] <= fastops_kernels.STREAM_WR_MAX_D
                and x.dtype in (torch.bfloat16, torch.float16) and x.is_contiguous()
                and fastops_kernels.stream_write_read_wins(x.shape[0], len(reads), u2 is not None, x.device)
                and all(v.dtype == x.dtype and v.is_contiguous() and v.shape == (x.shape[0], x.shape[2]) for v in us)
                and all(g.numel() == x.shape[1] and n.numel() == x.shape[2] for g, n in reads)):
            up, keep = self._stream_const((write, retention), ("swr", x.dtype, max_forget), lambda: tuple(
                g.reshape(-1).float().contiguous() for g in SO.stream_write_gates(self.stream_ops, write, retention, max_forget, self.stream_ops.dtype_of(x))))
            return fastops_kernels.stream_write_read(x, u, u2, up, keep, [(g.contiguous(), n.contiguous()) for g, n in reads], eps)
        return self.write_then_read(x, u, u2, eps=eps, max_forget=max_forget, write=write, retention=retention, logit=logit, norm=norm, logit2=logit2, norm2=norm2)

    def gdp_kernels(self, x, norm, *, dk, dv, conv_k, n_hh):
        if not (_on(x) and torch.is_tensor(norm)):
            return None
        from kyojin_core.backends import gdp_triton
        return gdp_triton.KERNELS if gdp_triton.supported(x, dk=dk, dv=dv, conv_k=conv_k, n_hh=n_hh) else None

    def _mlp_last(self, x):
        return lambda v, w: stream_linear(self, v, w, x)

    def _mlp_act(self, g, u, act, beta, linear_beta, limit, weights, dtype):
        gate, up, down = weights
        if act == "situ" and all(torch.is_tensor(w) for w in weights) and _on(g, u, *weights):
            return fastops_kernels.situ(g, u, beta, linear_beta, block=2048)
        if act.startswith("relu2_clamp@") and torch.is_tensor(up) and torch.is_tensor(down) and _on(u, up, down):
            return fastops_kernels.relu2_clamp(u, float(act.split("@")[1]))
        y = portable_glue.try_portable_swiglu(g, u, out_dtype=dtype) if act in ("silu", "swiglu") and not limit else None      # one launch, one rounding
        return y if y is not None else super()._mlp_act(g, u, act, beta, linear_beta, limit, weights, dtype)

    def _latent_ops(self, x, latent_in, latent_norm):
        if not (_on(x) and latent_norm is not None and torch.is_tensor(latent_in)):
            return super()._latent_ops(x, latent_in, latent_norm)

        from .wdtype_mm import scaled_mm

        def lin(a, m):                                           # Backend.linear_cast: plain casts, or the rocm kernels' load / store rounding
            if x.dtype == torch.float16 and a.shape[0] >= 256 and torch.is_tensor(m) and (y := scaled_mm(a.half(), m)) is not None:
                return y.to(m.dtype) if m is latent_in else y    # prompt rows: only the narrow side is cast. The experts sum in the latent rows' type: bf16 has the range
            return self.linear_cast(a, weight=m, xround=m.dtype, out_dtype=None if m is latent_in else x.dtype)
        return lin, fastops_kernels.latent_norm

    def logit_multimax(self, x, *, ranges, ts, fp32=False):
        if _on(x, ranges, ts) and ranges.numel() == 4 and ts.numel() == 4:
            return fastops_kernels.logit_multimax(x, ranges, ts, fp32)
        return super().logit_multimax(x, ranges=ranges, ts=ts, fp32=fp32)
