"""Wide-residual stream read / write (S parallel residual streams, sigmoid-gated), one body for every backend.

A backend sets `stream_ops` (its OpTable) and may override:
  _stream_norm(r, norm, eps)      RMSNorm of the read sum (default: fp32 reference)
  glue                            launcher of graph/glue_ops (default: none)
Fused kernels that replace a whole block stay in the backend and call super() outside their shapes.
"""
from __future__ import annotations

from functools import partial

from . import glue_ops as GO
from . import stream_ops as SO
from .group_linear import group_gemm
from .weight_cache import per_weight, widened


class WideStreamBlocks:
    glue = None

    def _stream_const(self, weights, tag, fn):
        """a value derived from `weights` alone: computed and evaluated once, outside the per-token graph"""
        return per_weight(self.stream_ops, self.__dict__.setdefault("_stream_w", {}), weights, tag, fn)

    def _stream_norm(self, r, norm, eps):
        o = self.stream_ops
        rf = o.cast(r, "float32")
        return o.cast_like(rf * o.rsqrt(o.mean_last(rf * rf) + eps) * o.cast(norm, "float32"), r)

    def stream_read(self, x, *, eps, logit, norm):
        """wide-residual read (vLLM mistral_large5 WideResidualReadout.read_normed): the sigmoid-weighted stream sum in x dtype, then RMSNorm"""
        o = self.stream_ops
        f = self._stream_const(logit, ("sr", x.dtype), lambda: SO.stream_read_gate(o, logit, o.dtype_of(x)))
        return self._stream_norm((x * f).sum(1), norm, eps)

    def stream_write(self, x, u, *, max_forget, write, retention):
        """wide-residual write (WideResidualConnection.write): x * retention + 2 sigmoid(write) * u; gates, u and x * retention rounded to the
        stream dtype, then one fp32 multiply-add (= portable_stream_write_core)"""
        o, g = self.stream_ops, self.glue
        wr, rt = self._stream_const((write, retention), ("sw", x.dtype, max_forget), lambda: SO.stream_write_gates(o, write, retention, max_forget, o.dtype_of(x)))
        u = o.cast_like(u, x)
        y = GO.stream_write(g, x, u, wr, rt) if g is not None and g.picks("stream_write", x) else None
        return SO.stream_write_mix(o, x, u, wr, rt) if y is None else y

    def write_then_read(self, x, u, u2=None, *, eps, max_forget, write, retention, logit, norm, logit2=None, norm2=None):
        """the composition a fused stream_write_read stands for"""
        x = self.stream_write(x, u if u2 is None else self.add(u, u2), max_forget=max_forget, write=write, retention=retention)
        return (x, *(self.stream_read(x, eps=eps, logit=g, norm=n) for g, n in ((logit, norm), (logit2, norm2)) if g is not None))

    def hc_collapse(self, x, pre=None, *, hc):
        return x[:, 0] if pre is None else self.stream_ops.fused(("collapse", x.shape[1]), partial(SO.collapse, self.stream_ops))(x, pre)


class StreamLinearBlocks:
    """the grouped linear over `stream_ops`"""

    def group_launch(self, x, weight, groups):
        """x through the backend's grouped kernel (any float dtype), None = no kernel for this shape / storage"""
        return None

    def group_linear(self, x, *, groups, weight):
        """x [T, groups * K] through one [R, K] weight per group (weight [groups * R, K]) -> [T, groups * R]. fp8 bytes + 128x128 block scales kept native
        by the loader (weight.fp8_scale) are dequantized exactly; a tracing library widens a stored weight once, not at every token"""
        o, y = self.stream_ops, self.group_launch(x, weight, groups)
        if y is None:
            w, sc = weight, getattr(weight, "fp8_scale", None)
            if sc is not None:                                       # the grid is cropped: a weight need not end on a block
                w = o.cast(w, "float32") * o.repeat_heads(o.repeat_heads(sc, 128, 0), 128, 1)[:w.shape[0], :w.shape[1]]
            y = group_gemm(o, x, widened(o, w, x.dtype) if o.TRACES else o.cast(w, x.dtype), groups)
        return o.cast(y, x.dtype)
