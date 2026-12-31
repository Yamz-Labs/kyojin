"""Multi-stream (mHC) plumbing + sliding-window / pool attention-side blocks for the MLX backend: pure mx (mlx_swa_pool.py). Output dtype = input dtype."""
from __future__ import annotations

from .mlx_swa_pool import MlxSwaPool
from kyojin_core.graph import stream_ops as SO
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.stream_block import StreamLinearBlocks, WideStreamBlocks


class MlxHcStreams(WideStreamBlocks, StreamLinearBlocks, MlxSwaPool):
    @property
    def stream_ops(self):
        return get_ops("mlx")

    def _stream_norm(self, r, norm, eps):
        import mlx.core as mx
        return mx.fast.rms_norm(r, self._stream_const(norm, ("srn", r.dtype), lambda: norm.astype(r.dtype)), eps)

    def _one_launch(self, x) -> bool:
        """the streams the read kernels take: 16-bit, a row of at most 1024 threads x 4 elements"""
        import mlx.core as mx
        return x.ndim == 3 and x.size > 0 and x.dtype in (mx.bfloat16, mx.float16) and 8 <= x.shape[-1] <= 4096 and x.shape[-1] % 4 == 0 and mx.default_device() == mx.gpu

    def stream_write_read(self, x, u, u2=None, *, eps, max_forget, write, retention, logit, norm, logit2=None, norm2=None):
        """write + 1 or 2 reads in one launch (portable_stream_write_read_core, the bits of the launches it replaces), else those"""
        import mlx.core as mx
        if not self._one_launch(x) or any(v is not None and v.dtype != x.dtype for v in (u, u2)):
            return self.write_then_read(x, u, u2, eps=eps, max_forget=max_forget, write=write, retention=retention, logit=logit, norm=norm, logit2=logit2, norm2=norm2)
        from kyojin_core.ext.mlx import gpu_port_glue as G
        o, dt, S = self.stream_ops, x.dtype, x.shape[1]
        logits, norms = ((logit,), (norm,)) if logit2 is None else ((logit, logit2), (norm, norm2))
        pad = lambda v: mx.concatenate([v.reshape(-1), mx.zeros((8,), v.dtype)])
        wr, rt = self._stream_const((write, retention), ("swr", dt, max_forget),
                                    lambda: tuple(pad(v) for v in SO.stream_write_gates(o, write, retention, max_forget, o.dtype_of(x))))
        g = self._stream_const(logits, ("srg2", dt), lambda: pad(mx.concatenate([SO.stream_read_gate(o, v, o.dtype_of(x)).reshape(-1) for v in logits])))
        return tuple(G.stream_write_read(x, u, u2, wr, rt, g, self._stream_const(norms, ("srn2", dt), lambda: mx.stack([v.astype(dt) for v in norms])), eps))

    def stream_read(self, x, *, eps, logit, norm):
        """one launch on a 16-bit stream (the shared portable_stream_read_core, bit-equal to the array form); else the common body"""
        import mlx.core as mx
        if not self._one_launch(x):
            return super().stream_read(x, eps=eps, logit=logit, norm=norm)
        from kyojin_core.ext.mlx import gpu_port_glue as G
        # tiled: MLX binds an input of under 8 elements in another address space
        g = self._stream_const(logit, ("srg", x.dtype), lambda: mx.tile(SO.stream_read_gate(self.stream_ops, logit, self.stream_ops.dtype_of(x)).reshape(-1), 8))
        return G.stream_read(x, g, self._stream_const(norm, ("srn", x.dtype), lambda: norm.astype(x.dtype)), eps)

    def group_launch(self, x, weight, groups):
        """fp8 bytes + block scales read in place, or fp32 rows over a narrower stored weight (mlx_gemv32)"""
        from kyojin_core.weights.fp8_block import Fp8BlockWeight
        from . import mlx_gemv32 as G
        if isinstance(weight, Fp8BlockWeight):
            return G.group_linear_fp8(x, weight, groups)
        return G.group_gemv_f32acc(x, weight, groups) if weight.dtype != x.dtype and G.supported(x, weight, groups) else None


BLOCKS = {"stream_read": "wide-residual read + RMSNorm in one launch, one core for every GPU", "stream_write_read": "wide-residual write + the reads after it in one launch", "stream_write": "wide-residual write, one core for every GPU", "expand_streams": "mx broadcast", "hc_collapse": "mx fp32 sum over streams", "hc_residual": "mx fp32 mHC post (post * out + comb^T x)", "row_select": "x[-1:] | x", "group_linear": "batched matmul over groups (graph/group_linear)", "rope_head_norm": "pure mx (fp32, cos / sin tables)", "swa_kv_append": "pure mx, rows appended to the window state", "attn_swa_pool": "pure mx, fixed-shape state, chunk-safe, compile-safe at T=1"}
