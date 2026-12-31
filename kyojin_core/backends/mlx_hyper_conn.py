"""MLX blocks of the hyper-connection family (catalog: hyper_connection, hyper_head; hc_residual / hc_collapse live once, in mlx_hc_streams):
graph/hc_block.HyperStreamBlocks compiled (identity form: post = magnitude * sigmoid + eps), what graph/hc_fused.identity_site leaves. Layout [T, hc, D].
The stateful n-gram engram lives in mlx_ngram_engram.py."""
from __future__ import annotations

from kyojin_core.graph.block_math import stream_cast
from kyojin_core.graph.hc_block import HyperStreamBlocks
from kyojin_core.graph.ops import get_ops


def _mx():
    import mlx.core as mx
    return mx


class HyperConnBlocks(HyperStreamBlocks):
    """graph/hc_block.HyperStreamBlocks over the MLX ops: gates in fp32, the stream sum in x's dtype into mx.fast.rms_norm"""
    widens = False

    @classmethod
    def _hc_gates(cls, x, *a, **k):
        return super()._hc_gates(x.astype(_mx().float32), *a, **k)

    @classmethod
    def _stream_sum_norm(cls, x, pre, eps, norm):
        mx = _mx()
        h = (x.astype(mx.float32) * pre[:, :, None]).sum(1)
        return mx.fast.rms_norm(stream_cast(get_ops("mlx"), h, "float16" if x.dtype == mx.float16 else str(x.dtype).split(".")[-1]), norm, eps)

    def hyper_head(self, x, *, eps_mode="inside", **k):
        return super().hyper_head(x if eps_mode == "inside" else x.astype(_mx().float32), eps_mode=eps_mode, **k)       # outside: the stream sum stays fp32


BLOCKS = {
    "add": "mx a + b",
    "expand_streams": "mx broadcast",
    "hyper_connection": "graph/hc_block.HyperStreamBlocks + mx.fast.rms_norm",
    "row_select": "x[-1:] | x",
    "hyper_head": "graph/hc_block.HyperStreamBlocks + mx.fast.rms_norm",
}
