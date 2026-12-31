"""MLX primitives of the n-gram `engram` block (body: graph/engram_block.NgramEngramBlocks)."""
from __future__ import annotations

from kyojin_core.graph import engram_block as _EB
from kyojin_core.graph.ops import get_ops


class NgramEngramBlocks(_EB.NgramEngramBlocks):
    engram_ops, engram_round = get_ops("mlx"), False

    def _engram_weights(self, state, x, weights):
        import mlx.core as mx
        from kyojin_core.graph.ops import get_ops
        from kyojin_core.graph.weight_cache import widened

        def f32(a):
            if type(a) is dict and a.get("fmt") in ("affine4", "affine8"):
                return mx.dequantize(a["w"], a["scales"], a["biases"], group_size=a.get("group_size", 64),
                                     bits=4 if a["fmt"] == "affine4" else 8).astype(mx.float32)
            return widened(get_ops("mlx"), a, mx.float32)
        return tuple(a if i == 1 else f32(a) for i, a in enumerate(weights))            # kv goes to the linear as stored

    def _glue(self):
        from kyojin_core.ext.mlx.gpu_port_glue import LAUNCH
        return LAUNCH


BLOCKS = {
    "engram": "numpy n-gram hash + row table + engram_forward op order (mx f32)",
}
