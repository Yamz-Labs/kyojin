"""Reference / baseline of the routed MoE block: per routed expert and projection a `Mul1Gemv` (rot, GEMV, finalize; f32 out), swiglu with mlx
ops, host read of the router ids. Same tgk as the fused path gives bit-identical partials."""
import numpy as np
import mlx.core as mx
import mlx.nn as nn

from kyojin_core.ext.mlx import kernels as KN
from kyojin_core.ext.mlx.moe import Stack, pick_tgk


def swiglu_ref(g, u, limit: float, alpha: float = 1.0, beta: float = 0.0):
    """fp32, op by op like mlx-vlm's _swiglu (min / clip / silu * up); alpha / beta give swigluoai."""
    g, u = mx.minimum(g, limit), mx.clip(u, -limit, limit)
    if alpha == 1.0 and beta == 0.0:
        return nn.silu(g) * u
    return g * mx.sigmoid(g * alpha) * (u + beta)


class MoeUnfused:
    def __init__(self, gate: Stack, up: Stack, down: Stack, topk: int, limit: float = 10.0, wpre: bool = False):
        self.g, self.u, self.d, self.topk, self.limit, self.wpre = gate, up, down, topk, float(limit), wpre
        self._lin: dict = {}

    def _gemv(self, st: Stack, name: str, e: int, tgk: int):
        key = (name, e)
        if key not in self._lin:
            self._lin[key] = KN.Mul1Gemv(st.expert_trellis(e), np.array(st.suh[e]), np.array(st.svh[e]), rows=1, out_dtype=mx.float32, tgk=tgk, cb=st.cb)
        return self._lin[key]

    def __call__(self, x, ids, wts):
        rows = x.shape[0]
        npairs = rows * self.topk
        tgu, tdn = pick_tgk(self.g.kt, self.g.blocks, 2 * npairs), pick_tgk(self.d.kt, self.d.blocks, npairs)
        ids_h = np.array(ids).reshape(rows, self.topk).tolist()
        outs = []
        for r in range(rows):
            xr = x[r:r + 1]
            acc = None
            for j in range(self.topk):
                e = ids_h[r][j]
                a = swiglu_ref(self._gemv(self.g, "g", e, tgu)(xr), self._gemv(self.u, "u", e, tgu)(xr), self.limit)
                w = wts[r, j]
                if self.wpre:
                    a = a * w
                y = self._gemv(self.d, "d", e, tdn)(a)
                if not self.wpre:
                    y = y * w
                acc = y if acc is None else acc + y
            outs.append(acc)
        return mx.concatenate(outs, axis=0)
