# SPDX-License-Identifier: MIT
"""MLX leaves of the vision towers of graph/vision_towers.py, and their registration."""
from __future__ import annotations

import numpy as np

import mlx.core as mx  # backend guard: without mlx, vision.import_towers skips this module

from kyojin_core.graph import vision_towers as T
from kyojin_core.graph.ops import get_ops
from kyojin_core.vision.vit_config import KINDS, VIT_MODEL_TYPES
from kyojin_core.weights.ids.traits import ids_implying

# FP8 bytes stay uint8 (the dequant kernels read them), as mx.load hands them out
_DTYPES = {"f64": "float64", "f32": "float32", "f16": "float16", "bf16": "bfloat16", "i64": "int64", "i32": "int32", "i16": "int16",
           "i8": "int8", "u8": "uint8", "bool": "bool_", "u16": "uint16", "u32": "uint32", "u64": "uint64", "f8_e4m3": "uint8",
           "f8_e5m2": "uint8", "f8_e8m0": "uint8"}


def _hi(x):
    """x with the low 13 mantissa bits cleared: exact through a matrix unit that keeps 10 of fp32's 23 mantissa bits"""
    return mx.view(mx.view(x, mx.uint32) & mx.array(0xFFFFE000, mx.uint32), mx.float32)


def _mm_split(x, w):
    """x @ w.T to ~1e-6 relative where fp32 matmuls truncate the operands (~1e-3): x = xh + xl, w = wh + wl, x w ~ xh wh + xh wl + xl wh
    (xl wl ~ 2^-20 dropped); the split runs per call, no second weight copy"""
    xh, wh = _hi(x), _hi(w)
    t = lambda m: m.swapaxes(-1, -2)                                     # noqa: E731  (batched: [..., n, k] operands)
    return xh @ t(wh) + (xh @ t(w - wh) + (x - xh) @ t(wh))


class MlxLeaf(T.VisionLeaf):
    o = get_ops("mlx")
    cos, sin = staticmethod(mx.cos), staticmethod(mx.sin)

    @staticmethod
    def wrap(a):
        return mx.array(np.ascontiguousarray(a))

    host = bias = wrap

    @staticmethod
    def from_raw(b, fmt, shape, key):
        name = _DTYPES.get(fmt)
        if name is None:
            raise ValueError(f"{key}: dtype {fmt} not supported for a vision tower")
        return mx.array(np.array(b)).view(getattr(mx, name)).reshape(shape)

    def device(self, name):
        return name

    def place(self, a, dtype):
        return a.astype(getattr(mx, dtype))

    def keep(self, a):
        return a.astype(mx.float32)

    def weight(self, a):
        return a                                                        # native dtype: MLX matmuls promote

    def host_patches(self, patches):
        return mx.array(np.ascontiguousarray(patches, dtype=np.float32))

    def vit_dtype(self, cfg):
        return "float32" if cfg.compute.startswith("f32") else "float16"   # residual stream and norms fp32, matmuls fp16

    def merger_dtype(self):
        return "bfloat16"

    def ln(self, x, w, b, eps):
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, eps)

    def matmul(self, x, w, split=False):
        return _mm_split(x.astype(mx.float32), w) if split and w.dtype == mx.float32 else super().matmul(x, w)

    def dense_weight(self, tbl, key):
        """the dense weight; modelopt block-scaled uint8 weights are dequantized once at load: MXFP8 (1 byte / weight, e8m0 scale per 32
        columns) or NVFP4 (2 weights / byte, e4m3 scale per 16 columns, times weight_scale_2), told apart by the weight / scale column ratio"""
        w = tbl.get(f"{key}.weight")
        if w is None or w.dtype != mx.uint8:
            return w
        scale, scale2 = tbl.get(f"{key}.weight_scale"), tbl.get(f"{key}.weight_scale_2")
        if scale is None:
            raise ValueError(f"vision: {key}: uint8 weight without weight_scale")
        ratio = w.shape[-1] // scale.shape[-1]
        if ratio == 32:
            return mx.from_fp8(w, mx.float32) * mx.repeat(mx.power(2.0, scale.astype(mx.float32) - 127.0), 32, axis=1)
        if ratio == 8:
            d = mx.dequantize(w.view(mx.uint32), scale, group_size=16, bits=4, mode="nvfp4").astype(mx.float32)
            return d if scale2 is None else d * scale2.astype(mx.float32)
        raise ValueError(f"vision: {key}: weight/scale column ratio {ratio} is neither mxfp8 (32) nor nvfp4 (8)")

    def group_kernel(self, parts, key, stats):
        """backends/mlx_exl3.Exl3MlxLinear (ext/mlx exl3_linear kernel)"""
        from kyojin_core.backends.mlx_exl3 import Exl3MlxLinear
        return Exl3MlxLinear(dict(parts), parts["svh"].shape[0], parts["suh"].shape[0])

    def tick(self, *arrays):
        mx.eval(*arrays)

    def releaser(self):
        return mx.clear_cache

    def free(self):
        mx.clear_cache()


class MlxVitTower(MlxLeaf, T.VitTower):
    def attend(self, q, k, v):
        if self.cfg.compute != "f32_split":
            return super().attend(q, k, v)
        sc = q.shape[3] ** -0.5                                           # explicit scores with exact products (_mm_split)
        return _mm_split(mx.softmax(_mm_split(q, k) * sc, axis=-1), v.swapaxes(-1, -2))


@T.register(*VIT_MODEL_TYPES, *ids_implying("vit_kind"), *KINDS, backend="mlx")
class MlxVitContractTower(T.VitServe):
    TOWER, DROPS = MlxVitTower, True


@T.register("pixtral_mistral", backend="mlx")
class PixtralTowerMlx(MlxLeaf, T.PixtralTower):
    pass


@T.register("muse_glimmer_vision", backend="mlx")
class MlxRope2dWindowTower(MlxLeaf, T.WindowTower):
    VRAM_GIB = 2.0                                  # fully resident on the unified-memory device once the first image is encoded

    def residency(self, tree):
        self._hw = None                             # the arrays are copies: the host weights go
        return super().residency(tree)


@T.register(*ids_implying("vision_layout"), backend="mlx")
class Rope2dVitTower(MlxLeaf, T.HalfRopeTower):
    pass
