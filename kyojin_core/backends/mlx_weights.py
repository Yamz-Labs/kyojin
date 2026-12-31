# SPDX-License-Identifier: MIT
"""MLX weight binding (interface: weights/binding.WeightBinding). The EXL3 pack is read through the numpy reader, linears and experts
are bound to the trellis kernels of backends/mlx_exl3. Returned by MLXBackend.weight_binding(); mlx is imported inside the method
bodies."""
from __future__ import annotations

import numpy as np

from kyojin_core.weights.binding import BindingBase


class MlxWeightBinding(BindingBase):
    NAME = "mlx"
    PACKED_EXPERTS = True
    FP8_BLOCK = True        # block-128 fp8 group_linear weights stay fp8 bytes + scale grid (Fp8BlockWeight), read in place by backends/mlx_gemv32.group_gemv_fp8blk
    NATIVE_EXL3 = True

    def exl3_source(self, path):
        from kyojin_core.weights.hc_hybrid_exl3 import NpPackSource
        return NpPackSource(path, self.ops)

    def exl3_linear(self, parts, factory):
        from .mlx_exl3 import Exl3MlxLinear
        return Exl3MlxLinear(parts, parts["svh"].shape[0], parts["suh"].shape[0], factory)

    def exl3_experts(self, per, beta, linear_beta, mm):
        from .mlx_exl3 import Exl3MlxExperts
        return Exl3MlxExperts(per, beta, linear_beta, mm)

    def fp8_block(self, u8, scale):
        import mlx.core as mx
        from kyojin_core.graph.ops import get_ops
        from kyojin_core.weights.fp8_block import Fp8BlockWeight
        return Fp8BlockWeight(get_ops("mlx"), mx.array(np.ascontiguousarray(u8, np.uint8)), mx.array(np.ascontiguousarray(scale, np.float32)))

    def packed_experts(self, src, layer, n_expert, beta, linear_beta):
        from .mlx_pack_backend import PackedExperts
        return PackedExperts(src, layer, n_expert, beta, linear_beta)
