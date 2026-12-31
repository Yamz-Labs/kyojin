# SPDX-License-Identifier: MIT
"""Exl3Linear: an EXL3 trellis linear as an MLX module. The routes and launch sequences are graph/exl3_linear.MlxExl3Linear."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from ...graph.exl3_linear import MlxExl3Linear

from . import kernels as KN, metal_nax as NX, tuning as TN
from . import mma_gemv as MM, tile_gemm as TG


class Exl3Linear(MlxExl3Linear, nn.Module):
    """graph/exl3_linear.MlxExl3Linear bound to the Metal kernel modules, as an MLX module."""

    kn, nax_mod, tile_mod, mma_mod, tn_mod = KN, NX, TG, MM, TN
    _floats = (mx.float16, mx.float32)
