# SPDX-License-Identifier: MIT
"""Activation fake-quantization FP8 E4M3 UE8M0 on one Metal kernel (the maths: weights/fake_quant.py).
Native implementation for kyojin_core without any mlx_vlm dependency."""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.graph.ops import get_ops
from kyojin_core.weights import fake_quant as _FQ

_FP8_KERN = None
_FP8_KERN_TRIED = False


def _fp8_kernel():
    global _FP8_KERN, _FP8_KERN_TRIED
    if not _FP8_KERN_TRIED:
        _FP8_KERN_TRIED = True
        if mx.metal.is_available():
            _FP8_KERN = mx.fast.metal_kernel(
                name="kyojin_fp8_roundtrip",
                input_names=["x"],
                output_names=["out"],
                source="""
                    uint i = thread_position_in_grid.x;
                    float value = float(x[i]);
                    float amax = metal::max(metal::simd_max(metal::abs(value)), 1e-4f);
                    uint bits = as_type<uint>(amax * (1.0f / 448.0f));
                    uint exponent = (bits >> 23) + ((bits & 0x7fffff) != 0);
                    float scale = as_type<float>(exponent << 23);
                    float v = metal::clamp(value / scale, -448.0f, 448.0f);
                    uint vbits = as_type<uint>(metal::abs(v));
                    uint qexp = metal::max(int(vbits >> 23) - 3, 118);
                    float step = as_type<float>(qexp << 23);
                    out[i] = T((metal::rint(v / step) * step) * scale);
                """,
                ensure_row_contiguous=True,
            )
    return _FP8_KERN


def fake_quant_fp8_ue8m0(x: mx.array, block: int = 32) -> mx.array:
    """FP8 E4M3 round-trip with power-of-two UE8M0 scales (one Metal kernel for blocks of 32 on the GPU)."""
    kern = _fp8_kernel()
    if kern is not None and mx.default_device() == mx.gpu and block == 32 and x.shape[-1] % block == 0 and x.size:
        return kern(
            inputs=[x],
            template=[("T", x.dtype)],
            grid=(x.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[x.dtype],
        )[0]
    return _FQ.fp8_ue8m0(get_ops("mlx"), x, block)
