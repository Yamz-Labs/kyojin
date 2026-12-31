# SPDX-License-Identifier: MIT
"""OCP MX FP8 block weights (E4M3 bytes + UE8M0 exponent scale per 32 elements, group size 32): the pack stores `<p>.weight` F8_E4M3
[N, K] bytes and `<p>.weight_scale_inv` (some exporters: `.weight_scale`) U8 [N, K/32] with value = e4m3 * 2**(code - 127).

    dense_rows(q, s, lo, hi)        -> float32 [hi - lo, K] rows of the pair (numpy, mmap-friendly)

"""
from __future__ import annotations

import numpy as np

from .formats import e4m3_lut


def dense_rows(q, s, lo: int, hi: int) -> np.ndarray:
    q = np.asarray(q, np.uint8)[lo:hi]
    s = np.asarray(s, np.uint8)[lo:hi]
    k = q.shape[1]
    if k % 32 or s.shape != (q.shape[0], k // 32):
        raise ValueError(f"mxfp8 scale {s.shape} does not match weight {q.shape}")
    sc = np.exp2(s.astype(np.float32) - 127.0)
    return (e4m3_lut()[q].reshape(q.shape[0], k // 32, 32) * sc[:, :, None]).reshape(q.shape[0], k)
