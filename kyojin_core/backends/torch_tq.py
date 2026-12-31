# SPDX-License-Identifier: MIT
"""TurboQuant KV ops mixin (rocm; cuda can reuse it): kv_tq_write / kv_tq_read in torch (bit-exact), attn_tq_decode through the native kernels
(kyojin_core/backends/torch_kv/tq_attn.py) on a GPU, the shared score path (engine/kv_window.TieredCache.attend) everywhere else or when the kernel does not cover the shape.
Format: kyojin_core/kv/tq_format.py. Nothing here runs unless one of these ops is called."""
from __future__ import annotations

from kyojin_core.graph.block_math import tq_decode
from kyojin_core.kv import tq_torch as TT

class TorchTq:
    def kv_tq_write(self, y, *, bits):
        return TT.tq_write(y, bits=bits)

    def kv_tq_read(self, words, scale, *, bits, dim, dtype=None):
        return TT.tq_read(words, scale, bits=bits, dim=dim, dtype=dtype)

    def attn_tq_decode(self, q, kpool, vpool, sink, ring, **kw):
        return tq_decode(TT, q, kpool, vpool, sink, ring, **kw)
