# SPDX-License-Identifier: MIT
"""TurboQuant KV in torch (any device): kv_tq_write / kv_tq_read (bit-exact) and the entry of the decode op without a fused
kernel (native kernels: ext/csrc/kv/tq_attn.cu, launched by backends/torch_kv/tq_attn.py). Format and semantics: kyojin_core/kv/tq_format.py (normative), docs/TQ_COMMON.md.

The bit decode is written as index arithmetic (`code_index`) the layout the native kernels read."""
from __future__ import annotations

import importlib

_READ_ELEMS = 1 << 21
_PLANE = {6: (15, 2, 3), 5: (15, 1, 1), 4: (15, 0, 0), 3: (3, 1, 1), 2: (3, 0, 0)}      # mask A, left shift of A, mask B

_TORCH_EXPORTS = frozenset((
    "_i32", "_cb", "_mid", "rot_matrix", "unpack_codes", "tq_read", "tq_write",
    "TQKVCache",
))


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        return getattr(importlib.import_module("kyojin_core.backends.torch_kv.tq_torch"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def code_index(d, bits):
    """per element d (int or tensor in [0, D)): (word idx A, shift A, word idx B, shift B) inside the key's word row; the code is
    ((wA >> shA) & MA) << SB | ((wB >> shB) & MB) -- same formulas as the Triton kernel. bits 4: B absent."""
    g, i = d // 32, d % 32
    if bits == 6:
        return g * 6 + i // 8, (i % 8) * 4, g * 6 + 4 + i // 16, (i % 16) * 2
    if bits == 5:
        return g * 5 + i // 8, (i % 8) * 4, g * 5 + 4, i
    if bits == 3:
        return g * 3 + i // 16, (i % 16) * 2, g * 3 + 2, i
    if bits == 2:
        return g * 2 + i // 16, (i % 16) * 2, None, None
    return g * 4 + i // 8, (i % 8) * 4, None, None


def attn_fallback(q, kpool, vpool, sink, ring, **kw):
    """the decode op without a fused kernel (any device, any T >= 1): the score path shared with the other backends"""
    from kyojin_core.graph.block_math import tq_decode
    return tq_decode(importlib.import_module("kyojin_core.backends.torch_kv.tq_torch"), q, kpool, vpool, sink, ring, fused=False, **kw)
