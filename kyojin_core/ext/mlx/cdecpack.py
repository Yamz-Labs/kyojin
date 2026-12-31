# SPDX-License-Identifier: MIT
"""cdecpack: the attention reads the K pool rows its top-k names from a packed layer, without building the layer's dense mirror.

`compact` gathers those rows of codes, unpacks only them and remaps the indices to the slab. The kernels use an index purely as a row address with the
bound test `0 <= idx < N`, so a row gathered by `unpack(codes[i]) == unpack(codes)[i]` (rows and blocks are independent) is read with the same bits, in
the same order, as the dense row it replaces; an index outside [0, n) stays -1. Taken for a compressed MlaDsa pool (`forced_packed`).
"""
from __future__ import annotations

import mlx.core as mx

from . import fp4pack

HITS = {"compact": 0, "rows": 0}


def compact(view, idx):
    """(rows, remap): `view` a PackedView (any object with codes / scales / n / dtype), `idx` int32 of any shape (-1 = no entry).
    rows [1, M, D] with M = idx.size are the dense fp16 rows of the entries idx names (unpacked from the gathered codes only); remap has idx's shape and holds the
    slot of each entry in `rows`, -1 where idx is outside [0, view.n)."""
    shape = idx.shape
    flat = idx.reshape(-1).astype(mx.int32)
    valid = (flat >= 0) & (flat < view.n)
    safe = mx.where(valid, flat, 0)
    rows = fp4pack.unpack(view.codes[0][safe], view.scales[0][safe], view.block, view.e4m3, view.dtype)[None]
    remap = mx.where(valid, mx.arange(flat.size, dtype=mx.int32), -1).reshape(shape)
    HITS["compact"] += 1
    HITS["rows"] += int(flat.size)
    return rows, remap
