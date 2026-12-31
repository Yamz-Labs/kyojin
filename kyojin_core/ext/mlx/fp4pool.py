# SPDX-License-Identifier: MIT
"""The MLX side of the packed KV slots (kv/packed_slots): codec = fp4pack (fp4 codes + e4m3 / ue8m0 scales), dense mirror = depthflat.

`PackedDsCache` keeps `compress` (pool) and `keys` as these slots; SEG / LAZY_POOL / LAZY_KEYS / MEMO_BYTES are read from this module at call time."""
from __future__ import annotations

from kyojin_core.kv import packed_slots as PS
from kyojin_core.kv.packed_slots import HITS, MEMO_BYTES, SEG, PackedView, SegSnapPk, _Pk, retained_walk, seg_class   # noqa: F401  (the slot API of this backend)

from . import fp4pack

LAZY_POOL = True                                   # the grid check of a pool append does not read back on the host (PoolSlots only)
LAZY_KEYS = True                                   # the same deferred grid check for the index keys (KeySlots); needs the depthflat mirror


class PackedSlots(PS.PackedSlots):
    ops, codec = "mlx", fp4pack
    seg_rows = property(lambda self: SEG)
    memo_bytes = property(lambda self: MEMO_BYTES)

    @staticmethod
    def mirrors():
        from . import depthflat
        return depthflat


class PoolSlots(PackedSlots):
    BLOCK, E4M3 = 16, True

    @property
    def lazy_check(self):                                   # KeySlots: the lazy check is LAZY_KEYS
        return LAZY_POOL


class KeySlots(PackedSlots):
    BLOCK, E4M3 = 32, False

    @property
    def lazy_check(self):                                   # the index-key append defers its on-grid host sync like the pool's
        return LAZY_KEYS
