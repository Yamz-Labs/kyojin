"""MLX `engram_qk` block (DeepSeek-V4.1 Engram) on SSD-resident tables (weights.rowtable.SsdRowTable).

The table (2 x ~95 GiB: f8_e4m3 [rows, 256] + f8_e8m0 [rows, 8]) is never loaded: the row ids come from the token ids only (served `kyojin_mlx.engram_rows.RowMap`,
the block's row-id function), the rows are read on demand by parallel pread with dedup, and the rows of the OTHER Engram layers are prefetched as soon as the
first Engram layer has its ids (the I/O overlaps the layers in between). Values: `mx.dequantize` mxfp8, then the mlx-vlm
Engram maths (`fake_quant_fp8_ue8m0`, wkv, gate score, apply gate) unchanged."""
from __future__ import annotations

from kyojin_core.graph import engram_block as _EB
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.rowtable import EngramRows

from .mlx import _km


class SsdEngramTable(EngramRows):
    """What the Binder returns for a flagged table tensor (reads: weights/rowtable.EngramRows); mxfp8 rows dequantised by MLX."""

    @staticmethod
    def array(a):
        import mlx.core as mx
        return mx.array(a)

    @staticmethod
    def dequant(w8, scale, shape):
        import mlx.core as mx
        w = w8.view(mx.uint32)                                           # [n, 64]: 256 e4m3 bytes
        rows = mx.dequantize(w, scale, None, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        return rows.reshape(tuple(shape) + (rows.shape[-1],))


class QkEngramState(_EB.QkEngramState):
    def rows_module(self):
        return _km("engram_rows")


class MlxEngramQk(_EB.EngramQkBlocks):
    @property
    def engram_ops(self):
        return get_ops("mlx")


BLOCKS = {"engram_qk": "SSD-resident Engram rows (SsdRowTable, RowMap ids, prefetch of the later layers) + native MLX engram maths"}
