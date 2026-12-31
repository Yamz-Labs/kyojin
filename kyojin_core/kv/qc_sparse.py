# SPDX-License-Identifier: MIT
"""Triton kernels of a QSA / kpool selection over the packed static KV store (kv/qc_static: int32 bit planes + one fp16 scale per 32
channels, H32-rotated), CUDA and ROCm alike, so kv/qc_rows no longer gathers + dequantises rows in torch:

  - sparse_decode: T >= 1 query rows (decode T = 1, verify T = 2..16) over the rows a PoolRows selects (k-row blocks top_p /
    valid_p + the tail block of each row's position). The twin of backends/kpool_triton._gqa_sparse_dec_kernel (same chunking, same
    selection, same merge) on the packed store: q is rotated once (H32), the K / V tiles are read packed and stay in the rotated domain
    (triton_paged._qc_load, the tiles of the packed decode kernels), each chunk's partial output is rotated back before
    the merge (the rotation is linear). Capture-safe: device tensors only, fixed shapes.
  - dequant: rows [0, n) of the store -> fp16 [n_kv, n, hd] in the model domain, one launch per store (K / V); prefill chunks with a
    selection then run the fp16 QSA prefill kernels on it (kv/qc_rows.attend_sel).
"""
from __future__ import annotations

import importlib

from kyojin_core.backends import caps

CH = 64                                                               # selected rows per program (as the fp16 kernel)
DQ_ROWS = 32                                                          # rows per program of the dequant kernel

def shape_ok(state: dict, n_head: int, n_kv: int, head_dim: int, kpool: int) -> bool:
    """a head width of one Triton tile, k-row blocks a power of two <= CH, a packed state without an exact ring"""
    return (caps.tile_width(head_dim) and n_head % n_kv == 0 and kpool > 0 and (kpool & (kpool - 1)) == 0 and kpool <= CH
            and state.get("_kvfmt") is not None and state.get("_kvwin") is None)


_TORCH_EXPORTS = frozenset((
    "HAVE", "covers", "sel_args", "_qc_sparse_dec_kernel", "_qc_dequant_kernel", "sparse_decode", "dequant",
))


def __getattr__(name: str):
    if name in _TORCH_EXPORTS:
        return getattr(importlib.import_module("kyojin_core.backends.torch_kv.qc_sparse"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
