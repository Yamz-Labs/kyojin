# SPDX-License-Identifier: MIT
"""Torch constructors of the `kyojin_core.weights.array_bind` providers (the kernel objects and device predicates only).
Runtime reads of `gguf_common._DRAFT_EXPERTS_Q8` go through the weights module so
existing monkeypatches keep working identically."""
from __future__ import annotations

import numpy as np
import torch

from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.weight_cache import FLOAT_DTYPES
from kyojin_core.weights.array_bind import ArrayKit
from kyojin_core.weights.fastload import to_device
from kyojin_core.weights.formats import NVFP4_FMT
from kyojin_core.weights.gguf_common import PerExpertStack, serve_dtype  # noqa: F401


class _TorchKit(ArrayKit):
    def device(self, device):
        return torch.device(device)

    def experts(self, w, s, mode, fac, rows, device):
        from kyojin_core.graph.packed_experts import PackedExperts
        return PackedExperts(torch.from_numpy(w.copy()).to(device), torch.from_numpy(s.copy()).to(device), mode, fac, rows)

    def joined_experts(self, fmt: str, device) -> bool:
        from kyojin_core.backends import foreign_quant_kernels as _fq
        return _fq.packed_pack_served(device) and _fq.matrix_unit_reads(device, (fmt,))

    def row_ids(self, ids, device):
        ids = torch.as_tensor(ids, device=device)
        return ids.reshape(-1).long(), ids.shape

    def pair_index(self, scales, weights, flat):
        return (scales.index_select(0, flat).int() << 8).repeat_interleave(8, 1) | weights.index_select(0, flat).int()

    def fq_shape_ok(self, t, shp) -> bool:
        from kyojin_core.backends import foreign_quant_kernels as _fq
        return len(shp) == 2 and _fq._is_fq_tensor(t) and _fq._shape_ok(t.fmt, int(shp[0]), int(shp[1]))

    def embed_table(self, t, device):
        from kyojin_core.backends.caps import free_vram_bytes
        from kyojin_core.engine.graph_decode_inputs import table_on_device
        from kyojin_core.engine.runtime_iface import device_allocated_bytes
        from kyojin_core.server.fit import reserve_bytes
        from kyojin_core.weights import residency
        if t.fmt == NVFP4_FMT and getattr(t, "parts", None):
            return self.NvfpRows(t, device)                     # packed: a dense copy of a vocabulary table costs 3.5x the bytes (GBs of KV room)
        free = free_vram_bytes(device)
        owed = 0 if free is None else max(0, int(residency.PACK_DEVICE_BYTES or 0) - device_allocated_bytes())
        if table_on_device(t, free, owed, int(reserve_bytes())):
            return self.stored_table(t, device)
        return super().embed_table(t, device)

    def stored_table(self, t, device):
        """a float table on the device in its stored type: `table[ids]` gives the rows RowTable.rows gives (the widening to fp32 is exact)"""
        raw = to_device(self.o, self.o.put(np.ascontiguousarray(t.view())), device)
        return self.o.view(raw.reshape(-1), FLOAT_DTYPES[t.fmt]).reshape(tuple(t.shape))

    def exl3_gather(self, packed, flat, codebook, signs):
        from kyojin_core.ext import portable_glue
        return portable_glue.try_portable_exl3_rows(packed, flat, codebook, signs)


KIT = _TorchKit(get_ops("torch"))
RowTable, LazyStack, Q8DenseStack, DeviceRows = KIT.RowTable, KIT.LazyStack, KIT.Q8DenseStack, KIT.DeviceRows
NvfpRows = KIT.NvfpRows
dequant, weights, embed_table, dense_or_raw = KIT.dequant, KIT.weights, KIT.embed_table, KIT.dense_or_raw
_dev_dequant = KIT.dev_dequant
