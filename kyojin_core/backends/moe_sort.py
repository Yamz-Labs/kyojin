# SPDX-License-Identifier: MIT
"""The ONE expert sort / tile plan of the grouped routed-MoE kernels (torch: cuda, rocm, torch ref)."""
from __future__ import annotations

import torch

from kyojin_core.graph.grouped_experts import Grouped, Tiles
from kyojin_core.graph.moe_block import fp16_rows


def sort_offsets(flat, n_bins: int, cache: dict | None = None):
    """(order, offs): the stable permutation grouping the assignments by expert id, and offs [n_bins + 1] int64 (offs[e] = assignments to ids < e); ids are
    in [0, n_bins) (a masked slot is its own bin). One sort + searchsorted, no host sync (torch.bincount on a GPU reads min / max back: a sync per MoE layer).
    Keys go 16-bit when the ids fit (the radix sort runs 2 passes instead of 8); `cache` keeps the bounds across calls (no allocation inside a graph capture)."""
    key = flat.to(torch.int16) if n_bins <= 32767 else flat
    skey, order = torch.sort(key, stable=True)
    ck = ("sort_bounds", str(flat.device), n_bins, key.dtype)
    bounds = cache.get(ck) if cache is not None else None
    if bounds is None:
        bounds = torch.arange(n_bins + 1, device=flat.device, dtype=key.dtype)
        if cache is not None:
            cache[ck] = bounds
    return order, torch.searchsorted(skey, bounds)


def tile_table(t: Tiles):
    """(expert int32 [n], first pass row int32 [n], rows int32 [n]) of every tile of a plan (rows 0 = unused tile): the kernels launch one program per
    entry, device ops only"""
    E, dev = t.off.numel() - 1, t.off.device
    b = torch.arange(t.n, device=dev, dtype=t.first.dtype)
    e = torch.searchsorted(t.first[1:], b, right=True).clamp_(max=E - 1)
    r0 = t.off[e] + (b - t.first[e]) * t.tile
    nr = torch.where(b < t.first[-1], torch.clamp(t.off[e + 1] - r0, max=t.tile), torch.zeros_like(r0))
    return e.to(torch.int32), r0.to(torch.int32), nr.to(torch.int32)


def padded_rows(t: Tiles, flat, pad_row: int = -1, idle_expert: int = -1):
    """(tile_expert int32 [n], rowmap int32 [n * tile]) of the expert ids `flat` the plan groups: the pairs of every tile in pair order, pad rows = pad_row,
    unused tiles = idle_expert. One scatter over the pairs: the gather over all the tile rows costs 2 % of a 2048-row layer on gfx1151."""
    dev, e = flat.device, flat[t.order].long()
    rowmap = torch.full((t.n * t.tile,), pad_row, dtype=torch.int32, device=dev)
    rowmap[t.first[e] * t.tile + (torch.arange(e.numel(), device=dev) - t.off[e])] = t.order.int()
    b = torch.arange(t.n, device=dev)
    te = torch.searchsorted(t.first[1:], b, right=True)
    return torch.where(b < t.first[-1], te, idle_expert).int().contiguous(), rowmap


class PaddedGrouped(Grouped):
    """kernels fed by `padded_rows`: fp16 saturated token rows, one program per tile over (expert of the tile, its pairs)"""
    pad_row = idle_expert = -1

    def rows(self, c, t):
        self.te, self.rowmap = padded_rows(t, c.sel.reshape(-1), self.pad_row, self.idle_expert)
        return fp16_rows(self.o, c.x).contiguous()
