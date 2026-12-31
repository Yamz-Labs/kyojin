"""Torch primitives of the PLE n-gram block (body: graph/ple_block): the static device buffers a captured graph reads its rows from, the in-place conv
history and the kernel launches; TorchPleNgram is the mixin of TorchRef."""
from __future__ import annotations

import numpy as np
import torch
from kyojin_core.graph import ple_block as _PB
from . import host_copy
from .torch_block_ops import TorchBlockOps


def _host(rows):
    """rows as read (numpy, or floats a row table decoded) as a tensor"""
    return torch.from_numpy(rows) if isinstance(rows, np.ndarray) else rows.float()


def _pinned(shape, dev, dtype=torch.int16):
    return torch.empty(shape, dtype=dtype, pin_memory=dev.type != "cpu" and torch.cuda.is_available())


class TorchPleOps(TorchBlockOps, _PB.ArrayPleOps):
    """torch side of graph.ple_block: the rows of a step of T <= 8 live in static buffers and the conv history is updated IN PLACE (a captured graph
    holds their addresses); the history keeps no spare rows"""
    conv_spare = 0

    def on_card(self):
        return self.device.type != "cpu"

    def codebook(self):
        from .torch_weights_backend import KIT
        return KIT.codebook(self.device)

    def staged(self, be, states, T):
        """the static buffers ple_ngram_prepare filled for this step (a captured graph reads them on every replay)"""
        capturing, one = self.traced(), len(states) == 1
        bufs = [st.get("_packed") if T == 1 else (st.get("_packed_m") or {}).get(T) for st in states]
        ready = [capturing or st.get("_packed_ready", 0) == T for st in states]
        if one:
            states[0].pop("_packed_ready", None)
            if capturing and bufs[0] is None:
                raise RuntimeError(f"PLE rows of a captured {T}-row step were not staged")
            return bufs[0] if ready[0] and 1 <= T <= 8 else None
        if T != 1 or not all(ready) or any(not torch.is_tensor(b) or b.device != self.device for b in bufs) or any(st.get("_ple_taps") for st in states) \
                or len({(tuple(b.shape), b.dtype) for b in bufs}) != 1:
            return None
        for st in states:
            st.pop("_packed_ready", None)
        return torch.cat(bufs, 0)

    def stage(self, state, T, rows):
        src, dev = _host(rows), self.device
        if not 1 <= T <= 8:
            return host_copy.move(src, dev) if src.device != dev else src.to(dev, copy=isinstance(rows, np.ndarray))
        if isinstance(rows, np.ndarray):                                    # through a reusable pinned buffer: no allocation per round, async copy
            pins = state.setdefault("_stage_m", {})
            if T not in pins or pins[T].shape != src.shape:
                pins[T] = _pinned(src.shape, dev)
            src = pins[T].copy_(src)
        buf = self.static_copy(state.setdefault("_packed_m", {}), T, src, dev)
        if T == 1:                                                          # the buffer of the last one-row step: this session's own, or its view of a joint round's (stage_many)
            state["_packed"] = buf
        return buf

    def stage_ahead(self, state, T, rows):
        """marked for the replay that reads the static buffer"""
        buf = self.stage(state, T, rows)
        if 1 <= T <= 8:
            state["_packed_ready"] = T
        return buf

    def stage_many(self, states, rows, table, cache):
        """one row per session, read at once: ONE pinned buffer, ONE copy into a device buffer [N, heads, W] kept in `cache`; session i's `_packed` is
        its view (a fixed address)"""
        src = _host(rows).reshape(len(states), -1, rows.shape[-1])
        key = (id(table), tuple(src.shape), src.dtype, src.device.type, str(self.device))
        if key not in cache:                                              # rows a table decoded on the card need no pinned buffer
            cache[key] = _pinned(src.shape, self.device, src.dtype) if src.device.type == "cpu" else None, torch.empty(src.shape, dtype=src.dtype, device=self.device)
        pin, buf = cache[key]
        buf.copy_(src if pin is None else pin.copy_(src), non_blocking=True)
        for st, d in zip(states, buf):
            v = st.get("_packed")
            if v is None or v.data_ptr() != d.data_ptr() or v.shape != d.shape:
                st["_packed"] = d
            st["_packed_ready"] = 1
        return buf

    def stage_prefix(self, cache, name, rows, total):
        """`rows` [n, W] into the first n rows of a static buffer [total, W] kept in `cache` (a slot arena bucket: the rest are the padding slots')"""
        src = _host(rows)
        key = (name, int(total), tuple(src.shape[1:]), src.dtype, src.device.type, str(self.device))
        if key not in cache:
            shape = (int(total),) + tuple(src.shape[1:])
            cache[key] = _pinned(shape, self.device, src.dtype) if src.device.type == "cpu" else None, torch.zeros(shape, dtype=src.dtype, device=self.device)
        pin, buf = cache[key]
        n = src.shape[0]
        buf[:n].copy_(src if pin is None else pin[:n].copy_(src), non_blocking=True)
        return buf

    def trellis_fused(self, rows, cb, hb, T):
        if T <= 8 or not rows.is_cuda:
            return None
        from kyojin_core.backends.fuse_triton import ple_trellis_rows
        return ple_trellis_rows(rows, cb, hb, *hb.shape)

    def conv_silu(self, seq, w, dil, T):
        y = torch.nn.functional.conv1d(seq.transpose(1, 2), w.unsqueeze(1), dilation=dil, groups=w.shape[0])
        return torch.nn.functional.silu(y).transpose(1, 2)

    def conv_fused(self, x, gv, nv, hist, w, dil):
        T, st = nv.shape[0], hist.shape[0]
        if not (T > 8 and st > 0 and T >= st and nv.is_cuda and x.is_contiguous()):
            return None
        from kyojin_core.backends.fuse_triton import ple_conv_tail
        y = ple_conv_tail(x, gv, nv, hist, w, dil)
        hist.copy_(nv[-st:])
        return y


class TorchPleNgram(_PB.PleBlocks):
    def ple_ops(self, x): return TorchPleOps(x.device)
