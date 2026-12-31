# SPDX-License-Identifier: MIT
"""The growing TurboQuant cache object written once over an OpTable (engine/kv_window.TieredCache with a quantized pool): allocate and grow the
pool, the tiled K layout, row writes, dequantized reads, the chunk prefill, the choice of the fused pass and the row-layout checkpoints.

A backend class sets `o` and supplies the codec and the kernels: quantize(rows [N, D], bits) -> (words, scales),
dequant(words, scales, bits, D, dtype), launch(q, scale, L, rows, info, new) and kernel_ok(q); with K words 32 keys wide (tiled_k) also dequant_tiled(words, scales, bits, D, lo, hi,
dtype) and contiguous(x); class attributes PF_MIN, FUSED_DIMS."""
from __future__ import annotations

import functools
import os

from kyojin_core.engine.kv_window import TieredCache
from kyojin_core.engine.tq_store import dense_keys, rotate
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv import tq_format as F


def rows_to_tiles(o, contiguous, w):
    """K words, row layout [B, H, n, NW] (n % 32 == 0) -> tiled layout [B, H, n / 32, NW, 32] (the runtime layout of the K pool)."""
    B, H, n, nw = w.shape
    return contiguous(o.permute(w.reshape(B, H, n // 32, 32, nw), 0, 1, 2, 4, 3))      # a transposed view would be copied again by every kernel launch


def tiles_to_rows(o, t):
    B, H, nt, nw, _ = t.shape
    return o.permute(t, 0, 1, 2, 4, 3).reshape(B, H, nt * 32, nw)


@functools.lru_cache(maxsize=8)
def int_row(ops: str, device, *row):
    """an int32 kernel-info row: one host -> device copy per step, shared by every layer"""
    o = get_ops(ops)
    a = o.asarray(list(row), "int32")
    return a if device is None else o.to(a, device)


class TQPool(TieredCache):
    """kq = (words, scale) for K, vq likewise for V.

    LAYOUT 2 (runtime state): the K words are TILED, [B, H, cap / 32, D / 32 * bits, 32] (32 consecutive keys interleave word by word) so the fused
    decode kernel gives one key per lane (coalesced loads, no cross-lane reduce); V words stay in rows [B, H, cap, D / 32 * bits], scales
    [B, H, cap]. Same bits and codebook as before (bytes per token unchanged), only the order differs. `state` (prefix / disk checkpoints) is always
    the row layout, LAYOUT 1: the setter tiles it, so old checkpoints load unchanged and new ones stay readable by the row-layout code."""
    tiled_k = True                      # False: K words in rows, as V
    ROW_ALIGN = 32                      # whole K tiles
    PF_MIN = 1 << 30                    # prompt rows from which _prefill serves a chunk
    LAYOUT = 2
    CKPT_LAYOUT = 1
    NPOOL = 4
    SLOTS = ("kq0", "kq1", "vq0", "vq1", "sk", "sv", "rk", "rv")
    FUSED_DIMS = (64, 128, 256)

    def tiled(self, w):
        """row-layout K words in the runtime layout of this pool"""
        if not self.tiled_k:
            return w
        return rows_to_tiles(self.o, self.contiguous, w)

    def __init__(self, kbits: int = 6, vbits: int = 6, sink: int = 4, window: int = 256, margin: int = 16, f32: bool = False):
        super().__init__(kbits, vbits, sink, window, margin, f32)
        self.fused = os.environ.get("KYOJIN_TQ_DECODE", "1") != "0"

    def rot(self, x, inverse: bool = False):
        """rows into the rotated domain of the pool (fp32), or back"""
        return rotate(self.o, self.o.cast(x, "float32"), inverse)

    # -------------------------------------------------------------- write
    def _fresh_pool(self, keys, values, rows):
        (B, H, _, kd), vd = keys.shape, values.shape[-1]
        assert F.supported(kd, self.kbits) and F.supported(vd, self.vbits), f"tq: head_dim {kd}/{vd} with {self.kbits}/{self.vbits} bits is not supported"
        zeros = self.o.zeros

        def new(dim, bits, tiled):
            w = dim // 32 * bits
            return zeros((B, H, rows // 32, w, 32) if tiled else (B, H, rows, w), "uint32", keys), zeros((B, H, rows), "float16", keys)

        return new(kd, self.kbits, self.tiled_k), new(vd, self.vbits, False)

    def _cap(self):
        return self.kq[1].shape[-1]

    def update_and_fetch(self, keys, values):
        H = keys.shape[1]
        kv32 = self.rot(self.o.concat([keys, values], 1))         # one matmul for K and V (same head_dim)
        k32, v32 = kv32[:, :H], kv32[:, H:]
        self._src = (k32, v32)                                  # the pool quantizes the fp32 rotation, the overlay keeps the rotated rows in the model dtype
        return super().update_and_fetch(self.o.cast_like(k32, keys), self.o.cast_like(v32, keys))

    def _write_pool(self, prev, keys, values):
        B, H, n, _ = keys.shape
        keys, values = self._src
        for dst, x, bits, tiled in ((self.kq, keys, self.kbits, self.tiled_k), (self.vq, values, self.vbits, False)):
            d = x.shape[-1]
            w, s = self.quantize(self.o.cast(x, "float32").reshape(-1, d), bits)
            w = w.reshape(B, H, n, -1)
            if not tiled:
                dst[0][:, :, prev:self.offset] = w
            elif n == 1:                                        # decode: one strided word column of one tile
                dst[0][:, :, prev >> 5, :, prev & 31] = w[:, :, 0]
            elif n <= 64:                                       # verify chunk: strided columns of the (at most 3) tiles it touches, written in place
                i = 0                                           # (the rows-view patch below reads the pool it overwrites, so MLX copies the whole pool)
                while i < n:
                    p = prev + i
                    m = min(n - i, 32 - (p & 31))
                    dst[0][:, :, p >> 5, :, (p & 31):(p & 31) + m] = w[:, :, i:i + m].swapaxes(-1, -2)
                    i += m
            else:                                              # chunk: rewrite the tiles it touches (rows view, patch, back to tiles)
                t0, t1, a = prev >> 5, (self.offset + 31) >> 5, prev & 31
                blk = tiles_to_rows(self.o, dst[0][:, :, t0:t1])
                blk[:, :, a:a + n] = w
                dst[0][:, :, t0:t1] = self.tiled(blk)
            dst[1][:, :, prev:self.offset] = s.reshape(B, H, n)

    # -------------------------------------------------------------- read
    def _dq(self, pool, bits, L, d, dtype):
        w, s = pool
        B, H = w.shape[0], w.shape[1]
        return self.dequant(w[:, :, :L].reshape(-1, w.shape[-1]), s[:, :, :L].reshape(-1), bits, d, dtype).reshape(B, H, L, d)

    def _dq_k(self, lo, hi, d, dtype):
        if not self.tiled_k:
            return self._dq(tuple(x[:, :, lo:hi] for x in self.kq), self.kbits, hi - lo, d, dtype)
        return self.dequant_tiled(self.kq[0], self.kq[1], self.kbits, d, lo, hi, dtype)

    def _pool_scores(self, q, L, rep):
        k = self._dq_k(0, L, q.shape[-1], self.o.dtype("float16"))
        k = k[..., None, :, :] if rep > 1 else k
        return q @ self.o.cast_like(k, q).swapaxes(-1, -2)

    def _pool_pv(self, p, L, rep):
        v = self._dq(self.vq, self.vbits, L, self.vq[0].shape[-1] // self.vbits * 32, self.o.dtype("float16"))
        v = v[..., None, :, :] if rep > 1 else v
        return p @ self.o.cast_like(v, p)

    def _deq_rows(self, lo, hi):
        kd = self.kq[0].shape[-2 if self.tiled_k else -1] // self.kbits * 32
        vd = self.vq[0].shape[-1] // self.vbits * 32
        dt = self.sk.dtype if self.sk is not None else self.o.dtype("float16")
        return (self._dq_k(lo, hi, kd, dt),
                self._dq((self.vq[0][:, :, lo:hi], self.vq[1][:, :, lo:hi]), self.vbits, hi - lo, vd, dt))

    def _overlay_as(self, like):
        """Sink and ring rows in the model dtype: a disk checkpoint written by a run with another stream dtype (GGUF norms left in F32) restores them
        as stored, and the decode kernels take them in the query dtype."""
        self.sk, self.sv, self.rk, self.rv = (x if x is None else self.o.cast_like(x, like) for x in (self.sk, self.sv, self.rk, self.rv))

    def attend(self, queries, scale: float):
        B, Hq, T, D = queries.shape
        if self.rk is not None and self.rk.dtype != queries.dtype:
            self._overlay_as(queries)
        if self.fused and D in self.FUSED_DIMS and (T == 1 or self._verify_ok(B, T)):
            return self._decode(queries, scale)
        return self.scored(queries, scale)

    def scored(self, queries, scale: float):
        """any rows / head dim / bits without a fused kernel: one attention call over dequantized keys for a chunk, else the score path of TieredCache"""
        qr = self.rot(queries)
        qr = qr if self.f32 else self.o.cast_like(qr, queries)
        out = self._prefill(qr, scale) if queries.shape[2] >= self.PF_MIN and self._prev is not None else super().attend(qr, scale)
        return self.o.cast_like(self.rot(out, True), queries)

    def _prefill(self, q, scale):
        """Chunk rows (rotated queries [B, Hq, T, D]) through ONE fused flash-attention call (no [Hq, T, L] score tensor): keys = fp16 sinks [0, S) |
        pool dequantized [S, c0) | fp16 ring + chunk [c0, L), plain causal mask (the stock kernel skips the masked blocks): row p reads keys [c0, p]
        at fp16, a superset of its window (c0 <= p - window + 1), so every row is at least as precise as on the decode path."""
        L, S = self.offset, min(self.sink, self.offset)
        ring, tail = (None, None), 0
        if self.window > 0:
            ring = self.tail_rows()
            tail = ring[0].shape[-2]                            # the fp16 rows held: positions [L - tail, L)
        pool = functools.lru_cache(maxsize=None)(self._deq_rows)          # one dequant graph for K and V
        k, v = dense_keys(self.o, pool, (self.sk, self.sv), ring, L, S, tail, q)
        return self.o.sdpa(q, k, v, scale=scale, mask="causal")

    def _verify_ok(self, B, T):
        """A chunk of 2..8 rows (MTP verify) can use the fused kernel when the fp16 ring still holds every key the rows read at fp16 (L - Tb of them)."""
        if B != 1 or T > 8 or self.window <= 0 or self.rk is None:
            return False
        L = self.offset
        return self.rk.shape[2] >= L - F.tiers(L, T, self.sink, self.window)[1]

    def kernel_ok(self, queries) -> bool:
        """the fused kernels of this backend take these queries over this pool; otherwise the score path"""
        return True

    def _decode(self, queries, scale, dyn=None, new=None):
        """Raw (unrotated) queries [B, Hq, T, D] -> attention output [B, Hq, T, D] in their dtype, through launch(queries, scale, L, rows, info, new).
        rows = (sk, sv, rk, rv), the fp16 rows the kernels index into: the sink and ring rows when keys are read there, else one never-read zero row;
        info = int32 [L, S, T0, NR, cap, NS, window, position of ring slot 0] on the device.
        dyn = (info, L_bound): fixed-shape caller (tq_store.StoreKit.decode, compiled): the kernels read the lengths from the `info` computed on the
        device, the static choices come from the bound L_bound >= L, and sink / ring are the caller's fixed buffers (circular ring).
        new = (k, v) raw rows [B * Hk, D] of this decode step (T = 1, with dyn): attended as key L itself, everything else describes the L rows before."""
        if not self.kernel_ok(queries):
            return self.scored(queries, scale)
        if dyn is not None:
            return self.launch(queries, scale, int(dyn[1]), (self.sk, self.sv, self.rk, self.rv), dyn[0], new)
        assert new is None, "new row: T = 1 decode of a fixed-shape state"
        o, L, (B, _, T, D) = self.o, self.offset, queries.shape
        S, T0 = F.tiers(L, T, self.sink, self.window)
        z = o.zeros((B, self.kq[0].shape[1], 1, D), queries.dtype, queries)
        rows = *((self.sk, self.sv) if S > 0 else (z, z)), *((self.rk, self.rv) if T0 < L else (z, z))
        NS, NR = rows[0].shape[2], rows[2].shape[2]
        return self.launch(queries, scale, L, rows, int_row(o.kind, o.device_of(queries), L, S, T0, NR, self._cap(), NS, self.window, L - NR))

    # -------------------------------------------------------------- pool hooks of TieredCache (checkpoints are layout 1 rows)
    def _pool_state(self):
        kw = tiles_to_rows(self.o, self.kq[0]) if self.tiled_k else self.kq[0]
        return [kw[:, :, :self.offset], self.kq[1][:, :, :self.offset], *(x[:, :, :self.offset] for x in self.vq)]

    def _load_pool(self, v):
        n = v[0].shape[2]                                       # checkpoint rows (layout 1) -> runtime layout 2: pad to whole tiles, tile K
        pad = lambda x: x if x.shape[2] % 32 == 0 else self.o.concat([x, self.o.zeros((*x.shape[:2], (-n) % 32, *x.shape[3:]), x.dtype, x)], 2)
        self.kq, self.vq = (self.tiled(pad(v[0])), pad(v[1])), (pad(v[2]), pad(v[3]))
