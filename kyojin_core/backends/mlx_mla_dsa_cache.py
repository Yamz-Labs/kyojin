# SPDX-License-Identifier: MIT
"""MLX storage of the MLA-DSA cache (graph/mla_dsa_state.DsaCache): the compressed pool and index keys live fp4-packed (no dense mirror)."""
from __future__ import annotations

import weakref

import mlx.core as mx

from kyojin_core.ext.mlx import fp4pool as _FP, fp4pack
from kyojin_core.graph.mla_block import verify_flags
from kyojin_core.graph.mla_dsa_state import DsaCache
from kyojin_core.kv import packed_slots as _PS
from kyojin_core.kv.mla_dsa_plan import parse_mla_dsa_layer_config

from .mlx_graph_ops import MlxOps

GROW_NUM = DsaCache.grow                                                   # capacity growth factor of the compressed pool / index key slabs (1 = the old fixed 256-row step)


class _MlaPoolSlots(_FP.PoolSlots):
    """Compressed pool slots for MlaDsaCache: fp4-packed storage, no dense mirror (tiny 256-row dense tail checks T=1 appends in batches)."""
    MIRROR = False
    TAIL_ROWS = 256


class _MlaKeySlots(_FP.KeySlots):
    """Compressed index-key slots for MlaDsaCache: fp4-packed storage, no dense mirror (tiny 256-row dense tail for T=1 appends)."""
    MIRROR = False
    TAIL_ROWS = 256


class MlxCacheOps(MlxOps):
    """array primitives of graph/mla_dsa_state.DsaCache. MLX arrays are values: `x[...]` is a fresh handle no later write can reach."""
    def full(self, shape, value, dtype): return mx.full(shape, value, dtype=dtype)
    def alias(self, x): return x[...]
    def copy(self, x): return x[...]

    def own_buffer(self, buf, at: int):
        """buf [1, C, ..] contiguous and unshared (copied only if it is shared), slot `at` cleared"""
        return mx.slice_update(mx.contiguous(buf), mx.zeros((1, 1, *buf.shape[2:]), dtype=buf.dtype), mx.array([at], dtype=mx.int32), (1,))


PROGRAM_ROWS = 8                    # most rows of one compiled call (decode, verify)
PROGRAM_CAP_STEP = 1024             # smallest capacity step of a store a compiled step reads: every new capacity is a new trace


def program_capacity(rows: int) -> int:
    """slots of a store for `rows` of them: whole steps of at least PROGRAM_CAP_STEP, at most a quarter over past 4096"""
    step = max(PROGRAM_CAP_STEP, 1 << max(0, rows.bit_length() - 3))
    return -(-rows // step) * step


def _entry(slots, i: int):
    """layer i as stored. A cache restored from kv-disk holds plain lists of dense rows, not packed slots"""
    return slots.raw_get(i) if isinstance(slots, _FP.PackedSlots) else slots[i]


def _set_entry(slots, i: int, value) -> None:
    if isinstance(slots, _FP.PackedSlots):
        slots.raw_set(i, value)
    else:
        slots[i] = value


class MlaDsaCache(DsaCache):
    """Per-sequence shared MLA-DSA attention cache; the composition and the verify rewind are DsaCache's."""
    ops = MlxCacheOps()

    # compiled steps; class defaults too: a cache rebuilt from an older kv-disk file holds only the fields of that file
    live = trace_at = _owned = _saved = None
    _flags_due = False

    def __init__(self, n_layers: int, compress_ratios=None, window_size: int = 128):
        super().__init__(n_layers, compress_ratios, window_size)
        self.compress = _MlaPoolSlots([None] * n_layers)
        self.keys = _MlaKeySlots([None] * n_layers)

    grow = property(lambda s: GROW_NUM)

    def _copy_slots(self, slots):
        """a private -> live slots copy / snapshot of a compress or keys container"""
        if isinstance(slots, _FP.PackedSlots):
            if hasattr(slots, "seg_base"):
                return slots.copy()                                   # thaw a snapshot into live entries (shared segments stay referenced)
            return slots.segment_snapshot()                           # live -> snapshot: full segments shared, open tail copied
        return list(slots)

    def _thaw_slots(self, slots):
        return slots.copy() if isinstance(slots, _FP.PackedSlots) else list(slots)

    def _append(self, arrays, buffers, layer_idx, values, packed=None):
        if not isinstance(arrays, _FP.PackedSlots):
            return super()._append(arrays, buffers, layer_idx, values)
        raw = arrays.raw_get(layer_idx)                              # never settle: resolve the tiny tail only at its 256-row batch boundary
        if isinstance(raw, _FP._Pk):
            return arrays.append_rows_tail(layer_idx, values, packed)
        if raw is None:
            enc = arrays._enc(values, packed)
            if isinstance(enc, _FP._Pk):
                arrays.raw_set(layer_idx, enc)
                return None                                           # packed at rest: no dense readback on the hot publish path
        elif not isinstance(raw, mx.array):
            raw = raw[...]                                            # thaw a segment snapshot entry to a live one
            arrays.raw_set(layer_idx, raw)
            if isinstance(raw, _FP._Pk):
                return arrays.append_rows_tail(layer_idx, values, packed)
        arr = self._append_dense(raw, buffers, layer_idx, values)     # dense off-grid fallback: the grow buffers
        arrays.raw_set(layer_idx, arr)
        return arr

    @staticmethod
    def _rewind_slots(slots, buffers, i, keep: int) -> None:
        """one live packed layer to `keep` rows without unpacking it (the codes stay packed at rest)"""
        if not isinstance(slots, _FP.PackedSlots):
            return DsaCache._rewind_slots(slots, buffers, i, keep)
        if slots.raw_get(i) is not None:
            slots.rewind(i, keep)
            buffers[i] = None

    def _packed_view(self, arrays, layer_idx, forced: bool):
        e = list.__getitem__(arrays, layer_idx) if isinstance(arrays, _FP.PackedSlots) else None
        if isinstance(e, _FP._Pk) and e.dtype == mx.float16 and e.codes.shape[0] == 1 and e.n > 0:
            return _FP.PackedView(e.codes, e.scales, e.n, e.dtype, None, arrays.BLOCK, arrays.E4M3, forced, slots=type(arrays), gen=e.gen)   # owner None: .dense() unpacks transiently, never a depthflat mirror
        return None

    def compress_view(self, layer_idx):
        """PackedView of the compressed pool layer (decode / prefill read the codes directly); None = dense fallback."""
        return self._packed_view(self.compress, layer_idx, True)

    def keys_view(self, layer_idx):
        """PackedView of the index-key layer (score kernels read the codes directly); None = dense fallback."""
        return self._packed_view(self.keys, layer_idx, False)

    # ------------------------------------------------------------------ compiled steps (graph/mla_dsa `cache.live`)
    # The storage above stays the only one: before a call a layer's arrays are lent to the program, after it the program's arrays are put back.
    def _stores(self, lc) -> list:
        """(name prefix, slots, grow buffers, head width, scale block, e4m3) of the stores this layer appends to"""
        if not (lc.compress_ratio and lc.is_kv_source):
            return []
        out = [("p", self.compress, self._compress_buffers, lc.head_dim, 16, True)]
        if lc.is_index_source:
            out.append(("k", self.keys, self._key_buffers, lc.idx_head_dim, 32, False))
        return out

    def program_ready(self, i: int, cfg: dict, end: int, max_ids: int) -> bool:
        """the layer's arrays can be lent for a call that ends at row `end`: a prefill has made its ring, a packed store is one fp16 sequence, and a
        compressed layer has a compressed row (before that the eager step runs another attention form, not bit-equal to the compiled one).
        A compiled step always selects index_topk ids: past `max_ids` (the one-launch attention) it would leave the form the eager step takes while
        few rows are visible"""
        lc = parse_mla_dsa_layer_config(cfg, i)
        if lc.compress_ratio and lc.idx_topk > max_ids:
            return False
        w = self.window[i]
        if w is None or w.shape[0] != 1 or w.shape[1] != self.window_size or getattr(self, "_ced_nohist", False) or end < lc.compress_ratio:
            return False
        for _, slots, _, _, _, _ in self._stores(lc):
            e = _entry(slots, i)
            if isinstance(e, _FP._Pk) and (e.dtype != mx.float16 or e.codes.shape[0] != 1):
                return False
        return True

    def _own(self, key, buf, at: int, release):
        """`buf` as a buffer a traced step may write in place from slot `at` on (kv/own_rows): kept when it is the one this cache handed out"""
        held = self._owned.get(key)
        if held is not None and held[0]() is buf and at >= held[1]:
            return buf
        release()                                   # the holder's reference goes: the copy is skipped when nobody else has the buffer
        return self.ops.own_buffer(buf, at)

    def _lend_packed(self, i: int, slots, cap: int, at: int, prefix: str, width: int, block: int) -> dict:
        e = slots.raw_get(i)
        if e is None:
            codes, scales = mx.zeros((1, cap, width // 2), dtype=mx.uint8), mx.zeros((1, cap, width // block), dtype=mx.uint8)
        else:
            e = slots._grown(i, e, cap)
            codes, scales = e.codes, e.scales
        out = {}
        for name, attr, buf in ((prefix + "0", "codes", codes), (prefix + "1", "scales", scales)):
            out[name] = self._own((i, name), buf, at, lambda: e is not None and setattr(e, attr, None))
            if e is not None:
                setattr(e, attr, out[name])
        return out

    def _lend_dense(self, i: int, rows, buffers, cap: int, at: int, prefix: str) -> dict:
        buf = buffers[i]
        if buf is None or buf.shape[1] < cap:
            buf = mx.zeros((1, cap, rows.shape[2]), dtype=rows.dtype)
            buf[:, :rows.shape[1]] = rows
        name = prefix + "0"
        buf = self._own((i, name), buf, at, lambda: buffers.__setitem__(i, None))
        buffers[i] = buf
        return {name: buf}

    def open_layer(self, i: int, cfg: dict, n: int, rows: int, prog: dict) -> None:
        """`prog` = the arrays one call of `rows` rows at position n reads and writes"""
        lc = parse_mla_dsa_layer_config(cfg, i)
        ratio = lc.compress_ratio
        if self._owned is None:
            self._owned = {}      # {(layer, name): (weak ref to a store buffer only this cache writes, first slot not written yet)}
            self._saved = {}      # {layer: the fields a trace overwrites}
        self._saved[i] = (self.window[i], self.kv_state[i], self.score_state[i], self._verify_comp_kv[i], self._verify_comp_sc[i], self.offset)
        self._flags_due, self.trace_at = True, None
        prog.clear()
        prog["at"] = mx.array(n, dtype=mx.int32)
        prog["win"] = self.window[i]
        if ratio > 1 and lc.is_kv_source:
            shape = (1, ratio, lc.head_dim)
            prog["ckv"] = mx.zeros(shape, dtype=mx.float32) if self.kv_state[i] is None else self.kv_state[i]
            prog["csc"] = mx.full(shape, float("-inf"), dtype=mx.float32) if self.score_state[i] is None else self.score_state[i]
            mask = sum(1 << t for t in range(rows) if (n + t + 1) % ratio == 0)      # which rows close a group: a shape, so one trace per phase
            prog["closes"] = mx.zeros((mask + 1,), dtype=mx.uint8)
            if rows >= 2:
                prog["vkv"] = prog["vsc"] = mx.zeros((1, rows, lc.head_dim), dtype=mx.float32)
        for prefix, slots, buffers, width, block, _ in self._stores(lc):
            cap = program_capacity((n + rows) // ratio + 1)
            packed = isinstance(slots, _FP.PackedSlots)
            if packed:
                e = slots.raw_get(i)
                if e is not None and not isinstance(e, (_FP._Pk, mx.array)):
                    slots.raw_set(i, e[...])                         # a restored segment snapshot becomes a live layer
                slots._settle(i)                                     # pending grid checks of eager appends: one host read
            e = _entry(slots, i)
            if not packed or isinstance(e, mx.array) or e is None and width % block:
                empty = mx.zeros((1, 0, width), dtype=self.window[i].dtype)
                prog.update(self._lend_dense(i, empty if e is None else e, buffers, cap, n // ratio, prefix))
            else:
                prog.update(self._lend_packed(i, slots, cap, n // ratio, prefix, width, block))
        if self.live is None:
            self.live = {}
        self.live[i] = prog

    def close_layer(self, i: int, cfg: dict, n: int, rows: int, prog: dict, ran: bool) -> None:
        """the program's arrays back into the cache (ran), or the cache as it was (the trace failed, or nothing was called)"""
        if not self.live or i not in self.live:
            return
        lc = parse_mla_dsa_layer_config(cfg, i)
        if ran and self._flags_due:     # first layer closed: the light verify record reads the state before the call (a trace left tracers in these fields)
            for j, held in self._saved.items():
                self.window[j], self.kv_state[j], self.score_state[j] = held[:3]
            self.offset, self._flags_due = n, False
            verify_flags(self, 0, n, rows, 1)
        window, kv, score, vkv, vsc, offset = self._saved.pop(i)
        if ran:
            self.window[i] = prog["win"]
            self.kv_state[i], self.score_state[i] = (prog["ckv"], prog["csc"]) if "ckv" in prog else (kv, score)
            self._verify_comp_kv[i], self._verify_comp_sc[i] = (prog["vkv"], prog["vsc"]) if "vkv" in prog else (vkv, vsc)
            self.offset = n
            for prefix, slots, buffers, _, _, _ in self._stores(lc):
                self._put_back(i, slots, buffers, prog, prefix, (n + rows) // lc.compress_ratio)
        else:
            self.window[i], self.kv_state[i], self.score_state[i], self.offset = window, kv, score, offset
            self._verify_comp_kv[i], self._verify_comp_sc[i] = vkv, vsc
        del self.live[i]
        self.trace_at = None
        if not self.live:
            self.live, self._flags_due = None, False
        self.reset_handoff()

    def _put_back(self, i: int, slots, buffers, prog: dict, prefix: str, rows: int) -> None:
        names = [x for x in (prefix + "0", prefix + "1") if x in prog]
        e = _entry(slots, i)
        if len(names) == 2:
            codes, scales = prog[names[0]], prog[names[1]]
            if isinstance(e, _FP._Pk):
                e.codes, e.scales = codes, scales
                if e.n != rows:
                    e.n, e.memo, e.gen = rows, None, _PS._next_gen()
            elif rows:
                slots.raw_set(i, _FP._Pk(codes, scales, rows, mx.float16))
        else:
            buffers[i] = prog[names[0]]
            if rows:
                _set_entry(slots, i, buffers[i][:, :rows])
        for name in names:
            self._owned[i, name] = (weakref.ref(prog[name]), rows)

    def put_pool(self, i: int, prog: dict, rows, write) -> None:
        self._put(prog, "p", rows, 16, True, write)

    def put_keys(self, i: int, prog: dict, rows, write) -> None:
        self._put(prog, "k", rows, 32, False, write)

    @staticmethod
    def _put(prog: dict, prefix: str, rows, block: int, e4m3: bool, write) -> None:
        if prefix + "1" in prog:
            write((prefix + "0", prefix + "1"), fp4pack.pack(rows, block, e4m3))
        else:
            write((prefix + "0",), (rows,))

    def _live_store(self, prog: dict, prefix: str, slots, forced: bool):
        """the whole capacity of a lent store, as the readers take it"""
        if prefix + "1" not in prog:
            return prog[prefix + "0"]
        codes = prog[prefix + "0"]
        return _FP.PackedView(codes, prog[prefix + "1"], codes.shape[1], mx.float16, None, slots.BLOCK, slots.E4M3, forced, slots=type(slots))

    def live_pool(self, prog: dict):
        return self._live_store(prog, "p", self.compress, True)

    def live_keys(self, prog: dict):
        return self._live_store(prog, "k", self.keys, False)
