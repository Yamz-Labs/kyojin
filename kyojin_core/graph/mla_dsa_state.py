# SPDX-License-Identifier: MIT
"""Per-sequence MLA-DSA attention cache (window ring, compressed pool, index keys, partial compressor group, cross-layer handoff, verify rewind)
written once over an OpTable `ops`. A backend sets `ops` and may override the slot storage (`_new_slots`, `_append`, `_rewind_slots`,
`_copy_slots`): the default keeps dense grow buffers in plain lists. `ops.copy(x)` must return an array later in-place writes cannot reach."""
from __future__ import annotations

import weakref

from kyojin_core.kv.contract import KVPoolCaps
from kyojin_core.spec.state_iface import StateKind, register


class DsaCache:
    ops = None
    step = 256
    grow = 1.25
    HANDOFF = ("index_k", "candidates", "compress_kv", "topk_idxs", "cand_ids")
    live = None                                          # inside a compiled step: {layer: its program arrays} (graph/mla_dsa)
    trace_at = None                                      # ... and the traced position its layers read
    _rings = None                                        # {layer: (its ring, the rings behind the rows of the call that wrote it)}: put_rings

    def __init__(self, n_layers: int, compress_ratios=None, window_size: int = 128):
        self.offset = 0
        self.n_layers = n_layers
        self.compress_ratios = tuple(int(r) for r in compress_ratios) if compress_ratios is not None else (0,) * n_layers
        self.window_size = int(window_size)
        self.window = [None] * n_layers
        self.compress = self._new_slots()
        self.keys = self._new_slots()
        self._compress_buffers = [None] * n_layers
        self._key_buffers = [None] * n_layers
        self.kv_state = [None] * n_layers
        self.score_state = [None] * n_layers
        self.index_k = None
        self.candidates = None
        self.cand_ids = None                          # block ids a candidate source of a prefill chunk hands its consumers
        self.compress_kv = None
        self.topk_idxs = None
        # Recorded on small multi-row verify passes (2 <= M <= 8) for O(1) in-place rewind without replay.
        self._verify_p0 = None
        self._verify_M = 0
        self._verify_comp_kv = [None] * n_layers
        self._verify_comp_sc = [None] * n_layers
        self._rewound_snap_id = None
        # Light snapshot path: no clone (no live reference to the pool / key slabs); the next verify pass records only the rows it
        # overwrites so rewind / restore stays bit-exact.
        self._light_verify = False
        self.clear_light_verify()

    # ------------------------------------------------------------------ storage (overridable)
    def _new_slots(self):
        return [None] * self.n_layers

    def _copy_slots(self, slots):
        return [None if a is None else self.ops.copy(a) for a in slots]

    def _thaw_slots(self, slots):
        return self._copy_slots(slots)

    def _append(self, arrays, buffers, layer_idx, values, packed=None):   # packed: the rows' stored form, for a store that packs
        prev = arrays[layer_idx]
        buf = self._append_dense(prev, buffers, layer_idx, values)
        arrays[layer_idx] = buf
        return buf

    def _append_dense(self, prev, buffers, layer_idx, values):
        """prev [B, n, ...] (or None) + values along axis 1 in a grow buffer of `buffers` -> the live [B, n + m, ...] view"""
        start = 0 if prev is None else prev.shape[1]
        end = start + values.shape[1]
        buf = buffers[layer_idx] if buffers[layer_idx] is not None else prev
        if buf is None or end > buf.shape[1]:
            cap = ((end + self.step - 1) // self.step) * self.step
            if buf is not None and self.grow > 1.0:             # geometric capacity: big prefill chunks do not realloc + copy the slab every chunk
                cap = max(cap, ((int(buf.shape[1] * self.grow) + self.step - 1) // self.step) * self.step)
            nb = self.ops.zeros((values.shape[0], cap, *values.shape[2:]), values.dtype if buf is None else buf.dtype)
            if prev is not None:
                nb[:, :start] = prev
            buf = nb
        else:
            buf = self.ops.alias(buf)
        buf[:, start:end] = values
        buffers[layer_idx] = buf
        return buf[:, :end]

    @staticmethod
    def _rewind_slots(slots, buffers, i, keep: int) -> None:
        """one layer back to `keep` rows"""
        if slots[i] is None:
            return
        slots[i] = slots[i][:, :keep] if keep > 0 else None
        buffers[i] = None

    # ------------------------------------------------------------------ handoff, appends
    def reset_handoff(self):
        """drop the cross-layer handoff: every forward pass republishes it in layer order before a consumer reads it (candidate masks are
        GBs at a 1M context)"""
        for k in self.HANDOFF:
            setattr(self, k, None)

    def append_compressed(self, layer_idx, values, packed=None):
        return self._append(self.compress, self._compress_buffers, layer_idx, values, packed)

    def append_index_keys(self, layer_idx, values, packed=None):
        return self._append(self.keys, self._key_buffers, layer_idx, values, packed)

    def compress_view(self, layer_idx):
        return None

    def keys_view(self, layer_idx):
        return None

    # ------------------------------------------------------------------ verify records
    def clear_light_verify(self):
        self._verify_light_p0 = None
        self._verify_light_M = 0
        self._verify_old_win = None
        self._verify_old_kv = None
        self._verify_old_sc = None

    def _slots_of_pass(self, lo: int, hi: int):
        return self.ops.arange(lo, hi) % self.window_size

    def record_light_verify(self, p0: int, M: int, batch: int) -> None:
        """Called at layer 0 of the verify pass [p0 .. p0 + M - 1] when the snapshot was light: keep only the M window slots the pass
        overwrites and the small partial-compress states."""
        idxs = self._slots_of_pass(p0, p0 + M)
        self._verify_light_p0 = int(p0)
        self._verify_light_M = int(M)
        self._verify_old_win = [None if w is None else self.ops.gather(w[:batch], idxs, 1) for w in self.window]
        self._verify_old_kv = list(self.kv_state)
        self._verify_old_sc = list(self.score_state)

    # ------------------------------------------------------------------ rewind
    def _ratio(self, i: int) -> int:
        return self.compress_ratios[i] if i < len(self.compress_ratios) else 0

    def put_rings(self, i: int, rings) -> None:
        """the ring of layer i behind each row of the call [rows, W, D]: the last one is the layer's, a rewind takes the one of the last row it keeps"""
        n = rings.shape[0]
        self.window[i] = rings if n == 1 else rings[n - 1:n]
        if self._rings is None:
            self._rings = {}
        if n > 1 and self.live is None:
            self._rings[i] = (self.window[i], rings)
        else:
            self._rings.pop(i, None)

    def _rows_of(self, i: int):
        """the rings of layer i when its ring is one of several, else None"""
        last, rings = (self._rings or {}).get(i, (None, None))
        return rings if rings is not None and last is self.window[i] else None

    def _window_back(self, i: int, keep: int) -> bool:
        """the ring behind row `keep` - 1 of the call that wrote it; False: it was not kept"""
        rings = self._rows_of(i)
        if rings is None or not 0 < keep <= rings.shape[0]:
            return False
        self.window[i] = rings[keep - 1:keep]
        self._rings[i] = (self.window[i], rings[:keep])
        return True

    def _window_put(self, i: int, idx, rows) -> None:
        w = self.ops.alias(self.window[i])
        w[:, idx, :] = 0 if rows is None else rows
        self.window[i] = w

    def _rebuild_partial(self, i: int, p0: int, end_keep: int, old_kv, old_sc) -> bool:
        """the open compressor group after keeping rows up to end_keep of the pass that started at p0 (old_* = the group before the pass)"""
        o, ratio = self.ops, self._ratio(i)
        rem = end_keep % ratio
        if rem == 0:
            if self.kv_state[i] is not None:
                self.kv_state[i] = o.zeros(self.kv_state[i].shape, self.kv_state[i].dtype)
                self.score_state[i] = o.full(self.score_state[i].shape, float("-inf"), self.score_state[i].dtype)
            return True
        ckv, csc = self._verify_comp_kv[i], self._verify_comp_sc[i]
        if ckv is None or csc is None:
            return False
        first, snap_blk = end_keep - rem, p0 - (p0 % ratio)
        kv_parts, sc_parts = [], []
        if first < p0:
            a, b = first - snap_blk, min(end_keep, p0) - snap_blk
            kv_parts.append(old_kv[:, a:b])
            sc_parts.append(old_sc[:, a:b])
        if end_keep > p0:
            a = max(first - p0, 0)
            kv_parts.append(ckv[:, a:end_keep - p0])
            sc_parts.append(csc[:, a:end_keep - p0])
        B, _, D = kv_parts[0].shape
        kv_parts.append(o.zeros((B, ratio - rem, D), kv_parts[0].dtype))
        sc_parts.append(o.full((B, ratio - rem, D), float("-inf"), sc_parts[0].dtype))
        self.kv_state[i] = o.concat(kv_parts, 1)
        self.score_state[i] = o.concat(sc_parts, 1)
        return True

    def _rewind_pool(self, i: int, end_keep: int) -> int:
        ratio = self._ratio(i)
        if ratio > 0:
            self._rewind_slots(self.compress, self._compress_buffers, i, end_keep // ratio)
            self._rewind_slots(self.keys, self._key_buffers, i, end_keep // ratio)
        return ratio

    def _light_rewind_ok(self, snap_n: int, keep: int) -> bool:
        p0, M = self._verify_light_p0, self._verify_light_M
        if p0 != snap_n or M <= 0 or keep < 0 or keep > M or self._verify_old_win is None or len(self._verify_old_win) != self.n_layers:
            return False
        if keep == 0:
            return True
        end_keep, old = p0 + keep, self._verify_old_kv
        for i in range(self.n_layers):
            ratio = self._ratio(i)
            old_kv = old[i] if old is not None else None
            if ratio > 1 and (self._verify_comp_kv[i] is not None or old_kv is not None) and end_keep % ratio:
                if self._verify_comp_kv[i] is None or self._verify_comp_sc[i] is None:
                    return False
                if end_keep - end_keep % ratio < p0 and old_kv is None:
                    return False
        return True

    def _rewind_light_impl(self, p0: int, keep: int) -> None:
        M, end_keep = self._verify_light_M, p0 + keep
        old_kv = self._verify_old_kv if self._verify_old_kv is not None else [None] * self.n_layers
        old_sc = self._verify_old_sc if self._verify_old_sc is not None else [None] * self.n_layers
        bad = self._slots_of_pass(end_keep, p0 + M) if keep < M else None
        for i in range(self.n_layers):
            ow = self._verify_old_win[i]
            if keep == 0 and ow is None:
                self.window[i] = None
            elif bad is not None and self.window[i] is not None and not self._window_back(i, keep):
                self._window_put(i, bad, None if ow is None else ow[:, keep:M, :])
            ratio = self._rewind_pool(i, end_keep)
            if ratio > 1:
                if keep == 0:
                    self.kv_state[i], self.score_state[i] = old_kv[i], old_sc[i]
                elif self._verify_comp_kv[i] is not None or old_kv[i] is not None:
                    self._rebuild_partial(i, p0, end_keep, old_kv[i], old_sc[i])
        self.offset = end_keep
        self.reset_handoff()
        if keep == 0:
            self._verify_p0 = None
            self._verify_M = 0

    def rewind_from_light(self, snap: dict, p0: int, keep: int) -> bool:
        """In-place rewind from a light snapshot record (no cache clone): bit-identical to rewind_from(clone)."""
        sid = id(snap)
        if self._rewound_snap_id == sid:
            return True
        if not self._light_rewind_ok(p0, keep):
            return False
        self._rewind_light_impl(p0, keep)
        self._rewound_snap_id = sid
        return True

    def restore_from_light(self, snap: dict) -> bool:
        """Restore the pre-verify state from a light snapshot record."""
        p0 = int(snap["n"])
        if not self._light_rewind_ok(p0, 0):
            return False
        self._rewind_light_impl(p0, 0)
        self._rewound_snap_id = id(snap)
        return True

    def clone(self):
        # Drop preallocated grow buffers so the clone allocates fresh slabs on future appends without aliasing.
        c = type(self)(self.n_layers, self.compress_ratios, self.window_size)
        if "ops" in self.__dict__:
            c.ops = self.ops
        c.offset = self.offset
        # a ring that is one of several leaves the others behind: a snapshot would hold them all
        c.window = [None if w is None else self.ops.copy(w) if self._rows_of(i) is None else self.ops.concat([w[:, :1], w[:, 1:]], 1) for i, w in enumerate(self.window)]
        c.compress = self._copy_slots(self.compress)
        c.keys = self._copy_slots(self.keys)
        c.kv_state = list(self.kv_state)
        c.score_state = list(self.score_state)
        return c                                        # the handoff is republished by every pass: a snapshot never pins it

    def restore_from(self, snap) -> None:
        self.offset = snap.offset
        self.window = [None if w is None else self.ops.copy(w) for w in snap.window]
        self.compress = self._thaw_slots(snap.compress)
        self.keys = self._thaw_slots(snap.keys)
        self._compress_buffers = [None] * self.n_layers
        self._key_buffers = [None] * self.n_layers
        self.kv_state = list(snap.kv_state)
        self.score_state = list(snap.score_state)
        self.reset_handoff()
        self._verify_p0 = None
        self._verify_M = 0
        self._rewound_snap_id = None

    def rewind_from(self, snap, p0: int, keep: int) -> bool:
        """In-place rewind after a multi-row verify pass [p0 .. p0 + M - 1] to keep only [p0 .. p0 + keep - 1]."""
        sid = id(snap)
        if self._rewound_snap_id == sid:
            return True
        M = self._verify_M
        if self._verify_p0 != p0 or M <= 0 or keep < 0 or keep > M:
            return False
        if keep == 0:
            self.restore_from(snap)
            self._rewound_snap_id = sid
            return True
        end_keep = p0 + keep
        bad = self._slots_of_pass(end_keep, p0 + M) if keep < M else None
        for i in range(self.n_layers):
            if bad is not None and self.window[i] is not None and not self._window_back(i, keep):          # rejected slots from the snapshot, accepted ones stay
                self._window_put(i, bad, None if snap.window[i] is None else snap.window[i][:, bad, :])
            ratio = self._rewind_pool(i, end_keep)
            if ratio > 1 and (self._verify_comp_kv[i] is not None or snap.kv_state[i] is not None):
                if not self._rebuild_partial(i, p0, end_keep, snap.kv_state[i], snap.score_state[i]):
                    return False
        self.offset = end_keep
        self.reset_handoff()
        self._rewound_snap_id = sid
        return True

    def raw_arrays(self) -> list:
        """arrays that hold the cache state (evaluation / memory accounting)"""
        out = [w for w in self.window if w is not None]
        for slots in (self.compress, self.keys):
            out += slots.raw_arrays() if hasattr(slots, "raw_arrays") else [x for x in slots if x is not None]
        return out


class DsaState:
    """One layer's state of a sequence: the position and a weak handle on the sequence cache shared by all layers. MlaDsa below
    snapshots / rewinds / resets it by the class NAME `MlaDsaState`: backends subclass it under that name."""
    cache_cls = DsaCache
    _shared = {"last": -1, "cache": None}

    def __init__(self, spec=None):
        self.spec = spec or {}
        self.layer = int(self.spec.get("layer", 0))
        self.n = 0
        self.attn = None
        cfg = self.spec["mla_dsa"]
        sh = self._shared
        cur = sh["cache"]() if sh["cache"] is not None else None
        if self.layer <= sh["last"] or cur is None:
            cur = self.cache_cls(len(cfg["compress_ratios"]), cfg["compress_ratios"], int(cfg.get("sliding_window", 128)))
            sh["cache"] = weakref.ref(cur)
        sh["last"] = self.layer
        self.cache = cur

    def __deepcopy__(self, memo):
        st = type(self).__new__(type(self))
        memo[id(self)] = st
        st.spec, st.layer, st.n, st.attn = self.spec, self.layer, self.n, self.attn
        cid = id(self.cache)
        if cid not in memo:
            memo[cid] = self.cache.clone()
        st.cache = memo[cid]
        return st


class MlaDsa(StateKind):
    """state kind of a DsaState: layer 0 snapshots / rewinds / resets the cache the layers share, every layer its position"""
    name = "mla_dsa"
    PREFIX = "none"                                                    # no prompt-end mark
    caps = KVPoolCaps(paged=False, packed=True, light_rewind=True)

    def matches(self, state):
        return not isinstance(state, dict) and type(state).__name__ == "MlaDsaState"

    def snapshot(self, state):
        if state.layer == 0:
            return {"n": state.n, "cache": state.cache.clone()}
        return {"n": state.n}

    def snapshot_light(self, state):
        # Truncate-capable verify path: no cache.clone(), the cache keeps no reference to its pool / key slabs (metal refcount stays 1).
        state.cache._light_verify = True
        return {"n": state.n}

    def rewind(self, state, snap, keep):
        if "cache" in snap:
            if not state.cache.rewind_from(snap["cache"], snap["n"], keep):
                return False
        elif state.layer == 0:
            if not state.cache.rewind_from_light(snap, snap["n"], keep):
                return False
        state.n = snap["n"] + keep
        return True

    def restore(self, state, snap):
        if "cache" in snap:
            state.cache.restore_from(snap["cache"])
        elif state.layer == 0:
            state.cache.restore_from_light(snap)
        state.n = snap["n"]

    def reset(self, state):
        c = state.cache
        if state.layer == 0:
            c.restore_from(type(c)(c.n_layers, c.compress_ratios, c.window_size))
            c._light_verify = False
            c.clear_light_verify()
        state.n = 0
        return True


register(MlaDsa())
