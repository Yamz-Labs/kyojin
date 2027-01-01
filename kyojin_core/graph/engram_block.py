"""Engram blocks, written once for every backend: the hashed n-gram `engram` block (single lane, batched lanes, prefill staging) and the
`engram_qk` orchestration (token-id history, row-id prefetch of the later layers, one read + one tail for a batch of lanes).

A backend mixes these in with `engram_ops` (its OpTable) and supplies:
  _engram_weights(state, x, weights)           the six weights placed / decoded for the tail
  _glue()                                      its launcher of graph/glue_ops (the gated merge in one launch)
  engram_round                                 the merge rounds a 16-bit stream through its own dtype
"""
from __future__ import annotations

import numpy as np

from kyojin_core.engine.ngram_hash import engram_compute_ids

from . import glue_ops as GO, mixer_math as MM
from .block_math import stream_cast
from .spec import CATALOG
from kyojin_core.spec.state_iface import block_taps, tap_put, tap_take

MAX_GRAPH_ROWS = 16          # graph decode stages T <= 8 rows; keep a margin: prefill passes are larger


class StagedRows:
    """one engram node's row ids for one pass; the layer reads the rows at its own turn and keeps the upload in `value`"""
    __slots__ = ("tbl", "ids", "valid", "dev", "value")

    def __init__(self, tbl, ids_np, valid_np, dev):
        self.tbl, self.ids, self.valid, self.dev, self.value = tbl, ids_np, valid_np, dev, None


def tap_history(state, T: int, ngram, dev) -> None:
    """marks: the n-gram context after the rows asked for (tap_rows) of the T rows the state was just moved by. Without it every prompt stops at its marks and
    pays a pass for the few rows after the last one"""
    if block_taps(dev):
        state["_tap_ok"] = 1
        hist = state["_hist"]
        for mk, r in tap_take(state, T):
            end = int(hist.size) - T + r
            tap_put(state, mk, {"toks": hist[max(0, end - int(ngram) + 1):end].copy()})


def table_rows(tbl, ids_np, dev):
    """rows of a table: raw bytes up + device decode where the table has it (bitwise the host values, no host fp8 decode), else its host rows"""
    return tbl.rows_dev(ids_np, dev) if hasattr(tbl, "rows_dev") else tbl.rows(ids_np)


def prepare_rows(o, ids_np, valid_np, state, *, table, head_dim: int, dev):
    """the rows of a captured decode / verify step (T rows) in the static buffers its replay reads: one (rows, valid) pair per row count"""
    T, n_cols = ids_np.shape
    pairs = state.setdefault("_rows_T", {})
    held = dict(enumerate(pairs.get(T) or ()))
    rows = o.cast(table_rows(table, ids_np, dev), "float32").reshape(T, n_cols, int(head_dim))
    pairs[T] = o.static_copy(held, 0, rows, dev), o.static_copy(held, 1, o.asarray(valid_np, "float32").reshape(T, 1), dev)
    state["_rows"], state["_rows_ready"] = pairs[T][0], True


class NgramEngramBlocks:
    engram_round = True

    def engram(self, x, tokens, *, ngram, heads, hc, head_dim, mult, primes, offs, token_map, pad_id, kv, kv_b, lookup_norm, gate, hc_scale,
               pre_gamma, table, eps=1.1920929e-07, state):
        """Hashed n-gram rows of `table` (read now, or staged / held in static buffers for a captured graph), gated into the streams"""
        T = x.shape[0]
        if T == 0:
            return x
        if isinstance(state, dict) and (arrive := state.get("_arrive")) is not None:
            arrive()                                                 # rows still on their way (engine/graph_decode_inputs.LateRows)
        staged = self._engram_staged(state, int(T))
        if staged is None:
            ids, valid = engram_compute_ids(self._engram_tokens(tokens, int(T)), state, ngram=ngram, heads=heads, mult=mult, primes=primes,
                                  offs=offs, token_map=token_map, pad_id=pad_id)
            tap_history(state, int(T), ngram, self.engram_ops.device_of(x))
            rows, valid = self._engram_upload(table.rows(ids), valid, x)
        elif isinstance(staged, StagedRows):
            if staged.value is None:
                staged.value = self._engram_upload(table_rows(staged.tbl, staged.ids, staged.dev), staged.valid, x)
            rows, valid = staged.value
        else:
            rows, valid = staged
        return self._engram_tail(x, rows, valid, self._engram_weights(state, x, (lookup_norm, kv, kv_b, gate, hc_scale, pre_gamma)), eps)

    def _engram_tokens(self, tokens, T):
        """host ids of the pass: the executor's host copy when it matches the row count (no device sync), else the tokens read back"""
        ht = getattr(self, "_host_tokens", None)
        t = ht if ht is not None and len(ht) == T else tokens
        return np.asarray(t.tolist() if hasattr(t, "tolist") else t, dtype=np.int64).reshape(-1)

    def _engram_upload(self, rows, valid_np, x):
        o = self.engram_ops
        dev = o.device_of(x)
        rows = o.cast(rows, "float32") if o.is_tensor(rows) else o.asarray(rows, "float32")
        return o.to(rows, dev, non_blocking=True), o.to(o.asarray(np.ascontiguousarray(valid_np)), dev, non_blocking=True)

    def _engram_norm(self, rows, lookup_norm, valid, eps):
        o = self.engram_ops
        pre = o.fused(("engram_pre", float(eps)), lambda r, ln, v: o.rms32(r, None, eps) * ln * v[:, :, None])
        return pre(rows, lookup_norm, valid)

    def _engram_epilogue(self, x, kp, w, valid, eps):
        """gated merge of the projected rows into the streams: one launch, else the array ops"""
        o, (_, hc, D), (kv_b, gate, hc_scale, pre_gamma) = self.engram_ops, x.shape, w
        lanes = lambda a: a if GO.size(a) == hc * D else o.broadcast(a, (hc, D))
        y = GO.engram_epilogue(self._glue(), x, kp, kv_b, lanes(gate), lanes(hc_scale), pre_gamma, valid, eps, self.engram_round and not o.is_dtype(x, "float32"))
        return y if y is not None else MM.engram_mix(o, x, kp, kv_b=kv_b, gate=gate, hc_scale=hc_scale, pre_gamma=pre_gamma, valid=valid, hc=hc, eps=eps)

    def _engram_staged(self, state, T):
        """rows prepared for this row count: a StagedRows or a static (rows, valid) pair a captured graph keeps reading; else None"""
        if not isinstance(state, dict):
            return None
        staged = (state.get("_rows_T") or {}).get(T)
        if staged is None:
            return None
        if self._engram_capturing():
            return staged
        if not state.get("_rows_ready"):
            return None
        state["_rows_ready"] = False
        return staged

    def _engram_capturing(self) -> bool:
        return False

    def engram_batch(self, x, tokens, *, ngram, heads, hc, head_dim, mult, primes, offs, token_map, pad_id, kv, kv_b, lookup_norm, gate, hc_scale,
                     pre_gamma, table, eps=1.1920929e-07, states, rows=1):
        """Batched decode: lane r owns rows r*rows .. r*rows+rows-1. Each lane hashes its rows against its own n-gram history (advancing it
        as engram() does) and reads its table rows, then ONE tail runs over the whole row block (row-wise: the kv weight is read once per step
        instead of once per lane). None (no host tokens, table without a host read) -> the per-lane loop."""
        ht = getattr(self, "_host_tokens", None)
        NR = int(x.shape[0])
        if ht is None or len(ht) != NR or len(states) * rows != NR or not callable(getattr(table, "rows_np", None)):
            return None
        tok = np.asarray(ht, dtype=np.int64).reshape(-1)
        on_device = getattr(table, "device_rows", False)           # a table decoded by array ops: its rows never come back to the host
        blocks, valid = [], []
        for r, st in enumerate(states):
            ids, v = engram_compute_ids(tok[r * rows:(r + 1) * rows], st, ngram=ngram, heads=heads, mult=mult, primes=primes, offs=offs,
                              token_map=token_map, pad_id=pad_id)
            tap_history(st, rows, ngram, self.engram_ops.device_of(x))
            blocks.append(table.rows(ids) if on_device else table.rows_np(ids))  # float32 [rows, n_cols, head_dim]
            valid.append(v)
        join = self.engram_ops.concat if on_device else np.concatenate
        block, vm = self._engram_upload(join(blocks, 0), np.concatenate(valid), x)
        return self._engram_tail(x, block, vm, self._engram_weights(states[0], x, (lookup_norm, kv, kv_b, gate, hc_scale, pre_gamma)), eps)

    def _engram_tail(self, x, rows, valid, weights, eps):
        """rows [T, n_cols, head_dim] f32, valid [T, 1] -> x with the gated engram value added (row-wise)"""
        lookup_norm, kv, kv_b, gate, hc_scale, pre_gamma = weights
        r = self._engram_norm(rows, lookup_norm, valid, eps).reshape(x.shape[0], -1)
        return self._engram_epilogue(x, self.engram_ops.cast(self.linear(r, weight=kv), "float32"), (kv_b, gate, hc_scale, pre_gamma), valid, eps)


def stage(ex, ids, dev) -> list:
    """Prefill: hash every engram layer's n-gram ids for the chunk on the host ONCE, before the pass, and start all their table prefetches in
    layer order. The rows are NOT waited for here: each layer reads them at its own turn (the read of a later layer overlaps the work of the
    layers before it), and no layer syncs the device to fetch its tokens. Bitwise the unstaged path. Row counts a captured decode / verify
    graph uses (T <= MAX_GRAPH_ROWS, or a T already holding a static buffer) are never touched.
    -> the states staged for this pass (give them to release() after it); [] when nothing is staged"""
    T = len(ids)
    if T <= MAX_GRAPH_ROWS:
        return []
    from kyojin_core.engine.host_rows import host_rows
    # a static buffer of this row count, or rows already staged: the engram() path decides
    work = host_rows(ex).hash_engram(ids, take=lambda st: T not in (st.get("_rows_T") or {}) and not st.get("_rows_ready"))
    for n, st, tbl, ids_np, valid_np in work:
        tap_history(st, T, n.params["ngram"], dev)
        st.setdefault("_rows_T", {})[T] = StagedRows(tbl, ids_np, valid_np, dev)
        st["_rows_ready"] = True
    return [w[1] for w in work]


def release(staged, T: int) -> None:
    for st in staged:
        (st.get("_rows_T") or {}).pop(T, None)
        st["_rows_ready"] = False


class QkEngramState:
    """Per sequence: the RowMap (token-id history) of the served engram_rows, built from the engram_* config carried by the state spec.
    Subclasses give rows_module() (the engram_rows module: EngramSpec, RowMap)."""

    def __init__(self, spec):
        self.spec, self.rowmap = spec, None
        self._prepared = None

    def _new_map(self, token_map):
        ER = self.rows_module()
        c = self.spec["engram"]
        es = ER.EngramSpec(tuple(c["layer_ids"]), tuple(c["num_embeddings"]), int(c["max_ngram_size"]), int(c["vocab_size"]), int(c["n_heads"]),
                           int(c["head_dim"]), int(c["pad_token_id"]), int(c["compressed_vocab_size"]))
        return ER.RowMap(es, token_map, cut=c.get("image_token_id") if CATALOG["engram_qk"].image.cut else None)

    def _ensure(self, token_map):
        if self.rowmap is None:
            self.layer_ids = list(self.spec["engram"]["layer_ids"])
            self.rowmap = self._new_map(token_map)

    def row_ids(self, tokens, token_map):
        self._ensure(token_map)
        arr = np.asarray(tokens, np.int64).reshape(-1)
        if self._prepared is not None:
            key, ids = self._prepared
            self._prepared = None
            if len(key) == len(arr) and np.array_equal(key, arr):
                return ids
        return self.rowmap(arr)                                              # [T, n_layers, n_cols]

    def peek(self, tokens, token_map):
        """Rows of `tokens` as the NEXT positions (after the ones already prepared), history untouched."""
        self._ensure(token_map)
        return self.rowmap.peek(np.asarray(tokens, np.int64).reshape(-1))

    def reader(self, ids, token_map, layer: int):
        """rows(a, b) = the rows of `layer` at the positions a .. b of the prompt `ids`, whatever this sequence has read. Nothing of the state is used or
        changed: any thread may ask"""
        rm, col = self._new_map(token_map), list(self.spec["engram"]["layer_ids"]).index(layer)

        def rows(a: int, b: int):
            rm.history = rm.compress(ids[max(0, a - rm.spec.max_ngram_size):a])
            return rm(np.asarray(ids[a:b], np.int64))[:, col]
        return rows

    def prepare(self, tokens, token_map):
        """Advance RowMap ahead of layer 0 so SsdRowTable.prefetch can overlap layer 0..L compute."""
        self._ensure(token_map)
        arr = np.asarray(tokens, np.int64).reshape(-1)
        ids = self.rowmap(arr)
        self._prepared = (arr, ids)
        return ids


def qk_gate_score(o, x, key, q_weight, k_weight, scale, eps, clamp_value):
    """signed sqrt of the q*k-gated cosine of the stream and the Engram key (fp32)"""
    h = o.cast(x, "float32")
    key = o.cast(key, "float32")
    weight = o.cast(q_weight, "float32") * o.cast(k_weight, "float32")
    rstd = o.rsqrt((h * h).mean(-1) + eps) * o.rsqrt((key * key).mean(-1) + eps)
    dot = (h * weight * key).sum(-1) * rstd * scale
    magnitude = o.sqrt(o.clamp_min(abs(dot), clamp_value))
    return o.where(dot >= 0, magnitude, -magnitude)


def qk_apply_gate(o, x, value, gate):
    return stream_cast(o, o.cast(x, "float32") + gate[..., None] * o.cast(value, "float32")[:, :, None, :], o.dtype_of(x))


def qk_tail(o, linear, fake_quant, x, rows, eps, q, k, kv):
    """x [T, hc, D] + the gated value of the Engram rows [T, n_cols, head_dim]: fake-quantised KV projection, gate score, gated add"""
    T, hc, D = x.shape
    emb = o.cast_like(rows, x).reshape(1, T, -1)                            # [1, T, n_cols * head_dim]
    kvv = linear(fake_quant(emb), kv)
    key, value = kvv[..., :hc * D].reshape(1, T, hc, D), kvv[..., hc * D:]
    scale = o.to(o.asarray(D ** -0.5, "float32"), o.device_of(x))
    score = o.fused(("qk_gate", float(eps)), lambda h, ky, qw, kw, sc: qk_gate_score(o, h, ky, qw, kw, sc, eps, 1e-6))(x[None], key, q, k, scale)
    return o.fused("qk_apply", lambda h, v, g: qk_apply_gate(o, h, v, g))(x[None], value, o.sigmoid(score)).squeeze(0)


class EngramQkBlocks:
    """Backends set `engram_ops` (their OpTable)"""

    def _engram_qk_tail(self, x, rows, eps, q, k, kv):
        return qk_tail(self.engram_ops, lambda a, w: self.linear(a, weight=w), self.engram_ops.fq8, x, rows, eps, q, k, kv)

    @staticmethod
    def _engram_qk_ids(state, tokens, table, layer):
        """this layer's row ids [T, n_cols]; on a lane not prepared ahead, also prefetch the later Engram layers' rows (read while the layers
        in between compute)"""
        was_prep = state._prepared is not None
        ids = state.row_ids(tokens, table.token_map)
        if not was_prep:
            for sib in table.group:
                if sib is not table and sib.layer_id > layer:
                    sib.rows.prefetch(np.ascontiguousarray(ids[:, state.layer_ids.index(sib.layer_id)]))
        return np.ascontiguousarray(ids[:, state.layer_ids.index(layer)])

    def engram_qk(self, x, tokens, *, layer, eps, q, k, kv, table, state):
        ht = getattr(self, "_host_tokens", None)
        tok_in = ht if (ht is not None and len(ht) == int(x.shape[0])) else tokens
        mine = self._engram_qk_ids(state, tok_in, table, layer)              # [T, n_cols]
        return self._engram_qk_tail(x, table.read_rows(mine), eps, q, k, kv)

    def engram_qk_batch(self, x, tokens, *, layer, eps, q, k, kv, table, states, rows=1):
        """Batched decode: lane r owns rows r*rows .. r*rows+rows-1. Each lane advances its own RowMap, then ONE row read (all lanes' ids) and
        ONE tail over the whole row block instead of one read + one tail per lane (the tail is row-wise). None -> per-lane loop."""
        ht = getattr(self, "_host_tokens", None)
        NR = int(x.shape[0])
        if ht is None or len(ht) != NR or len(states) * rows != NR:
            return None
        parts = [self._engram_qk_ids(st, ht[r * rows:(r + 1) * rows], table, layer)           # each = the key of this lane's prefetch
                 for r, st in enumerate(states)]
        return self._engram_qk_tail(x, table.read_row_parts(parts), eps, q, k, kv)
