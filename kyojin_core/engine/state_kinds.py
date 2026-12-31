"""Node state kinds registered on the generic spec state interface (kyojin_core.spec.state_iface): how each node state goes back to "before a multi-row call + the first
`keep` rows of it". Registered once at import (register_all(), idempotent); MlxGraphSpec only calls snapshot_states / rewind_states / restore_states.

  SwaPool     dict with wk / wpos (ERNIE swa_pool: ring + compressor + pool)   graph/swa_block.rewind_state (rows recorded by the call), False when the call recorded nothing
  FixedMla    FixedMlaKV (dict subclass, fixed buffers written at their pos)   rows past the kept ones are masked and rewritten: nothing to do
  FixedKpool  FixedKpoolLn (GLM k-pool: rows + pools written at their pos)     nothing to do (a block is read only once its last row is written)
  GrowMla     MlaKV (growing latent / key rows)                                cut back to n0 + keep
  Kpool       Hy4 kpool indexer state (val / gate rows, n)                     cut back to n0 + keep (pools are recomputed from the rows every call)
  RecValues   gated-delta-net (conv hist + S)                                  spec/kda_rec.rewind from the captured rows, False without them
A kind is matched by class name for the object states so importing this module does not import mlx_vlm / numpy-heavy modules.
Array work goes through the OpTable of the states' framework (`StateKind.o`)."""
from __future__ import annotations

from kyojin_core.engine.ngram_hash import ple_cut, ple_drop
from kyojin_core.graph.gdn_ops import rec_vals
from kyojin_core.graph.hc_swa_ops import KEEP_ROWS
from kyojin_core.graph.mla_dsa_state import MlaDsa  # noqa: F401  (registered there, for every backend)
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import rewind_state
from kyojin_core.spec import kda_rec
from kyojin_core.spec.state_iface import KINDS, RowCut, StateKind, ValueKind, register


class _Kind(StateKind):
    @property
    def o(self):
        return get_ops("mlx")


class SwaPool(_Kind):
    name = "mlx_swa_pool"
    PREFIX = "none"                                                    # no prompt-end mark: the MLX stepper snapshots whole states

    def matches(self, state):
        return isinstance(state, dict) and "wk" in state and "wpos" in state

    def rewind(self, state, snap, keep):
        return rewind_state(self.o, state, snap, keep)


def _pos_snapshot(self, state):
    """position-indexed fixed buffers (rows written at their pos, rows past the stepper's n masked and rewritten): rewind / restore need nothing
    from before the call. No array reference either: a live reference keeps the compiled step from updating the buffers in place, so every verify
    step copied all of them (q27 32K: +4.6 ms per step)"""
    return {}


def _pos_restore(self, state, snap):
    """back to an earlier n: the caller resets the stepper's n; the buffers stay (see _pos_snapshot)"""
    return None


class _ByPos(_Kind):
    """rows (and pooled rows, read only once complete) written at their position: a rewind needs nothing"""
    cls = ""
    snapshot, restore = _pos_snapshot, _pos_restore

    def matches(self, state):
        return isinstance(state, dict) and type(state).__name__ == self.cls

    def rewind(self, state, snap, keep):
        return True


class FixedMla(_ByPos):
    name, cls = "mlx_mla_fixed", "FixedMlaKV"
    KV_ROWS = {"k": 2, "v": 2}                                         # the GQA layout of the store
    PREFIX = "none"                                                    # no prompt-end mark: the MLX stepper snapshots whole states

    def by_row(self, state):
        return True                                         # a sliding store: down to the rows it holds (Stepper._floor)

    def row_slot(self, state, n0, rows):
        first = n0 - getattr(state, "base", 0)
        return lambda r: first + r


def _sink_ring(state) -> bool:
    """a FixedBiasSinkKV written as a ring of `window` rows (attn_gqa_bias_sink: not glob and window); else rows sit at their pos"""
    spec = getattr(state, "spec", None) or {}
    return bool(not spec.get("glob") and spec.get("window"))


class FixedBiasSink(_Kind):
    name = "mlx_bias_sink_fixed"
    PREFIX = "none"                                                    # no prompt-end mark: the MLX stepper snapshots whole states

    def matches(self, state):
        return isinstance(state, dict) and type(state).__name__ == "FixedBiasSinkKV"

    def by_row(self, state):
        return not _sink_ring(state)

    def snapshot(self, state):
        """global layers: position-indexed buffers of the full capacity, rewound in place (see _pos_snapshot): no array reference, else every
        verify step copies them in full (8 global layers at a 1M context: 33 GiB per lane per step). Window layers: the ring rows rewind reads."""
        return dict(state) if _sink_ring(state) else _pos_snapshot(self, state)

    def restore(self, state, snap):
        if not _sink_ring(state):
            return _pos_restore(self, state, snap)
        state.clear()
        state.update(snap)

    def rewind(self, state, snap, keep):
        if not _sink_ring(state):
            return True
        if "k" not in snap or "last_p0" not in state:
            return False
        p0 = state["last_p0"]
        cap = int(state["k"].shape[0])
        k, v, kpos = snap["k"], snap["v"], snap["kpos"]
        for i in range(int(keep)):
            idx = (p0 + i) % cap
            k = self.o.copy_row(k, state["k"], idx)
            v = self.o.copy_row(v, state["v"], idx)
            kpos = self.o.copy_row(kpos, state["kpos"], idx)
        state["k"], state["v"], state["kpos"] = k, v, kpos
        return True


class RecValues(_Kind):
    """hist + S as values (FixedRecState of a compiled step, growing RecState): the gdn op rebinds both, so references are a snapshot and a prefix mark"""
    name = "mlx_recurrent"

    def matches(self, state):
        return type(state).__name__ in ("FixedRecState", "RecState")

    def snapshot(self, state):
        return {k: v for k, v in rec_vals(state).items() if k in ("hist", "S")}

    def rewind(self, state, snap, keep):
        return kda_rec.rewind(state, keep, snap)

    def restore(self, state, snap):
        st = rec_vals(state)
        st.pop("hist", None), st.pop("S", None)
        st.update(snap)
        return True

    prefix_snapshot, prefix_restore = snapshot, restore


class FixedKpool(_ByPos):
    name, cls = "glm_kpool_fixed", "FixedKpoolLn"
    prefix_snapshot, prefix_restore = ValueKind.prefix_snapshot, ValueKind.prefix_restore


class IdxKeys(_ByPos):
    """DSA token_indexer keys (mlx_dsa_indexer.IdxState): fixed rows, or re-cut to the call's pos[0] (growing)"""
    name, cls = "mlx_idx_keys", "IdxState"

    def by_row(self, state):
        return True                                         # else every kept point holds the whole key buffers and none fits its byte cap past ~57K rows

    prefix_snapshot, prefix_restore = ValueKind.prefix_snapshot, ValueKind.prefix_restore


class _Obj(_Kind):
    cls = ""
    PREFIX = "none"                                                    # no prompt-end mark: the MLX stepper snapshots whole states

    def matches(self, state):
        return not isinstance(state, dict) and type(state).__name__ == self.cls


class _Rows(RowCut, _Obj):
    def rows(self, state):
        return state.n


class GrowMla(_Rows):
    name, cls = "mlx_mla_grow", "MlaKV"

    def by_row(self, state):
        return True

    def cut(self, state, n):
        state.truncate(n)


class Kpool(_Obj):
    name, cls = "mlx_kpool", "KpoolState"

    def snapshot(self, state):
        return {"n": state.n, "pk_j": getattr(state, "pk_j", 0)}

    def rewind(self, state, snap, keep):
        state.truncate((0 if snap is None else snap["n"]) + int(keep), 0 if snap is None else int(snap.get("pk_j", 0)))
        return True

    def restore(self, state, snap):
        self.rewind(state, snap, 0)


class QkEngram(_Rows):
    name, cls = "mlx_engram_qk", "QkEngramState"

    def rows(self, state):
        return len(state.rowmap.history) if state.rowmap is not None else 0

    def cut(self, state, n):
        if state.rowmap is not None:
            state.rowmap.history = state.rowmap.history[:n]
        state._prepared = None


class TqGqa(_Rows):
    """TqGqaKV (shared TurboQuant GQA cache): rewind = trim the cache (exact within the fp16 rollback margin, refilled from the pool past it);
    restore = an independent fork taken at snapshot (the TQ pool may be written in place, so a plain reference is not a snapshot)."""
    name, cls = "mlx_tq_gqa", "TqGqaKV"

    def snapshot(self, state):
        return {"n": state.n, "fork": state.c.fork()}

    snapshot_light = RowCut.snapshot

    def cut(self, state, n):
        state.trim_to(n)

    def restore(self, state, snap):
        if "fork" in snap:
            state.c = snap["fork"].fork()
        else:
            self.cut(state, snap["n"])


class FixedTq(RowCut, _Kind):
    """FixedTqKV (fixed-shape TurboQuant GQA state): rewind = the fp16 ring repaired from the pool (engine/tq_store.ring_fix); pool / sink rows
    past n are masked. Restore (dict snapshot) = the arrays of the snapshot (arrays are values)."""
    name = "mlx_tq_fixed"
    PREFIX = "none"                                                    # no prompt-end mark: the MLX stepper snapshots whole states

    def matches(self, state):
        return isinstance(state, dict) and type(state).__name__ == "FixedTqKV"

    def rows(self, state):
        return int(state["n"].item()) if "n" in state else 0

    def cut(self, state, n):
        state.rewind(n)

    def snapshot(self, state):
        return {"n": self.rows(state), "d": dict(state)}

    snapshot_light = RowCut.snapshot

    def restore(self, state, snap):
        if "d" in snap:
            state.clear()
            state.update(snap["d"])
        else:
            self.rewind(state, snap, 0)


class SnapState(ValueKind, _Kind):
    """MLX qsa (pooled block keys + tail) and ple (token / conv tails) states: values are immutable mx arrays or rebinded host arrays, so a snapshot is a shallow copy
    and a full rewind (keep 0) restores it. A partial rewind (keep > 0) has no per-row record: False, the caller restores and replays the kept rows."""
    name = "mlx_snap_state"

    def matches(self, state):
        if not isinstance(state, dict):
            return False
        if type(state).__name__ in ("FixedQsaState", "FixedPleState"):
            return True
        tk = state.get("tail_k")
        if tk is not None and "blk_k" in state:
            return not hasattr(tk, "clone")
        return "toks" in state and "conv" in state and not hasattr(state["conv"], "clone")

    def rewind(self, state, snap, keep):
        if keep <= 0:
            self.restore(state, snap)
            return True
        if type(state).__name__ == "FixedQsaState":
            return True              # ring of r + 8 position-indexed slots, block keys read by position: rows past `keep` are never read and are overwritten by the next step
        if "toks" in state and "conv" in state and (drop := ple_drop(state, snap, keep)) is not None:
            if drop > KEEP_ROWS:                                     # the conv history holds KEEP_ROWS spare rows, no more
                return False
            ple_cut(state, drop)
            if drop:
                conv = state["conv"]
                state["conv"] = self.o.concat([self.o.zeros((drop, conv.shape[1]), conv.dtype), conv[:conv.shape[0] - drop]])
            return True
        return False


ALL = (SnapState, SwaPool, IdxKeys, FixedMla, FixedBiasSink, RecValues, FixedKpool, GrowMla, Kpool, QkEngram, TqGqa, FixedTq)


def register_all():
    have = {k.name for k in KINDS}
    for c in ALL:
        if c.name not in have:
            register(c())


register_all()
