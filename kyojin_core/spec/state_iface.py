"""Per-slot state interface for speculative decoding: how each kind of node state goes back to "before a multi-row call + the first k rows of it" WITHOUT a second pass.

A model family declares its state slots by registering a `StateKind` (or reuses a built-in one). The generic driver (spec/graph_spec.py) only calls
`snapshot_states(executor_states)` before the verify pass and `rewind_states(executor_states, snaps, keep)` after it; a slot nobody can rewind makes
`rewind_states` return False and the driver falls back to restore + replay of the kept rows (exact, one extra pass).

Contract of a kind (state = the node's state dict, mutated by the backend op):
  matches(state)            True when this kind owns that state dict (keys it knows).
  snapshot(state) -> snap   default: references (shallow dict copy), for states whose op never writes a listed tensor in place EXCEPT rows beyond the
                            snapshot's length (append buffers, ignored after the rewind). ArrayKind: own() copies of the arrays an op writes in place.
  rewind(state, snap, keep) state := snap + first `keep` rows of the LAST call. The backend op may stash what it needs under state["_rec"] (rows of the call).
Shared by every backend: RowCut (rows cut back / a counter moved), ArrayKind / ValueKind (a few arrays, whole), ConvTail (short-conv tails), VerifyRound's
rewind_rows over them. Torch buffers of captured graphs: RecordKind (per-row records), AppendKV / StaticKV. Recurrent: cannot truncate, replay.
Optional kind hooks: arm(state, rows) (driver: arm_states before the first call; e.g. per-row history buffers so a recurrent slot rewinds in place),
rewind_rows(state, snap, keep, rows) (the driver knows the row count of a replayed CUDA graph). A verify pass runs under `with verify_pass():` so backends
can tell a speculative verify (keep per-row state) from a prefill chunk of the same length (in_verify())."""
from __future__ import annotations

import contextlib
import importlib
import os
import threading

import numpy as np

from kyojin_core import arrays
from kyojin_core.engine.batch_decode_ops import tok_ints
from kyojin_core.engine.ngram_hash import ple_cut, ple_drop
from kyojin_core.engine.runtime_iface import get_runtime, runtime_for_array
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.graph.ops import ops_of
from kyojin_core.spec import kda_rec
from typing import Callable, Dict, List, NamedTuple


def _torch_helpers():
    return importlib.import_module("kyojin_core.backends.torch_state_iface")


KINDS: List["StateKind"] = []


def _shrink_gdn_exact(states: Dict[str, object], rows: int) -> None:
    """shrink the GDN history slots to exactly `rows` rows while keeping the live state"""
    for st in states.values():
        if isinstance(st, dict) and "_K" in st and "rec" in st and "conv" in st and int(st["rec"].shape[1]) > rows:
            K, c0, r0 = int(st["_K"]), st["conv"], st["rec"]
            rt = runtime_for_array(c0)
            c = rt.zeros((c0.shape[0], c0.shape[1], K if rows <= 1 else 2 * K + rows - 1), c0.dtype, c0.device)
            c[:, :, :K] = c0[:, :, :K]
            r = rt.zeros((r0.shape[0], rows, *r0.shape[2:]), r0.dtype, r0.device)
            r[:, 0] = r0[:, 0]
            st["conv"], st["rec"], st["_hist"], st["_R"] = c, r, rows, rows


class StateKind:
    name = "kind"
    PREFIX = None                             # how a prompt-end mark (mark_prefix / restore_prefix) recovers this kind: "generic" = the shared
    #                                          tag rules of _snap_slot (row counter n / refs / inplace / ring) read it from the state; "none" = no
    #                                          prompt-end mark, a reused slot is reset (the MLX stepper snapshots whole states). A kind whose state
    #                                          needs its own copy defines prefix_snapshot / prefix_restore instead. None = undeclared: the
    #                                          state-kind contract test fails on it (a reuse would silently reset the slot)

    def matches(self, state: dict) -> bool:
        raise NotImplementedError

    def snapshot(self, state: dict) -> dict:
        return dict(state)

    def by_row(self, state) -> bool:
        """True: every row this slot has read is still held at its position, so cut(state, n) goes back to any earlier row (engine/state_cut)"""
        return False

    def cut(self, state, n: int):
        """by_row: keep the first n rows. Default: nothing to do (rows past n are masked and rewritten)"""

    def back_rows(self, state) -> int:
        """how many rows before its last one this slot still stands at by itself (a mark that close needs no tap inside the forward)"""
        return 0

    def at_row(self, state, n: int):
        """back_rows: the live entries as they are for a reader at row n; None = row n is out of reach"""
        return None

    def snapshot_light(self, state: dict) -> dict:
        """the snapshot of a verify round that never restores (graph-mode GraphSpec: keep >= 1, a failed rewind raises): what rewind(keep >= 1)
        reads, no tensor copies. Default: the full snapshot; kinds whose snapshot clones device buffers only for restore override it"""
        return self.snapshot(state)

    def rewind(self, state: dict, snap: dict, keep: int) -> bool:
        """True when the state was rewound in place; False = needs restore + replay"""
        raise NotImplementedError

    def restore(self, state, snap) -> None:
        """back to the snapshot (default for dict states: replace the content)"""
        state.clear()
        state.update(snap)

    KV_ROWS: Dict[str, int] = {}              # the row axis of every tensor a tree round moves rows of; {} = its accepted path is replayed

    def row_slot(self, state, n0: int, rows: int):
        """slot(r) of row r of the last pass (`rows` rows written from row n0 on)"""
        return lambda r: n0 + r

    def pick(self, state, n0: int, path, rows: int, sent: dict | None = None) -> bool:
        """rows `path` of the last pass become its first len(path) rows (a draft tree's accepted path; ascending, so no source is lost).
        sent: the slot lists already on the device, shared by the states of one round (every layer moves the same rows)"""
        if not self.KV_ROWS or any(not hasattr(state.get(k), "shape") for k in self.KV_ROWS):
            return False
        sent = {} if sent is None else sent
        o, slot = ops_of(state[next(iter(self.KV_ROWS))]), self.row_slot(state, n0, rows)
        moved = [(slot(r), slot(i)) for i, r in enumerate(path) if r != i]
        for k, ax in self.KV_ROWS.items():
            dev = o.device_of(state[k])
            key = str(dev), tuple(moved)
            if key not in sent:
                sent[key] = tuple(o.send_long(list(x), dev) for x in zip(*moved))
            src, dst = sent[key]
            state[k] = o.put_rows(state[k], o.gather(state[k], src, ax), dst, ax)
        return True

    REC: Dict[str, str] = {}                  # per-row record buffers arm() allocates: record key -> the state key it records ([rows, *state[src].shape])

    def live_part(self, state: dict) -> dict:
        """{key: index} of the buffers arm() sizes by the verify rows: the part that is state, the rest is scratch of a verify call. The slot arena moves a
        state into buffers of another depth by this part alone. {} = arm() resizes no buffer"""
        return {}

    def seated(self, state: dict) -> None:
        """the buffers of live_part were replaced by ones of another depth: read the depth off them"""

    def arm(self, state: dict, rows: int) -> bool:
        """prepare the state for verify calls of up to `rows` rows that must rewind in place (e.g. per-row recurrent history buffers); True when armed"""
        return False

    def arm_bytes(self, state: dict, rows: int) -> int:
        """bytes arm(state, rows) would allocate now (records of REC missing or shorter than `rows`)"""
        r, n = int(rows), 0
        for rk, src in self.REC.items():
            t = state.get(src)
            if not hasattr(t, "element_size"):
                return 0
            have = state.get(rk)
            if have is None or have.shape[0] < r:
                n += r * t.numel() * t.element_size()
        return n

    def disarm(self, state: dict) -> bool:
        """free the per-row records (the slot decodes plain: one row per call never reads them); the next arm() allocates them again"""
        hit = False
        for rk in self.REC:
            hit = state.pop(rk, None) is not None or hit
        return hit

    def rewind_rows(self, state: dict, snap: dict, keep: int, rows: int) -> bool:
        """rewind when the caller knows the row count of the last call (a replayed CUDA graph runs no Python, so a kind cannot record it)"""
        return self.rewind(state, snap, keep)

    def reset(self, state: dict) -> bool:
        """back to an empty sequence IN PLACE (keep the buffers: captured CUDA graphs point at them); False = no in-place reset (the slot is cleared)"""
        return False



def register(kind: "StateKind") -> "StateKind":
    KINDS.insert(0, kind)                      # later registrations win (a model can override a built-in)
    return kind


def _put(state: dict, key: str, src) -> None:
    """state[key] := src, in place when the buffer has its shape (captured graphs point at it), else a private copy"""
    if key not in state or state[key].shape != src.shape:
        state[key] = src.clone()
    else:
        state[key].copy_(src)


def own(v):
    """v as a snapshot keeps it, a private copy of whatever a later call could write: torch tensors clone, containers copy, and arrays that are
    values (MLX) or that the ops only rebind (host arrays) stay references"""
    if hasattr(v, "clone"):
        return v.clone()
    if isinstance(v, dict):
        return {k: own(x) for k, x in v.items()}
    return type(v)(own(x) for x in v) if type(v) in (list, tuple) else v


class ArrayKind(StateKind):
    """a state of a few arrays. The snapshot owns copies where the framework writes arrays in place (torch: .clone), and references where arrays are
    values (MLX, host arrays the ops rebind); a restore writes back into the live buffers (captured graphs point at them) or rebinds."""

    def snapshot(self, state):
        getattr(state, "flush", lambda: None)()                        # a pipelined host tail living on the device comes back first
        return {k: own(v) for k, v in state.items()}

    def restore(self, state, snap):
        for k, v in snap.items():
            cur = state.get(k)
            if hasattr(v, "clone") and hasattr(cur, "copy_") and cur.shape == v.shape and cur.dtype == v.dtype:
                cur.copy_(v)
            else:
                state[k] = own(v)
        for k in [k for k in state if k not in snap]:                  # born after the snapshot: a buffer is empty again, the rest goes
            if hasattr(state[k], "zero_"):
                state[k].zero_()
            else:
                del state[k]


_TAP_KEYS = ("_at", "_tap_rows", "_tap_req")                # a prompt pass's request for its prefix marks and what it handed over: no part of a state


class ValueKind(ArrayKind):
    """an ArrayKind whose prompt-end mark (fork / next-turn reuse) is the same snapshot: the arrays are the whole state"""

    def prefix_snapshot(self, state):
        return ArrayKind.snapshot(self, {k: v for k, v in state.items() if k not in _TAP_KEYS} if type(state) is dict else state)

    def prefix_restore(self, state, snap):
        ArrayKind.restore(self, state, snap)
        return True


class ConvTail(ValueKind):
    """the last k - 1 input rows of a short causal conv: {hist} (the reference op, all streams), {conv} (gated conv, a persistent buffer), or a
    FixedConvState's {h<off>: rows per stream, x<off>: the input rows of the last multi-row call}. A stream with its rows recorded rewinds in place
    (old tail + the kept rows); without a record: restore + replay."""
    name = "conv_tail"

    def matches(self, state):
        if not isinstance(state, dict):
            return False
        if type(state).__name__ == "FixedConvState":
            return True
        if "hist" in state:
            return all(k in ("hist", "spec") or k.startswith("_") for k in state)
        spec = state.get("spec")
        return "conv" in state and "rec" not in state and not hasattr(state.get("kk"), "shape") and isinstance(spec, dict) \
            and spec.get("kind") == "conv" and "conv_k" in spec

    def rewind(self, state, snap, keep):
        return self.rewind_rows(state, snap, keep, None)

    def rewind_rows(self, state, snap, keep, rows):
        tails = [k for k in snap if k[0] == "h" and k[1:].isdigit()]   # per-stream tails: a {hist} beside them only seeded them
        recs = {k: state.get("x" + k[1:]) for k in tails}
        if not tails:                                                  # {conv}: the rows the block declared for this verify step
            return kda_rec.rewind(state, keep, snap)
        if any(x is None or max(int(keep), int(rows or 0)) > x.shape[0] for x in recs.values()):
            return False
        for k, x in recs.items():
            old = snap[k]
            state[k] = arrays.of(old).concat([old, x[:int(keep)]])[-old.shape[0]:] if int(keep) > 0 else old
        return True

    def reset(self, state):
        bufs = [state[k] for k in ("hist", "conv") if hasattr(state.get(k), "zero_")]
        for b in bufs:
            b.zero_()
        return bool(bufs)


class RecordKind(StateKind):
    """static buffers (the values of REC) with per-row records: an armed T-row call leaves every buffer after row i in state[record][i], so a rewind
    to `keep` rows copies row keep - 1 back. COUNT: state["n"] moves with the kept rows."""
    COUNT = False

    def arm(self, state, rows):
        if any(src not in state for src in self.REC.values()):
            return False
        r = int(rows)
        if any(rk not in state or state[rk].shape[0] < r for rk in self.REC):
            for rk, src in self.REC.items():
                state[rk] = state[src].new_zeros((r, *state[src].shape))
        return True

    def rewind(self, state, snap, keep):
        if keep <= 0:
            if snap.get("_light"):
                return False                                        # a light snapshot cannot restore: never reset silently
            self.restore(state, snap)
            return True
        if not all(rk in state and state[rk].shape[0] >= keep for rk in self.REC):
            return False
        for rk, src in self.REC.items():
            state[src].copy_(state[rk][keep - 1])
        self._count(state, snap, keep)
        return True

    def rewind_rows(self, state, snap, keep, rows):
        if rows is not None and int(keep) >= int(rows):
            self._count(state, snap, keep)
            return True
        return self.rewind(state, snap, keep)

    def _count(self, state, snap, keep) -> None:
        if self.COUNT:
            state["n"] = int(snap["n"]) + int(keep)


class KdaRecurrent(RecordKind):
    """state = {hist: [conv_k-1, C], S: [H, DK, DV]}: in-place static KDA / GDN recurrent state (buffers kept for captured HIP/CUDA graphs)."""
    name = "kda_recurrent"
    PREFIX = "generic"
    REC = {"_hrec": "hist", "_srec": "S", "_xrec": "S"}            # _srec: S0 of the last armed call (1 row), _xrec: its input rows (spec/kda_rec)

    def matches(self, state):
        return isinstance(state, dict) and "hist" in state and "S" in state

    def snapshot(self, state):
        kda_rec.settle(state)
        return {"hist": state["hist"].clone(), "S": state["S"].clone()}

    def snapshot_light(self, state):
        return {"_light": True}                                     # keep >= 1 reads the per-row records (_hrec / _srec)

    def restore(self, state, snap):
        if isinstance(snap, dict) and "hist" in snap and "S" in snap:
            state["hist"].copy_(snap["hist"])
            state["S"].copy_(snap["S"])
            kda_rec.forget(state)
        else:
            self.reset(state)

    def arm(self, state, rows):
        if "hist" not in state or "S" not in state:
            return False
        r = int(rows)
        S = state["S"]
        if not self._replays(S):                                     # not a [H, DK, DV] fp32 recurrence: S recorded per row
            if "_hrec" not in state or state["_hrec"].shape[0] < r:
                state["_hrec"] = state["hist"].new_zeros((r, *state["hist"].shape))
                state["_srec"] = S.new_zeros((r, *S.shape))
            return True
        if "_xrec" not in state or state["_xrec"].shape[0] < r or state["_hrec"].shape[0] < r:
            from kyojin_core.spec.kda_rec import xrec_width
            state["_hrec"] = state["hist"].new_zeros((r, *state["hist"].shape))
            state["_srec"] = S.new_zeros((1, *S.shape))                  # rewind by replay: S0 + the rows' inputs, not S per verify row
            state["_xrec"] = S.new_zeros((r, xrec_width(*S.shape)))      # fp32 (S is the fp32 recurrent state)
        return True

    @staticmethod
    def _replays(S):
        return S.dim() == 3 and str(S.dtype) == "torch.float32"

    def arm_bytes(self, state, rows):
        h, S = state.get("hist"), state.get("S")
        if not hasattr(h, "element_size") or not hasattr(S, "element_size"):
            return 0
        r = int(rows)
        if not self._replays(S):
            return 0 if ("_hrec" in state and state["_hrec"].shape[0] >= r) else r * (h.numel() * h.element_size() + S.numel() * S.element_size())
        if "_xrec" in state and state["_xrec"].shape[0] >= r and state["_hrec"].shape[0] >= r:
            return 0
        from kyojin_core.spec.kda_rec import xrec_width
        return r * h.numel() * h.element_size() + S.numel() * S.element_size() + r * xrec_width(*S.shape) * 4

    def rewind(self, state, snap, keep):
        if keep <= 0:
            if snap.get("_light") or "hist" not in snap or "S" not in snap:
                return False                                        # nothing to restore from: ArrayKind.restore would zero the live state
            self.restore(state, snap)
            return True
        return kda_rec.rewind(state, keep, snap)

    def reset(self, state):
        state["hist"].zero_()
        state["S"].zero_()
        kda_rec.forget(state)
        return True


class GdpRecurrent(KdaRecurrent):
    """gated DeltaProduct slot ({hist, S, _gdp}: the Triton gdp op and graph/rec_rows.gdp_rows both set the marker). Verify calls (1 < T <= R rows)
    leave the history after every row in _hrec [R, conv_k - 1, C] and S after every row in _srec [R, n_v, dk, dv]; a rewind to `keep` rows copies row
    keep - 1 back (two copies per layer, no replay: a row is n_hh updates, which the one-update kda_rec replay does not cover)."""
    name = "gdp_recurrent"
    REC = {"_hrec": "hist", "_srec": "S"}
    arm_bytes, rewind = StateKind.arm_bytes, RecordKind.rewind

    def matches(self, state):
        return isinstance(state, dict) and "_gdp" in state and "hist" in state and "S" in state

    def arm(self, state, rows):
        return self.matches(state) and RecordKind.arm(self, state, rows)


class BlockPoolStatic(RecordKind):
    """static indexer buffers over a pooled index: state[POOL] holds one row per state[first buffer].shape[0] positions (kept across prompts
    for captured HIP/CUDA graphs). IDS: the per-row position table of the pool, IDS_OF(row, ratio)."""
    COUNT, POOL, IDS = True, "", ""

    def matches(self, state):
        return isinstance(state, dict) and self.POOL in state and "n" in state and all(src in state for src in self.REC.values())

    def snapshot(self, state):
        return {"n": int(state["n"]), **{src: state[src].clone() for src in self.REC.values()}}

    def snapshot_light(self, state):
        return {"n": int(state["n"]), "_light": True}

    def restore(self, state, snap):
        if isinstance(snap, dict) and "n" in snap and all(src in snap for src in self.REC.values()):
            state["n"] = int(snap["n"])
            for src in self.REC.values():
                state[src].copy_(snap[src])
        else:
            self.reset(state)

    def reset(self, state):
        state["n"] = 0
        for src in self.REC.values():
            state[src].zero_()
        return True

    def prefix_snapshot(self, state):
        n, bufs = int(state["n"]), list(self.REC.values())
        return (n, *(state[src].clone() for src in bufs), state[self.POOL][:n // int(state[bufs[0]].shape[0])].clone())

    def prefix_restore(self, state, snap):
        n, *bufs, used = snap
        state["n"] = int(n)
        for src, b in zip(self.REC.values(), bufs):
            _put(state, src, b)
        if self.POOL not in state or state[self.POOL].shape[0] < used.shape[0]:
            rt, cap = runtime_for_array(used), max(used.shape[0] + 64, 256)
            state[self.POOL] = rt.zeros((cap, used.shape[1]), used.dtype, used.device)
            state[self.IDS] = self.IDS_OF(rt.int_range(0, cap, used.device), int(bufs[0].shape[0]))
        if used.shape[0] > 0:
            state[self.POOL][:used.shape[0]].copy_(used)
        return True


class KpoolStatic(BlockPoolStatic):
    """state = {gt_buf, ik_buf, pk, n}: static k-pool indexer buffers."""
    name, REC, POOL, IDS = "kpool_static", {"_grec": "gt_buf", "_irec": "ik_buf"}, "pk", "_gend"
    IDS_OF = staticmethod(lambda row, k: row * k + (k - 1))         # last position of each pool row


class QsaStatic(BlockPoolStatic):
    """state = {tail_k, blk_k, n}: static QSA block-mean indexer buffers."""
    name, REC, POOL, IDS = "qsa_static", {"_trec": "tail_k"}, "blk_k", "_blk_ids"
    IDS_OF = staticmethod(lambda row, k: row)

    def matches(self, state):
        return super().matches(state) and hasattr(state["tail_k"], "clone")     # a torch buffer (MLX arrays: engine/state_kinds.SnapState)


class PleStatic(RecordKind):
    """state = {toks, ntok, conv, _packed / _hash}: PLE token tail (host, engine/ngram_hash.ple_advance) + static conv buffer (kept across prompts for
    captured HIP/CUDA graphs)."""
    name = "ple_static"
    REC = {"_crec": "conv"}

    def matches(self, state):
        return isinstance(state, dict) and "toks" in state and hasattr(state.get("conv"), "clone")

    def snapshot(self, state):
        return {**self.snapshot_light(state), "conv": state["conv"].clone(), "_light": False}

    def snapshot_light(self, state):
        return {"toks": state["toks"].copy(), "ntok": int(state.get("ntok", 0)), "_light": True}     # the token context (host), not the device conv

    def restore(self, state, snap):
        if isinstance(snap, dict) and "conv" in snap:
            toks = snap.get("toks")                                       # a snapshot written by an older run: a tensor, maybe no ntok
            self._seek(state, () if toks is None else toks, snap.get("ntok", 0))
            state["conv"].copy_(snap["conv"])
        else:
            self.reset(state)

    def _seek(self, state, toks, ntok):
        state["toks"], state["ntok"], state["_packed_ready"] = np.array(tok_ints(toks), dtype=np.int64), int(ntok), 0

    def rewind(self, state, snap, keep):
        drop = ple_drop(state, snap, keep) if keep > 0 else 0
        if drop is None or not super().rewind(state, snap, keep):
            return False
        if keep > 0:
            ple_cut(state, drop)
            state["_packed_ready"] = 0
        return True

    def reset(self, state):
        self._seek(state, (), 0)
        state["conv"].zero_()
        return True

    def prefix_snapshot(self, state):
        return state["toks"].copy(), state["conv"].clone()

    def prefix_restore(self, state, snap):
        toks, conv = snap
        self._seek(state, toks, len(toks))
        _put(state, "conv", conv)
        return True


class EngramStatic(StateKind):
    """state = {toks, _rows / _tm_np / _dev_w, ...}: Hy4 Engram with preallocated GPU decode buffers.
    Resets token history in place while keeping static _rows/_valid buffers alive for captured HIP/CUDA graphs."""
    name = "engram_static"

    def matches(self, state):
        return isinstance(state, dict) and "toks" in state and ("_rows" in state or "_tm_np" in state or "_dev_w" in state)

    def snapshot(self, state):
        return {"toks": state["toks"].copy()}

    def restore(self, state, snap):
        if isinstance(snap, dict) and "toks" in snap:
            state["toks"] = snap["toks"].copy()
            state["_rows_ready"] = False
            state["_hist"] = None
        else:
            self.reset(state)

    def rewind(self, state, snap, keep):
        """history := before the pass + its first `keep` tokens (the op records prev + pass as _hist); False when that record is not this pass"""
        prev = snap["toks"] if snap else np.empty(0, dtype=np.int64)            # no snapshot: the slot was empty before the pass
        hist, keep = state.get("_hist"), int(keep)
        n = int(prev.size)
        if keep <= 0:
            self.restore(state, snap)
            return True
        if hist is None or int(hist.size) < n + keep or not np.array_equal(hist[:n], prev):
            return False
        ctx = int(max(n, int(state["toks"].size)))
        kept = hist[:n + keep]
        state["toks"] = kept[-ctx:].copy() if ctx > 0 else np.empty(0, dtype=np.int64)
        state["_hist"] = kept
        state["_rows_ready"] = False
        return True

    def reset(self, state):
        state["toks"] = np.empty(0, dtype=np.int64)
        state["_hist"] = None
        state["_rows_ready"] = False
        return True

    def prefix_snapshot(self, state):
        return state["toks"].copy()

    def prefix_restore(self, state, snap):
        state["toks"] = snap.copy()
        state["_rows_ready"] = False
        return True


class _PerThread(threading.local):
    """a one-slot list with its own value in every thread: a pass is described to the code that runs inside it, never to another engine's thread (one value
    for the process: a second engine's prefill sized this one's stores, and two that overlapped left the end of one of them set for good)"""

    def __init__(self, value):
        self.value = value

    def __getitem__(self, i):
        return self.value

    def __setitem__(self, i, value):
        self.value = value


def _flag(counter):
    """(context manager, predicate) of a reentrant flag backed by `counter` (_PerThread: the predicate is `counter[0] > 0`)"""
    @contextlib.contextmanager
    def ctx(on: bool = True):
        counter[0] += bool(on)
        try:
            yield
        finally:
            counter[0] -= bool(on)
    return ctx, lambda: counter[0] > 0


_VERIFY = _PerThread(0)
# the enclosed executor run (eager or being captured) is a speculative verify of drafted rows
verify_pass, in_verify = _flag(_VERIFY)

_HEAD_LAST = _PerThread(0)
# prefill of a graph without a row_select node: only the last row's logits are needed, backends may run the lm_head on that row alone
# (Qwen3.x 27B: a 2048-row prefill chunk would allocate ~1 GB of fp16 logits)
head_last_row, in_head_last = _flag(_HEAD_LAST)

_HEAD_PICK = _PerThread(None)
_HEAD_TOPK = _PerThread(0)
# only the top of each logits row is read: the output head may screen the vocab with a low-bit copy (graph/head_screen.py). None = the full row is read;
# else the window W under the row's best logit whose rows must be exact (0: the best token only; > 0: a min-p draw, spec/sampler.pick_window),
# and _HEAD_TOPK: the k best rows that must be exact too (a top-k draw; 0 = none)


class HeadNeed(NamedTuple):
    """head_pick of a pass with a top-k draw: every logit within `window` of the row's best and the `topk` best ones are exact"""
    window: float
    topk: int


@contextlib.contextmanager
def head_pick(on=True):
    """on: False = no change, True = only the best token is read, a float = every logit within that window of the best is read, a HeadNeed = its window
    and its k best (the widest nesting wins)"""
    prev, prev_k = _HEAD_PICK[0], _HEAD_TOPK[0]
    if on:
        window, topk = on if isinstance(on, HeadNeed) else (0.0 if on is True else float(on), 0)
        _HEAD_PICK[0], _HEAD_TOPK[0] = max(prev or 0.0, window), max(prev_k, topk)
    try:
        yield
    finally:
        _HEAD_PICK[0], _HEAD_TOPK[0] = prev, prev_k


def in_head_pick() -> bool:
    return _HEAD_PICK[0] is not None


def head_window() -> float:
    return _HEAD_PICK[0] or 0.0


def head_topk() -> int:
    return _HEAD_TOPK[0]


_PF_END = _PerThread(0)
_PF_REL = _PerThread(False)


@contextlib.contextmanager
def prefill_reach(end: int):
    """a prefill whose last row is `end` (absolute position + 1) runs inside: a KV store that has to grow during it sizes itself for the whole prompt at
    its first growth, so the growths do not land on the late chunks (hy4 256K served: the 196K -> 262K doubling of 41 MLA latents, old + new alive, at
    chunk 48 with the host already near full -> +6.5 GiB in 5 s, box-memguard SIGKILL)"""
    prev = _PF_END[0]
    rel = _PF_REL[0]
    if not prev:
        _PF_REL[0] = False
    _PF_END[0] = max(prev, int(end))
    try:
        yield
    finally:
        _PF_END[0] = prev
        _PF_REL[0] = rel


def prefill_end() -> int:
    """the last row (+ 1) of the running prefill, 0 outside one"""
    return _PF_END[0]


def prefill_release_once() -> bool:
    """True the first time a store grows for the running prefill (once per prefill_reach): the caller hands the allocator's cached blocks back to the
    driver before the growth (hy4 256K: 11 GiB of freed slot-KV blocks too small for the 0.29 GiB latents stayed reserved next to the new stores)"""
    if not _PF_END[0] or _PF_REL[0]:
        return False
    _PF_REL[0] = True
    return True


_DRAFT_FN = _PerThread(0)
# a GraphFn call (a draft head's device-only work, eager or captured): the embed rows a trunk step staged before its replay
# (graph_decode._prepare_embed, keyed by table and row count) belong to that step, not to this call's tokens
draft_fn, in_draft_fn = _flag(_DRAFT_FN)


class Recurrent(StateKind):
    """fixed-size recurrent state (linear attention / SSM / conv tail) updated row by row: no truncation possible without per-row intermediates -> replay.
    A model that records per-row states in state["_rec"] registers its own kind instead."""
    name = "recurrent"
    PREFIX = "generic"

    def __init__(self, keys=("rec", "conv", "ssm", "h")):
        self.keys = tuple(keys)

    def matches(self, state):
        return isinstance(state, dict) and any(k in state for k in self.keys)

    def rewind(self, state, snap, keep):
        return False


class RowCut(StateKind):
    """rows written in order: going back is a cut to the first n of them (a counter moved, a tensor sliced), so the snapshot is their count.
    A kind gives rows(state) and cut(state, n) -> False when the state cannot go there."""

    def rows(self, state) -> int:
        return int(state["n"])

    def cut(self, state, n: int):
        state["n"] = n

    def snapshot(self, state):
        return {"n": self.rows(state)}

    def rewind(self, state, snap, keep):
        return self.cut(state, (int(snap.get("n", 0)) if snap else 0) + int(keep)) is not False

    def restore(self, state, snap):
        self.rewind(state, snap, 0)

    def reset(self, state):
        return self.cut(state, 0) is not False


class ArrayRows(RowCut):
    """rows held as whole arrays an append REPLACES (never written in place): ROWS = {key: its row axis}, a cut slices them. `keep` counts from the
    snapshot's rows, 0 when it holds none ({"n": 0}: the slot was empty)"""
    ROWS: Dict[str, int] = {}

    def rows(self, state):
        k, ax = next(iter(self.ROWS.items()))
        return int(state[k].shape[ax]) if hasattr(state.get(k), "shape") else 0

    def cut(self, state, n):
        if n < 0 or any(not hasattr(state.get(k), "shape") or state[k].shape[ax] < n for k, ax in self.ROWS.items()):
            return False
        for k, ax in self.ROWS.items():
            state[k] = state[k][(slice(None),) * ax + (slice(0, n),)]

    def rewind(self, state, snap, keep):
        snap = snap if isinstance(snap, dict) else {}
        return self.cut(state, (self.rows(snap) or int(snap.get("n", 0))) + int(keep)) is not False


class RefKV(ArrayRows):
    """state = {k: [N, n_kv, hd], v: ..., pos: [N]}: the torch reference attention's cat-grown cache; a snapshot / prompt-end mark keeps the arrays as
    they are (a sliding `_win` cache drops its front rows: a row count would not bring them back)."""
    name, ROWS = "ref_kv", {"k": 0, "v": 0, "pos": 0}
    PREFIX = "generic"
    snapshot, restore = StateKind.snapshot, StateKind.restore
    KV_ROWS = {"k": 0, "v": 0}                                         # `pos` names the slots, which stay

    def row_slot(self, state, n0, rows):
        first = self.rows(state) - rows
        return lambda r: first + r

    def matches(self, state):
        return isinstance(state, dict) and "n" not in state and all(hasattr(state.get(k), "shape") for k in self.ROWS)

    def rewind(self, state, snap, keep):
        if "_win" not in state or not hasattr(state.get("pos"), "shape"):
            return super().rewind(state, snap, keep)
        # a sliding cache drops its oldest rows: the rows are found by position
        base = snap.get("pos") if isinstance(snap, dict) else None
        n = _ref_prefix_rows(state, (int(base[-1]) + 1 if hasattr(base, "shape") and int(base.shape[0]) else 0) + int(keep))
        return n is not None and self.cut(state, n) is not False

    def rewind_rows(self, state, snap, keep, rows):
        """the pass appended `rows` rows at the tail: the last rows - keep go. A sliding cache dropped old rows in the same pass, so a count from the
        front would keep rejected rows (or refuse); no position is read here"""
        if "_win" not in state or not hasattr(state.get("k"), "shape"):
            return self.rewind(state, snap, keep)
        return self.cut(state, self.rows(state) - (int(rows) - int(keep))) is not False

    def reset(self, state):
        super().reset(state)
        return True


class CounterKV(RowCut):
    """a KV state whose only moving part is its row counter n (rows past n are dead); a snapshot keeps the whole dict"""
    PREFIX = "generic"                                                  # row counter n (_N_KINDS)
    snapshot, restore = StateKind.snapshot, StateKind.restore


class AppendKV(CounterKV):
    """state = {k: preallocated buffer, n: rows written}: the call writes rows [n, n+T) in place; moving n back is the whole rewind."""
    name = "append_kv"

    def row_slot(self, state, n0, rows):
        base = int(state.get("_base", 0))
        return lambda r: n0 - base + r

    def matches(self, state):
        return isinstance(state, dict) and "k" in state and "n" in state and "ring" not in state and "pk" not in state


class StaticKV(CounterKV):
    """state = {kk, vv, n}: preallocated fp16 static GQA KV (no _kvfmt packed marker). Rewind moves n back; reset sets n = 0."""
    name = "static_kv"
    KV_ROWS = {"kk": 1, "vv": 1}

    def row_slot(self, state, n0, rows):
        ring = int(state.get("_ring") or 0)
        return (lambda r: (n0 + r) % ring) if ring else (lambda r: n0 + r)

    def matches(self, state):
        return isinstance(state, dict) and "kk" in state and "vv" in state and "n" in state and "_kvfmt" not in state

    def rewind(self, state, snap, keep):
        n = snap.get("n", 0) + keep
        sl, top = _ring_slack(state), max(int(state.get("n", 0)), int(state.get("_ring_hi", 0)))
        if sl is not None and top - n > sl:                           # an SWA ring no longer holds the window of position n: refuse (the caller replays)
            return False
        if state.get("_ring"):
            state["_ring_hi"] = top                                   # the rows past n stay in the ring: the next rewind counts from them
        return super().rewind(state, snap, keep)

    def reset(self, state):
        state.pop("_ring_hi", None)                                   # a new sequence is written from row 0
        return super().reset(state)


class ConvRing(StateKind):
    """state = {ring: [16, C] fp32, p: {off: int}}: position-indexed short-conv ring buffer (Inkling 2).
    Resets in place (keeps ring buffer address for captured HIP/CUDA graphs) and snapshots cleanly for prefix reuse."""
    name = "conv_ring"

    def matches(self, state):
        return isinstance(state, dict) and "ring" in state and "p" in state and "np" not in state

    def snapshot(self, state):
        return {"p": dict(state.get("p") or {})}

    def restore(self, state, snap):
        if isinstance(snap, dict) and "p" in snap:
            state["p"] = dict(snap["p"])

    def rewind(self, state, snap, keep):
        if not isinstance(snap, dict) or "p" not in snap:
            return False
        state["p"] = {k: int(v) + keep for k, v in snap["p"].items()}
        return True

    def rewind_rows(self, state, snap, keep, rows):
        if rows is not None and (int(rows) > 13 or int(rows) - int(keep) > 13):
            return False
        return self.rewind(state, snap, keep)

    def back_rows(self, state):
        return 17 - int((state.get("spec") or {}).get("k", 4))         # 16 rows held, a reader at row n looks at the k - 1 before it

    def at_row(self, state, n):
        p = state.get("p") or {}
        return {"p": {o: int(n) for o in p}} if p and all(0 <= int(v) - int(n) <= self.back_rows(state) for v in p.values()) else None

    def reset(self, state):
        state["ring"].zero_()
        state["p"] = {}
        return True

    def prefix_snapshot(self, state):
        return (state["ring"].clone(), dict(state.get("p") or {}))    # of a tapped mark too: its buffer was allocated between the temporaries of the pass, kept it would pin their blocks

    def prefix_restore(self, state, snap):
        ring, p = snap
        _put(state, "ring", ring)
        state["p"] = dict(p)
        return True


class TokenIndexKeys(ArrayRows):
    """state = {ik [N, d], ipos [N]}: the DSA token_indexer's per-token keys (graph/spec.py token_indexer), grown by concatenation (snapshot = the row count)"""
    name, ROWS = "token_index_keys", {"ik": 0, "ipos": 0}

    def matches(self, state):
        return isinstance(state, dict) and "ik" in state and "ipos" in state

    def prefix_snapshot(self, state):
        """a prompt-end mark (mark_prefix) / a clone source: references to the rows, which are never written again (cut)"""
        state["_ikkept"] = max(int(state.get("_ikkept", 0)), self.rows(state))
        return {"ik": state["ik"], "ipos": state["ipos"]}

    def cut(self, state, n):
        """the next append writes over the rows cut here (graph/tokidx.reserve_keys), unless a snapshot views them: a rejected draft copies no key"""
        end = self.rows(state)
        if super().cut(state, n) is False:
            return False
        if state.get("_ikhw") == end and n >= int(state.get("_ikkept", 0)):
            state["_ikhw"] = n

    def prefix_restore(self, state, snap):                              # this session's own mark, or a clone into another session's slot
        state["ik"], state["ipos"] = snap["ik"], snap["ipos"]
        return True


class TokenIndexStatic(RowCut):
    """state = {ikbuf [cap, d], n}: the capture-safe form of the DSA token_indexer keys (backends/tokidx_static.py), slot == position. Rows >= n are stale
    and never read (the selection masks them by the position), so a rewind is the row count; snapshot = n"""
    name = "token_index_static"
    ROW_BUFS = ("ikbuf",)

    def matches(self, state):
        return isinstance(state, dict) and "ikbuf" in state

    def cut(self, state, n):
        if n > int(state["n"]) or n > state["ikbuf"].shape[0]:
            return False
        from kyojin_core.backends import tokidx_static as _ts
        _ts.own(state, n)
        state["n"] = n

    def rewind(self, state, snap, keep):
        """back into the pass just run: its rows are in the buffer whatever the count says (a replayed pass counts from its position, and a pass timed
        again and again at one row leaves the count behind the snapshot's)"""
        n = int(snap["n"]) + int(keep)
        if n > state["ikbuf"].shape[0]:
            return False
        from kyojin_core.backends import tokidx_static as _ts
        _ts.own(state, n)
        state["n"] = n
        return True

    def prefix_snapshot(self, state):
        from kyojin_core.backends import tokidx_static as _ts
        return _ts.mark(state)                    # a view, no copy: the rows are not written again (tokidx_static.own)

    def mark_at(self, state, n):
        from kyojin_core.backends import tokidx_static as _ts
        return _ts.mark(state, n)

    def prefix_restore(self, state, snap):
        from kyojin_core.backends import tokidx_static as _ts
        _ts.load(state, snap["ikbuf"], int(snap["n"]))         # a fresh session (clone / park / restore target) allocates here
        if "_top" in snap:
            state["_top"] = snap["_top"]
        return True


register(Recurrent())
register(ConvTail())
register(TokenIndexKeys())
register(TokenIndexStatic())
register(KdaRecurrent())
register(GdpRecurrent())
register(RefKV())
register(KpoolStatic())
register(QsaStatic())
register(PleStatic())
register(EngramStatic())
register(ConvRing())
register(StaticKV())
register(AppendKV())


def _kind_of(st):
    for kind in KINDS:
        if kind.matches(st):
            return kind
    return None


def snapshot_states(states: Dict[str, object], light: bool = False) -> Dict[str, object]:
    """dict and object states: their kind's snapshot (dict without kind: shallow copy); None / no kind -> None.
    light: truncate-capable kinds give snapshot_light (no device clones / no live buffer references, so Metal can donate the KV slabs in place);
    kinds whose snapshot is needed for restore keep the full snapshot"""
    out = {}
    for k, v in states.items():
        kind = None if v is None or (isinstance(v, dict) and not v) else _kind_of(v)
        if kind is None:
            out[k] = dict(v) if isinstance(v, dict) else None
        else:
            out[k] = ((getattr(kind, "snapshot_light", None) if light else None) or kind.snapshot)(v)
    return out


def pick_rows(states: Dict[str, object], n0: int, path, rows: int) -> bool:
    """the rows `path` of the last pass (`rows` rows from n0 on) moved to its front in every state; False when some slot cannot: the caller replays"""
    if list(path) == list(range(len(path))):
        return True
    sent: dict = {}
    for st in states.values():
        if st is None or (isinstance(st, dict) and not st):
            continue
        pick = getattr(_kind_of(st), "pick", None)
        if pick is None or not pick(st, n0, path, rows, sent):
            return False
    return True


def rewind_states(states: Dict[str, object], snaps: Dict[str, object], keep: int, rows: int | None = None) -> bool:
    """rewind every non-empty state; False when some slot has no kind (or its kind needs replay): the caller must restore + replay.
    rows = row count of the last call when the caller knows it (graph replays), passed to kind.rewind_rows."""
    for name, st in states.items():
        if st is None or (isinstance(st, dict) and not st):
            continue
        kind = _kind_of(st)
        if kind is None:
            return False
        rr = getattr(kind, "rewind_rows", None) if rows is not None else None     # optional hook (duck-typed kinds may lack it)
        ok = rr(st, snaps[name], keep, rows) if rr is not None else kind.rewind(st, snaps[name], keep)
        if not ok:
            return False
    return True


def arm_states(states: Dict[str, object], rows: int) -> int:
    """let every kind prepare its slots for in-place rewind of verify calls of up to `rows` rows; returns how many slots armed.
    Call before any CUDA graph capture (arming may reallocate state buffers). Dict states only; each kind decides from the content or the slot spec (a slot may not be allocated yet)."""
    n = 0
    for st in states.values():
        if not isinstance(st, dict):
            continue
        for kind in KINDS:
            arm = getattr(kind, "arm", None)
            if arm is not None and arm(st, rows):
                n += 1
                break
    return n


def arm_exact(states: Dict[str, object], rows: int) -> int:
    """arm_states, then SHRINK a CUDA gdn slot a larger earlier arming widened (arm only grows) to exactly `rows` history rows: the slot arena (graph/arena.py) holds one
    shape for every session. The live state (conv window [0, K), rec[:, 0]) is kept; the history planes are scratch between verify calls."""
    n = arm_states(states, rows)
    rows = int(rows)
    if rows >= 1 and any(
        isinstance(st, dict) and "_K" in st and "rec" in st and "conv" in st and int(st["rec"].shape[1]) > rows
        for st in states.values()
    ):
        _shrink_gdn_exact(states, rows)
    return n


def live_part(state: dict) -> tuple:
    """(live_part of the state's kind, that kind's seated hook); ({}, None) = no buffer of this state follows the armed rows"""
    kind = _kind_of(state)
    part = getattr(kind, "live_part", None)                        # kinds registered by a model need not derive from StateKind
    live = part(state) if part is not None else {}
    return (live, kind.seated) if live else ({}, None)


def _armed_kind(st: dict):
    """the kind arm_states would arm this slot with (the first whose arm takes it): the one whose REC sources the slot holds"""
    for kind in KINDS:
        rec = getattr(kind, "REC", None)                               # kinds registered by a model need not derive from StateKind
        if rec and kind.matches(st) and all(hasattr(st.get(src), "element_size") for src in rec.values()):
            return kind
    return None


def block_pool(state):
    """(pool key, its id row key, ids(row, ratio), positions per pool row) of a static state with a pooled index that starts small and grows
    (BlockPoolStatic); None = the state has no such pool"""
    for kind in KINDS:
        if getattr(kind, "POOL", "") and kind.matches(state):
            return kind.POOL, kind.IDS, kind.IDS_OF, int(state[next(iter(kind.REC.values()))].shape[0])
    return None


def verify_records(state) -> dict:
    """{record key: live buffer key} of the per-row rewind records a verify pass writes for this state (RecordKind.REC); {} = the state keeps none of its own"""
    kind = _armed_kind(state) if isinstance(state, dict) else None
    return dict(kind.REC) if kind is not None else {}


def arm_bytes(states: Dict[str, object], rows: int) -> int:
    """device bytes arm_states(states, rows) would allocate now (per-row records not held yet): the VRAM a verify of `rows` rows still needs"""
    n = 0
    for st in states.values():
        kind = _armed_kind(st) if isinstance(st, dict) else None
        if kind is not None:
            n += kind.arm_bytes(st, rows)
    return n


def disarm_states(states: Dict[str, object]) -> int:
    """free every slot's per-row verify records (a session leaving speculative decode); returns how many slots dropped some.
    A captured graph keyed on them recaptures (graph_decode._state_caps keys the record pointers)."""
    n = 0
    for st in states.values():
        kind = _armed_kind(st) if isinstance(st, dict) else None
        if kind is not None and kind.disarm(st):
            n += 1
    return n


def row_bytes_of(st: dict) -> tuple:
    """(bytes per row of a slot's buffers [rows, ...] that grow with the length, their names, rows allocated) of the kind's ROW_BUFS;
    (0.0, (), 0) for a kind that declares none"""
    kind = _kind_of(st)
    names = tuple(k for k in getattr(kind, "ROW_BUFS", ()) if hasattr(st.get(k), "shape") and st[k].shape[0] > 0)
    rows = max((int(st[k].shape[0]) for k in names), default=0)
    return sum(st[k].numel() * st[k].element_size() / st[k].shape[0] for k in names), names, rows


def growth_of(st: dict):
    """THE definition of a KV store that grows with the context, read by admission, the spec fit and the lane accounting:
    (row axis, buffer keys, positions per row, row bound) of a state slot, or None (fixed, a ring, no store).
    A row bound is set for a windowed latent store: it grows up to window_store_rows(window) and stays there.
    Window stores of kv/window_rows are accounted by window_rows.held, not here."""
    def rows_of(k, axis):
        t = st.get(k)
        return hasattr(t, "shape") and len(t.shape) > axis

    if "_tqfmt" in st:                                                # TurboQuant pool [1, n_kv, cap, ..]; sink and ring are fixed
        return (2, ("tq_kw", "tq_vw", "tq_ks", "tq_vs"), 1, None) if rows_of("tq_kw", 2) else None
    if not st.get("_ring") and not st.get("_ring_win") and rows_of("kk", 1):     # (an SWA ring is bounded)
        return 1, ("kk", "vv", *st.get("_kvx", ())), 1, None
    if "_latent" in st and rows_of("k", 1):
        win = st.get("_swin")
        if win:
            from kyojin_core.graph.mla_state import window_store_rows
            return 0, ("k", "ks"), 1, window_store_rows(win)
        return 0, ("k", "ks"), 1, None
    pool = block_pool(st)
    if pool is not None and rows_of(pool[0], 0):                      # pooled index: one row per `ratio` positions
        return 0, (pool[0], pool[1]), max(1, pool[3]), None
    _, names, _ = row_bytes_of(st)
    return (0, names, 1, None) if names else None


def store_rows(st: dict) -> tuple:
    """(bytes per context position, positions allocated, row bound, buffer keys) of a slot's growing store; (0.0, 0, None, ()) without one"""
    got = growth_of(st)
    if got is None:
        return 0.0, 0, None, ()
    axis, keys, ratio, bound = got
    keys = tuple(k for k in keys if hasattr(st.get(k), "shape") and len(st[k].shape) > axis and st[k].shape[axis] > 0)
    if not keys:
        return 0.0, 0, None, ()
    per = sum(st[k].nbytes / st[k].shape[axis] for k in keys) / ratio
    return per, int(st[keys[0]].shape[axis]) * ratio, bound, keys


def state_growth_bytes(states: Dict[str, object], target: int) -> int:
    """bytes the growing stores of `states` still allocate to hold `target` positions (window stores up to their bound)"""
    from kyojin_core.kv import window_rows
    total = 0.0
    for st in (states or {}).values():
        if not isinstance(st, dict):
            continue
        per, held, window = window_rows.held(st)
        if held:
            total += per * max(0, min(target, window) - held)
            continue
        per, have, bound, _ = store_rows(st)
        total += per * max(0, (target if bound is None else min(target, bound)) - have)
    return int(total)


def state_held_bytes(states: Dict[str, object], target: int) -> int:
    """bytes the growing stores of `states` already hold of their first `target` positions (with state_growth_bytes: the whole store at `target`)"""
    from kyojin_core.kv import window_rows
    total = 0.0
    for st in (states or {}).values():
        if not isinstance(st, dict):
            continue
        per, held, window = window_rows.held(st)
        if held:
            total += per * min(target, window, held)
            continue
        per, have, bound, _ = store_rows(st)
        total += per * min(have, target if bound is None else min(target, bound))
    return int(total)


def rec_keys(st: dict) -> tuple:
    """the per-row verify record keys of a slot (armed or not): optional buffers, not part of its fixed decode state"""
    kind = _armed_kind(st) if isinstance(st, dict) else None
    return tuple(kind.REC) if kind is not None else ()


def reset_states(states: Dict[str, object]) -> None:
    """start a new sequence on the same executor: kinds reset in place (buffers kept for captured graphs), other dict slots go back to their spec and context only"""
    for st in states.values():
        if st is None or (isinstance(st, dict) and not st):
            continue
        kind = _kind_of(st)
        if kind is not None and getattr(kind, "reset", None) is not None and kind.reset(st) or not isinstance(st, dict):
            continue
        keep = {k: v for k, v in st.items() if k in ("spec", "max_ctx") or (k.startswith("_") and not hasattr(v, "shape"))}
        st.clear()
        st.update(keep)


def restore_states(states: Dict[str, object], snaps: Dict[str, object]) -> None:
    for k, v in snaps.items():
        st = states[k]
        if st is None:
            continue
        kind = _kind_of(st) if (not isinstance(st, dict) or st) else None
        if kind is not None:
            kind.restore(st, v)
        elif isinstance(st, dict) and isinstance(v, dict):
            st.clear()
            st.update(v)


# ---- prompt-end snapshot (prefix cache phase 2): a kept session goes back to the END OF A PREVIOUS PROMPT, not only to a row count ----
# A recurrent slot cannot truncate, so the engine marks the state when a prompt has just been read (mark_prefix); SessionPool.reuse_prefix restores it when the next request
# shares that whole prompt but diverges after it (regenerate, re-rendered chat history), and reads only the rest. One snapshot per session (the latest prompt end).
# Per slot, the snapshot is a (tag, data) pair chosen by the slot's kind (a kind may define prefix_snapshot(state) / prefix_restore(state, snap) to override):
#   n        append buffers (AppendKV / StaticKV / MLA K): the row counter only (0 bytes: rows below n are never rewritten)
#   refs     slots whose tensors are REPLACED, never mutated (CatKV, torch_ref kv / swa_pool): a shallow copy; the old tensors stay alive until the next call
#            (the kernel-path SWA ring + pool slot writes its ring / staging in place: its kind's prefix_snapshot hook owns a copy instead)
#   inplace  recurrent slots whose kernels update the state in place (GDN conv / rec, torch_ref hist / S): owned clones of the LIVE part, copied back in place (captured CUDA graphs keep their buffers)
#   ring     an SWA ring KV (static_kv with _ring: row = position % cap) marked at an EARLIER turn cut (lead marks): the window rows before the mark are
#            copied out (the ring overwrites them once the session moves more than cap - window rows past the mark) and written back in place
# Anything else -> None (no snapshot: the caller resets). Memory: see prefix_bytes().
# An "n" snapshot of an SWA ring is restored only while the ring still holds its window (restore_prefix checks the distance).
RING_MARGIN = 16                                                      # rows a verify call may have written past the session position (rejected drafts)
_N_KINDS = ("append_kv", "static_kv", "packed_kv", "tq_kv")             # tq_kv (kv/tq_static.py): n moves, its fp16 ring is refilled from the pool
_REF_KINDS = ("cat_kv", "swa_ring_pool", "ref_kv")
_INPLACE_KINDS = ("gdn_recurrent", "recurrent", "kda_recurrent", "gdp_recurrent")


def _ring_slack(st):
    """rows an SWA ring (static_kv with _ring: row = position % cap) can move back while it still holds the window: cap - window; None = not a ring"""
    if isinstance(st, dict) and st.get("_base"):                      # a windowed latent store that has shifted (graph/mla_state.window_room)
        return int(st["n"]) - st["_base"] - st["_swin"]
    if not isinstance(st, dict) or not st.get("_ring"):
        return None
    cap = int(st["_ring"])
    return cap - int(st.get("_ring_win", cap))


def _ring_top(st, pos: int = 0) -> int:
    """the row an SWA ring counts as written up to: its window of position n is intact while top - n <= slack. A rewind lowers n and the session
    position but leaves the later rows in the ring: state["_ring_hi"] remembers them"""
    return max(int(st.get("_ring_hi", 0)), max(int(pos), int(st.get("n", 0))) + RING_MARGIN)


def note_ring_tops(states: Dict[str, object], pos: int) -> None:
    """call before moving these states back: every SWA ring keeps how far it was written (`pos` rows were reached, RING_MARGIN past them)"""
    for st in states.values():
        if isinstance(st, dict) and st.get("_ring"):
            st["_ring_hi"] = _ring_top(st, pos)


def rings_hold(states: Dict[str, object], pos: int, n: int) -> bool:
    """every SWA ring slot still holds the window of position n when the session reached `pos` (state n is not moved by captured graph replays),
    counting the rows written before earlier rewinds (_ring_top)"""
    for st in states.values():
        sl = _ring_slack(st)
        if sl is not None and _ring_top(st, pos) - int(n) > sl:
            return False
    return True


def pass_rewinds(states: Dict[str, object], held: int, rows: int) -> bool:
    """can a forward that was writing `rows` rows after `held` die and run again? Every slot holding content is a row-counter KV, and no SWA ring
    wrote over the window of `held`: the rows [held, held + rows) stay below the first live row's ring position. Exact where rings_hold assumes a ring
    that already wrapped (a short history leaves most of the ring free)."""
    return _every_slot(states, _rows_only) is not False and ring_rewinds(states, held, rows)


def ring_rewinds(states: Dict[str, object], held: int, rows: int) -> bool:
    """the ring half of pass_rewinds: no SWA ring (nor windowed latent store) of these states wrote over the window of `held`. The rows of that pass
    count as written from here on (_ring_top), the pass dead or not"""
    for st in states.values():
        if isinstance(st, dict) and "_swin" in st:                   # windowed latent store: a shift inside the pass keeps LATENT_BACK rows behind it
            from kyojin_core.graph.mla_state import LATENT_BACK
            base = st["_base"]
            if (base and held < base + st["_swin"]) or (held + rows - base > st["k"].shape[0] and rows + RING_MARGIN > LATENT_BACK):
                return False
            continue
        if _ring_slack(st) is None:
            continue
        cap = int(st["_ring"])
        if held + rows + RING_MARGIN > max(0, held - int(st.get("_ring_win", cap))) + cap:
            return False
    note_ring_tops(states, held + rows)
    return True


def marks_leave(x) -> bool:
    """the window rows a mark copies out of x (an array, or its device) go to host RAM, as a recurrent state does: x is on a card with memory of its own
    (one that allocates from the host's RAM would only pay the copy)"""
    from kyojin_core.backends import caps
    return caps.on_accel(x) and not get_runtime("torch").shares_host_memory(getattr(x, "device", x))


def _snap_ring(st, at: int, pend=None):
    """("ring", n, lo, cap, k rows, v rows): the window rows [n - window, n) of an SWA ring, copied out. pend (a list): the copy is a mark that lives on,
    in host RAM where marks_leave; pend collects the events of the copies (_to_host)"""
    cap, n = int(st["_ring"]), int(at)
    lo = max(0, n - int(st.get("_ring_win", cap)))
    idx = runtime_for_array(st["kk"]).int_range(lo, n, st["kk"].device) % cap
    if pend is not None and marks_leave(st["kk"]):
        return ("ring", n, lo, cap, *(_to_host(st[k][:, idx], pend, own=True) for k in ("kk", "vv")))
    return ("ring", n, lo, cap, arrays.of(st["kk"]).copy(st["kk"][:, idx]), arrays.of(st["vv"]).copy(st["vv"][:, idx]))


def _ring_fits(st, sn) -> bool:
    _, n, lo, cap, k, v = sn
    kk = st.get("kk")
    return (int(st.get("_ring") or 0) == cap and hasattr(kk, "shape") and hasattr(st.get("vv"), "shape") and int(kk.shape[1]) == cap
            and kk.shape[0] == k.shape[0] and kk.shape[2:] == k.shape[2:] and int(k.shape[1]) == n - lo)


def _restore_ring(st, sn):
    _, n, lo, cap, k, v = sn
    idx = runtime_for_array(st["kk"]).int_range(lo, n, st["kk"].device) % cap
    st["kk"][:, idx] = arrays.of(st["kk"]).like(k, st["kk"])
    st["vv"][:, idx] = arrays.of(st["vv"]).like(v, st["vv"])
    st["n"] = n
    st["_ring_hi"] = lo + cap if lo else n                            # the copied rows [lo, n) are whole again; older ones may not be


def _has_content(st: dict) -> bool:
    return any(k not in ("spec", "max_ctx") and not (k.startswith("_") and not hasattr(v, "shape")) for k, v in st.items())


def _live(st, k, v):
    """the live part of a state tensor: armed CUDA GDN buffers hold R rows of per-row history around the live state (rec[:, 0], conv[..., :K])"""
    if "_K" in st and int(st.get("_hist", 1)) > 1:
        if k == "rec":
            return v[:, :1]
        if k == "conv":
            return v[..., :int(st["_K"])]
    return v


def _copy_val(v):
    """a private copy of a state array: torch tensors clone, host (numpy) arrays copy"""
    return v.clone() if hasattr(v, "clone") else v.copy()


def _copy_into(dst, src) -> bool:
    if dst.dim() != src.dim() or any(d < s for d, s in zip(dst.shape, src.shape)):
        return False
    dst[tuple(slice(0, s) for s in src.shape)].copy_(src, non_blocking=_pinned(src))
    return True


def _pinned(v) -> bool:
    """a pinned host tensor (a host snapshot): its copy to the device can be async (stream ordered; the caching host allocator keeps the block until
    the copy is done), a pageable one blocks the host for the whole copy"""
    try:
        return v.device.type == "cpu" and v.is_pinned()
    except Exception:      # noqa: BLE001  (no accelerator runtime)
        return False


def _side_stream(dev):
    return _torch_helpers().side_stream(dev)


def _to_host(v, pend, own=False):
    """v copied to pinned host RAM on a per-device side stream, ready after an event recorded there. pend (a list) collects the events; the caller
    stores them on the snapshot (_SnapDict) and waits only when the snapshot is consumed or freed ('_wait_snap'), so a mark never blocks the
    prefill on the copy (the old same-stream copy + sync at every mark cost the two 8K grid marks ~104 ms). Without pend or pinned memory: the
    blocking copy. own: v is a private copy (a tap), the stream that goes on needs not wait for its read."""
    return _torch_helpers().to_host(v, pend, side_stream_fn=_side_stream, own=own)


def _sync_pend(pend):
    """wait for the events of the async host copies of a snapshot"""
    if pend:
        for x in pend:
            if hasattr(x, "synchronize"):
                x.synchronize()


class _SnapDict(dict):
    """a snapshot dict carrying the events of its deferred host copies; waits on consumption (restore/disk dump) or when freed"""
    __slots__ = ("_events",)

    def __init__(self, *a, events=None, **kw):
        super().__init__(*a, **kw)
        self._events = events if events is not None else []

    def __del__(self):
        ev = getattr(self, "_events", None)
        if ev:
            try:
                _sync_pend(ev)
            except Exception:                                  # noqa: BLE001  (interpreter / CUDA teardown)
                pass
            self._events = []


def _wait_snap(snaps):
    """wait for a snapshot's deferred host copies before its host tensors are read or reused"""
    ev = getattr(snaps, "_events", None)
    if ev:
        _sync_pend(ev)
        snaps._events = []


def _clone_inplace(st: dict, pend=None, own=()) -> dict:
    """the cloned recurrent state of a prompt-end mark lives in host RAM instead of the accelerator pool (GLM KDA state: ~1.27 GiB per marked
    session, fixed size, pinned for as long as the mark lives); a restore copies it back in place."""
    from kyojin_core.backends import caps
    kda_rec.settle(st)
    return {k: _to_host(lv, pend, k in own) if caps.on_accel(lv) else lv.clone() for k, lv in _marked(st)}


def _marked(st: dict):
    """(key, live part) of the arrays a mark copies of a recurrent slot"""
    drop = {*kda_rec.LATE, *(getattr(_kind_of(st), "REC", None) or ())}      # the records of a verify's rows are no part of the prefix: arm() makes them
    return [(k, _live(st, k, v)) for k, v in st.items() if hasattr(v, "shape") and k not in drop]


def _home(v):
    """the accelerator a host snapshot tensor was copied from (_to_host tags it); None for an untagged host tensor (loaded from disk, plain clone)"""
    d = getattr(v, "_home", None)
    return d if d is not None and getattr(d, "type", "cpu") != "cpu" else None


def _like(v, ref, st=None):
    """v (maybe a host snapshot tensor) as a fresh tensor on ref's device. ref None (the slot has no such tensor yet: a fresh session, a state reset
    to {}): the accelerator of a live tensor of the slot `st` (a host-side one, the PLE token context, says nothing), else the device the snapshot
    was taken on (_home); none known: a plain clone. A recurrent / conv buffer left on the host faults the next Triton launch."""
    dev = getattr(ref, "device", None)
    if dev is None and st is not None:
        dev = next((x.device for x in st.values() if hasattr(x, "shape") and getattr(getattr(x, "device", None), "type", "cpu") != "cpu"), None)
    if dev is None:
        dev = _home(v)
    return ops_of(v).to(v, dev, non_blocking=_pinned(v)) if dev is not None and v.device != dev else v.clone()


def _snap_slot(st: dict, ring_at=None, pend=None, own=()):
    kind = _kind_of(st)
    hook = getattr(kind, "prefix_snapshot", None)
    if hook is not None:
        s = hook(st)
        return None if s is None else ("hook", getattr(kind, "name", None), s)
    name = getattr(kind, "name", None)
    spec = st.get("spec") if isinstance(st.get("spec"), dict) else {}
    if not _has_content(st):
        return ("refs", dict(st))
    if "S" in st and "hist" in st:                                       # torch_ref GDN (S is updated in place, hist replaced)
        return ("inplace", _clone_inplace(st, pend, own))
    if name in _N_KINDS and "n" in st:
        if ring_at is not None and st.get("_ring") and hasattr(st.get("kk"), "shape"):
            return _snap_ring(st, ring_at, pend)
        return ("n", int(st["n"]))
    if name in _REF_KINDS or (kind is None and spec.get("kind") in ("kv", "swa_pool")):
        return ("refs", dict(st))
    if name in _INPLACE_KINDS:
        return ("inplace", _clone_inplace(st, pend, own))
    return None


def _rows_only(st: dict) -> bool:
    """a row-counter KV: its row count is the whole state (an SWA ring among them only within its slack)"""
    kind = _kind_of(st)
    return getattr(kind, "prefix_snapshot", None) is None and getattr(kind, "name", None) in _N_KINDS and "n" in st


def _every_slot(states: Dict[str, object], ok):
    """True when ok(st) holds for every slot with content, False when one fails it (or is not a dict), None while no slot holds content"""
    seen = False
    for st in states.values():
        if st is None:
            continue
        if not isinstance(st, dict):
            return False
        if not _has_content(st):
            continue
        if not ok(st):
            return False
        seen = True
    return True if seen else None


def prefix_rewinds_anywhere(states: Dict[str, object]):
    """True when every slot holding content is a row-counter KV (_N_KINDS): prefix reuse rewinds it in place to ANY length, no marked snapshot needed.
    False when some slot needs its exact marked snapshot (recurrent / hook / ref kinds, object states; an SWA ring only rewinds within its
    slack). None while no slot holds content (cannot tell yet)."""
    return _every_slot(states, lambda st: _rows_only(st) and not st.get("_ring"))


def prefix_taps_at(states: Dict[str, object]):
    """can the prefill of `states` read past its marks in one forward? True when every slot holding content either rewinds in place to any length
    (row-counter KV, prefix_rewinds_anywhere) or is tap-capable: its op set st["_tap_ok"] and hands over, inside the forward, the values a mark at a
    chosen row needs (tap_rows / tap_take / tap_put: st["_at"][row], the keys of the slot they replace). False when some slot can do neither: the
    prefill then stops at its marks as before. None while no slot holds content (cannot tell yet). An SWA ring reads a mark back as long as the
    forward ends within its slack: the scheduler bounds the slice by tap_reach."""
    return _every_slot(states, lambda st: bool(st.get("_tap_ok")) or (_rows_only(st) and (_ring_slack(st) is None or _ring_slack(st) > RING_MARGIN)))


def tap_reach(states: Dict[str, object]):
    """rows a prefill forward may end past a mark taken from the longer state: what the smallest sliding-window ring keeps besides its window (a live
    window store counts as the ring it becomes); None = any number"""
    from kyojin_core.kv import window_rows as WR
    got = [_ring_slack(st) for st in states.values() if _ring_slack(st) is not None]
    live = {WR.window_of(st) for st in states.values() if isinstance(st, dict) and st.get("_win_rows")} - {0}
    got += [WR.ring_rows(w) - w for w in live]
    return max(0, min(got) - RING_MARGIN) if got else None


def tap_device(dev) -> bool:
    """can an op on device `dev` hand over mark taps? The build profile decides (backends/caps.Caps.state_taps: the ROCm chunk kernels write the
    state at a chunk boundary, the conv inputs are sliced); the other backends keep the split prefill (no _tap_ok, prefix_taps_at False)"""
    try:
        from kyojin_core.backends import caps
        return caps.of(dev).state_taps
    except Exception:                                                  # noqa: BLE001
        return False


def block_taps(dev) -> bool:
    """can a block whose marks are host counters and row copies (block indexers, the n-gram context) hand them over on device `dev`? On any accelerator: no kernel
    writes them. One such block that refuses makes every prompt of the pool stop at its marks and read its last rows in a pass of their own (prefix_taps_at)"""
    from kyojin_core.backends import caps
    return caps.on_accel(dev)


def taps_on(o, x) -> bool:
    """block_taps of the array x (op table o), outside a graph capture"""
    return block_taps(o.device_of(x)) and not o.capturing(x)


def tap_grain(states: Dict[str, object]) -> int:
    """the row grain of this pool's taps: a mark row must be a multiple of it (the GDN chunk kernels write their state every 64 rows); 1 = any row"""
    import math
    g = 1
    for st in states.values():
        if isinstance(st, dict) and st.get("_tap_ok"):
            g = math.lcm(g, int(st["_tap_ok"]))
    return g


def tap_rows(states: Dict[str, object], a: int, end: int, rows=()) -> None:
    """before a prefill forward (or a chain of chunk forwards) over the rows [a, end): every tap-capable slot (st["_tap_ok"]) is asked for its
    values after each absolute row of `rows` (a < row <= end); its op leaves them in st["_at"][row] (tap_put). Clears the taps of an earlier
    forward; tap_rows(states, 0, 0) only clears (a prefill's end)."""
    rows = tuple(sorted({int(m) for m in rows if int(a) < int(m) <= int(end)}))
    for st in states.values():
        if not isinstance(st, dict) or not st.get("_tap_ok"):
            continue
        st.pop("_at", None)
        back = _back_rows(st)
        far = [m for m in rows if not back or int(end) - m > back]     # a nearer mark is read from the slot itself after the forward (_tapped)
        if far:
            st["_tap_rows"], st["_tap_req"] = (int(a), tuple(far)), frozenset(far)
        else:
            st.pop("_tap_rows", None)
            st.pop("_tap_req", None)


def tap_take(state, T: int) -> list:
    """the op side: [(row, r)] the rows a mark wants after this call of T rows (0 < r <= T, r rows into the call); the request moves past the
    call (a prefill reads its rows in consecutive calls). [] when nothing is asked, or while a graph is captured (a replay runs no Python)."""
    req = state.get("_tap_rows") if isinstance(state, dict) else None
    if not req or int(T) <= 0:
        return []
    try:
        from kyojin_core.backends import caps
        if caps.capturing():
            return []
    except Exception:                                                  # noqa: BLE001
        pass
    a, rows = req
    out = [(m, m - a) for m in rows if 0 < m - a <= int(T)]
    rest = tuple(m for m in rows if m - a > int(T))
    if rest:
        state["_tap_rows"] = (a + int(T), rest)
    else:
        state.pop("_tap_rows", None)
    return out


def _back_rows(st) -> int:
    kind = _kind_of(st)
    return kind.back_rows(st) if kind is not None else 0


def _held_at(st: dict, n: int):
    """the entries of a slot standing past row n, as they are at row n without a tap (StateKind.at_row); None = it needs one"""
    kind = _kind_of(st)
    return kind.at_row(st, n) if kind is not None else None


def tap_put(state, row: int, vals: dict) -> None:
    """the op side: the slot's values after absolute row `row` (private copies, keyed like the live entries they replace)"""
    state.setdefault("_at", {})[int(row)] = vals


def tap_bytes(states: Dict[str, object]) -> int:
    """the bytes the last prefill forward copied at its prefix marks (st["_at"])"""
    return sum(prefix_bytes({"t": ("inplace", at)}) for st in states.values() if isinstance(st, dict) for at in (st.get("_at") or {}).values())


def taps_ready(states: Dict[str, object], n: int) -> bool:
    """can a mark at row n be taken now? False when a tap-capable slot was asked for row n (tap_rows) and holds no tapped values for it (an op
    path that could not tap, a graph replay): the mark is then skipped, never taken from a state standing past it"""
    for st in states.values():
        if isinstance(st, dict) and n in (st.get("_tap_req") or ()) and n not in (st.get("_at") or {}) and _held_at(st, n) is None:
            return False
    return True


def _needs_tap(st: dict) -> bool:
    """a slot whose snapshot is a copy of its live VALUES (hook kinds, recurrent state): taken past the mark it is not the state at the mark"""
    kind = _kind_of(st)
    if getattr(kind, "prefix_snapshot", None) is not None:
        return True
    if not _has_content(st):
        return False
    if "S" in st and "hist" in st:
        return True
    name = getattr(kind, "name", None)
    return name in _INPLACE_KINDS and name not in _N_KINDS


def tapped_where_past(states: Dict[str, object], at: int, pos) -> bool:
    """a mark at row `at` of a state that already stands past it (`pos` > at: the forward read on): every slot that snapshots its live values must
    hold its tapped values for `at`. A slot that never got the request (a session whose op had not run yet when the forward was asked to tap, a path
    that cannot tap) would be snapshotted from the longer state: that mark is wrong (row counters of one slot ahead of the KV's), so it is skipped"""
    if pos is None or int(pos) <= int(at):
        return True
    if not rings_hold(states, int(pos), int(at)):
        return False
    for st in states.values():
        if isinstance(st, dict) and _needs_tap(st) and int(at) not in (st.get("_at") or {}) and _held_at(st, int(at)) is None:
            return False
    return True


def rewinds_in_place(states: Dict[str, object], pos: int, n: int) -> bool:
    """would a prefix reuse move this state back from `pos` to `n` tokens in place (no marked snapshot), without touching it: every slot holding
    content is a row-counter KV, an SWA ring among them still holding the window of n (rings_hold). False = only a marked snapshot gets there"""
    return _every_slot(states, _rows_only) is not False and rings_hold(states, pos, n)


def _rows_at(states: Dict[str, object], snaps, n: int):
    """a prompt-end snapshot taken with the state standing PAST the marked prefix (n rows): valid only when every slot holding content rewinds
    in place to any length (prefix_rewinds_anywhere), whose snapshots are row counters, then set back to n. The prefill of such a pool is not
    split at its marks (graph_spec.marks_split): the trunk reads past them in one forward and the marks are taken from the longer state."""
    if snaps is None or (prefix_rewinds_anywhere(states) is not True and prefix_taps_at(states) is not True):
        return snaps
    res = {k: (("n", min(int(sn[1]), int(n))) if sn is not None and sn[0] == "n" else sn) for k, sn in snaps.items()}
    if isinstance(snaps, _SnapDict):
        ev = snaps._events
        snaps._events = []
        return _SnapDict(res, events=ev)
    return res


def _tapped(st: dict, at) -> dict:
    """st as it was at position `at` when its ops tapped it inside the prefill forward: st["_at"][at] = private device copies of the live keys it
    stands for (popped: consumed once); st itself when there is no tap at that position"""
    taps = st.get("_at")
    src = taps.pop(at, None) if isinstance(taps, dict) else None
    if not src:
        held = _held_at(st, at)
        return st if held is None else {**{k: v for k, v in st.items() if k not in kda_rec.LATE}, **held}
    out = {k: v for k, v in st.items() if k != "_at" and k not in kda_rec.LATE}
    out.update(src)
    return out


def snapshot_prefix(states: Dict[str, object], ring_at=None, at=None):
    """snapshots of every slot at the end of a prompt, or None when a slot cannot be snapshotted (the session then resets as before).
    ring_at = the prompt length when the snapshot must outlive the session moving on (a lead mark): SWA rings copy their window rows.
    at = a position tapped inside the prefill forward (the mark lies inside the last chunk): a slot with a tap there is snapshotted from it
    (_tapped), the others from their live state"""
    out, pend = {}, []
    for name, st in states.items():
        if st is None:
            out[name] = None
        elif not isinstance(st, dict):
            _sync_pend(pend)
            return None
        else:
            own = () if at is None else tuple((st.get("_at") or {}).get(at) or ())      # the entries a tap holds: private copies
            sn = _snap_slot(st if at is None else _tapped(st, at), ring_at, pend, own)
            if sn is None:
                _sync_pend(pend)
                return None
            out[name] = sn
    return _SnapDict(out, events=pend)


def _put_slot(st: dict, sn, src: dict | None = None) -> bool:
    """one slot := its prefix snapshot; False = it cannot be. src = the live slot a CLONE is made from (st: a fresh slot): st then gets private copies
    of everything, the mark stays the source's"""
    tag = sn[0]
    if tag == "hook":
        kind = _kind_of(st if src is None else src)
        if kind is None and len(sn) == 3 and sn[1] is not None:
            kind = next((k for k in KINDS if getattr(k, "name", None) == sn[1]), None)
        pr = getattr(kind, "prefix_restore", None)
        return pr is not None and bool(pr(st, sn[-1]))
    if tag == "inplace":
        for k, v in sn[1].items():
            dst = st.get(k)
            if src is not None or dst is None or not hasattr(dst, "shape") or not _copy_into(dst, v):
                st[k] = _like(v, dst, st if src is None else src)
        kda_rec.forget(st)
        if src is not None:
            _clone_counters(src, st)
        elif "_hT" in st:
            st["_hT"] = 0
        return True
    if tag == "refs":
        if src is None:
            st.clear()
            st.update(sn[1])
        else:
            st.update({k: own(v) for k, v in sn[1].items() if k != "spec"})
        return True
    if src is not None:                                              # "n" / "ring" of a clone: the row kinds copy their buffers themselves (clone_prefix)
        return False
    if tag == "n":
        if "_kvwin" in st:                                           # the exact window ring next to a packed store (kv/kvwin)
            from kyojin_core.kv import kvwin
            kvwin.note_rewind(st, int(st.get("n", 0)), int(sn[1]))
        st["n"] = sn[1]
    else:
        _restore_ring(st, sn)
    return True


def restore_prefix(states: Dict[str, object], snaps, pos=None) -> bool:
    """states := the marked prompt end (in place for append / recurrent slots); False = a slot could not be restored (the caller must reset).
    pos = the position the session reached (default: each slot's n): an SWA ring's "n" snapshot is refused, every slot left untouched, once the
    ring has moved more than its slack past the mark (its window rows are overwritten)"""
    if snaps is None or set(snaps) != set(states):
        return False
    _wait_snap(snaps)
    for name, sn in snaps.items():
        st = states[name]
        if sn is None or st is None:
            continue
        if sn[0] == "n" and _ring_slack(st) is not None:
            if _ring_top(st, pos or 0) - int(sn[1]) > _ring_slack(st):
                return False
        elif sn[0] == "ring" and not _ring_fits(st, sn):
            return False
    for name, sn in snaps.items():
        st = states[name]
        if sn is None or st is None:
            continue
        if sn[0] == "n":
            note_ring_tops({name: st}, pos or 0)
        if not _put_slot(st, sn):
            return False
    return True


def put_back(states: Dict[str, object], snaps) -> None:
    """states := the snapshot_prefix of them taken just before a pass that died. restore_prefix without its ring test, which is for a mark the session
    moved on from: the caller asked ring_rewinds"""
    _wait_snap(snaps)
    for name, sn in snaps.items():
        if sn is not None and states.get(name) is not None and not _put_slot(states[name], sn):
            raise RuntimeError(f"state {name} not put back after a failed pass")


def _owned_bytes(obj) -> int:
    if getattr(obj, "VIEW", False):                                    # rows of a session's live buffer (tokidx_static.KeyMark): dropping the mark frees none
        return 0
    if hasattr(obj, "numel") and hasattr(obj, "element_size"):
        return int(obj.numel()) * int(obj.element_size())
    if isinstance(obj, dict):
        return sum(_owned_bytes(v) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(_owned_bytes(v) for v in obj)
    return 0


def prefix_bytes(snaps) -> int:
    """device bytes OWNED by a snapshot (the cloned recurrent / hook state); n / refs slots add no copy (refs pin the replaced ring / px tensors, <= window rows per SWA layer)"""
    tot = 0
    for sn in (snaps or {}).values():
        if not sn:
            continue
        if sn[0] == "inplace":
            tot += _owned_bytes(sn[1])
        elif sn[0] == "ring":
            tot += _owned_bytes(sn[4:])
        elif sn[0] == "hook":
            tot += _owned_bytes(sn[-1])
    return tot


def _buffers(obj, out: dict) -> dict:
    """{buffer: (bytes, a host copy of accelerator state)} of every array in obj; views of one buffer are one entry"""
    if hasattr(obj, "shape") and hasattr(obj, "dtype"):
        base = obj.untyped_storage() if hasattr(obj, "untyped_storage") else None
        key, size = (id(obj), int(obj.nbytes)) if base is None else (base.data_ptr(), int(base.nbytes()))
        if size:
            out[key] = size, _home(obj) is not None
    elif isinstance(obj, (dict, list, tuple)):
        for v in obj.values() if isinstance(obj, dict) else obj:
            _buffers(v, out)
    return out


def mark_memory(sess, host) -> tuple:
    """(bytes the marks of a session hold beside its live state, bytes ONE mark copies of the slots that are not window rings). host() -> bool, asked
    only when there is a host copy: they count too (the card allocates from the same memory). Before the first mark the second number is read from the live recurrent slots."""
    from kyojin_core.backends import caps
    states = sess["ex"].state if (sess or {}).get("ex") is not None else {}
    marks = [e[1] for e in (sess.get("psnap"), sess.get("base_psnap"), *(sess.get("lead_snaps") or ())) if e and e[1]] if states else []
    live = _buffers(states, {}) if marks else {}
    held = {}
    each = sum(int(v.nbytes) for st in states.values() if isinstance(st, dict) and getattr(_kind_of(st), "name", None) in _INPLACE_KINDS
               for _, v in _marked(st) if not caps.on_accel(v) or host())
    for snaps in marks:
        copied = {}
        for sn in snaps.values():
            got = {k: b for k, (b, away) in _buffers(sn, {}).items() if k not in live and (not away or host())}
            held.update(got)
            if sn and sn[0] != "ring":
                copied.update(got)
        each = max(each, sum(copied.values()))
    return sum(held.values()), each


def marks_due(points, rows: int, rings: dict, each: int, free: int | None = None) -> float:
    """bytes the marks of one request will hold, taken in turn at `points` (its cuts; the last one is the prompt-end mark) under _keep_spread's rule.
    rows = the rows its session is allocated for; rings = window_rows.ring_bytes; each = mark_memory's second number"""
    from kyojin_core.kv.window_rows import marked_rows
    size = lambda e: each + sum(b * marked_rows(w, live, rows, len(e[0])) for (w, live), b in rings.items())
    kept = []
    for p in points:
        kept = _keep_spread(kept + [(range(p), None)], lead_snaps_max(), lead_snaps_mb(free) * 1e6, size)
    return sum(map(size, kept)) + (each if kept and len(kept[-1][0]) != points[-1] else 0)      # dropped from the leads, the prompt end is still the session's psnap


def on_own_rows(states: Dict[str, object], snaps):
    """a mark of the state `states` was cloned from, its views set on the clone's own rows (the same ones): else it keeps the source's buffer alive"""
    out = {}
    for name, sn in snaps.items():
        st = states.get(name)
        if sn is not None and getattr(sn[-1], "VIEW", False) and isinstance(st, dict) and int(st.get("n", 0)) >= int(sn[-1]["n"]):
            sn = (*sn[:-1], _kind_of(st).mark_at(st, int(sn[-1]["n"])))
        out[name] = sn
    return _SnapDict(out, events=list(snaps._events)) if isinstance(snaps, _SnapDict) else out


def lead_snaps_max() -> int:
    """marked snapshots kept per session at the EARLIER turn cuts of a conversation (the system / developer lead the chat templates cut:
    jinja_cut_texts, and the prompt end of every earlier turn), besides the prompt-end one: an edited message, a compacted history or another
    agent with the same system prompt still reuse the deepest one below the change. Default 8 (the shortest, the newest
    and the ones that split the conversation most evenly; also capped in bytes: lead_snaps_mb); 0 = none (only the prompt-end mark).
    4 lost the turn an edit lands on: an 8K agent conversation has 5-6 turn cuts (system, then every turn end), the spread rule dropped the
    second turn's and an edit in the middle re-read from the system lead (Strix 1 and 2 agents: 0.157 of the prompt reused, 0.258 there)"""
    return 8


def lead_snaps_mb(free: int | None = None) -> float:
    """device MB the lead marks of ONE session may own (their copied SWA ring rows / recurrent state: prefix_bytes): past it _keep_spread
    drops marks as it does past lead_snaps_max(). 512, or 2 % of the device's free bytes `free` (the engine's measure at the mark) when larger. A fixed 512 kept 2 marks of an Inkling 2 session on
    Strix (188 MB each: the system lead and the newest), so an 8K agent edit re-read from the system lead (0.156 of the prompt reused,
    0.258 with the turn mark); the fraction of what is still free bounds the sessions' marks together as memory fills up."""
    if free is None or free <= 0:
        return 512.0
    return max(512.0, 0.02 * float(free) / 1e6)


def _prefix_of(a, b) -> bool:
    return len(a) <= len(b) and list(a) == list(b[:len(a)])


def _keep_spread(leads: list, k: int, max_bytes: float = 0, size=lambda e: prefix_bytes(e[1]), drop_newest: bool = True) -> list:
    """at most k marks (sorted by length): the shortest (the shared system lead), the newest two (this prompt's end and the previous prompt's
    tail cut: a sibling fork or a follow-up sharing all but the last tokens reuses the latter), and the ones that leave the smallest re-read
    for an edit anywhere in between: the dropped mark is the inner one whose two gaps have the smallest product (an edit point uniform over
    the conversation re-reads, on average, sum(gap^2) / 2 tokens). max_bytes > 0: also drop while the marks own more device bytes than that
    (prefix_bytes); when no inner mark is left, drop_newest=True drops the newest (a durable copy repeating psnap) and drop_newest=False drops
    the stale middle mark so [shortest, newest lead] stays"""
    leads = list(leads)
    if k <= 0:
        return []
    if k == 1:
        return leads[:1]
    nb = (lambda: sum(map(size, leads))) if max_bytes > 0 else (lambda: 0)
    while len(leads) > k or (len(leads) > 2 and nb() > max_bytes):
        ln = [len(e[0]) for e in leads]
        inner = range(1, len(leads) - 2) if len(leads) > 3 else range(0)  # the shortest and the newest two stay
        if inner:
            i = min(inner, key=lambda j: (ln[j] - ln[j - 1]) * (ln[j + 1] - ln[j]))
            del leads[i]
        elif len(leads) > k:
            del leads[1 if len(leads) > 2 else 0]                        # k <= 2: the newest stays
        else:
            del leads[-1 if drop_newest else 1]                          # bytes over with 3 leads: drop durable psnap repeat, or stale middle lead
    return leads


def _durable(states: Dict[str, object], snaps, at: int):
    """the prompt-end snapshot as a lead mark: the same slot snapshots (shared, read-only), the SWA ring slots ("n": their rows get
    overwritten as the conversation moves on) replaced by a copy of their window rows. None when a ring slot cannot be copied."""
    out, pend = {}, list(getattr(snaps, "_events", ()))
    for name, sn in snaps.items():
        st = states.get(name)
        if sn is not None and sn[0] == "n" and isinstance(st, dict) and st.get("_ring"):
            if not hasattr(st.get("kk"), "shape") or not hasattr(st.get("vv"), "shape"):
                _sync_pend(pend)
                return None
            sn = _snap_ring(st, at, pend)
        out[name] = sn
    return _SnapDict(out, events=pend)


def _promote_old_psnap(st: dict, leads: list, old_psnap, ids: list, k: int, cap: float) -> list:
    """a previous prompt-end mark that _keep_spread dropped earlier (because psnap held it) moves into lead_snaps when a longer prompt replaces psnap,
    provided no SWA ring slot still needs a live copy of its window"""
    if k <= 0 or old_psnap is None or len(old_psnap[0]) >= len(ids) or not _prefix_of(old_psnap[0], ids):
        return leads
    if any(sn is not None and sn[0] == "n" and isinstance(st.get(nm), dict) and st[nm].get("_ring") for nm, sn in old_psnap[1].items()):
        return leads
    if any(len(e[0]) == len(old_psnap[0]) for e in leads):
        return leads
    return _keep_spread(sorted(leads + [old_psnap], key=lambda e: len(e[0])), k, cap, drop_newest=False)


def mark_prefix(sess: dict, ids, lead: bool = False, free: int | None = None) -> int:
    """engine hook, called when a prompt has just been read (session state == exactly `ids`, or past it on a pool that rewinds anywhere:
    _rows_at): store the snapshot on the session dict. Returns the owned bytes (0 = nothing stored / refs only).
    lead=True: a turn cut before the prompt end (sess["lead_snaps"], at most lead_snaps_max(): _keep_spread), its SWA ring rows copied so it
    outlives the rest of the conversation; the prompt-end mark (sess["psnap"]) is left alone. A mark drops the leads that are not a prefix of its ids.
    _keep_spread protects the newest and the SECOND newest lead: the previous prompt's tail cut (pc_tail, len - 1) is the reuse point of every
    sibling fork and of a follow-up whose BPE boundary shifts the last shared token; the gap-product rule alone dropped it (its gap to the new
    prompt-end lead is a few tokens: 128K 4u on the ROCm iGPU from a kept session, the forks fell back to a 57344 grid lead and re-read 77K rows each).
    The prompt-end mark is also kept as a lead (_durable: only the SWA ring rows are copied): the next turns of the conversation still find
    it when a message after it is edited (the psnap moves on with the conversation). free: the device's free bytes (lead_snaps_mb)."""
    ids = list(ids)
    k = lead_snaps_max()
    cap = lead_snaps_mb(free) * 1e6
    leads = [e for e in (sess.get("lead_snaps") or []) if len(e[0]) < len(ids) and _prefix_of(e[0], ids)]
    st = sess["ex"].state
    at = len(ids) if prefix_taps_at(st) is True else None             # a prefill that read past this mark: the slots' values tapped at it
    if at is not None and (not taps_ready(st, at) or not tapped_where_past(st, at, sess.get("pos"))):
        if not lead:
            sess["lead_snaps"] = _promote_old_psnap(st, leads, sess.pop("psnap", None), ids, k, cap)
        return 0
    if lead:
        sn = _rows_at(st, snapshot_prefix(st, ring_at=len(ids), at=at), len(ids)) if k > 0 else None
        if sn is not None:
            leads = _keep_spread(sorted(leads + [(ids, sn)], key=lambda e: len(e[0])), k, cap, drop_newest=False)
        sess["lead_snaps"] = leads
        return prefix_bytes(sn) if sn is not None else 0
    leads = _promote_old_psnap(st, leads, sess.pop("psnap", None), ids, k, cap)
    sess["lead_snaps"] = leads
    sn = _rows_at(st, snapshot_prefix(st, at=at), len(ids))
    if sn is None:
        return 0
    sess["psnap"] = (ids, sn)
    if k > 0:
        dur = _durable(sess["ex"].state, sn, len(ids))
        if dur is not None:
            sess["lead_snaps"] = _keep_spread(leads + [(ids, dur)], k, cap)
            return prefix_bytes(sn) + sum(prefix_bytes({n: d}) for n, d in dur.items() if d is not sn[n])   # (the shared slots are counted once)
    return prefix_bytes(sn)


def _ref_prefix_rows(src, n):
    """rows of a ref_kv cache that form the first n positions: n when the cache is whole (row i = position i), or the rows with position < n of a
    sliding-window cache that dropped its old rows (state["_win"] = the window), valid only while every key a later query at n can see is still there"""
    pos = src["pos"]
    if int(pos.shape[0]) == 0 or int(pos[0]) == 0:
        return n if int(pos.shape[0]) >= n else None
    win = src.get("_win")
    if not win:
        return None
    c = int((pos < n).sum())
    if c == 0 or int(pos[0]) > max(0, n - int(win)):
        return None
    return c


def _clone_counters(src: dict, dst: dict) -> None:
    """the armed-history counters of a cloned recurrent slot: the clone holds the live row only"""
    if "_K" in src:
        dst["_K"] = int(src["_K"])
    if "_hist" in src:
        dst["_hist"] = int(dst["rec"].shape[1]) if ("rec" in dst and hasattr(dst["rec"], "shape")) else 1
    if "_hT" in src:
        dst["_hT"] = 0


def _clone_store(src: dict, k: str, v, n: int):
    """buffer `k` of a cloned counter KV: the rows of the n-position prefix, not the donor's capacity. Windowed stores, rings and
    every buffer that is not rows of the prefix are owned whole."""
    got = growth_of(src)
    if got is None or got[3] is not None or got[2] != 1 or k not in got[1] or not hasattr(v, "shape"):
        return own(v)
    axis = got[0]
    if "_tqfmt" in src or "_kvpage" in src:
        from kyojin_core.kv.live import PAGE, page_ceil
        cap = page_ceil(n + 1, int(src.get("_kvpage") or PAGE))
    elif "_latent" in src:
        from kyojin_core.graph.mla_state import cap_bucket
        cap = cap_bucket(n + 1)
    else:
        from kyojin_core.kv.live import lane_cap
        cap = lane_cap(n + 1, 0, src.get("max_ctx"))
    if cap >= v.shape[axis]:
        return own(v)
    from kyojin_core.graph.mla_ops import regrown
    from kyojin_core.graph.ops import ops_of
    return regrown(ops_of(v), v, cap, n, axis, fill=1 if k == "ks" and "_q8" in src else 0)   # q8 scales start at 1


def buffers_of(states: Dict[str, object]) -> dict:
    """the device buffers the states hold, by (state, key)"""
    return {(name, k): v for name, st in states.items() if isinstance(st, dict) for k, v in st.items() if hasattr(v, "data_ptr")}


def into_buffers(states: Dict[str, object], had: dict) -> None:
    """after a clone into a session: its states move into the buffers it had before (buffers_of) wherever those hold them, as their leading
    rows. A captured graph reads its session's buffers by address: new ones are captured again. A ring or a paged pool is laid out by its
    size: only the same shape"""
    from kyojin_core.kv import window_rows as WR
    for (name, k), old in had.items():
        st = states[name]
        new = st.get(k)
        if new is None or new is old or new.dtype != old.dtype or (old.shape != new.shape and ("_ring" in st or "_tqfmt" in st)):
            continue
        if _copy_into(old, new):
            st[k] = old
            if (seated := getattr(_kind_of(st), "seated", None)) is not None:     # a kind's counters follow the buffers it is in
                seated(st)
    for st in states.values():
        w = WR.window_of(st) if isinstance(st, dict) and "kk" in st else 0
        if w and st["kk"].shape[1] > w:                                            # a window layer moved into a buffer longer than its window is a ring of that size
            st["_ring"], st["_ring_win"] = int(st["kk"].shape[1]), w


def clone_prefix(src_states: Dict[str, object], dst_states: Dict[str, object], n: int, *, src_pos: int = 0, psnap=None) -> bool:
    """Clone the first `n` prefix rows of `src_states` into a fresh `dst_states` without mutating `src_states`.
    Supports StaticKV, AppendKV, ConvRing, PackedKV (qc_static), and snapshotted/exact-end Recurrent slots."""
    if set(src_states) != set(dst_states):
        return False
    snaps = psnap if (psnap is not None and set(psnap) == set(src_states)) else None
    if snaps is not None:
        _wait_snap(snaps)           # the host copies of a mark ride a side stream: read them only after their events (a clone of a just-marked session raced them)
    for name, src in src_states.items():
        dst = dst_states[name]
        if src is None or dst is None:
            continue
        if not isinstance(src, dict) or not isinstance(dst, dict):
            return False
        if not _has_content(src):
            continue
        kind = _kind_of(src)
        kname = getattr(kind, "name", None)
        sn = snaps[name] if snaps is not None else None
        if kname == "static_kv" or ("kk" in src and "vv" in src and "n" in src and "_kvfmt" not in src):
            kk, vv = src["kk"], src["vv"]
            if src.get("_ring") and sn is not None and sn[0] == "ring" and int(sn[1]) == int(n) and _ring_fits(src, sn):
                # a copied window of the prefix (the coalescing snapshot at the shared point): valid at any distance the live ring moved on
                cap = int(src["_ring"])
                dst["kk"], dst["vv"] = kk.clone(), vv.clone()
                _restore_ring(dst, sn)
                dst["_ring"], dst["_ring_win"] = cap, src.get("_ring_win", cap)
                continue
            if src.get("_ring"):                                          # SWA ring (row = position % cap): a prefix n is held only while the ring still has its window
                cap, top = int(src["_ring"]), _ring_top(src, src_pos)
                if int(src["n"]) < n or top - n > cap - int(src.get("_ring_win", cap)):
                    return False
                dst["kk"], dst["vv"] = kk.clone(), vv.clone()
                dst["n"], dst["_ring"], dst["_ring_win"], dst["_ring_hi"] = int(n), cap, src.get("_ring_win", cap), top   # the copy holds the later rows too
                continue
            if int(src["n"]) < n or kk.shape[1] < n:
                return False
            from kyojin_core.graph.mla_ops import regrown
            from kyojin_core.graph.ops import ops_of
            from kyojin_core.kv.live import lane_cap
            cap = lane_cap(n + 1, 0, dst.get("max_ctx"))
            dst["kk"], dst["vv"] = (regrown(ops_of(x), x, cap, n, 1) for x in (kk, vv))
            dst["n"] = int(n)
            for k in ("_ring", "_ring_win", "_ring_hi"):
                dst.pop(k, None)
        elif (kname in ("tq_kv", "packed_kv", "append_kv") or "_tqfmt" in src or ("_kvfmt" in src and "n" in src)
              or ("k" in src and "n" in src and "ring" not in src)):
            # copy, n = the prefix (a TurboQuant ring's rows past n are refilled from the pool on the next call: tq_hi stays the source's)
            if int(src["n"]) < n or (src.get("_base") and n < src["_base"] + src["_swin"]):
                return False
            for k, v in src.items():
                if k == "spec":
                    continue
                dst[k] = v.fork(int(n)) if k == "_kvwin" else _clone_store(src, k, v, int(n))     # one exact window ring per state (kv/kvwin)
            if "_kvwin" in dst and "_kvwin" not in src:                  # the destination's own ring holds another sequence
                from kyojin_core.kv import kvwin
                kvwin.lose(dst, int(n))
            dst["n"] = int(n)
        elif kname == "ref_kv" or (kind is None and "k" in src and "v" in src and "pos" in src and "n" not in src):
            if not hasattr(src.get("k"), "shape"):
                return False
            sel = _ref_prefix_rows(src, n)
            if sel is None or int(src["k"].shape[0]) < sel:
                return False
            if "_win" in src:
                dst["_win"] = src["_win"]
            dst["k"], dst["v"], dst["pos"] = src["k"][:sel].clone(), src["v"][:sel].clone(), src["pos"][:sel].clone()
        elif kname == "token_index_static" or ("ikbuf" in src and "n" in src):
            if int(src["n"]) < n or not hasattr(src.get("ikbuf"), "shape") or int(src["ikbuf"].shape[0]) < n:
                return False
            from kyojin_core.backends import tokidx_static as _ts
            _ts.load(dst, src["ikbuf"], int(n))
            if "_top" in src:
                dst["_top"] = src["_top"]
        elif kname == "token_index_keys" or ("ik" in src and "ipos" in src):
            if not hasattr(src.get("ik"), "shape") or not hasattr(src.get("ipos"), "shape") or int(src["ik"].shape[0]) < n or int(src["ipos"].shape[0]) < n:
                return False
            dst["ik"] = _copy_val(src["ik"][:n])
            dst["ipos"] = _copy_val(src["ipos"][:n])
        elif kname == "conv_ring" or ("ring" in src and "p" in src and "np" not in src):
            if sn is not None and sn[0] == "hook":
                ring, p = sn[2] if len(sn) == 3 else sn[1]
                dst["ring"] = ring.clone()
                dst["p"] = dict(p)
            elif (moved := (kind if kind is not None else ConvRing()).at_row(src, n)) is not None:
                dst["ring"] = src["ring"].clone()
                dst["p"] = moved["p"]
            else:
                return False
        elif isinstance(kind, BlockPoolStatic):
            if sn is not None:
                if not _put_slot(dst, sn, src):
                    return False
                continue
            written = max(int(src.get("n", 0)), int(src_pos))
            if written < n:
                return False
            bufs = list(kind.REC.values())
            B = int(src[bufs[0]].shape[0])
            full = n // B
            if int(src[kind.POOL].shape[0]) < full:
                return False
            if n % B == 0:
                part = [src[b].new_zeros(src[b].shape) for b in bufs]
            elif kname == "kpool_static" and written <= (full + 1) * B:
                part = [src[b].clone() for b in bufs]
            elif n == written:
                part = [src[b].clone() for b in bufs]
            else:
                return False
            if not kind.prefix_restore(dst, (int(n), *part, src[kind.POOL][:full].clone())):
                return False
        elif sn is not None:
            if not _put_slot(dst, sn, src):
                return False
        elif n == src_pos:
            kda_rec.settle(src)
            ps, pr = getattr(kind, "prefix_snapshot", None), getattr(kind, "prefix_restore", None)
            if ps is not None and pr is not None:                       # the kind owns its prefix copy (host arrays, static decode buffers): same as a snapshot hook
                if not pr(dst, ps(src)):
                    return False
                continue
            for k, v in src.items():
                if k == "spec" or k in kda_rec.LATE or (k.startswith("_") and not hasattr(v, "shape")):
                    continue
                dst[k] = _copy_val(_live(src, k, v)) if hasattr(v, "shape") else (dict(v) if isinstance(v, dict) else v)
            kda_rec.forget(dst)
            _clone_counters(src, dst)
        else:
            return False
    return True
