# SPDX-License-Identifier: MIT
"""Backend-neutral batched decode scheduling, pooling metadata, snapshot/restore,
speed auto-policy, and Engram prefetch planning helpers.

Zero torch / mlx imports."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


def row_room(states, n: int) -> int:
    """rows the position-indexed stores can hold (n when there is none)"""
    return min((int(v.maxcap) for v in states.values() if getattr(v, "maxcap", None)), default=n)


def is_array_like(x: Any) -> bool:
    """True when `x` exposes array-like shape/dtype/ndim attributes."""
    return hasattr(x, "shape") and hasattr(x, "dtype") and hasattr(x, "ndim")


def compute_seg_offsets(seg_lens: list[int] | tuple[int, ...]) -> tuple[list[int], int]:
    """Prefix-sum offsets and total row count for ragged segments."""
    seg = [int(x) for x in seg_lens]
    offs = [0]
    for sl in seg:
        offs.append(offs[-1] + sl)
    return offs, offs[-1]


def row_positions(p0s: list, seg: list) -> list:
    """THE row layout of a round: session i owns seg[i] consecutive rows at positions p0s[i] .. -> one position per row"""
    return [p + j for p, n in zip(p0s, seg) for j in range(n)]


def per_row(values: list, seg: list) -> list:
    """one value per session (rope delta, ...) -> one per row of the layout"""
    return [v for v, n in zip(values, seg) for _ in range(n)]


def row_kind(x: Any, NR: int, n_sess: int) -> int:
    """how a node input splits over the sessions of an NR-row block: 0 rows lo:hi (array or list of NR), 1 item r (per-session list),
    2 x.batch_rows(lo, hi) (row-factored values such as the ROCm LowRankBias), 3 whole"""
    bl = getattr(type(x), "batch_len", None)
    if bl is not None:
        return 2 if bl(x) == NR else 3
    if isinstance(x, list):
        return 1 if len(x) == n_sess else (0 if len(x) == NR else 3)
    return 0 if is_array_like(x) and x.ndim > 0 and x.shape[0] == NR else 3


def take_rows(x: Any, kind: int, r: int, lo: int, hi: int) -> Any:
    """session r's part (rows lo:hi) of an input classified by row_kind"""
    if kind == 0:
        return x[lo] if hi - lo == 1 and isinstance(x, list) else x[lo:hi]
    return x[r] if kind == 1 else (x.batch_rows(lo, hi) if kind == 2 else x)


def per_session(call: Callable[[int, Any], Any], ins: Any, NR: int, ranges: list, enter: Callable[[int, int, int], None] | None = None,
                take: Callable[[Any, int, int, int, int], Any] = take_rows) -> list:
    """THE per-session loop of a batched pass (every backend): call(r, args) once per session over its own rows ranges[r] = (lo, hi);
    enter(r, lo, hi) sets the backend's per-row inputs first. The caller restores them. take = how one input is cut (take_rows)."""
    n_sess = len(ranges)
    kinds = [row_kind(x, NR, n_sess) for x in ins]
    whole = all(k == 3 for k in kinds)
    res = []
    for r, (lo, hi) in enumerate(ranges):
        if enter is not None:
            enter(r, lo, hi)
        res.append(call(r, ins if whole else [take(x, k, r, lo, hi) for x, k in zip(ins, kinds)]))
    return res


def gather_rows(res: list, n_outs: int, multi: bool, cat):
    """per-session results of one block -> its row-stacked output(s): `cat` stacks one output's parts (or keeps the list)"""
    return tuple(cat([o[k] for o in res]) for k in range(n_outs)) if multi else cat(res)


def vision_done(ex: Any) -> bool:
    """no image rows of the prompt left to read on this executor: its next rows are plain text rows"""
    vr = getattr(ex, "vision", None)
    return vr is None or vr.done


def lane_ok(ln: Any) -> bool:
    """True when a lane's T=1 step can compile (fixed-shape states, no aux taps,
    no pending vision rows, no attached drafter)."""
    return bool(ln.compile) and not ln.aux and vision_done(ln.ex) and ln.max_rows >= 1 and getattr(ln, "drafter", None) is None


def pool_unread(g: Any, gdp_ok_fn: Callable[[int, int], bool] | None = None) -> set[str]:
    """State keys of recurrent nodes whose batched pass does not read the pooled buffer."""
    out: set[str] = set()
    for n in getattr(g, "nodes", ()):
        if not (n.state and n.block == "gdn"):
            continue
        nhh = int(n.params.get("n_hh", 1) or 1)
        if nhh == 1 and not bool(n.params.get("gate_first", False)):
            continue
        if nhh == 3 and n.params.get("dk") == 128 and n.params.get("dv") == 64:
            nk = int(n.params.get("n_k", 1) or 1)
            nv = int(n.params.get("n_v", 1) or 1)
            if gdp_ok_fn is not None and gdp_ok_fn(nk, nv):
                continue
        out.add(n.state)
    return out


def can_pool_rec(lanes: list[Any], k: str, gdp_ok_fn: Callable[[int, int], bool] | None = None) -> bool:
    """True when all lanes hold shape- and dtype-compatible FixedRecState dicts for key `k`, S in the layout of the batched kernels, [1, H, dv, dk]:
    the reference rows keep S [H, dk, dv] and run session by session on their own dicts, they never read the pool"""
    sts = [ln.ex.state.get(k) for ln in lanes]
    if not all(type(st).__name__ == "FixedRecState" and "S" in st and "hist" in st for st in sts):
        return False
    if k in pool_unread(lanes[0].ex.g, gdp_ok_fn=gdp_ok_fn):
        return False
    s0, h0 = sts[0]["S"], sts[0]["hist"]
    return len(s0.shape) == 4 and s0.shape[0] == 1 and all(
        st["S"].shape == s0.shape and st["S"].dtype == s0.dtype
        and st["hist"].shape == h0.shape and st["hist"].dtype == h0.dtype
        for st in sts[1:]
    )


def can_pool_qsa_tail(lanes: list[Any], k: str) -> bool:
    """True when all lanes hold shape- and dtype-compatible FixedQsaState tail buffers for key `k`."""
    sts = [ln.ex.state.get(k) for ln in lanes]
    if not all(type(st).__name__ == "FixedQsaState" and "tail_k" in st and "blk_k" in st for st in sts):
        return False
    t0 = sts[0]["tail_k"]
    return all(st["tail_k"].shape == t0.shape and st["tail_k"].dtype == t0.dtype for st in sts[1:])


def flush_pool_state(pool_state: dict[str, Any], lanes: list[Any]) -> None:
    """Scatter pooled recurrent and QSA tail arrays back into each lane's state dicts."""
    for k, d in pool_state["rec"].items():
        S, H = d.get("S"), d.get("hist")
        if S is not None and H is not None:
            for r, ln in enumerate(lanes):
                st = ln.ex.state[k]
                st["S"] = S[r:r + 1]
                st["hist"] = H[r]
        d["S"] = None
        d["hist"] = None
    for k, arr in list(pool_state["qsa_tail"].items()):
        if arr is not None:
            for r, ln in enumerate(lanes):
                ln.ex.state[k]["tail_k"] = arr[r]
        pool_state["qsa_tail"][k] = None


def cap_sig(lanes: list[Any]) -> tuple[tuple[int, ...], ...]:
    """Tuple of growable-KV capacity signatures across all lanes."""
    return tuple(grow_caps(ln.ex.state) if getattr(ln, "ex", None) is not None else () for ln in lanes)


_SHARED = ("attn", "w", "spec", "rowmap")                    # what a state object only refers to (weights, node spec): one object for every lane


def state_sig(o: Any, is_array: Callable[[Any], bool]) -> Any:
    """the structure of a state as a traced program sees it: containers, names and their order, the shape and dtype of every array, every host value
    but those its class names host_only (the token tail of an n-gram context: two users never have the same one, and no program could move)"""
    if is_array(o):
        return tuple(o.shape), str(o.dtype)
    if o is None or isinstance(o, (bool, int, float, str, bytes)):
        return type(o).__name__, o
    if isinstance(o, (list, tuple)):
        return type(o).__name__, tuple(state_sig(v, is_array) for v in o)
    own = vars(o) if hasattr(o, "__dict__") and not callable(o) else None
    host = getattr(type(o), "host_only", ())
    if isinstance(o, dict):
        items = tuple((k, state_sig(v, is_array)) for k, v in o.items() if k not in host)
    elif own is None:
        return id(o)
    else:
        items = ()
    return type(o).__name__, items, tuple((k, _spec_sig(v) if k in _SHARED else state_sig(v, is_array)) for k, v in (own or {}).items() if k not in host)


def _spec_sig(v: Any) -> Any:
    return repr(v) if isinstance(v, dict) and all(isinstance(x, (bool, int, float, str, tuple, type(None))) for x in v.values()) else id(v)


def lanes_sig(lanes: list[Any], is_array: Callable[[Any], bool]) -> tuple[Any, ...]:
    """what a decode program of these lanes was traced from, besides its key: two sets with equal signatures run one program (their arrays are its inputs)"""
    return tuple((int(getattr(ln.ex, "rope_delta", 0) or 0), tuple(getattr(ln, "aux", None) or ()), bool(getattr(ln, "aux_mean", False)), tuple((k, id(f)) for k, f in (getattr(ln.ex, "patch", None) or {}).items()),
                  tuple((k, state_sig(v, is_array)) for k, v in ln.ex.state.items())) for ln in lanes)


def grow_caps(states: Any) -> tuple[int, ...]:
    """sorted capacities of the growable fixed-KV buffers of a state map (part of every traced program key)"""
    return tuple(sorted(v.cap for v in states.values() if v is not None and getattr(v, "grow_cap", None) is not None))


def grow_mincap(lanes: list[Any], n: int, bucket_fn: Callable[[int], int]) -> int:
    """Shared growable-KV capacity target across `lanes` >= `bucket_fn(n)`."""
    m = bucket_fn(n)
    for ln in lanes:
        gm = getattr(ln, "_grow_max", None)
        ex = getattr(ln, "ex", None)
        if gm is not None and ex is not None and gm[0] is ex.state:
            if gm[1] > m:
                m = gm[1]
            continue
        if ex is not None:
            for v in ex.state.values():
                if v is not None and getattr(v, "grow_cap", None) is not None and getattr(v, "allocated", lambda: True)():
                    if int(v.cap) > m:
                        m = int(v.cap)
    return m


def shared_row_tables(lanes: list[Any]) -> list[Any] | None:
    """Return lane 0's row tables when every lane shares the exact same table objects, else None."""
    rts = list(lanes[0]._row_tables())
    ref = [id(t) for t in rts]
    if any([id(t) for t in ln._row_tables()] != ref for ln in lanes[1:]):
        return None
    return rts


def shared_ple_nodes(lanes: list[Any]) -> bool:
    """True when every lane exposes the same tuple of PLE state node keys."""
    ple_nodes = [tuple(n.state for n in ln._ple_nodes) for ln in lanes]
    return not any(sig != ple_nodes[0] for sig in ple_nodes[1:])


def snap_state(o: Any, array_type: type | None = None, seen: dict[int, int] | None = None) -> tuple[Any, ...]:
    """Snapshot mutable containers (dicts, lists, state objects' __dict__) in place so a
    failed trace can be rolled back without breaking caller object identity."""
    seen = {} if seen is None else seen
    if id(o) in seen:
        return ("v", o)
    if isinstance(o, dict):
        seen[id(o)] = 1
        return ("d", o, {k: snap_state(v, array_type, seen) for k, v in o.items()})
    if isinstance(o, list):
        seen[id(o)] = 1
        return ("l", o, [snap_state(v, array_type, seen) for v in o])
    leaf_types: tuple[type, ...] = (str, bytes, int, float, bool, tuple, type(None))
    if array_type is not None:
        leaf_types = (array_type,) + leaf_types
    if not isinstance(o, leaf_types) and hasattr(o, "__dict__"):
        seen[id(o)] = 1
        return ("o", o, {k: snap_state(v, array_type, seen) for k, v in vars(o).items()})
    return ("v", o)


def restore_state(sn: tuple[Any, ...]) -> Any:
    """Undo a snapshot created by `snap_state`, restoring containers in place."""
    kind, o = sn[0], sn[1]
    if kind == "d":
        vals = {k: restore_state(v) for k, v in sn[2].items()}
        o.clear()
        o.update(vals)
    elif kind == "l":
        o[:] = [restore_state(v) for v in sn[2]]
    elif kind == "o":
        o.__dict__.update({k: restore_state(v) for k, v in sn[2].items()})
    return o


def speed_eager(speed_tab: dict[Any, dict[str, Any]], key: Any) -> bool:
    """True when the decode step of `key` = (id(weights), n_lanes) runs eager: the pair is pinned there, or its eager rounds are being timed again"""
    rec = speed_tab.get(key)
    return bool(rec and (rec["off"] or rec.get("again")))


def speed_note(
    speed_tab: dict[Any, dict[str, Any]],
    lanes: list[Any],
    compiled: bool,
    wall: float,
    traces: int,
    speed_n: int = 8,
) -> None:
    """Auto policy: compare median round wall of eager vs compiled for `(id(weights), n_lanes)`, once.
    Pins the pair to eager when compiled is not at least 2% faster. The verdict waits for the compiled rounds to stop getting faster (a
    device clock ramps up after the pause of a trace), and a loss is confirmed against eager rounds timed right after them: the first eager
    ones are warm-up rounds, at another context length and clock (served 4 lanes: they pinned a 19.6 ms compiled step to a 27 ms eager one)."""
    if any(not lane_ok(ln) for ln in lanes):
        return
    rec = speed_tab.setdefault((id(lanes[0].ex.w), len(lanes)), {"e": [], "c": [], "off": False, "kept": False, "again": False, "t": traces, "skip": 0})
    if traces != rec["t"]:
        rec["t"], rec["skip"] = traces, 2
    if compiled and rec["skip"] > 0:
        rec["skip"] -= 1
        return
    if rec["off"] or rec["kept"]:
        return
    e, c = rec["e"], rec["c"]
    L = c if compiled else e
    L.append(wall)
    del L[:-4 * speed_n]
    if len(e) < speed_n or len(c) < speed_n:
        return
    med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
    last, half = c[-speed_n:], speed_n // 2
    if len(c) < 4 * speed_n and med(last[half:]) < 0.95 * med(last[:half]):
        return                                          # still getting faster: not the compiled price yet
    if med(last) < 0.98 * med(e[-speed_n:]):
        rec["kept"], rec["again"] = True, False
    elif rec["again"]:
        rec["off"], rec["again"] = True, False
    else:
        rec["again"] = True                             # once more, beside eager rounds of now
        e.clear()


def collect_state_arrays(
    lanes: list[Any],
    ps_info: tuple[Any, Any] | None,
    arr_type: type,
    is_array: Callable[[Any], bool],
    arrs: list[Any],
) -> list[Any]:
    """Append all live state arrays from either the active batch pool or each lane's state dict."""
    if ps_info is not None and ps_info[0] is not None:
        pool_state, unpooled = ps_info
        for d in pool_state["rec"].values():
            arrs.append(d["S"])
            arrs.append(d["hist"])
        for a in pool_state["qsa_tail"].values():
            arrs.append(a)
        for v in unpooled:
            if type(v) is arr_type:
                arrs.append(v)
            elif isinstance(v, dict):
                for x in v.values():
                    if type(x) is arr_type:
                        arrs.append(x)
            else:
                collect_arrays(v, arrs, is_array)
    else:
        seen: set[int] = set()
        for ln in lanes:
            for v in ln.ex.state.values():
                if type(v) is arr_type:
                    arrs.append(v)
                elif isinstance(v, dict):
                    for x in v.values():
                        if type(x) is arr_type:
                            arrs.append(x)
                elif v is not None:
                    collect_arrays(v, arrs, is_array, seen)
    return arrs


def taps_concat(o, caps, aux, mean: bool, tail_keep: int | None = None):
    """drafter taps [T, D] of the captures, for prefill, decode and batch. A value kept as parallel streams [T, hc, D] is handed over whole,
    [T, hc*D]; mean (spec/heads/pack_heads.BoundHead.mean, the one place a head says how it reads streams): their mean [T, D]"""
    parts = []
    for a in aux:
        v = caps[a]
        if tail_keep is not None and int(v.shape[0]) > tail_keep:
            v = v[-tail_keep:]
        parts.append(v if v.ndim != 3 else o.mean32(v) if mean else v.reshape(v.shape[0], -1))
    return o.cat_last(parts) if len(parts) > 1 else parts[0]


def collect_arrays(obj, out, is_array, seen=None):
    """every array leaf of dicts / lists / tuples / state objects, for one eval"""
    seen = set() if seen is None else seen
    oid = id(obj)
    if oid in seen:
        return
    if is_array(obj):
        seen.add(oid); out.append(obj); return
    if isinstance(obj, dict):
        vals = obj.values()
    elif isinstance(obj, (list, tuple)):
        vals = obj
    elif callable(getattr(obj, "raw_arrays", None)):
        vals = obj.raw_arrays()
    elif hasattr(obj, "__dict__"):
        vals = (v for k, v in vars(obj).items() if k not in ("attn", "w", "spec", "rowmap"))
    else:
        return
    seen.add(oid)
    for v in vals:
        collect_arrays(v, out, is_array, seen)
