"""Sliding-window + pool attention on a CIRCULAR ring written in place (fixed pointers: a captured step replays it): the store of
graph/swa_block for such buffers (RingStore), the device step of decode / verify rows, the rewind record and the state kind.

State: ring_buf [W + 16, hd] (row p in slot p % len), n live rows; pool [cap, hd], np finished entries; with a pool kvc_buf / sc_buf [ratio, hd]
(fp32 projections of the open block) and ent_buf (compressor scratch); _W, _ratio; _rec = what the last eager call of <= 16 rows overwrote;
_rrec / _krec / _srec = the same record of a device verify step, armed before a capture.

A backend's kit subclasses RingStore and holds the kernels only:
  ops                                     OpTable name
  capturing(q)                            a graph is being recorded
  device_ok(q, c, pos, T)                 the one-kernel step serves this call
  step_positions(q, state, pos, T)        device positions [T] of that step
  device_step(state, c, q3, kv, x, pos, rec, sinks)   compressor, ring write and attention in kernels; rec = (rrec, krec, srec)
  sessions_step(states, c, q3, kv, x, pos, sinks)     device_step for one row of each of N states in the same launches (kits without it: None)
  project(x, c)                           (kvc, sc) fp32 [T, hd]
  pool_compress(kvc, sc, starts, c)       blocks [B, ratio, hd] (sc already + ape) at first positions [B] -> roped entries [B, hd]
  seg_bounds(q, T, n, kbase, W, ratio, npool)         (lo, hi, phi, zeros) in one launch, or None
  attend(q3, keys, pool, segs, scale, sinks, hd)      split-K attention over the window and pool segments
  prefill(q3, keys, pool, p, kbase, W, ratio, scale, sinks)     prompt attention in one kernel, None = no kernel for this shape (swa_block.swa_blocks runs)
`c` = graph.swa_block.swa_params."""
from __future__ import annotations

from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.poshint import host_list, host_pos
from kyojin_core.graph.swa_block import OpKit, swa_pool_attn
from kyojin_core.graph.mla_state import grow_rows

try:                                                                # spec package absent (stripped tree): the kind is never registered
    from kyojin_core.spec.state_iface import StateKind
except Exception:                                                   # noqa: BLE001
    StateKind = object

SLACK = 16                        # rows past the window: verify rows (T <= 8) never overwrite a key inside row 0's window
DEVICE_ROWS = 8                   # most rows of a device step
RECORD_ROWS = 16                  # most rows of an eager call that records a rewind


def pool_cap_rows(state, ratio, dflt):
    """pool rows for the session's max context (state["max_ctx"], set by the session pool's new_state); dflt when unset"""
    return (state["max_ctx"] // ratio + 8) if state.get("max_ctx") and ratio else dflt


def open_state(o, state, c, kv) -> None:
    if "ring_buf" in state:
        return
    hd, W, ratio = c.head_dim, c.window, c.ratio
    state.update(ring_buf=o.zeros((W + SLACK, hd), kv.dtype, kv), n=0,
                 pool=o.zeros((pool_cap_rows(state, ratio, 256) if ratio else 1, hd), kv.dtype, kv), np=0, _W=W, _ratio=ratio)
    if ratio:
        state["kvc_buf"], state["sc_buf"] = (o.zeros((ratio, hd), "float32", kv) for _ in range(2))
        state["ent_buf"] = o.zeros((hd,), "float32", kv)


class RingStore(OpKit):
    """the store calls of graph/swa_block on the in-place buffers, positions from the host counter n"""
    step_rows = 63                                      # from 64 rows on the prompt kernel runs
    sessions_step = None

    def device_append(self, state, c, kv, pos) -> bool:
        """optional capture-safe write of kv rows [T, hd] at device positions pos [T] into state['ring_buf']; False = host-indexed ring write"""
        return False

    def open(self, state, c, q, kv, x, pos):
        open_state(self.o, state, c, kv)

    def kv_rows(self, state, kv, c):
        return self.o.cast(kv, state["ring_buf"].dtype)

    def grow(self, buf, n, extra, cap):
        """buf holding n + extra rows, the first n kept"""
        return grow_rows(self.o, buf, n, extra, cap)

    def push(self, state, c, rows, pos):
        """-> (the ring's last W - 1 rows | this call's rows, the position of the first); n moves past the rows"""
        o, ring, n, T = self.o, state["ring_buf"], state["n"], rows.shape[0]
        W_CAP, m = int(ring.shape[0]), min(n, c.window - 1)
        keys = o.concat([ring[(o.arange_like(m, pos) + (n - m)) % W_CAP], rows], 0) if m > 0 else rows
        last = min(T, W_CAP)
        idx = (o.arange_like(last, pos) + (n + T - last)) % W_CAP
        state["_rec"] = (n, idx, ring[idx], None, None, rows, None, None, W_CAP, c.ratio) if T <= RECORD_ROWS else None      # indexing copies
        ring[idx] = rows[T - last:]
        state["n"] = n + T
        return keys, n - m

    def opened(self, state, c, pos):
        r0 = (state["n"] - pos.shape[0]) % c.ratio
        return state["kvc_buf"][:r0], state["sc_buf"][:r0]

    def entries(self, blocks, starts, c):
        kvc, sc = blocks
        return self.pool_compress(kvc, sc + self.o.cast(c.cape, "float32"), starts, c)

    def commit(self, state, c, ent, rest, pos, rows):
        o, have, staging = self.o, state["n"] // c.ratio, (state["kvc_buf"], state["sc_buf"])
        if ent is not None:
            state["pool"] = self.grow(state["pool"], state["np"], have - state["np"], pool_cap_rows(state, c.ratio, 0))
            state["pool"][state["np"]:have] = o.cast(ent, state["pool"].dtype)
            state["np"] = have
        if state["_rec"]:
            state["_rec"] = (*state["_rec"][:3], *(_copy(o, b) for b in staging), state["_rec"][5], *rows, *state["_rec"][8:])
        left = rest[0].shape[0]
        if left:
            for b, r in zip(staging, rest):
                b[:left] = r
        return state["pool"][:state["np"]]

    def whole_chunk(self, pos, window):
        return True

    def chunk(self, q3, keys, kbase, pos, pool, sinks, c, scale):
        return self.prefill(q3, keys, pool, pos, kbase, c.window, c.ratio, scale, sinks)

    def fused(self, q3, keys, kbase, pos, pool, sinks, c, scale):
        o, T, W, npool = self.o, q3.shape[0], c.window, 0 if pool is None else pool.shape[0]
        bounds = self.seg_bounds(q3, T, kbase + keys.shape[0] - T, kbase, W, c.ratio, npool)       # one launch
        if bounds is None:
            i32 = lambda t: o.cast(t, "int32")
            bounds = (i32(o.clip(pos - W + 1 - kbase, 0, None)), i32(pos - kbase + 1),
                      *((i32(o.clip((pos + 1) // c.ratio, None, npool)), o.zeros((T,), "int32", q3)) if npool else (None, None)))
        lo, hi, phi, zeros = bounds
        segs = [(lo, hi, min(W, keys.shape[0]))]
        if npool:                                                   # window and pool rows are different tensors: two segments, one softmax
            segs.append((zeros, phi, npool))
        return self.attend(q3, keys, pool, segs, scale, sinks, c.head_dim)


def attn(k, state, c, q, kv, x, pos, sinks):
    """q [T, H*hd], kv [T, hd] (k = v), x [T, D] -> [T, H*hd] in q's dtype (inverse rope NOT applied)"""
    o, T = k.o, q.shape[0]
    k.open(state, c, q, kv, x, pos)
    if k.device_ok(q, c, pos, T):
        out = device_rows(o, k, state, c, q, q.reshape(T, c.n_head, c.head_dim), kv, x, pos, sinks)
    else:
        out = swa_pool_attn(o, k, state, c, q, kv, x, o.arange_like(T, q) + state["n"], sinks)      # any T, host counters
    return o.cast(out.reshape(T, -1), q.dtype)


def append(k, state, c, kv, pos):
    """write context kv rows [T, hd] at positions pos [T] into the circular ring store without attending (ratio = 0); returns kv"""
    o, T = k.o, int(kv.shape[0])
    open_state(o, state, c, kv)
    if T <= 0:
        return kv
    if k.device_append(state, c, kv, pos):
        return kv
    rows = k.kv_rows(state, kv, c)
    ring = state["ring_buf"]
    w_cap = int(ring.shape[0])
    last = min(T, w_cap)
    p = pos.reshape(-1)[T - last:]
    ring[o.cast(p, "int64") % w_cap] = rows[T - last:]
    state["n"] = int(host_pos(p, -1)) + 1
    state["_rec"] = None
    return kv


def ring_as_ref(o, state, window: int) -> dict:
    """temporary torch-ref view of the live window rows [max(0, n - window), n) stored in a circular ring_buf state (ratio = 0)"""
    rb = state["ring_buf"]
    n = int(state.get("n", 0))
    lo = max(0, n - int(window))
    w_cap = int(rb.shape[0])
    dev = o.device_of(rb)
    if n <= lo:
        empty = o.cast(rb[:0], "float32")
        return {"kv": empty, "pos": o.arange(0, 0, dev), "px": empty, "pool": empty, "n": n}
    kpos = o.arange(lo, n, dev)
    keys = o.cast(rb[o.cast(kpos, "int64") % w_cap], "float32")
    empty = keys[:0]
    return {"kv": keys, "pos": kpos, "px": empty, "pool": empty, "n": n}


def attn_sessions(k, states, c, q, kv, x, pos, sinks, rows=1):
    """`attn` for one decode row of each of N sessions, each over its own ring and pool, in the launches of one; None = the per-session loop: other rows,
    a state not opened yet, stores of two shapes, a capture no eager step of these stores came before"""
    N = len(states)
    if k.sessions_step is None or N < 2 or rows != 1 or q.shape[0] != N or not k.o.is_tensor(pos) or not k.device_ok(q[:1], c, pos[:1], 1):
        return None
    kind = lambda s: (tuple(s["ring_buf"].shape), s["ring_buf"].dtype, s["pool"].dtype, s["_W"], s["_ratio"])
    if any("ring_buf" not in s for s in states) or len({kind(s) for s in states}) != 1 or (states[0]["_W"], states[0]["_ratio"]) != (c.window, c.ratio):
        return None
    pos = pos.reshape(-1)
    ends = [] if k.capturing(q) else [p + 1 for p in host_list(pos)]      # a captured step: the graph's driver makes the room and moves the counters
    for s, end in zip(states, ends):
        _pool_room(k, s, c.ratio, end)
    out = k.sessions_step(states, c, q.reshape(N, c.n_head, c.head_dim), kv, x, pos, sinks)
    if out is None:
        return None
    for s, end in zip(states, ends):
        _moved(s, c.ratio, end)
    return k.o.cast(out.reshape(N, -1), q.dtype)


def _pool_room(k, state, ratio, end):
    """the pool holds the entry a row may close at position end - 1"""
    need = end // ratio + 1 if ratio else 0
    if state["pool"].shape[0] < need:
        state["pool"] = k.grow(state["pool"], state["np"], need - state["np"], pool_cap_rows(state, ratio, 0))


def _moved(state, ratio, end):
    """the host counters after a device step up to position end - 1"""
    state["n"] = end
    if ratio:
        state["np"] = end // ratio
    state["_rec"] = None


def device_rows(o, k, state, c, q, q3, kv, x, pos, sinks):
    """capture-safe decode (T = 1) and verify (T <= 8) rows: ring + staging + pool written and attended by kernels; the host counters move only
    outside a capture"""
    T, ratio = q.shape[0], c.ratio
    captured = k.capturing(q)
    p = k.step_positions(q, state, pos, T)
    if not captured:
        end = host_pos(p, -1) + 1
        _pool_room(k, state, ratio, end)
    rec = [None, None, None]
    if T > 1:                                                       # verify rows keep the overwritten slots for the rewind
        for i, name in enumerate(("_rrec", "_krec", "_srec")):
            if (i and not ratio) or name not in state or state[name].shape[0] < T:
                break
            rec[i] = state[name]
    out = k.device_step(state, c, q3, kv, x, p, rec, sinks)
    if not captured:
        _moved(state, ratio, end)
    return out


def rewind(state, snap, keep: int) -> bool:
    """in-place rewind after a recorded T-row call: back to snap + only the first `keep` rows of that call (the overwritten ring slots and the
    staging rows are restored, the kept rows replayed in place). False when there is no record of the call `snap` was taken before."""
    if "ring_buf" not in state or not state.get("_rec"):
        return False
    n0, idx, old_ring, old_kvc, old_sc, rows, kvc, sc, _, ratio = state["_rec"]
    if int(snap.get("n", n0)) != int(n0) or not 0 <= int(keep) <= int(idx.shape[0]):
        return False                                    # the record describes another call (captured replays do not clear it; prefix reuse passes
    #                                                     {'n': 0} + an absolute keep): the caller restores a mark or replays
    state["ring_buf"][idx] = old_ring
    if keep > 0:
        state["ring_buf"][idx[:keep]] = rows[:keep]
    end = n0 + keep
    if ratio:
        state["kvc_buf"][:], state["sc_buf"][:] = old_kvc, old_sc
        have, left = end // ratio, end % ratio
        if keep > 0 and left > 0:
            if have == n0 // ratio:
                at = n0 % ratio
                state["kvc_buf"][at:at + keep], state["sc_buf"][at:at + keep] = kvc[:keep], sc[:keep]
            else:
                state["kvc_buf"][:left], state["sc_buf"][:left] = kvc[keep - left:keep], sc[keep - left:keep]
        state["np"] = have
    state["n"] = end
    state["_rec"] = None
    return True


def _copy(o, a):
    """an owned copy (a one-part concat allocates)"""
    return o.concat([a], 0)


class RingPoolKind(StateKind):
    """SWA circular ring + compressor pool node: kyojin_core.spec.state_iface kind (in-place buffer preservation for captured graphs)"""
    name = "swa_ring_pool"

    def __init__(self, ops: str):
        self.ops = ops

    @property
    def o(self):
        return get_ops(self.ops)

    def matches(self, state):
        return isinstance(state, dict) and "ring_buf" in state and "np" in state

    def _pool_back(self, state, used) -> None:
        n = int(used.shape[0])
        if state["pool"].shape[0] < n:
            state["pool"] = grow_rows(self.o, state["pool"], 0, n)
        state["pool"][:n] = used

    def snapshot(self, state):
        snap = {"n": int(state["n"]), "np": int(state["np"]), "ring_buf": _copy(self.o, state["ring_buf"])}
        if int(state["np"]) > 0 and "pool" in state:
            snap["pool_used"] = _copy(self.o, state["pool"][:int(state["np"])])
        if "kvc_buf" in state:
            snap["kvc_buf"], snap["sc_buf"] = _copy(self.o, state["kvc_buf"]), _copy(self.o, state["sc_buf"])
        return snap

    def snapshot_light(self, state):
        return {"n": int(state["n"]), "np": int(state["np"]), "_light": True}

    def prefix_snapshot(self, state):
        """prompt-end mark (state_iface.mark_prefix): the kernel path writes ring_buf / kvc_buf / sc_buf IN PLACE (decode, verify and prefill), so a
        shallow 'refs' copy would see the rows written after the mark (the ring holds window + 16 rows: 17 decoded rows already overwrite the
        marked window). Owned copies of the ring, the compressor staging and the pool rows in use; read-only (shared by the prompt-end and lead
        marks)."""
        if "ring_buf" not in state:
            return None
        return dict(self.snapshot(state), _W=state.get("_W"), _ratio=state.get("_ratio"))

    def prefix_restore(self, state, snap):
        """copies the mark back IN PLACE when the slot holds same-shape buffers (captured graphs keep their pointers), else allocates them
        (state_iface.clone_prefix into a fresh session); never adopts the snapshot's arrays (it stays read-only for the next restore)"""
        if not isinstance(snap, dict) or "ring_buf" not in snap:
            return False
        o, rb = self.o, snap["ring_buf"]
        for name in ("ring_buf", "kvc_buf", "sc_buf"):
            if name not in snap:
                continue
            a = snap[name]
            if name in state and state[name].shape == a.shape and state[name].dtype == a.dtype:
                state[name][:] = a
            else:
                state[name] = _copy(o, a)
        if "kvc_buf" in snap and "ent_buf" not in state:
            state["ent_buf"] = o.zeros((rb.shape[1],), "float32", rb)     # per-step scratch of the compressor kernels
        used = int(snap["np"])
        if "pool" not in state:
            ratio = int(snap.get("_ratio") or 0)
            state["pool"] = o.zeros((max(used, pool_cap_rows(state, ratio, 256) if ratio else 1), rb.shape[1]), rb.dtype, rb)
        if used > 0:
            self._pool_back(state, snap["pool_used"])
        for name in ("_W", "_ratio"):
            if snap.get(name) is not None:
                state[name] = snap[name]
        state["n"], state["np"], state["_rec"] = int(snap["n"]), used, None
        return True

    def restore(self, state, snap):
        if not (isinstance(snap, dict) and "ring_buf" in snap):
            self.reset(state)
            return
        state["ring_buf"][:] = snap["ring_buf"]
        if "pool_used" in snap and "pool" in state:
            self._pool_back(state, snap["pool_used"])
        if "kvc_buf" in snap and "kvc_buf" in state:
            state["kvc_buf"][:], state["sc_buf"][:] = snap["kvc_buf"], snap["sc_buf"]
        state["n"], state["np"], state["_rec"] = int(snap["n"]), int(snap["np"]), None

    def reset(self, state):
        state["n"] = state["np"] = 0
        state["_rec"] = None
        state["ring_buf"][:] = 0
        if "kvc_buf" in state:
            state["kvc_buf"][:] = 0
            state["sc_buf"][:] = 0
        return True

    def arm(self, state, rows):
        """the record buffers of a device verify step of up to `rows` rows (before a capture)"""
        if "ring_buf" not in state:
            return False
        for name, src in self._records(state, int(rows)):
            state[name] = self.o.zeros((int(rows), src.shape[1]), src.dtype, src)
        return True

    def arm_bytes(self, state, rows):
        """what arm(state, rows) allocates now"""
        rb = state.get("ring_buf")
        if not hasattr(rb, "nbytes"):
            return 0
        return len(list(self._records(state, int(rows)))) * int(rows) * (int(rb.nbytes) // int(rb.shape[0]))

    def _records(self, state, rows: int):
        """(record name, the array whose rows it keeps) of the records still missing"""
        missing = lambda name: name not in state or state[name].shape[0] < rows
        if missing("_rrec"):
            yield "_rrec", state["ring_buf"]
        if int(state.get("_ratio") or 0) > 0 and missing("_krec"):
            yield "_krec", state["kvc_buf"]
            yield "_srec", state["sc_buf"]

    def rewind_rows(self, state, snap, keep, rows):
        """a device step of `rows` rows (it records into _rrec / _krec / _srec, no host record)"""
        n0, keep = int(snap["n"]), int(keep)
        rows = int(rows) if rows is not None else 0
        ratio = int(state.get("_ratio") or 0)
        if not (rows > 0 and keep >= rows):
            if not (rows > 0 and "_rrec" in state and state["_rrec"].shape[0] >= rows):
                return self.rewind(state, snap, keep)
            W_CAP = int(state["ring_buf"].shape[0])
            for j in range(rows - 1, keep - 1, -1):
                state["ring_buf"][(n0 + j) % W_CAP] = state["_rrec"][j]
            if ratio and "_krec" in state and "_srec" in state:
                for j in range(rows - 1, keep - 1, -1):
                    slot = (n0 + j) % ratio
                    state["kvc_buf"][slot], state["sc_buf"][slot] = state["_krec"][j], state["_srec"][j]
            state["_rec"] = None
        state["n"] = n0 + keep
        if ratio:
            state["np"] = (n0 + keep) // ratio
        return True

    def rewind(self, state, snap, keep):
        if keep <= 0:
            if snap.get("_light"):
                return False
            self.restore(state, snap)
            return True
        return rewind(state, snap, keep)
