# SPDX-License-Identifier: MIT
"""Position-indexed short-conv ring state [16, n_chan] fp32 (rows p % 16; rollback = reset the position counters): the bookkeeping of the
device short_conv (graph/device_blocks) and of the taps layout every backend computes with. `lib` = the device array library."""
from __future__ import annotations

from kyojin_core.graph.poshint import host_list


def conv_taps(taps, k: int, C: int):
    """short_conv taps in the [C, k] layout every backend and kernel computes with (column j = tap on x[t - k + 1 + j]): the HF conv1d layout
    [C, 1, k] (safetensors packs) -> [C, k]; the [k, C] layout (newest tap first) -> flipped and transposed; [C, k] (GGUF packs) unchanged."""
    if taps.ndim == 3 and taps.shape[1] == 1:
        taps = taps[:, 0, :]
    if taps.shape == (k, C) and C != k:
        taps = taps.flip(0).T.contiguous() if hasattr(taps, "flip") else taps[::-1].T      # a strided view where the library has one
    return taps


def ensure_ring(lib, state, device):
    if "ring" not in state:
        state["ring"] = lib.zeros(16, state["spec"]["channels"], device=device)
        state["p"] = {}


def claim_rows(lib, state, off, T: int, cur_pos, device, *, device_pos: bool, capturing: bool):
    """reserve the positions of T rows for the ring offset `off` -> (host position, device position [1] or None). device_pos: the launch reads
    cur_pos itself (host position returned as 0; the host mirror is left alone while a capture records)."""
    ensure_ring(lib, state, device)
    pn = state["p"]
    if device_pos:
        if not capturing:
            pn[off] = int(cur_pos.reshape(-1)[0]) + T
        return 0, cur_pos.reshape(-1)[:1]
    p = pn.get(off, 0)
    pn[off] = p + T
    return p, None


def pos_tensor(lib, state, off, p, device):
    """device int32 [1] holding the host position p, one per ring offset (a launch reads it; capture-safe once allocated)"""
    pos = state.setdefault("pos", {})
    if off not in pos:
        pos[off] = lib.zeros(1, dtype=lib.int32, device=device)
    pos[off].fill_(p)
    return pos[off]


def ring_history(lib, ring, channels, off, C, p, k, device):
    """the k - 1 rows before position p of channels [off, off + C) as a [k - 1, channels] history (zeros for positions before the sequence start)"""
    hist = lib.zeros(k - 1, channels, device=device)
    idx = lib.tensor([(p - k + 1 + i) % 16 for i in range(k - 1)], device=device)
    hist[:, off:off + C] = ring[idx, off:off + C] if p > 0 else 0
    if 0 < p < k - 1:                                           # fewer than k-1 rows before: the missing positions are zeros, not ring slots
        hist[:k - 1 - p, off:off + C] = 0
    return hist


def ring_store(lib, ring, x, off, C, p, device):
    """write the last min(T, 16) rows of x (positions p .. p + T - 1) into the ring"""
    T = x.shape[0]
    n = min(T, 16)
    ring[lib.tensor([(p + T - n + i) % 16 for i in range(n)], device=device), off:off + C] = x[-n:].float()


def tap_marks(state, x, off, C, p, k):
    """before the rows x [T, C] of positions p .. p + T - 1 are written: the ring as it stands after each prefix mark inside them (the k - 1 rows before the
    mark, all a reader at the mark looks at), one per mark for every stream of the state (spec/state_iface: tap_rows asks, st["_at"] holds)"""
    ring, T = state["ring"], x.shape[0]
    for m in state.get("_tap_req") or ():
        if not p < m <= p + T:
            continue
        at = state.setdefault("_at", {}).setdefault(m, {})
        if not at:
            at.update(ring=ring.new_zeros(ring.shape), p={})
        dst, a = at["ring"], max(0, m - k + 1)
        while a < m:                                                     # runs that cross neither the ring's end nor the first new row
            b = min(m, (a // 16 + 1) * 16, p if a < p else m)
            dst[a % 16:a % 16 + b - a, off:off + C] = ring[a % 16:a % 16 + b - a, off:off + C] if a < p else x[a - p:b - p]
            a = b
        at["p"][off] = m


def ring_from_history(lib, state, pos0: int, device):
    """the reference layout state['hist'] [k - 1, channels] (positions pos0 - k + 1 .. pos0 - 1) -> the ring; no-op while the ring is the live copy"""
    if "ring" not in state:
        hist = state.pop("hist", None)
        ring = lib.zeros(16, int(state["spec"]["channels"]), device=device, dtype=lib.float32)
        if hist is not None:
            for i in range(hist.shape[0]):
                p = pos0 - hist.shape[0] + i
                if p >= 0:
                    ring[p % 16] = hist[i]
        state["ring"] = ring
    state.setdefault("p", {})
    return state["ring"]


def history_from_ring(lib, state, pos0: int, k: int = 4):
    """ring -> state['hist'] for a reader of the reference layout; pos0 = the next position"""
    if "ring" not in state:
        return
    ring = state.pop("ring")
    zero = lib.zeros(ring.shape[1], device=ring.device)
    state["hist"] = lib.stack([ring[(pos0 - k + 1 + i) % 16] if pos0 - k + 1 + i >= 0 else zero for i in range(k - 1)], 0).contiguous()


def batch_ring_table(lib, states, off, pos, device, capturing, rows: int = 1):
    """N sessions' rings as ONE launch operand -> (ring of session 0, int64 table of each ring's address + off), or None (the per-session loop): a ring
    not allocated yet / table not built under capture, or rings of unequal layout. The table is cached in the first session's own state (lives as long
    as any capture that reads it; no eviction, one entry per row group it leads). Outside a capture, also advances every session's host position."""
    if any("ring" not in st for st in states):
        if capturing:
            return None
        for st in states:
            ensure_ring(lib, st, device)
    rings = [st["ring"] for st in states]
    r0 = rings[0]
    if any(r.shape != r0.shape or r.dtype != lib.float32 or not r.is_contiguous() or r.device != r0.device for r in rings):
        return None
    key = (off,) + tuple(r.data_ptr() for r in rings)
    cache = states[0].setdefault("_ptab", {})
    ptrs = cache.get(key)
    if ptrs is None:
        if capturing:
            return None
        # sent without waiting: a pass that a session joined or left misses in every convolution, and a blocking copy drained the card's queue each time
        ptrs = cache[key] = lib.tensor([p + off * r0.element_size() for p in key[1:]], dtype=lib.int64).to(device, non_blocking=True)
    if not capturing:                                                    # host position counters, as short_conv keeps them (the pass read them once: a read here drained the queue in every convolution)
        ps = host_list(pos)
        step = rows if len(ps) == len(states) * rows else 1
        for i, st in enumerate(states):
            st.setdefault("p", {})[off] = int(ps[i * step]) + rows
    return r0, ptrs
