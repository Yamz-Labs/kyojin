"""KV of a sliding-window layer in a pool of several sessions: position-indexed rows {kk, vv, n} by live length (kv/live), as a full layer, and the
ring of engine/kv_ring only once a session needs its size. A ring is window + 1024 rows from the first token: 100 short sessions held 100 rings.
Row = position in both stores while position < the ring's rows, so the change of store is a growth. The live store never holds more rows than the
window: a request that passes it takes the ring from its first token (plan), and a ring never has the shape of the store it replaces (the shape is
what a captured graph is keyed on)."""
from __future__ import annotations

from kyojin_core.kv.live import ensure_rows, live_cap


VERIFY_ROWS = 32                                    # a request's stores reach past its last token by the rows a draft verify writes


def ring_rows(window: int) -> int:
    from kyojin_core.engine.kv_ring import static_kv_cap
    return static_kv_cap(0, window, True)


def live_rows(window: int, need: int) -> int:
    """rows of the live store for `need` positions, 0 = only the ring takes them"""
    return min(live_cap(need), int(window)) if need <= window else 0


def plan(states, need: int) -> None:
    """the rows the request of a fresh session will reach: its window layers are allocated for them once, not grown slice by slice"""
    for st in states.values():
        if isinstance(st, dict) and st.get("_win_rows") and "kk" not in st:
            st["_win_rows"] = max(1, int(need))


def window_of(state) -> int:
    """the window of a live store; 0 = a ring, a full layer or no store"""
    if "kk" not in state or state.get("_ring"):
        return 0
    return int(state.get("_ring_win") or (state.get("spec") or {}).get("window") or 0)


def grow(state, need: int, n: int) -> None:
    """a live store with room for `need` positions, its first n rows kept: more rows, or the ring"""
    window = window_of(state)
    rows = live_rows(window, need)
    ensure_rows(state, ("kk", "vv"), rows or ring_rows(window), n, cap_fn=lambda nd, cur: nd)
    if not rows:
        state["_ring"], state["_ring_win"] = ring_rows(window), window


def rows_of(window: int, need: int) -> int:
    """rows a window layer takes for a request of `need` positions (plan's: + VERIFY_ROWS): the live store, or the whole ring past the window"""
    return live_rows(window, need + VERIFY_ROWS) or ring_rows(window)


def held(state) -> tuple:
    """(bytes per row, rows held, window) of a window layer that started live; (0, 0, 0) for any other state (a full layer included)"""
    if not state.get("_win_rows") or "kk" not in state:
        return 0.0, 0, 0
    kk, vv, window = state["kk"], state["vv"], int(state.get("_ring_win") or (state.get("spec") or {}).get("window") or 0)
    if not window:
        return 0.0, 0, 0
    rows = int(kk.shape[1])
    return (int(kk.nbytes) + int(vv.nbytes)) / max(1, rows), rows, window


def ring_bytes(states) -> dict:
    """{(window, starts live): bytes per row} of the window layers of a session: what a mark that copies their rows costs (marked_rows)"""
    out = {}
    for st in states.values():
        if not isinstance(st, dict) or not hasattr(st.get("kk"), "nbytes"):
            continue
        per, rows, window = held(st)
        if not rows and st.get("_ring"):
            per, window = (int(st["kk"].nbytes) + int(st["vv"].nbytes)) / max(1, int(st["kk"].shape[1])), int(st.get("_ring_win") or st["_ring"])
        if window:
            key = window, bool(rows)
            out[key] = out.get(key, 0.0) + per
    return out


def marked_rows(window: int, live: bool, need: int, at: int) -> int:
    """rows a mark at position `at` copies of a window layer: its window; none of a layer that stays on the live store (row = position, a counter is enough)"""
    return 0 if live and rows_of(window, need) != ring_rows(window) else min(int(at), int(window))
