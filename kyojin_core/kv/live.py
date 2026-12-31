"""KV rows allocated by LIVE length (grow on demand), shared by every backend whose attention state is a preallocated [heads, cap, head_dim] buffer.

A static cap makes decode attention cost and VRAM scale with the cap instead of the filled length (Qwen 27B CUDA: OOM at 64K, decode 38.7 -> 27.7 tok/s at 8K because sdpa ran
over the whole power-of-two cap). Policy: cap = the need rounded UP to a page, with at most `slack` (12.5 %) extra rows, so the graph / kernel only ever sees ~ the filled
length; the number of distinct caps (= CUDA graph recaptures) stays logarithmic in the length.

    cap = live_cap(need, cur)                    # new capacity (never below `need`, never below `cur` unless shrink=True)
    grown = ensure_rows(state, ("kk", "vv"), need, n_live)   # reallocates the buffers on axis 1, copies the n_live live rows, True when it did
    kv_bytes(n_kv, cap, head_dim, ...)           # for budgeting

Constants: PAGE (rows, 256), SLACK (0.125), FLOOR (first allocation, 256), PAST_CTX (rows a verify writes past the context, 16)."""
from __future__ import annotations

from kyojin_core.graph.mla_ops import regrown, round_up
from kyojin_core.graph.ops import ops_of

PAGE = 256
SLACK = 0.125
FLOOR = 256
PAST_CTX = 16


def page_ceil(n: int, page: int = PAGE) -> int: return round_up(n, int(page))  # `n` rounded up to whole `page`-row pages


def live_cap(need: int, cur: int = 0, *, floor: int = None, page: int = None, slack: float = None) -> int:
    """capacity for `need` live rows: page-rounded, <= need * (1 + slack) + page, >= need. cur = current capacity (kept when it already fits)."""
    need = max(int(need), 1)
    if cur >= need:
        return int(cur)
    page = int(page or PAGE)
    slack = SLACK if slack is None else slack
    floor = int(FLOOR if floor is None else floor)
    want = max(need, int(floor))
    step = page * max(1, int(want * slack) // page)                    # grow in steps of ~slack x the length, in whole pages
    return ((want + step - 1) // step) * step


def lane_cap(need: int, cur: int = 0, ctx: int | None = None) -> int:
    """live_cap of a session served with `ctx` positions (state["max_ctx"], None = unknown): the slack stops at the context + PAST_CTX rows, in whole pages; a need
    past that still gets its rows. The one rule of the allocations and of the admission that bills them"""
    cap = live_cap(need, cur)
    return min(cap, page_ceil(max(int(need), int(ctx) + PAST_CTX), PAGE)) if ctx and cur < need else cap


def ensure_rows(state: dict, keys, need: int, n_live: int, *, axis: int = 1, cap_fn=None) -> bool:
    """make every buffer state[k] hold >= need rows on `axis`; returns True when they were reallocated (the live rows [0, n_live) are copied, the old buffers are dropped).
    All of them or none: an allocation that fails leaves the store as it was, because the kernels address every buffer with the capacity of the first.
    cap_fn(need, cur): another policy than lane_cap at the state's max_ctx"""
    keys = tuple(dict.fromkeys((*keys, *state.get("_kvx", ()))))       # _kvx: rows that grow with the KV (packed scales)
    cur = 0 if state.get(keys[0]) is None else min(state[k].shape[axis] for k in keys if state.get(k) is not None)
    if cur and cur >= need:
        return False
    cap = cap_fn(need, cur) if cap_fn else lane_cap(need, cur, state.get("max_ctx"))
    pg = state.get("_kvpage")                                          # a paged store (kv/qc_static.py) keeps whole pages
    if pg:
        cap = page_ceil(cap, pg)
    for k in keys:
        if state.get(k) is None:
            raise KeyError(f"{k}: shape unknown, allocate the first buffer by hand")
    state.update({k: regrown(ops_of(state[k]), state[k], cap, n_live, axis) for k in keys})
    return True


def copy_rows(dst, src, n: int, axis: int = 1) -> None:
    """copy the first n rows of `src` into the leading rows of `dst` on `axis`, in place (dst keeps its storage)"""
    if n <= 0:
        return
    d, s = dst.narrow(axis, 0, n), src.narrow(axis, 0, n)
    if axis > 0 and getattr(dst, "device", None) != getattr(src, "device", None) and not getattr(d, "is_contiguous", lambda: True)():
        import itertools
        for idx in itertools.product(*(range(k) for k in d.shape[:axis])):
            d[idx].copy_(s[idx])
        return
    d.copy_(s)


def kv_bytes(n_kv: int, cap: int, head_dim: int, itemsize: int = 2, tensors: int = 2) -> int:
    return n_kv * cap * head_dim * itemsize * tensors
