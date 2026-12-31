"""Start-up context fit: a server never silently serves without its graph decoder.

When the graph warm-up runs out of memory at the requested context, the engine finds the largest context that warms (fit_ctx, on the serving
thread) and reports it; startup_decision then refuses an explicit -c that does not fit (naming the -c that does), clamps a defaulted -c with
one log line, and refuses any other failed warm-up."""
from __future__ import annotations


from kyojin_core.engine.lanes import is_oom as _is_oom  # one OOM rule

from kyojin_core.engine import runtime_iface
from kyojin_core.engine.kv_budget import GIB as GB, fmt_gib, remaining_bytes   # one GiB constant, display and free-minus-deductions rule


def fit_ctx(attempt, ctx: int, step: int = 1024, lo: int = 1024, log=None):
    """largest multiple of `step` in [lo, ctx) for which attempt(n) succeeds (the engine warmed at n); None when even `lo` does not fit.
    attempt(n) raises an OOM when n does not fit (any other exception propagates). On return the engine is warmed at the result (attempt is
    re-run when the last try was another size)."""
    hi = (ctx - 1) // step * step                                     # the largest candidate below the context that failed
    if hi < lo:
        return None

    def ok(n):
        try:
            attempt(n)
        except Exception as exc:                                      # noqa: BLE001
            if not _is_oom(exc):
                raise
            if log:
                log(f"ctx fit: {n} does not fit")
            return False
        if log:
            log(f"ctx fit: {n} warms")
        return True
    if not ok(lo):
        return None
    good = last = lo
    a, b = lo // step + 1, hi // step                                 # binary search in units of `step`
    while a <= b:
        mid = (a + b) // 2
        if ok(mid * step):
            good = last = mid * step
            a = mid + 1
        else:
            last = None
            b = mid - 1
    if last != good:
        attempt(good)
    return good




def need_gb(points, ctx: int):
    """the memory a context would take after warm-up, from (ctx, allocated bytes) of the sizes that warmed (linear in ctx); None with < 2 points"""
    pts = sorted({c: b for c, b in points if b is not None}.items())
    if len(pts) < 2 or pts[-1][0] == pts[0][0]:
        return None
    (c0, b0), (c1, b1) = pts[0], pts[-1]
    return (b1 + (b1 - b0) / (c1 - c0) * (ctx - c1)) / GB


def startup_decision(rep, *, explicit: bool):
    """(serve, message) for the engine's warm-up report (None = warmed at the requested context)"""
    if rep is None:
        return True, None
    what = f"graph warm-up failed at ctx {rep['ctx']} ({rep['error']})"
    fit = rep.get("fit")
    if rep.get("oom") and fit:
        need, free = rep.get("need_gb"), rep.get("free_gb")
        mem = (f"needs ~{need:.1f} GB, {free:.1f} GB free after load" if need is not None and free is not None
               else f"{free:.1f} GB free after load" if free is not None else "out of memory")
        took = f"; fit search: {rep['tries']} warm-ups, {rep['search_s']:.0f} s" if rep.get("search_s") is not None else ""
        if explicit:
            return False, f"-c {rep['ctx']} does not fit this device ({mem}); use -c <= {fit}{took}"
        return True, f"default ctx {rep['ctx']} does not fit this device ({mem}): clamped to ctx {fit} (pass -c to choose){took}"
    if rep.get("oom"):
        return False, f"{what}: not even ctx {rep.get('lo', 1024)} fits; refusing to serve without the graph decoder"
    return False, f"{what}; refusing to serve without the graph decoder"


def kv_row_bytes(state) -> float:
    """bytes one more context token takes in a session state: the row-growing attention buffers (kv/live.ensure_rows: kk / vv + the packed
    _kvx rows) of every layer; 0 when the state has none (pure recurrent / not allocated yet)"""
    return runtime_iface.kv_row_bytes(state)


def kv_rows_held(state) -> int:
    """context rows the session's row-growing attention buffers hold now (kv/live.ensure_rows capacity; 0 when none)"""
    return runtime_iface.kv_rows_held(state)


def reserve_bytes() -> float:
    """memory the start-up fit keeps free beyond the KV: the prefill transients and the buffers created on the first request (lm_head, scratch);
    1 GiB"""
    return float(GB)


def kv_fits(states: dict, cfg: dict, ctx: int, users=None, free=None, log=print, backend: str = "cuda"):
    """engine/ctx_plan.apply_gate_format's fit test on a torch runtime BEFORE the engine allocates its states (the stores read their format
    env then): fits(fmt) -> bool / None for `ctx` tokens x `users` sequences (None: 1) under the modeled state cost (ctx_plan.fits).
    room = free device memory - the device-bound pack bytes not yet allocated (lazy weights: weights/residency.PACK_DEVICE_BYTES minus what
    the allocator holds) - reserve_bytes(). free: bytes (tests), else server/slots.free_bytes(); unknown -> every fits() is None (fp16 kept).
    The context itself is still planned on the measured memory after the warm-up (ctx_plan.after_load)."""
    from kyojin_core.engine import ctx_plan as CP
    from kyojin_core.graph import block_exp
    if free is None:
        from kyojin_core.server.slots import free_bytes
        free = free_bytes()
    room = None
    if free is not None:
        from kyojin_core.weights import residency
        held = runtime_iface.device_allocated_bytes()
        owed = max(0, int(residency.PACK_DEVICE_BYTES or 0) - held)
        room = remaining_bytes(free, owed, reserve_bytes())
        c = CP.state_cost(states, cfg, "fp16", window_ctx=int(ctx))            # a torch runtime: windowed latent stores slide
        log(f"kv fit: room {fmt_gib(room)} GB (free {fmt_gib(free)} - weights to come {fmt_gib(owed)} - reserve), fp16 "
            f"{fmt_gib(max(1, int(users or 1)) * (c.per_token * int(ctx) + c.fixed))} GB for {int(ctx)} x {max(1, int(users or 1))}")
    return lambda fmt: CP.fits(states, cfg, room, fmt, int(ctx), int(users or 1), window_ctx=int(ctx), backend=backend)


def plan_copies(states: dict, cfg: dict, ctx: int, users, fmt: str, free=None, log=print, backend: str = "cuda") -> int:
    """what derived decode copies (graph/block_exp) leave free for the KV, under the format it is served in: `fmt` when it is a planned one, else
    ('explicit', 'engine-default') each store in the format the env asks for. The stores grow with the live rows, so only a plan the device can hold is reserved: one it cannot hold at all is bounded at run time
    by admission (kept sessions parked to host RAM), and the copies keep their own headroom."""
    from kyojin_core.engine import ctx_plan as CP
    from kyojin_core.graph import block_exp
    if free is None:
        from kyojin_core.server.slots import free_bytes
        free = free_bytes()
    block_exp.KV_PLANNED = 0
    if free is None or not states:
        return 0
    from kyojin_core.weights import residency
    room = remaining_bytes(free, max(0, int(residency.PACK_DEVICE_BYTES or 0) - runtime_iface.device_allocated_bytes()), reserve_bytes())
    if fmt in CP.FORMATS:
        c = CP.state_cost(states, cfg, fmt, window_ctx=int(ctx), backend=backend)
        need = int(max(1, int(users or 1)) * (c.per_token * int(ctx) + c.fixed))
    else:
        need = CP.served_bytes(states, cfg, int(ctx), users, window_ctx=int(ctx), backend=backend)
    if need <= room:
        block_exp.KV_PLANNED = need
    else:
        log(f"kv fit: {fmt_gib(need)} GB planned, {fmt_gib(room)} GB of room: the KV is bounded by admission, decode copies keep their own headroom")
    return block_exp.KV_PLANNED
