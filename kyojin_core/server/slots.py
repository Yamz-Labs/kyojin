# SPDX-License-Identifier: MIT
"""Session count from free memory, shared by every model and backend (HIP / CUDA / MLX).

The per-session cost is MEASURED, not read from a per-model table: a probe session prefills two short prompts and the drop of free memory
gives fixed + slope x tokens (KV rows, rings and recurrent state all included, whatever the attention type). The cost at the serving context
is then fixed + slope x ctx, and slots = (free - margin) // cost, clamped to [1, cap].

The rule over the measured cost is engine/kv_budget.plan_slots; this module measures. --slots still forces a value."""
from __future__ import annotations

from kyojin_core._meminfo import read_meminfo
from kyojin_core.engine import ctx_plan, kv_budget, runtime_iface
from kyojin_core.engine.startup import probe_lengths as _probe_lengths

GIB = 2 ** 30
CAP = 4                                                                # default session cap: a card with its own memory
# an accelerator that shares the host's RAM has room for more sessions, and one batched step over 8 costs far less than twice a step over 4
# (agentic 10 / 32 users: aggregate +20-30 %, TTFT halved, each user's decode slower)
CAP_SHARED = 8


def plan_slots(free, fixed: float, slope: float, ctx: int, cap: int = CAP) -> int:
    """kv_budget.plan_slots over a measured session (fixed + slope x ctx). The free reading already holds the prefill buffers the probe left, so no
    transient is taken off, and the margin is 10 % (>= 2 GiB). Unknown free memory or an unmeasurable cost -> 1."""
    return kv_budget.plan_slots(None, free or None, fixed + slope * ctx, cap=cap, transient=0, margin=max(2 * GIB, int(0.10 * (free or 0))))


def free_bytes(device=None) -> int | None:
    """free device memory in bytes: accelerator device (unified-memory APUs report what the allocator can still get), else MemAvailable (Linux), else unified memory / None"""
    free = runtime_iface.accel_free_bytes(device)
    if free is not None:
        return free
    avail = read_meminfo().get("MemAvailable")
    return avail if avail is not None else runtime_iface.unified_free_bytes()


def measure_session(prefill, close, free, n1: int = 1024, n2: int = 2048) -> tuple[float, float]:
    """(fixed_bytes, bytes_per_token) of one session. prefill(n) opens a probe session and feeds n tokens (returns its handle); close(h) frees it;
    free() reads free memory. Runs a 1-token warmup first to settle lazy weights/caches, samples a fresh baseline before each probe, and always
    closes handles on exception. A probe that cannot be measured (free memory did not drop) returns (0, 0): the caller then keeps one slot."""
    if n2 <= n1:
        return 0.0, 0.0
    hw = prefill(1)
    try:
        pass
    finally:
        close(hw)
    f0a = free()
    h1 = prefill(n1)
    try:
        f1 = free()
    finally:
        close(h1)
    f0b = free()
    h2 = prefill(n2)
    try:
        f2 = free()
    finally:
        close(h2)
    if None in (f0a, f1, f0b, f2):
        return 0.0, 0.0
    d1, d2 = max(0, f0a - f1), max(0, f0b - f2)
    slope = max(0.0, (d2 - d1) / float(n2 - n1))
    fixed = max(0.0, d1 - slope * n1)
    return fixed, slope


def _backend_device(backend):
    """Best-effort torch device string/object from a backend without triggering Backend.device's global device.get()."""
    for d in (backend.dev, vars(backend).get("device")):
        if isinstance(d, (str, int)) or type(d).__name__ == "device":
            return d
    return None


def auto_slots(pk, ctx: int, log=print, cfg: dict | None = None) -> int:
    """default slot count for a loaded pack: CAP at most (CAP_SHARED on a shared-memory accelerator), 1 if the probe fails.
    A measured session is never counted below the state model the KV format was chosen by (engine/ctx_plan.served_bytes over `cfg`): the
    second probe length reuses what the first one left in the allocator, so the slope can read several times too low"""
    lens = _probe_lengths(int(ctx))
    if lens is None:
        return 1
    n1, n2 = lens
    dev = _backend_device(pk.backend)

    def _flush():
        try:
            import gc
            gc.collect()
            runtime_iface.empty_cache(dev, sync=True)
        except Exception:                                              # noqa: BLE001
            pass

    pool = None
    try:
        from kyojin_core.graph.sessions import SessionPool
        pool = SessionPool(pk.graph, pk.backend, pk.weights, pk.new_state, max_ctx=ctx, max_sessions=2)
        ids = [1] * n2

        def prefill(n):
            sid = pool.open()
            try:
                pool.prefill(sid, ids[:n])
            except Exception:
                pool.close(sid)
                raise
            _flush()
            return sid

        def close(sid):
            pool.close(sid)
            _flush()

        _free = lambda: free_bytes(dev)
        fixed, slope = measure_session(prefill, close, _free, n1=n1, n2=n2)
        free = _free()
        need = fixed + slope * ctx
        if need > 0:                                                   # 0 = unmeasurable: stays one slot
            need = max(need, ctx_plan.served_bytes(pk.graph.states, cfg or {}, ctx, window_ctx=ctx))
        n = plan_slots(free, need, 0.0, ctx, cap=CAP_SHARED if runtime_iface.accel_shares_host_memory(dev) else CAP)
        log(f"auto slots: free {0 if free is None else free / GIB:.1f} GiB, session {fixed / GIB:.2f} GiB + {slope * 1000 / GIB:.3f} GiB/1K tokens "
            f"measured, {need / GIB:.2f} GiB at ctx {ctx} -> {n}")
        return n
    except Exception as e:                                             # noqa: BLE001
        log(f"auto slots: probe failed ({type(e).__name__}: {e}) -> 1")
        return 1
    finally:
        if pool is not None:
            for sid in list(pool.sess):
                try:
                    pool.close(sid)
                except Exception:                                      # noqa: BLE001
                    pass
            _flush()
