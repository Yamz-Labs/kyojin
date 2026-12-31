# SPDX-License-Identifier: MIT
"""Load-time memory probes, state accounting and drafter warm-up, written once over `engine.runtime_iface.BackendRuntime` (`rt`)."""
from __future__ import annotations

import math

from kyojin_core import arrays
from kyojin_core.spec.state_iface import snapshot_states


def state_bytes_by_key(rt, states, seen=None) -> dict:
    """{'state name' or 'state name.attr/key': bytes} of the backend arrays reachable from `states` (dict / list / tuple / object attributes),
    every array counted once (by id) over the whole walk, so a slab shared by a snapshot and the live state is not double counted."""
    out: dict = {}
    for name, a in arrays.leaves(states or {}, rt.owns_array, max_depth=6, seen=seen):
        out[name] = out.get(name, 0) + int(a.nbytes)
    return out


def vocab_cfg(graph, cfg) -> dict | None:
    """what the probes read the vocabulary size from: the graph's own output head (an engine may be built without a pack config), else `cfg`"""
    v = [int(n.params["vocab"]) for n in getattr(graph, "nodes", None) or () if n.params.get("vocab")]
    return {"vocab_size": min(v)} if v else cfg


def measure_prefill_transient(rt, st, cfg, rows: int, *, probe_piece_cap: int, probe_ids_fn, measure_peaks_fn, probe_need_fn,
                              log_fn) -> int | None:
    """Peak memory above the loaded state for one prefill piece of `rows` rows on a throwaway state (None when it cannot run)."""
    try:
        cap = min(int(rows), probe_piece_cap)

        def run_rows(n):
            tmp = st.rebuild()
            rt.materialize(tmp.prefill(probe_ids_fn(cfg, n)))
            del tmp

        sizes = (cap, 2 * cap) if cap < int(rows) else (cap,)
        _, deltas = measure_peaks_fn(sizes, run_rows)
        return probe_need_fn(deltas[0], deltas[1], cap, int(rows), safety=1.0) if len(deltas) == 2 else deltas[0]
    except Exception as exc:                                           # noqa: BLE001
        log_fn(f"engine: prefill transient probe failed ({type(exc).__name__}: {exc}); static guess")
        return None


def probe_memory(rt, st, cfg, piece: int, slots, *, probe_skip_fn, probe_piece_fn, probe_budget_s_fn, probe_clock_cls,
                 probe_budget_exc_cls, probe_ids_fn, log_fn) -> tuple | None:
    """Six prompt pieces on a throwaway state -> (growth, transient_fixed, transient_per_key) or None."""
    try:
        why = probe_skip_fn()
        if why:
            log_fn(f"engine: memory probe skipped ({why}); static plan")
            return None
        piece = probe_piece_fn(piece)
        clock = probe_clock_cls(probe_budget_s_fn())
        names = set(slots)
        tmp = st.rebuild()
        n = 6
        ids = list(probe_ids_fn(cfg, n * int(piece)))
        rt.empty_cache()
        peaks, held = [], []
        for i in range(n):
            rt.reset_peak()
            rt.materialize(tmp.prefill(ids[i * piece:(i + 1) * piece]))
            clock.check()
            peaks.append(max(0, int(rt.peak_bytes()) - int(rt.active_bytes())))
            held.append(sum(v for k, v in state_bytes_by_key(rt, tmp.ex.state).items() if k.split(".")[0] in names) if names else 0)
        g = max(0.0, (held[n - 1] - held[1]) / ((n - 2) * int(piece)))
        del tmp
        rt.empty_cache()
        rt.reset_peak()
        xs = [float((i + 1) * int(piece)) for i in range(1, n)]
        ys = [float(v) for v in peaks[1:]]
        xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
        sxx = sum((x - xm) ** 2 for x in xs)
        b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sxx
        res = sum((y - (ym + b * (x - xm))) ** 2 for x, y in zip(xs, ys))
        se = math.sqrt(res / (len(xs) - 2) / sxx)
        h = lambda a, c: (ys[c] - ys[a]) / (xs[c] - xs[a])
        per_key = min(b, h(0, 2), h(2, 4)) if b > 2 * se else 0.0
        per_key = max(0.0, per_key)
        return g, int(max(y - per_key * x for x, y in zip(xs, ys))), per_key
    except probe_budget_exc_cls as exc:
        log_fn(f"engine: memory probe aborted ({exc}); static plan")
        return None
    except Exception as exc:                                           # noqa: BLE001
        log_fn(f"engine: memory probe failed ({type(exc).__name__}: {exc})")
        return None


def verify_copy_bytes(rt, st) -> int:
    """Bytes a speculative verify step copies per sequence (fixed state arrays held by light snapshot)."""
    try:
        from kyojin_core.engine import state_kinds  # noqa: F401
        live = {k: v for k, v in (getattr(getattr(st, "ex", None), "state", None) or {}).items() if getattr(v, "fixed", False)}
        if not live:
            return 0
        ids = {id(a) for v in live.values() if isinstance(v, dict) for a in v.values() if rt.owns_array(a)}
        seen, n = set(), 0
        for snap in snapshot_states(live, light=True).values():
            for a in (snap.values() if isinstance(snap, dict) else ()):
                if rt.owns_array(a) and id(a) in ids and id(a) not in seen:
                    seen.add(id(a))
                    n += int(a.nbytes)
        return n
    except Exception:                                                  # noqa: BLE001
        return 0


def mem_snapshot(rt) -> dict:
    """allocator and device memory in GiB for /health ({} without an accelerator, or when the runtime cannot say)"""
    try:
        if not rt.accel():
            return {}
        free, total = rt.mem_info()
        active, cache = rt.active_bytes(), rt.cache_bytes()
        return {k: round(v / 2 ** 30, 3) for k, v in (("active_gb", active), ("peak_gb", rt.peak_bytes()), ("cache_gb", cache),
                                                      ("reserved_gb", active + cache), ("device_used_gb", total - free), ("total_memory_gb", total))}
    except Exception:                                                  # noqa: BLE001
        return {}
