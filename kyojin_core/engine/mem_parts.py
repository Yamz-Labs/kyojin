# SPDX-License-Identifier: MIT
"""GET /v1/stats?memory=1: the device bytes a served engine holds, by what holds them. Read only, computed when asked, nothing per round.

The arrays are found by walking the objects that own them, in a fixed order (a buffer is billed once, to the first owner that reaches it):
vision tower, weights (with the backend's derived copies), live KV / state, prefix snapshots, drafter (its weights and state where they are not in
the weights), the engine's other arrays, module-level caches. Then the CUDA / HIP graph pools. `rest` = allocated - all of these: nobody names it.
MLX has no buffer identity: two views of one buffer count twice, so `rest` can be negative there."""
from __future__ import annotations

import collections
import sys
import types
import weakref

_CONTAINERS = (list, tuple, set, frozenset, collections.deque)


class _Walk:
    def __init__(self):
        self.seen: set = set()          # objects already walked
        self.buffers: set = set()       # buffers already billed

    def bytes(self, *roots, block=()) -> int:
        total, stack, skip = 0, list(roots), {id(b) for b in block if b is not None}
        while stack:
            o = stack.pop()
            if type(o) in weakref.ProxyTypes:          # not an owner; a dead one raises on any look
                continue
            if o is None or isinstance(o, (str, bytes, bytearray, int, float, bool, type, types.ModuleType)) or id(o) in skip or id(o) in self.seen:
                continue
            self.seen.add(id(o))
            mod = type(o).__module__ or ""
            if mod.startswith("torch") and hasattr(o, "untyped_storage"):
                if o.device.type != "cpu":
                    s = o.untyped_storage()
                    key = s.data_ptr()
                    if key and key not in self.buffers:
                        self.buffers.add(key)
                        total += int(s.nbytes())
            elif type(o).__name__ == "array" and hasattr(o, "nbytes"):
                total += int(o.nbytes)
            elif isinstance(o, dict):
                stack.extend(list(o.values()))
            elif isinstance(o, _CONTAINERS):
                stack.extend(list(o))
            elif isinstance(o, types.FunctionType):
                for c in o.__closure__ or ():
                    try:
                        stack.append(c.cell_contents)
                    except ValueError:
                        pass
                stack.extend(o.__defaults__ or ())
            elif isinstance(o, (types.MethodType, types.BuiltinMethodType)):          # `table.get` owns its table
                stack.append(o.__self__)
            elif mod == "functools" and hasattr(o, "func") and hasattr(o, "args"):    # the module first: a kernel namespace imports on any lookup
                stack.extend((o.func, o.args, o.keywords))
            elif mod.startswith("kyojin_core") or isinstance(o, types.SimpleNamespace):
                stack.extend(list(getattr(o, "__dict__", {}).values()))
                for cls in type(o).__mro__:
                    for name in getattr(cls, "__slots__", ()) or ():
                        if name != "__dict__":
                            stack.append(getattr(o, name, None))
                if isinstance(o, (dict, list, tuple)):
                    stack.extend(list(o.values() if isinstance(o, dict) else o))
        return total


def _sessions(engine) -> list:
    pool = getattr(engine, "pool", None)
    return [s for s in list(getattr(pool, "sess", {}).values()) if isinstance(s, dict)]


def parts(engine, vision=None) -> dict:
    """bytes by owner for a served engine (torch: BatchGraphEngine; MLX: MlxEngine)"""
    w = _Walk()
    pool, prefix = getattr(engine, "pool", None), getattr(engine, "prefix", None)
    drafter = getattr(engine, "drafter", None)
    app_objects = (engine, pool)
    out = {"vision": w.bytes(vision, block=app_objects)}
    ex = getattr(getattr(engine, "st", None), "ex", None)               # a stepper engine holds its executor, not a pool
    out["weights"] = w.bytes(getattr(pool, "w", None), getattr(pool, "be", None), getattr(ex, "w", None), getattr(ex, "be", None), block=(*app_objects, drafter))
    sess = _sessions(engine)
    lanes = list(engine._lanes())
    live = [getattr(s.get("ex"), "state", None) for s in sess]
    live += [getattr(pool, "_arena", None), getattr(engine, "st", None), getattr(engine, "_lane_pool", None), lanes, getattr(prefix, "resident", None)]
    out["kv"] = w.bytes(*live, block=(*app_objects, drafter))
    marks = [s.get(k) for s in sess for k in ("psnap", "base_psnap", "lead_snaps")]
    out["snapshots"] = w.bytes(marks, getattr(prefix, "entries", None), getattr(engine, "park", None), block=app_objects)
    out["drafter"] = w.bytes(getattr(pool, "spec_head", None), drafter, [s.get("gspec") for s in sess], block=app_objects)
    w.seen.discard(id(engine))
    w.seen.discard(id(pool))
    out["engine_other"] = w.bytes(engine, pool)
    caches = [v for name, m in list(sys.modules.items()) if name.startswith("kyojin_core") and m is not None
              for k, v in list(vars(m).items()) if not k.startswith("__") and not isinstance(v, (types.FunctionType, type, types.ModuleType))]
    out["module_caches"] = w.bytes(*caches)
    return out


def report(engine, vision=None) -> dict:
    out: dict = {}
    for _ in range(3):                            # the engine thread may change a dict while it is walked
        try:
            out = parts(engine, vision)
            break
        except Exception as e:                    # noqa: BLE001  the device figures below still stand
            out = {"error": f"{type(e).__name__}: {e}"[:160]}
    from kyojin_core.engine.runtime_iface import get_runtime
    rt = getattr(engine, "rt", None) or get_runtime("torch")
    try:
        out.update(rt.device_memory())            # active, cache, peak, graphs (+ the card's own total / used where it has them)
    except Exception as e:                        # noqa: BLE001  no accelerator
        out["device_error"] = str(e)[:160]
    if "active" in out and "weights" in out:
        out["rest"] = out["active"] - sum(out.get(k, 0) for k in ("vision", "weights", "kv", "snapshots", "drafter", "engine_other", "module_caches", "graphs"))
    return out
