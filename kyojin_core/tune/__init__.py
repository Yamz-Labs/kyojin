"""kyojin_core.tune: one self-tuner for every backend (see core.py). Ops register their tuner here so the serving loop can spend idle time on
every queued key with ONE call (idle_all), whatever backend or op queued it."""
from __future__ import annotations

import threading

from .core import Close, CpuBackend, Exact, Op, Store, Tuner, key_str, measure, mlx_backend, torch_backend, user_dir  # noqa: F401

_OPS_EXPORTS = frozenset({"OP_REGISTRY", "describe_ops", "get_op", "list_ops", "register_op"})


def __getattr__(name: str):
    """Lazily resolve `.ops` exports (PEP 562) so backend `*_op` modules importing `kyojin_core.tune.core` never hit a circular import."""
    if name in _OPS_EXPORTS:
        from . import ops
        val = getattr(ops, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _OPS_EXPORTS)

_TUNERS: list = []
_LOCK = threading.Lock()


def register(tuner: Tuner) -> Tuner:
    with _LOCK:
        if tuner not in _TUNERS:
            _TUNERS.append(tuner)
    return tuner


_PROC: dict = {}


def process_tuner(device) -> Tuner:
    """the idle-mode torch tuner of this process for a device (created and registered for the serving loop's idle step on first use)"""
    k = str(device)
    with _LOCK:
        t = _PROC.get(k)
    if t is None:
        t = Tuner(torch_backend(device), mode="idle")
        with _LOCK:
            t = _PROC.setdefault(k, t)
        register(t)
    return t


def lookup(device, op: Op, key) -> str | None:
    """the measured pick of key on this machine, or None (unmeasured: queued for the idle step, unless run-to-run determinism is on, so a
    pick never changes inside a deterministic process)"""
    from kyojin_core import determinism
    return process_tuner(device).lookup(op, key, queue=not determinism.enabled())


def lookup_captured(device, op: Op, key, capturing: bool) -> str | None:
    """`lookup`; inside a stream capture (`capturing`, told by the backend) only what is already loaded is read: no file read, queueing or tuning"""
    if not capturing:
        return lookup(device, op, key)
    t = _PROC.get(str(device))
    ent = None if t is None else t._loaded.get(op.name, {}).get(key_str(key))
    return None if ent is None else ent["pick"]


def pending() -> int:
    return sum(t.pending() for t in list(_TUNERS))


def idle_all(budget_s: float) -> int:
    """tune queued keys of every registered tuner within the budget (the serving loop calls this while no request is in flight)"""
    import time
    t0, n = time.perf_counter(), 0
    for t in list(_TUNERS):
        left = budget_s - (time.perf_counter() - t0)
        if left <= 0 and n:
            break
        if t.pending():
            n += t.idle(max(left, 0.0))
    return n
