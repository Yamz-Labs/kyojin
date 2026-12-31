"""Deferred CUDA dense-GEMM tuning, run by the serving loop while no request is in flight.

The prefill GEMM tuner (ext/csrc/hgemm.cu, ltune) no longer screens cuBLASLt configs inside a request: the first call of an
untuned (n, k, m class, layout, out dtype) key runs cublasGemmEx and queues the key (a first 8192-row class took ~40 s on a
3090, inside the time to first token). An idle server loop calls tune_one(): it tunes one queued key on fresh operands
and persists the winner, so the next request of that class takes it. EXL3_CUDA_GEMM_TUNE_INLINE=1 = the former inline tuning.
The same idle step serves kyojin_core.tune: keys queued by any registered self-tuner (any backend) are tuned one per step after the
extension's queue is empty.

Only an extension that is already loaded is asked (an engine that never ran a CUDA GEMM has nothing queued): importing this
module never loads or builds the extension, so the MLX / CPU servers are untouched.
"""
from __future__ import annotations

import time


def _ext():
    try:
        from kyojin_core import ext as _e
    except Exception:  # noqa: BLE001 - no extension package (MLX-only install)
        return None
    m = getattr(_e, "_EXT", None)       # duck: optional compiled extension (absent on an MLX-only install)
    if m is None or not hasattr(m, "hgemm_tune_pending_count") or not hasattr(m, "hgemm_tune_pending"):   # duck: compiled extension, older builds lack the tune counters
        return None
    return m


def _ext_pending(m) -> int:
    if m is None:
        return 0
    try:
        return int(m.hgemm_tune_pending_count())
    except Exception:  # noqa: BLE001
        return 0


def _tune_pending() -> int:
    from kyojin_core import tune
    return tune.pending()


_CANCELLED = False


def cancel_tune(cancel: bool = True) -> None:
    """Signal the loaded extension (if it supports cancellation) to abort or resume idle GEMM tuning.
    Legacy-safe: older compiled builds without `hgemm_tune_cancel` are a silent no-op."""
    global _CANCELLED
    _CANCELLED = bool(cancel)
    fn = getattr(_ext(), "hgemm_tune_cancel", None)
    if callable(fn):
        try:
            fn(bool(cancel))
        except Exception:  # noqa: BLE001
            pass


def pending() -> int:
    """queued untuned keys: the extension's GEMM keys (0 when no CUDA extension is loaded) + kyojin_core.tune's"""
    return _ext_pending(_ext()) + _tune_pending()


def tune_one(log=None, *, reset: bool = True) -> int:
    """tune at most one queued key now (seconds at most, aborted early on cancel_tune(True)): the extension's first, else one
    kyojin_core.tune key; returns the number tuned. Never raises: a failure drops the key's tuning. A step of 0.1 s or more is
    logged: a request submitted meanwhile waits for it."""
    m = _ext()
    if reset:
        cancel_tune(False)
    t0 = time.perf_counter()
    n, src = 0, ""
    try:
        if _ext_pending(m) > 0:
            n, src = int(m.hgemm_tune_pending(1)), "ext hgemm"
        elif not _CANCELLED and _tune_pending() > 0:
            from kyojin_core import tune
            n, src = int(tune.idle_all(0.0)), "tune " + str(next((t.last for t in tune._TUNERS if t.last), ""))
    except Exception as exc:  # noqa: BLE001
        if log is not None:
            log(f"gemm idle tune failed: {type(exc).__name__}: {exc}")
    dt = time.perf_counter() - t0
    if log is not None and n and dt >= 0.1:
        log(f"[idle-tune] {n} key(s) in {dt:.2f}s ({src}); a request arriving now waits for it")
    return n


GRACE_S = 2.0   # the serving loop starts a deferred tuning step only after it has been idle this long (cancel_tune interrupts it on arrival)


def idle_wait(cv, busy, timeout: float = 1.0, log=None, since: float | None = None) -> None:
    """one idle step of a serving loop that holds `cv` (a threading.Condition): while busy() is false and a GEMM key is queued,
    clear the cancel flag under `cv`, release `cv`, and tune one key (a request submitted meanwhile sets cancel_tune(True) so the
    tuner aborts cleanly at its next loop iteration and re-queues the key), else cv.wait(timeout). `since` = perf_counter when
    the loop went idle: the tuning step waits for GRACE_S of idleness (None = no grace). The caller re-checks its own wake-up
    condition afterwards, as with a plain cv.wait."""
    if not busy() and pending() > 0:
        left = 0.0 if since is None else GRACE_S - (time.perf_counter() - since)
        if left > 0:
            cv.wait(timeout=min(timeout, left))
            return
        cancel_tune(False)
        cv.release()
        try:
            tune_one(log, reset=False)
        finally:
            cv.acquire()
        return
    cv.wait(timeout=timeout)
