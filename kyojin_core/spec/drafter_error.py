"""A drafter that fails to bind must never be a silent plain decode (a KeyError("e_norm") once cost a whole sweep of spec cells).

record(where, exc) logs the full traceback to stderr and keeps the error for /health (`drafter_error`, null when none).
kind "missing_weights": the pack lacks tensors the head needs (a KeyError raised by the head's own weight check, "MTP head: missing weights [...]");
kind "bug": anything else (a KeyError of another key, a shape or attribute error: a code bug, not a pack property)."""
from __future__ import annotations

import sys
import traceback

MISSING_PREFIX = "MTP head: missing weights"
_LAST: dict | None = None


def kind_of(exc: BaseException) -> str:
    return "missing_weights" if isinstance(exc, KeyError) and str(exc.args[0] if exc.args else "").startswith(MISSING_PREFIX) else "bug"


def record(where: str, exc: BaseException, log=None) -> dict:
    global _LAST
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    _LAST = {"where": where, "kind": kind_of(exc), "type": type(exc).__name__, "message": str(exc.args[0] if isinstance(exc, KeyError) and exc.args else exc)}
    msg = f"[kyojin] DRAFTER ERROR ({_LAST['kind']}) in {where}: {_LAST['type']}: {_LAST['message']}; speculation OFF, plain decode\n{tb}"
    print(msg, file=sys.stderr, flush=True)
    if log is not None:
        try:
            log(msg.splitlines()[0])
        except Exception:                                              # noqa: BLE001  (a logger never hides the error)
            pass
    return dict(_LAST)


def get() -> dict | None:
    return dict(_LAST) if _LAST else None


def clear() -> None:
    global _LAST
    _LAST = None
