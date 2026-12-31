"""Who is answering: every core server states `engine=kyojin_core <sha> backend=<x> native=<true|false>` at start and in /health + /v1/stats,
so a bench can refuse a cell served by another engine or a legacy external tree (`KYOJIN_SERVED_TREE`, copied 1.x runners, `mlx_vlm` wrappers).

`KYOJIN_NATIVE_ONLY=1` (or `--native-only`) turns any external/legacy dependency into a hard NativeOnlyError at load time.
sha: git HEAD of the tree this package is imported from (+dirty), else 'unknown'."""
from __future__ import annotations

import os
import subprocess
import sys
import threading

ENGINE = "kyojin_core"

_LOCK = threading.Lock()
_EXTERNAL: dict[str, str] = {}
_SHA_CACHE: dict[str, str] = {}


class NativeOnlyError(RuntimeError):
    """Raised when KYOJIN_NATIVE_ONLY=1 blocks an external/legacy engine tree or wrapper."""


def native_only() -> bool:
    return os.environ.get("KYOJIN_NATIVE_ONLY", "0") == "1"


def check_native_only(source: str, detail: str = "") -> None:
    """Fail fast before importing an external/legacy dependency when KYOJIN_NATIVE_ONLY=1."""
    if native_only():
        msg = f"KYOJIN_NATIVE_ONLY=1 forbids external/legacy dependency {source!r}"
        if detail:
            msg += f" ({detail})"
        raise NativeOnlyError(msg)


def record_external(source: str, detail: str = "") -> None:
    """Record use of an external/legacy engine tree or wrapper (and block if KYOJIN_NATIVE_ONLY=1)."""
    check_native_only(source, detail)
    with _LOCK:
        _EXTERNAL[str(source)] = str(detail)


def external_deps() -> list[dict[str, str]]:
    with _LOCK:
        return [{"source": k, "detail": v} for k, v in sorted(_EXTERNAL.items())]


def clear_external() -> None:
    with _LOCK:
        _EXTERNAL.clear()


def build_sha() -> str:
    cached = _SHA_CACHE.get("git")
    if cached is not None:
        return cached
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        top = subprocess.check_output(["git", "-C", root, "rev-parse", "--show-toplevel"], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        if os.path.realpath(top) != os.path.realpath(root):                  # an install inside another project's checkout: its sha is not this engine's
            raise LookupError(top)
        sha = subprocess.check_output(["git", "-C", root, "rev-parse", "--short=8", "HEAD"], stderr=subprocess.DEVNULL, timeout=5).decode().strip()
        dirty = subprocess.call(["git", "-C", root, "diff", "--quiet", "HEAD"], stderr=subprocess.DEVNULL, timeout=10) != 0
        out = sha + ("+dirty" if dirty else "")
    except Exception:                                                        # noqa: BLE001  (an installed copy, no git)
        try:
            from importlib.metadata import version
            out = "v" + version("kyojin-core")
        except Exception:                                                    # noqa: BLE001
            out = "unknown"
    _SHA_CACHE["git"] = out
    return out


def ck_libs() -> dict[str, str]:
    """the composable-kernel libraries loaded from outside the extension, {file: sha256[:12]}.
    libckmla.so is loaded here (it opens only where its runtime is), so that the start line already names it."""
    if sys.modules.get("torch") is None:               # never imported from here: an MLX process has no torch
        return {}
    from kyojin_core.backends import ck_mla
    ck_mla.available()
    return dict(ck_mla.LOADED)


def identity(backend: str) -> dict:
    ext = external_deps()
    return {
        "engine": ENGINE,
        "engine_sha": build_sha(),
        "engine_backend": backend,
        "native": len(ext) == 0,
        "external_deps": ext,
        **({"ck_libs": ck} if (ck := ck_libs()) else {}),
    }


def resolve(ident) -> dict:
    """Accept either a static dict or a zero-arg callable returning an identity dict (live /health)."""
    if callable(ident):
        return ident()
    return ident if isinstance(ident, dict) else {}


def banner(backend: str) -> str:
    i = identity(backend)
    nat = "true" if i["native"] else "false"
    out = f"engine={i['engine']} {i['engine_sha']} backend={i['engine_backend']} native={nat}"
    if i["external_deps"]:
        srcs = ",".join(d["source"] for d in i["external_deps"])
        out += f" ext=[{srcs}]"
    if "ck_libs" in i:
        out += f" ck=[{','.join(f'{n}@{h}' for n, h in sorted(i['ck_libs'].items()))}]"
    return out
