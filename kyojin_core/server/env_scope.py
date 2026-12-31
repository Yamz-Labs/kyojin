"""Environment variables only one engine reads: the serving engine's own table (backends/registry.ENGINE_ENV: framework -> its table) and the
declared settings of one framework or backend kind (settings.Setting.on). On another backend they change nothing; the server names the ones
that are set in one line at load, instead of a silent no-op. This module only asks the tables."""
from __future__ import annotations

import os


def _foreign(framework: str, kind: str | None) -> dict:
    """label of each other engine -> the variables only it reads"""
    from kyojin_core import settings
    from kyojin_core.backends import registry
    out = {}
    for fw in registry.ENGINE_ENV:
        if fw != framework:
            t = registry.engine_env(fw)
            out[fw] = (f"{t.ENGINE} engine", set(t.ONLY))
    for s in settings.SETTINGS.values():
        if s.on and s.on not in (framework, kind):
            out.setdefault(s.on, (s.on.upper(), set()))[1].add(s.name)
    return out


def notice(backend: str, env=None, framework: str = "torch", kind: str | None = None) -> str | None:
    """one load line for a `framework` backend of `kind` naming the variables it ignores, per engine that reads them; None when none is set"""
    env = os.environ if env is None else env
    parts = []
    for _, (label, only) in sorted(_foreign(framework, kind).items()):
        if (names := sorted(k for k in only if k in env)):
            parts.append(f"({label} only): " + ", ".join(f"{k}={env[k]}" for k in names))
    return f"[kyojin] ignored on {backend} " + "; ".join(parts) if parts else None


def drafter_label(gs) -> str | None:
    """the drafter a decoder bound, for /health and the load banner: drafter class (head class), e.g. "PackMTPDrafter(PackMTPHead)"; None for a
    plain decoder (spec/binder logs only its failures, so a bound head was otherwise invisible)"""
    dr = gs.disk_drafter() if gs is not None else None
    if dr is None:
        return None
    head = getattr(dr, "m", None)                                  # SlotHead's executor; other drafters carry .head
    if head is None:                                             # `is None`, never `or`: a tensor head would raise in bool(), an empty Module is falsy
        head = dr.head                                             # declared on DraftDiskState (None = headless)
    return type(dr).__name__ + (f"({type(head).__name__})" if head is not None and not isinstance(head, (int, float, str)) else "")
