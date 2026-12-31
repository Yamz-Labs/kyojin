"""Runtime flag flip for A/B runs on ONE loaded server (no reload per arm): POST /admin/flags {"set": {"KYOJIN_<NAME>": "0"}, "unset": ["KYOJIN_<NAME>"]}, GET /admin/flags.

OFF by default: the routes exist only when the server runs with KYOJIN_ADMIN_FLAGS=1, and only a loopback client is served. Only the settings of the declared table
(kyojin_core/settings.py) and the speed levers below may be set; names containing a secret-looking word and the admin switch itself are refused; a value is at most 32 characters of [A-Za-z0-9_.,:=-].

Apply or refuse, never a silent no-op. A change is applied between two requests (engine.run_exclusive), then the engine's on_flags_changed hook
re-reads it: the MLX engine re-traces its Stepper, the torch graph engines reopen their sessions and re-warm (decoders, captured graphs and kept
prefixes are rebuilt under the new value). A flag the running server cannot apply is refused with HTTP 409 "needs restart: <flag> (<why>)" and
nothing is changed: a flag read at import time (IMPORT_TIME), or one read once at load (LOAD_TIME) unless the
engine re-applies it (engine.live_flags), or one the engine itself refuses (engine.flag_refusals(changes) -> {flag: why}). Setting a flag to the
value it already has is not a change. A flag read at call time flips for the next request."""
from __future__ import annotations

import os
import re

from kyojin_core import settings

_NAME = re.compile(r"^KYOJIN_[A-Z0-9_]{2,64}$")
_VALUE = re.compile(r"^[A-Za-z0-9_.,:=\-]{0,32}$")
_DENY = ("TOKEN", "SECRET", "PASSWORD", "KEY_", "_KEY", "ADMIN", "HOST", "PATH", "_DIR", "SSH", "PORT")
# ext/mlx/flags.py levers kept out of the user table for the speed phase
_LEVERS = frozenset({"KYOJIN_GDP_SCAN_WARPS", "KYOJIN_MOE_AUTO_SKEW", "KYOJIN_MOE_HOTK"})

# bound at import or into a load-time structure by name: no engine applies them live
IMPORT_TIME = frozenset({
    "KYOJIN_CED_TAIL", "KYOJIN_EXPERT_OFFLOAD", "KYOJIN_FP32_MM", "KYOJIN_HIP_GRAPH_IDX", "KYOJIN_MLA_KV",
    "KYOJIN_ROW_CACHE_MB", "KYOJIN_SWA_POOL_CAP", "KYOJIN_TQ", "KYOJIN_TQ_NSPLIT",
})

# read once when the server loads (verified read sites): a running server cannot apply them unless its engine lists them in live_flags
LOAD_TIME = {
    "KYOJIN_SPEC": "the speculative decoder is built at load",
    "KYOJIN_KV_BITS": "the KV cache format is allocated at load",
    "KYOJIN_NATIVE_ONLY": "the load path is chosen at start-up",
}

# read dynamically per request / per step / per prefill chunk (never baked into captured decode graphs or MLX compiled decode steppers):
# flipping only LIGHT_FLAGS via /admin/flags or X-Kyojin-Flags takes <1 ms with no graph recapture or stepper retrace.
LIGHT_FLAGS = frozenset({
    "KYOJIN_PC_MIN",
    "KYOJIN_PC_KEEP",
    "KYOJIN_PREFILL_BUDGET",
    "KYOJIN_PREFILL_CHUNK",
    "KYOJIN_PREFILL_CHUNK_PROFILE",
    "KYOJIN_KV_DISK_OFF",
    "KYOJIN_KV_DISK_RO",
    "KYOJIN_LOOP_GUARD",
    "KYOJIN_SPEC_GATE",
    "KYOJIN_SPEC_LOOKUP",
    "KYOJIN_SPEC_LOOKUP_MIN_MATCH",
    "KYOJIN_SPEC_POLICY_FROZEN",
    "KYOJIN_PF_SDPA_LR",
    "KYOJIN_SHARED_ROWS",
    "KYOJIN_TUNABLEOP",
})

# HEAVY but live (not LIGHT, not refused): the engine's on_flags_changed rebuilds what the flag was baked into, the next request reads the new value.
#  KYOJIN_SPEC_DEPTH    MLX engine: any depth 1..(depth bound at load); deeper is refused (verify widths are warmed / compiled only up to the load depth).
#                       Torch graph engines: re-read when the sessions reopen, EXCEPT with a pool MTP head bound (depth is baked into the head and the
#                       slot arena at load): refused with 409 there (batch_engine.flag_refusals).


def _engine_load_time() -> None:
    """+ the load-time knobs of each framework's own serving engine (their tables live with the backend: registry.ENGINE_ENV)"""
    from kyojin_core.backends import registry
    for fw in registry.ENGINE_ENV:
        LOAD_TIME.update(registry.engine_env(fw).LOAD_TIME)


_engine_load_time()


class NeedsRestart(Exception):
    """HTTP 409: the running server cannot apply these flags (nothing was changed)"""

    def __init__(self, why: dict):
        self.why = dict(why)
        super().__init__("needs restart: " + "; ".join(f"{k} ({v})" for k, v in sorted(self.why.items())))


def bench_enabled() -> bool:
    return settings.get("KYOJIN_BENCH_ADMIN")


def enabled() -> bool:
    return settings.get("KYOJIN_ADMIN_FLAGS") or bench_enabled()


def needs_rebuild(changed, engine=None) -> bool:
    """True if any changed flag may be baked into captured graphs / compiled steppers and therefore needs on_flags_changed()."""
    if not changed:
        return False
    light = LIGHT_FLAGS | (engine.light_flags if engine is not None else frozenset())
    return any(k not in light for k in changed)


def parse_header(raw: str) -> dict:
    """Parse X-Kyojin-Flags header ('KEY=VAL,KEY2=VAL2' or JSON object) into {'set': {...}, 'unset': [...]}."""
    s = (raw or "").strip()
    if not s:
        return {"set": {}, "unset": []}
    if s.startswith("{"):
        import json
        obj = json.loads(s)
        if not isinstance(obj, dict):
            raise ValueError("X-Kyojin-Flags JSON must be an object")
        sets, unset = {}, []
        for k, v in obj.items():
            if v is None or v == "":
                unset.append(str(k))
            else:
                sets[str(k)] = str(v)
        return {"set": sets, "unset": unset}
    sets, unset = {}, []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"bad X-Kyojin-Flags entry (expected KEY=VAL): {part!r}")
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if not v:
            unset.append(k)
        else:
            sets[k] = v
    return {"set": sets, "unset": unset}


def allowed(name: str) -> bool:
    return (bool(_NAME.match(name)) and not any(w in name for w in _DENY)
            and (name in _LEVERS or name in settings.SETTINGS))


def current() -> dict:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("KYOJIN_") and allowed(k)}


def _parse(body: dict):
    if not isinstance(body, dict):
        raise ValueError('body: {"set": {NAME: value}, "unset": [NAME]}')
    sets, unset = body.get("set") or {}, body.get("unset") or []
    if not isinstance(sets, dict) or not isinstance(unset, list):
        raise ValueError('body: {"set": {NAME: value}, "unset": [NAME]}')
    for k, v in sets.items():
        if not allowed(k):
            raise ValueError(f"flag not allowed: {k!r}")
        if not isinstance(v, (str, int)) or not _VALUE.match(str(v)):
            raise ValueError(f"bad value for {k}: {v!r}")
    for k in unset:
        if not isinstance(k, str) or not allowed(k):
            raise ValueError(f"flag not allowed: {k!r}")
    return {k: str(v) for k, v in sets.items()}, list(unset)


def check(body: dict, engine=None) -> dict:
    """validate, then -> {flag: new value or None (unset)} of the flags whose value really changes; raises ValueError (400) on a bad name / value
    and NeedsRestart (409) when the running server cannot apply one of them. Changes nothing."""
    sets, unset = _parse(body)
    ch = {k: v for k, v in sets.items() if os.environ.get(k) != v}
    ch.update({k: None for k in unset if k in os.environ and k not in sets})
    live = set(engine.live_flags if engine is not None else ())
    why = {}
    for k in ch:
        if k in IMPORT_TIME:
            why[k] = "read at import time"
        elif k in LOAD_TIME and k not in live:
            why[k] = LOAD_TIME[k]
    if engine is not None:
        why.update(engine.flag_refusals(dict(ch)) or {})
    if why:
        raise NeedsRestart(why)
    return ch


def apply(body: dict, engine=None) -> dict:
    """check() everything first (ValueError / NeedsRestart: nothing changed), then change the environment; `live` = the flags that changed
    (the caller then runs engine.on_flags_changed)"""
    ch = check(body, engine)
    sets, unset = _parse(body)
    before = {k: os.environ.get(k) for k in list(sets) + list(unset)}
    for k, v in sets.items():
        os.environ[k] = v
    for k in unset:
        os.environ.pop(k, None)
    return {"changed": {k: {"from": before[k], "to": os.environ.get(k)} for k in before},
            "live": sorted(ch),
            "note": "applied between two requests; the engine re-reads them (flags it cannot apply live are refused with 409)"}
