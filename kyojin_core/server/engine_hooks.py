# SPDX-License-Identifier: MIT
"""The hooks the HTTP layer (app.py, http.py, llama_routes.py, slot_files.py, admin_flags.py, metrics.py) calls on an engine, with the default
of an engine that has none: every name always exists, so the server calls it directly instead of probing for it. `Engine` (server/engine.py)
and the test fakes inherit this; an engine overrides what it supports. Capabilities are the two `has_*` properties (a hook counts as
provided once a class below EngineHooks overrides it)."""
from __future__ import annotations

import contextlib
from typing import Any


class EngineHooks:
    ctx: int | None = None                                             # the served context (tokens)
    supports_response_format = True
    wants_stages = False                                               # the HTTP thread times its render / tokenize stages for the engine
    max_step_gap: float | None = None
    stats: Any = None                                                  # timing counters (dict) when the engine keeps them
    spec_policy_last: dict | None = None
    disk: Any = None                                                   # engine/kv_disk.KvDisk when --kv-disk is set
    ns_args: Any = None                                                # (args, kwargs) of the disk namespace when the engine was built from a pack
    pool: Any = None                                                   # the torch engines' session pool (with .chunk)
    chunk_override: Any = None                                         # the MLX engine's prefill chunk
    live_flags: frozenset = frozenset()                                # /admin/flags: applied without a restart
    light_flags: frozenset = frozenset()                               # /admin/flags: applied without a rebuild

    def kv_admit(self, n_tokens: int) -> None:
        """raises PromptTooLong when a prompt of n_tokens cannot fit the device memory now (no check by default)"""
        return None

    def admin(self, method: str, path: str, body: Any) -> tuple | None:
        """(code, obj) for an engine-owned admin path, None for an unknown path"""
        return None

    def alive(self) -> bool:
        return True

    def run_exclusive(self, fn, timeout: float = 600.0):
        return fn()

    def request_scope(self, flags: Any = None):
        """context held while one request is served (per-request overrides)"""
        return contextlib.nullcontext()

    def on_flags_changed(self) -> None:
        return None

    def flag_refusals(self, changes: dict) -> dict:
        """{flag: why} of the changes this engine cannot apply to the running server"""
        return {}

    def reset_prefix_cache(self, disk: bool = False) -> dict:
        raise NotImplementedError

    @property
    def has_prefix_cache(self) -> bool:
        return type(self).reset_prefix_cache is not EngineHooks.reset_prefix_cache

    def slot_dump(self):
        raise NotImplementedError

    def slot_template(self):
        return None, None

    def slot_tokens(self) -> int:
        return 0

    @property
    def has_slots(self) -> bool:
        return type(self).slot_dump is not EngineHooks.slot_dump
