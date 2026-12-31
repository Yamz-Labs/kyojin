# SPDX-License-Identifier: MIT
"""CUDA caching-allocator default of the torch server (V1 parity).

V1 (exllamav3 `_default_allocator_settings`) turns on `expandable_segments:True` for every CUDA process unless PYTORCH_CUDA_ALLOC_CONF is set
(EXL3_EXPANDABLE_SEGMENTS=0 opts out). Without it the V2 server fragments: Q27 RTX 3090 at -c 251904 failed a 245K prompt on a 160 MiB
reconstruct buffer with 618 MiB reserved-but-unallocated (OOM 3.1 s into the prefill); with it the same request is served. The setting only
changes how the allocator maps memory, never a value.

DEFAULT "1" = apply on NVIDIA CUDA (ROCm keeps the torch default until its own gate), "0" = never.
An explicit PYTORCH_CUDA_ALLOC_CONF / PYTORCH_ALLOC_CONF always wins."""
from __future__ import annotations

import os
import sys

from kyojin_core.engine import runtime_iface

DEFAULT = "1"          # Q27 RTX -c 251904 KV 4,4: 245K served (pf 343.9, dec 48.9; OOM at 3.1 s without), 32K dec 42.4 vs 43.1
SETTING = "expandable_segments:True"


BIG_PACK_FRAC = 0.5    # ROCm iGPU: pack > this x host RAM => weights fill most of the unified memory; expandable_segments then made every slab copy slow (hy4 155 GB pack on a 124 GiB Strix: device-copy 154 s -> 39 s, ready 462 s -> 284 s with it off)


def _pack_bytes(model: str | None) -> int:
    try:
        if not model:
            return 0
        from kyojin_core.add import source
        return source.weight_bytes(model)
    except OSError:
        return 0


def _host_ram_bytes() -> int:
    from kyojin_core.engine.kv_budget import physical_ram_bytes
    return physical_ram_bytes() or 0


def apply_default(env=None, torch_mod=None, model: str | None = None, loaded: bool = False) -> str | None:
    """set the allocator default when it applies; returns the setting applied, None when not (and why is the caller's log line).
    loaded=True (the pack's weights are resident): the big-pack skip is a load-time rule (slab copies), so it no longer holds. Without the setting
    the serving allocations fragment: hy4 256K served on the Strix box kept 14-16 GiB reserved above 100 GiB allocated that empty_cache could
    not return (segments pinned by live blocks) -> box-memguard SIGKILL."""
    env = os.environ if env is None else env
    if DEFAULT.strip() != "1" or sys.platform == "win32":
        return None

    def _is_big_pack() -> bool:
        if loaded:
            return False
        ram = _host_ram_bytes()
        return bool(ram and _pack_bytes(model) > BIG_PACK_FRAC * ram)

    return runtime_iface.apply_allocator_default(SETTING, env=env, backend_mod=torch_mod, is_big_pack=_is_big_pack)
