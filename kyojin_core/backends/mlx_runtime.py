# SPDX-License-Identifier: MIT
"""Tiny MLX runtime import and load-prologue helpers for backend-neutral server modules."""
from __future__ import annotations


def load_mlx_core():
    """Import and return `mlx.core`."""
    import mlx.core as mx
    return mx


def try_load_mlx_core():
    """Return `mlx.core` if importable, else None."""
    try:
        import mlx.core as mx
        return mx
    except Exception:  # noqa: BLE001
        return None


def begin_stepper_load(cap: int, *, begin_load_cache_fn=None, apply_wired_limit_fn=None):
    """Shared MLX stepper load prologue: import mlx.core, cap load cache, wire residency limit, grow swa_pool tables."""
    mx = load_mlx_core()
    from kyojin_core.backends import mlx_memory
    mlx_memory.note_wired_baseline(mx)                                 # before the first weight: what start-up plans add the loaded arrays to
    if begin_load_cache_fn is not None:
        begin_load_cache_fn(mx)
    wired = apply_wired_limit_fn(mx) if apply_wired_limit_fn is not None else 0
    from kyojin_core.backends import mlx_swa_pool as SP
    if SP.POOL_CAP < cap:  # the swa pool / rope tables cover positions < POOL_CAP (default 16384): grow them to the state capacity
        SP.POOL_CAP = int(cap)
    return mx, wired
