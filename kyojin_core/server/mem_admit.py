# SPDX-License-Identifier: MIT
"""Per-request memory admission of the served engines (F9, V1 kyojin-mac KYOJIN_MEM_BUDGET_GIB): before a request reaches the engine, the
server projects the memory it would take (what the process holds now + prompt tokens x the memguard slope, engine/memguard.MemGuard) and
answers HTTP 413 with the numbers when that is over the budget; the server stays up and the next request is served.

One check for every engine (BatchGraphEngine, MlxEngine), done by the HTTP layer (App.memguard). Armed only by an explicit
budget (--mem-budget-gib or KYOJIN_MEM_BUDGET_GIB > 0): the torch engines pre-allocate their KV at startup (server/fit.py), so a default slope
tuned on one model must not refuse another model's requests unasked. Readers per backend:
  torch  active = torch.cuda.memory_allocated(), cache = memory_reserved() - memory_allocated()
  mlx    active = mx.get_active_memory(), cache = mx.get_cache_memory(), plus the process physical footprint (macOS)."""
from __future__ import annotations

import os

from kyojin_core.engine import runtime_iface
from kyojin_core.engine.memguard import GIB, MemGuard, phys_footprint_bytes, slope_bytes_per_token


def budget(explicit_gib=None, env=None):
    """the byte budget, or None (off): --mem-budget-gib wins over KYOJIN_MEM_BUDGET_GIB; 0 / unset = off"""
    env = os.environ if env is None else env
    raw = explicit_gib if explicit_gib is not None else env.get("KYOJIN_MEM_BUDGET_GIB")
    if raw in (None, ""):
        return None
    gib = float(raw)
    return int(gib * GIB) if gib > 0 else None


def torch_readers():
    return runtime_iface.mem_readers("torch", phys_footprint_bytes)


def mlx_readers():
    return runtime_iface.mem_readers("mlx", phys_footprint_bytes)


READERS = {"torch": torch_readers, "mlx": mlx_readers}


def build(kind: str, explicit_gib=None, env=None):
    """the MemGuard of a served engine (`kind` torch / mlx), or None when no budget is set; the readers are read at every request"""
    b = budget(explicit_gib, env)
    if b is None:
        return None
    active, cache, foot, _clear = READERS[kind]()
    return MemGuard(b, slope_bytes_per_token(env), active, cache, foot)


def add_args(ap) -> None:
    ap.add_argument("--mem-budget-gib", type=float, default=None, metavar="GIB",
                    help="refuse (HTTP 413) a request whose projected memory is over GIB (default KYOJIN_MEM_BUDGET_GIB; unset / 0 = off); "
                         "slope 0.36 GiB per 1000 prompt tokens")
