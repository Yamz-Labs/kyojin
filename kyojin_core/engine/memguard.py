# SPDX-License-Identifier: MIT
"""Memory admission rule of the serve engine: refuse a prompt whose projected memory is over the budget (armed by server/mem_admit.build).

Used memory: the larger of MLX active + buffer cache and the process physical footprint (the footprint also sees what MLX does not count).
Slope: 0.36 GiB of active memory per 1000 prompt tokens, the upper end of the served memlog cells
(0.31-0.36 GiB per 1K at 24K-145K tokens; 158 GiB at 145K). It is a constant on purpose: the engine's own bytes-per-token (`Engine.bpt`) bills the
cache ledger, which does not see the private copy a prefix hit makes, so it under-estimates what the process really holds.

The class is pure (readers are injected), so the projection is tested on CPU without Metal."""
from __future__ import annotations

import ctypes
import os
import sys

from kyojin_core.engine.kv_budget import GIB, physical_ram_bytes  # noqa: F401  (GIB / physical_ram_bytes: one definition, re-exported for the server)

DEFAULT_GIB_PER_1K = 0.36


from kyojin_core.server.api import MemoryBudgetExceeded, PromptTooLong  # noqa: E402,F401  (the server maps them to HTTP 503 / 413)


def phys_footprint_bytes() -> int | None:
    """Physical footprint of this process (macOS proc_pid_rusage, ri_phys_footprint); None elsewhere or on error. One cheap syscall."""
    if sys.platform != "darwin":
        return None
    try:
        buf = (ctypes.c_uint64 * 40)()                                  # rusage_info_v2 is 36 x 8 bytes; room to spare
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        if lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) != 0:
            return None
        return int(buf[9])                                             # v2 layout: uuid(2) + user, system, pkg_idle, interrupt, pageins, wired, resident_size, phys_footprint
    except Exception:                                                  # noqa: BLE001
        return None


def slope_bytes_per_token(env=None) -> float:
    return DEFAULT_GIB_PER_1K * GIB / 1000.0


class MemGuard:
    def __init__(self, budget: int, slope: float, read_active, read_cache, read_footprint=None):
        self.budget, self.slope = int(budget), float(slope)
        self._active, self._cache, self._foot = read_active, read_cache, read_footprint

    def active(self) -> int:
        return int(self._active())

    def cache(self) -> int:
        return int(self._cache())

    def used(self) -> int:
        """In-flight reading: MLX active + buffer cache, or the process footprint when that is larger."""
        u = self.active() + self.cache()
        f = self._foot() if self._foot is not None else None
        return max(u, int(f)) if f else u

    def base(self) -> int:
        """Admission reading: what is held for good. The reclaimable MLX buffer cache is left out (the footprint less that cache counts)."""
        f = self._foot() if self._foot is not None else None
        a = self.active()
        return max(a, int(f) - self.cache()) if f else a

    def project(self, tokens: int) -> int:
        return self.base() + int(tokens * self.slope)

    def max_tokens(self) -> int:
        return max(int((self.budget - self.base()) / self.slope), 0) if self.slope > 0 else 0

    def admit(self, tokens: int) -> None:
        """Refuse a prompt whose projected memory (everything held now + all its tokens, which also covers a prefix-restore copy) is over the budget."""
        if self.project(tokens) > self.budget:
            raise PromptTooLong(f"prompt too long for the memory budget: {tokens} tokens would take the process to about {self.project(tokens) / GIB:.0f} GiB, "
                                f"the budget is {self.budget / GIB:.0f} GiB (KYOJIN_MEM_BUDGET_GIB); max ~{self.max_tokens()} tokens now")
