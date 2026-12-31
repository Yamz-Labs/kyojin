# SPDX-License-Identifier: MIT
"""MLX (Apple Silicon) adapter for `kyojin_core.engine.runtime_iface`."""
from __future__ import annotations

import os
from typing import Any

from kyojin_core.backends.mlx_runtime import try_load_mlx_core
from kyojin_core.engine.runtime_iface import ArrayHooks


class MlxServerRuntime(ArrayHooks):
    """BackendRuntime implementation backed by MLX."""

    name = "mlx"
    UNIFIED = True

    def unified_free_bytes(self) -> int | None:
        return None if try_load_mlx_core() is None else self.mem_info()[0]

    def empty_cache(self, device: Any = None, *, sync: bool = False) -> None:
        mx = try_load_mlx_core()
        if mx is None:
            return
        clear = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if clear is not None:
            clear()

    # allocator / device hooks (mx.* with the mx.metal.* fallback of older MLX)
    @staticmethod
    def _fn(name: str):
        import mlx.core as mx
        return getattr(mx, name, None) or getattr(mx.metal, name)

    def submit(self, *arrays: Any) -> None:
        self._fn("async_eval")(*arrays)

    def active_bytes(self, device: Any = None) -> int:
        return int(self._fn("get_active_memory")())

    def peak_bytes(self) -> int:
        return int(self._fn("get_peak_memory")())

    def reset_peak(self) -> None:
        self._fn("reset_peak_memory")()

    def cache_bytes(self) -> int:
        return int(self._fn("get_cache_memory")())

    def device_memory(self) -> dict:
        """bytes for /v1/stats?memory=1 (compiled programs are not told apart)"""
        return {"active": self.active_bytes(), "cache": self.cache_bytes(), "peak": self.peak_bytes(), "graphs": 0}

    def set_cache_limit(self, nbytes: int) -> int:
        return int(self._fn("set_cache_limit")(int(nbytes)))

    def set_wired_limit(self, nbytes: int) -> int:
        return int(self._fn("set_wired_limit")(int(nbytes)))

    def device_info(self) -> dict:
        return dict(self._fn("device_info")())

    def accel(self) -> bool:
        mx = try_load_mlx_core()
        return bool(mx is not None and mx.metal.is_available())

    def mem_info(self, device: Any = None) -> tuple[int, int]:
        ram = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        return max(0, ram - self.active_bytes() - self.cache_bytes()), ram

    def token_slots(self, n: int, device: Any) -> tuple[Any, Any]:
        z = self.zeros((n, 1), self.dtype("int32"))
        return z, z                                                    # unified memory: one array is both

    def read_later(self, t: Any):
        return t.tolist                                                # each array is waited for on its own

    @staticmethod
    def get_runtime() -> MlxServerRuntime:
        return _RUNTIME


_RUNTIME = MlxServerRuntime()
get_runtime = MlxServerRuntime.get_runtime
