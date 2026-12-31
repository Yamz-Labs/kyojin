# SPDX-License-Identifier: MIT
"""Torch (CUDA / ROCm / CPU) adapter for `kyojin_core.engine.runtime_iface`."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kyojin_core.engine.runtime_iface import ArrayHooks


def _try_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


class TorchServerRuntime(ArrayHooks):
    """BackendRuntime implementation backed by PyTorch (CUDA / ROCm / CPU)."""

    name = "torch"

    def empty_cache(self, device: Any = None, *, sync: bool = False) -> None:
        if not self.accel():
            return
        import torch
        if getattr(device, "type", device) == "cpu":
            return
        if sync:
            torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    def apply_allocator_default(
        self,
        setting: str,
        *,
        env: Any = None,
        backend_mod: Any = None,
        is_big_pack: Callable[[], bool] | None = None,
    ) -> str | None:
        from kyojin_core.backends import caps
        if env is not None and any(k in env for k in caps.ALLOC_CONF_ENV):
            return None
        if backend_mod is None:
            backend_mod = _try_torch()
            if backend_mod is None:
                return None
        cap = caps.current(backend_mod)
        if not cap.expandable_segments:
            return None
        if cap.expandable_segments_big_pack_skip and is_big_pack is not None and is_big_pack():
            return None
        setter = getattr(backend_mod._C, "_accelerator_setAllocatorSettings", None) or backend_mod.cuda.memory._set_allocator_settings
        try:
            setter(setting)
        except Exception:                                              # noqa: BLE001  (a torch build that rejects the option)
            return None
        caps.expandable_set(True)
        return setting

    # allocator / device hooks (CUDA and ROCm share torch.cuda; no accelerator: zeros / no-ops)
    @staticmethod
    def _cuda():
        torch = _try_torch()
        return torch.cuda if torch is not None and torch.cuda.is_available() else None

    def active_bytes(self, device: Any = None) -> int:
        from kyojin_core.backends import caps
        return caps.allocator_bytes(device)[0] if self._cuda() is not None else 0

    def peak_bytes(self) -> int:
        from kyojin_core.backends import caps
        return caps.allocator_bytes(None, "peak")[0] if self._cuda() is not None else 0

    def reset_peak(self) -> None:
        if (c := self._cuda()) is not None:
            c.reset_peak_memory_stats()

    def cache_bytes(self) -> int:
        from kyojin_core.backends import caps
        if self._cuda() is None:
            return 0
        active, reserved = caps.allocator_bytes()
        return max(0, reserved - active)

    def device_memory(self) -> dict:
        """bytes for /v1/stats?memory=1; graphs = allocated bytes of the captured graphs' private pools"""
        c = self._cuda()
        free, total = c.mem_get_info()
        out = {"active": self.active_bytes(), "cache": self.cache_bytes(), "peak": self.peak_bytes(), "device_total": total, "device_used": total - free}
        try:
            out["graphs"] = sum(s.get("allocated_size", 0) for s in c.memory._snapshot().get("segments", [])
                                if s.get("segment_pool_id") is not None and tuple(s["segment_pool_id"]) != (0, 0))
        except Exception as e:                                        # noqa: BLE001
            out["graphs_error"] = str(e)[:160]
        return out

    def device_info(self) -> dict:
        c = self._cuda()
        if c is None:
            return {}
        p = c.get_device_properties(c.current_device())
        return {"device_name": p.name, "memory_size": int(p.total_memory)}

    def device(self, dev: Any) -> Any:
        return _try_torch().device(dev)

    def accel(self) -> bool:
        from kyojin_core.backends import caps
        torch = _try_torch()
        return bool(torch is not None and caps.current(torch).accel)

    def mem_info(self, device: Any = None) -> tuple[int, int]:
        return _try_torch().cuda.mem_get_info(device)                  # raises without an accelerator: callers decide the fallback

    def shares_host_memory(self, device: Any = None) -> bool:
        c = self._cuda()
        if c is None:
            return False
        try:
            p = c.get_device_properties(c.current_device() if device is None else device)
        except Exception:                                              # noqa: BLE001
            return False
        return bool(getattr(p, "is_integrated", False))

    def graph_pool_handle(self) -> Any:
        return _try_torch().cuda.graph_pool_handle()

    _side = None

    def beside(self) -> Any:
        """work given inside runs on a queue of its own, beside the passes launched before it: only for arrays no launched work still writes"""
        c = self._cuda()
        if c is None:
            return super().beside()
        if self._side is None:
            self._side = c.Stream()
        return c.stream(self._side)

    def token_slots(self, n: int, device: Any) -> tuple[Any, Any]:
        """(device [n, 1] int64, host [n, 1] int64, pinned on an accelerator): the landing buffers of a batch's last tokens"""
        from kyojin_core.backends import caps
        torch = _try_torch()
        return (torch.zeros(n, 1, dtype=torch.long, device=device),
                torch.zeros(n, 1, dtype=torch.long, pin_memory=caps.on_accel(device)))

    def read_later(self, t: Any):
        """a device array on its way to the host behind the work queued so far -> a call that waits for it and gives its list (what is queued after it is not waited for)"""
        if not (t.is_cuda and hasattr(t, "record_stream")):
            return t.tolist
        torch = _try_torch()
        h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        h.copy_(t, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()

        def read():
            ev.synchronize()
            return h.tolist()
        return read

    @staticmethod
    def get_runtime() -> TorchServerRuntime:
        return _RUNTIME


_RUNTIME = TorchServerRuntime()
get_runtime = TorchServerRuntime.get_runtime
