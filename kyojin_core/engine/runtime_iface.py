# SPDX-License-Identifier: MIT
"""Neutral backend runtime interface and adapter registry.

Decouples common engine/server/weights code from framework-specific calls (device memory queries,
cache clearing, allocator settings, KV state tensor sizing and memory-admission readers). Contains zero framework imports; concrete adapters live in
`kyojin_core/backends/` and are loaded lazily by name or registered at runtime."""
from __future__ import annotations

import contextlib
import importlib
import sys
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class BackendRuntime(Protocol):
    """Minimal runtime hooks implemented by each backend adapter in `kyojin_core/backends/`."""

    name: str

    def owns_array(self, obj: Any) -> bool: ...
    def accel_free_bytes(self, device: Any = None) -> int | None: ...
    def unified_free_bytes(self) -> int | None: ...
    def device_allocated_bytes(self, device: Any = None) -> int: ...
    def empty_cache(self, device: Any = None, *, sync: bool = False) -> None: ...
    def apply_allocator_default(
        self,
        setting: str,
        *,
        env: Any = None,
        backend_mod: Any = None,
        is_big_pack: Callable[[], bool] | None = None,
    ) -> str | None: ...
    def mem_readers(self, phys_footprint_fn: Callable[[], int | None] | None = None) -> tuple[Any, Any, Any, Any]: ...
    # allocator / device hooks a serving engine drives (one call site per hook, whatever the backend)
    def active_bytes(self) -> int: ...
    def peak_bytes(self) -> int: ...
    def reset_peak(self) -> None: ...
    def cache_bytes(self) -> int: ...
    def set_cache_limit(self, nbytes: int) -> int: ...
    def set_wired_limit(self, nbytes: int) -> int: ...
    def synchronize(self) -> None: ...
    def submit(self, *arrays: Any) -> None: ...
    def materialize(self, *arrays: Any) -> None: ...
    def device_info(self) -> dict: ...
    def device(self, dev: Any) -> Any: ...
    def accel(self) -> bool: ...
    def dtype(self, name: str) -> Any: ...
    def mem_info(self, device: Any = None) -> tuple[int, int]: ...
    def graph_pool_handle(self) -> Any: ...
    def beside(self) -> Any: ...
    def token_slots(self, n: int, device: Any) -> tuple[Any, Any]: ...
    def read_later(self, t: Any) -> Any: ...
    def zeros(self, shape: tuple, dtype: Any, device: Any = None) -> Any: ...
    def int_array(self, values: Any, device: Any = None) -> Any: ...
    def int_range(self, start: int, stop: int, device: Any = None, *, bits: int = 64) -> Any: ...
    # array hooks of the disk KV tier
    def array_device(self, obj: Any) -> Any: ...
    def array_to_device(self, obj: Any, device: Any) -> Any: ...
    def array_ndim(self, obj: Any) -> int: ...
    def array_dtype(self, obj: Any) -> Any: ...


class ArrayHooks:
    """the array half of BackendRuntime, written once over the framework's OpTable (`name`): a runtime adapter only adds allocator / device calls"""

    name: str
    UNIFIED = False                                                    # unified memory: the process footprint is a reader of its own

    # hooks a library may have no equivalent of: an adapter overrides the ones it has
    def unified_free_bytes(self) -> int | None: return None                        # unified memory
    def set_cache_limit(self, nbytes: int) -> int: return 0                        # a byte cap on the allocator cache
    def set_wired_limit(self, nbytes: int) -> int: return 0                        # unified-memory wiring
    def device(self, dev: Any) -> Any: return None                                 # one implicit device
    def shares_host_memory(self, device: Any = None) -> bool: return False         # an accelerator (APU) allocating from the host's RAM
    def graph_pool_handle(self) -> Any: return None                                # the compiler owns its buffers
    def beside(self) -> Any: return contextlib.nullcontext()                       # a device queue of its own
    def apply_allocator_default(self, setting: str, *, env: Any = None, backend_mod: Any = None,
                                is_big_pack: Callable[[], bool] | None = None) -> str | None: return None

    def accel_free_bytes(self, device: Any = None) -> int | None:
        """free bytes of a discrete device (None: unified memory, or no accelerator)"""
        return None if self.UNIFIED or not self.accel() else int(self.mem_info(device)[0])

    def device_allocated_bytes(self, device: Any = None) -> int:
        """bytes live tensors hold on a discrete device"""
        return 0 if self.UNIFIED else self.active_bytes(device)

    def mem_readers(self, phys_footprint_fn: Callable[[], int | None] | None = None) -> tuple[Any, Any, Any, Any]:
        """(active bytes, cached bytes, physical footprint or None, empty the cache): what memory admission reads"""
        return self.active_bytes, self.cache_bytes, phys_footprint_fn if self.UNIFIED else None, self.empty_cache

    def _ops(self):
        from kyojin_core.graph.ops import get_ops   # imported late: the engine tier loads no framework
        return get_ops(self.name)

    def owns_array(self, obj: Any) -> bool:
        if self.name not in sys.modules:                               # not loaded: no array of it exists. A failed import is not cached by Python: on a
            return False                                               # host without the library each call scanned sys.path (0.8 s per served request)
        try:
            return bool(self._ops().is_tensor(obj))
        except Exception:                                              # noqa: BLE001  (framework not installed)
            return False

    def array_device(self, obj: Any) -> Any:
        return self._ops().device_of(obj)

    def array_to_device(self, obj: Any, device: Any) -> Any:
        return self._ops().to(obj, device)

    def array_ndim(self, obj: Any) -> int:
        return int(obj.ndim)

    def array_dtype(self, obj: Any) -> Any:
        return obj.dtype

    def submit(self, *arrays: Any) -> None:
        """start the work behind `arrays` without waiting (eager frameworks already have)"""

    def synchronize(self) -> None:
        self._ops().sync_device()

    def materialize(self, *arrays: Any) -> None:
        self._ops().materialize(*arrays)

    def dtype(self, name: str) -> Any:
        return self._ops().dtype(name)

    def zeros(self, shape: tuple, dtype: Any, device: Any = None) -> Any:
        return self._ops().zeros(shape, dtype, device)

    def int_array(self, values: Any, device: Any = None) -> Any:
        return self._ops().as_long(values, device)

    def int_range(self, start: int, stop: int, device: Any = None, *, bits: int = 64) -> Any:
        o = self._ops()
        return o.arange(start, stop, device, o.dtype("int32") if bits == 32 else None)


def _default_modules() -> dict[str, str]:
    """framework -> its runtime adapter module (backends/registry.FRAMEWORKS; imported late: the engine tier loads no framework)"""
    from kyojin_core.backends.registry import FRAMEWORKS
    return {k: v["runtime"] for k, v in FRAMEWORKS.items()}


_REGISTRY: dict[str, BackendRuntime] = {}


def register(name: str, runtime: BackendRuntime) -> None:
    """Register a backend runtime adapter under `name`."""
    _REGISTRY[str(name)] = runtime


def unregister(name: str) -> None:
    """Remove a registered backend runtime adapter (if present)."""
    _REGISTRY.pop(str(name), None)


def registered_names() -> tuple[str, ...]:
    """Return currently registered runtime adapter names."""
    return tuple(_REGISTRY)


def get_runtime(name: str) -> BackendRuntime:
    """Return the runtime adapter for `name`, lazily importing its default module if needed."""
    key = str(name)
    rt = _REGISTRY.get(key)
    if rt is not None:
        return rt
    mod_path = _default_modules().get(key)
    if mod_path is None:
        raise KeyError(f"unknown runtime backend: {name!r}")
    mod = importlib.import_module(mod_path)
    rt = mod.get_runtime()
    _REGISTRY[key] = rt
    return rt


def _all_runtimes() -> list[BackendRuntime]:
    out: list[BackendRuntime] = []
    seen: set[str] = set()
    for name in (*_default_modules(), *_REGISTRY):
        if name in seen:
            continue
        seen.add(name)
        try:
            out.append(get_runtime(name))
        except Exception:                                              # noqa: BLE001
            continue
    return out


def runtime_for_array(arr: Any) -> BackendRuntime:
    """Resolve the runtime adapter that owns `arr`."""
    for rt in list(_REGISTRY.values()):
        try:
            if rt.owns_array(arr):
                return rt
        except Exception:                                              # noqa: BLE001
            continue
    top = type(arr).__module__.split(".", 1)[0]
    if top in _default_modules():
        rt = get_runtime(top)
        if rt.owns_array(arr):
            return rt
    for rt in _all_runtimes():
        try:
            if rt.owns_array(arr):
                return rt
        except Exception:                                              # noqa: BLE001
            continue
    raise TypeError(f"no runtime backend registered for array type {type(arr).__module__}.{type(arr).__qualname__}")


def is_array(obj: Any) -> bool:
    """True when a registered / default backend runtime owns `obj` (a tensor of that backend)."""
    return _owner(obj) is not None


def _owner(obj: Any) -> BackendRuntime | None:
    for rt in [*_REGISTRY.values(), *_all_runtimes()]:
        try:
            if rt.owns_array(obj):
                return rt
        except Exception:                                              # noqa: BLE001
            continue
    return None


def array_device(obj: Any) -> Any:
    """The device of a backend array (None when its backend has no device notion or nothing owns it)."""
    rt = _owner(obj)
    return None if rt is None else rt.array_device(obj)


def array_to_device(obj: Any, device: Any) -> Any:
    """`obj` moved to `device` by its backend runtime (unchanged when nothing owns it)."""
    rt = _owner(obj)
    return obj if rt is None else rt.array_to_device(obj, device)


def array_ndim(obj: Any) -> int:
    """Number of dimensions of a backend array (0 when nothing owns it)."""
    rt = _owner(obj)
    return 0 if rt is None else int(rt.array_ndim(obj))


def array_dtype(obj: Any) -> Any:
    """The element type of a backend array, comparable with `==` within one backend (None when nothing owns it)."""
    rt = _owner(obj)
    return None if rt is None else rt.array_dtype(obj)


def accel_free_bytes(device: Any = None) -> int | None:
    """Free accelerator device memory in bytes, or None if no accelerator runtime reports it."""
    for rt in _all_runtimes():
        try:
            free = rt.accel_free_bytes(device)
            if free is not None:
                return int(free)
        except Exception:                                              # noqa: BLE001
            continue
    return None


def accel_shares_host_memory(device: Any = None) -> bool:
    """True when the accelerator allocates from the host's RAM (an APU); False when unknown."""
    for rt in _all_runtimes():
        try:
            if rt.shares_host_memory(device):
                return True
        except Exception:                                              # noqa: BLE001
            continue
    return False


def unified_free_bytes() -> int | None:
    """Free unified-memory bytes reported by a runtime adapter, or None."""
    for rt in _all_runtimes():
        try:
            free = rt.unified_free_bytes()
            if free is not None:
                return int(free)
        except Exception:                                              # noqa: BLE001
            continue
    return None


def device_allocated_bytes(device: Any = None) -> int:
    """Accelerator bytes currently allocated by the active device allocator (0 when unavailable)."""
    for rt in _all_runtimes():
        try:
            val = int(rt.device_allocated_bytes(device))
            if val > 0:
                return val
        except Exception:                                              # noqa: BLE001
            continue
    return 0


def empty_cache(device: Any = None, *, sync: bool = False) -> None:
    """Flush allocator caches on available runtimes."""
    for rt in _all_runtimes():
        try:
            rt.empty_cache(device, sync=sync)
        except Exception:                                              # noqa: BLE001
            continue


def _row_growing(state: Any):
    """(bytes per context position, positions allocated, positions per row) of every store that grows with the context without bound
    (spec/state_iface.growth_of, the one definition)"""
    from kyojin_core.spec.state_iface import growth_of, store_rows
    for st in (state or {}).values():
        if isinstance(st, dict):
            per, rows, bound, _ = store_rows(st)
            if rows and bound is None:
                yield per, rows, growth_of(st)[2]


def kv_row_bytes(state: Any) -> float:
    """Marginal bytes per context token held by row-growing KV buffers in `state`."""
    return float(sum(per for per, _, _ in _row_growing(state)))


def kv_rows_held(state: Any) -> int:
    """Context rows currently held by row-growing KV buffers in `state`: those of the position-addressed stores when there are any
    (a pooled index rounds its capacity differently)."""
    got = list(_row_growing(state))
    return max((rows for _, rows, ratio in got if ratio == 1), default=max((rows for _, rows, _ in got), default=0))


def apply_allocator_default(
    setting: str,
    *,
    env: Any = None,
    backend_mod: Any = None,
    is_big_pack: Callable[[], bool] | None = None,
) -> str | None:
    """Apply a backend caching-allocator default setting when applicable."""
    for rt in _all_runtimes():
        res = rt.apply_allocator_default(setting, env=env, backend_mod=backend_mod, is_big_pack=is_big_pack)
        if res is not None:
            return res
    return None


def mem_readers(kind: str, phys_footprint_fn: Callable[[], int | None] | None = None) -> tuple[Any, Any, Any, Any]:
    """Return `(active_fn, cache_fn, footprint_fn, clear_fn)` for backend `kind`."""
    return get_runtime(kind).mem_readers(phys_footprint_fn)
