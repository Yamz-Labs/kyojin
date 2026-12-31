# SPDX-License-Identifier: MIT
"""The device seam of the serve core: what the engine, the memory guard and the executor ask the device for, behind one object.

An engine installs one with `install(framework)`: one body over that framework's runtime adapter and op table. Tensors are opaque to the core. Sampling is not here: one law, spec/sampler.

Memory
  info() -> {"memory_size": bytes of RAM / VRAM, "max_recommended_working_set_size": bytes the device may hold} (empty values when unknown)
  active_bytes() / cache_bytes()                   memory held by live tensors / by the allocator's buffer cache
  clear_cache()                                    hand the allocator's buffer cache back
Tensors and sync
  ids(list[int]) -> int32 vector                   token ids as a device tensor
  async_eval(*t)                                   submit work without waiting (a no-op where the framework is eager)
"""
from __future__ import annotations


class Device:
    def info(self) -> dict:
        return {}

    def active_bytes(self) -> int:
        return 0

    def cache_bytes(self) -> int:
        return 0

    def clear_cache(self) -> None:
        pass

    def ids(self, toks):
        raise NotImplementedError

    def async_eval(self, *t) -> None:
        pass

class RuntimeDevice(Device):
    def __init__(self, framework: str):
        from kyojin_core.engine.runtime_iface import get_runtime
        self.framework, self.rt = framework, get_runtime(framework)

    @property
    def ops(self):
        """loaded on first use: installing a device (an engine over a host stepper) needs no array library"""
        from kyojin_core.graph.ops import get_ops
        return get_ops(self.framework)

    def info(self) -> dict:
        try:
            return self.rt.device_info()
        except Exception:                                                    # noqa: BLE001
            return {}

    def active_bytes(self) -> int:
        return self.rt.active_bytes()

    def cache_bytes(self) -> int:
        return self.rt.cache_bytes()

    def clear_cache(self) -> None:
        self.rt.empty_cache()

    def ids(self, toks):
        return self.ops.asarray(toks, "int32")

    def async_eval(self, *t) -> None:
        self.rt.submit(*t)


_dev: Device | None = None


def install(framework: str) -> Device:
    d = RuntimeDevice(framework)
    set_device(d)
    return d


def set_device(d: Device) -> None:
    global _dev
    _dev = d


def installed() -> Device | None:
    return _dev


def get() -> Device:
    if _dev is None:
        raise RuntimeError("kyojin_core: no device installed (device.install(framework))")
    return _dev
