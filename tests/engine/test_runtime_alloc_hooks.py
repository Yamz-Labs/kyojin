# SPDX-License-Identifier: MIT
"""Every runtime adapter implements the allocator / device hooks of BackendRuntime (no backend routing at call sites)."""
import importlib.util

import pytest

from kyojin_core.engine import runtime_iface as RI

HOOKS = ("active_bytes", "peak_bytes", "reset_peak", "cache_bytes", "set_cache_limit", "set_wired_limit",
         "synchronize", "materialize", "device_info")


@pytest.mark.parametrize("name", ["mlx", "torch"])
def test_runtime_alloc_hooks(name):
    if importlib.util.find_spec("mlx" if name == "mlx" else "torch") is None:
        pytest.skip(f"{name} not installed")
    rt = RI.get_runtime(name)
    assert isinstance(rt, RI.BackendRuntime)
    for h in HOOKS:
        assert callable(getattr(rt, h)), h
    assert rt.active_bytes() >= 0 and rt.peak_bytes() >= 0 and rt.cache_bytes() >= 0
    assert isinstance(rt.device_info(), dict)
    rt.reset_peak(); rt.synchronize(); rt.materialize()


def test_protocol_lists_hooks():
    for h in HOOKS:
        assert h in RI.BackendRuntime.__dict__, h
