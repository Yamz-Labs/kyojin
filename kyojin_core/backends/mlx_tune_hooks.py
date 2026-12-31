# SPDX-License-Identifier: MIT
"""MLX backend for `kyojin_core.tune.core`.

Loaded lazily from `tune/core.py` so `kyojin_core/tune/` stays 100% backend-neutral.
"""
from __future__ import annotations

import mlx.core as mx

from kyojin_core.tune.core import ArrayBackend


class MlxBackend(ArrayBackend):
    """mlx arrays on the default device."""

    framework = "mlx"

    def __init__(self):
        self.mx, self.name = mx, "mlx"

    def validators(self) -> dict:
        info = mx.metal.device_info() if hasattr(mx, "metal") and mx.metal.is_available() else {}
        return {"backend": "mlx", "arch": str(info.get("architecture", "cpu")), "runtime": str(getattr(mx, "__version__", "?"))}

    def sync(self):
        self.mx.synchronize() if hasattr(self.mx, "synchronize") else None
