# SPDX-License-Identifier: MIT
"""Image input for every pack and every backend: one contract, config-driven towers, no model-name branch.

    kyojin_core.vision.base      the CONTRACT (VisionTower protocol, Prepared, VisionOut, Plan, Span) + Vision, the family.vision object
                                 the server uses (plan / expand / real_ids on the HTTP thread, rows / overlay / deepstack on the engine thread)
    kyojin_core.vision.toy       a tiny numpy tower for CPU tests (vision_config.model_type "kyojin_toy")
    kyojin_core.vision.load(pack, device) -> Vision | None    the tower registered for the pack's vision_config.model_type, None without one
"""
from .base import (BACKENDS, VID_BASE, Plan, Prepared, Span, Vision, VisionError, VisionOut, VisionTower, deepstack_add, backend_of, import_towers, load, overlay,
                   prepare_spans, register, touches, towers, wire)

__all__ = ["BACKENDS", "backend_of", "import_towers", "VID_BASE", "Plan", "Prepared", "Span", "Vision", "VisionError", "VisionOut", "VisionTower", "deepstack_add", "load", "overlay",
           "prepare_spans", "register", "touches", "towers", "wire"]
