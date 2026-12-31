# SPDX-License-Identifier: MIT
"""Env-switch helpers shared across engines, backends, graph, and spec (true leaf module: stdlib only)."""
from __future__ import annotations

import os

OFF_VALUES = ("0", "off", "false", "no")                               # the one spelling of "switched off" for an env switch


def env_on(name: str, default: str = "1") -> bool:
    """env switch read per call: on unless its value is 0 / off / false / no (case-insensitive); unset = `default`"""
    return os.environ.get(name, default).strip().lower() not in OFF_VALUES


def spec_env_on() -> bool:
    return env_on("KYOJIN_SPEC")                                       # kill flag of the default-on speculative decode (read per call, /admin/flags)


def env_int(name: str, default: int, lo: int | None = None) -> int:
    """int env value read per call: unset / empty / not an integer = `default`; `lo` clamps from below"""
    try:
        v = int(os.environ.get(name) or default)
    except ValueError:
        v = default
    return v if lo is None else max(lo, v)


def env_float(name: str, default: float) -> float:
    """float env value read per call: unset / empty / not a number = `default`"""
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default
