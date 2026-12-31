# SPDX-License-Identifier: MIT
"""/proc/meminfo, parsed in one place (true leaf module: stdlib only). Host RAM only: no accelerator or allocator-cache reading belongs here
(those differ between callers: engine/runtime_iface.accel_free_bytes leaves the allocator's cache out, backends/caps.alloc_free_bytes counts it)."""
from __future__ import annotations


def read_meminfo() -> dict:
    """{field: bytes} of /proc/meminfo; {} where it cannot be read (not Linux). A line that is not "name: number" is left out."""
    out = {}
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                name, _, rest = line.partition(":")
                try:
                    out[name] = int(rest.split()[0]) * 1024
                except (IndexError, ValueError):
                    continue
    except (OSError, ValueError):
        return {}
    return out


def host_mem() -> tuple | None:
    """(MemAvailable, MemTotal) in bytes; None unless both are known"""
    m = read_meminfo()
    avail, total = m.get("MemAvailable"), m.get("MemTotal")
    return None if avail is None or total is None else (avail, total)
