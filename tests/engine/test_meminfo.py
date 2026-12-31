# SPDX-License-Identifier: MIT
"""kyojin_core/_meminfo.py and what each caller makes of it: which field it wants, what it falls back to, and whether the allocator's cache counts."""
import io
import sys
import types

import pytest

from kyojin_core import _meminfo
from kyojin_core.engine import kv_budget, runtime_iface
from kyojin_core.graph import sessions
from kyojin_core.server import batch_vram, slots

GIB = 1 << 30
# "kB" as the kernel writes it; HugePages_Total has no unit
TEXT = "MemTotal:       67108864 kB\nMemFree:         8388608 kB\nMemAvailable:   33554432 kB\nHugePages_Total:       0\n"


def proc(monkeypatch, text):
    """/proc/meminfo reads as `text`; None = there is no such file"""
    def fake(path, *a, **k):
        assert path == "/proc/meminfo"
        if text is None:
            raise FileNotFoundError(path)
        return io.StringIO(text)
    monkeypatch.setattr(_meminfo, "open", fake, raising=False)


def test_fields_are_bytes(monkeypatch):
    proc(monkeypatch, TEXT)
    assert _meminfo.read_meminfo() == {"MemTotal": 64 * GIB, "MemFree": 8 * GIB, "MemAvailable": 32 * GIB, "HugePages_Total": 0}
    assert _meminfo.host_mem() == (32 * GIB, 64 * GIB)


def test_missing_file_and_odd_lines(monkeypatch):
    proc(monkeypatch, None)
    assert _meminfo.read_meminfo() == {} and _meminfo.host_mem() is None
    proc(monkeypatch, "no colon\nEmpty:\nWord: x kB\nMemTotal: 4 kB\n")
    assert _meminfo.read_meminfo() == {"MemTotal": 4096} and _meminfo.host_mem() is None


def test_torch_engines_share_the_pair():
    assert sessions._host_mem is _meminfo.host_mem and batch_vram.host_mem_info is _meminfo.host_mem


def test_slots_takes_the_device_then_memavailable_then_unified(monkeypatch):
    monkeypatch.setattr(runtime_iface, "accel_free_bytes", lambda device=None: 5 * GIB)
    monkeypatch.setattr(runtime_iface, "unified_free_bytes", lambda: 7 * GIB)
    proc(monkeypatch, TEXT)
    assert slots.free_bytes() == 5 * GIB
    monkeypatch.setattr(runtime_iface, "accel_free_bytes", lambda device=None: None)
    assert slots.free_bytes() == 32 * GIB
    proc(monkeypatch, "MemAvailable: 1024 kB\n")                       # MemTotal is not asked for
    assert slots.free_bytes() == 1 << 20
    for text in (None, "MemTotal: 4 kB\nMemFree: 4 kB\n"):             # MemFree is no stand-in
        proc(monkeypatch, text)
        assert slots.free_bytes() == 7 * GIB


def test_kv_budget_on_linux_wants_memavailable(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    proc(monkeypatch, TEXT)
    assert kv_budget.reclaimable_parts() == {"free": 32 * GIB, "file_cache": 0, "purgeable": 0}
    for text in (None, "MemFree: 4 kB\n"):
        proc(monkeypatch, text)
        assert kv_budget.reclaimable_parts() is None


def test_page_cache_pressure_reads_memfree_not_memavailable(monkeypatch):
    fastload = pytest.importorskip("kyojin_core.weights.fastload")
    proc(monkeypatch, TEXT)                                            # 8 GiB free < 6.4 + 4, with 32 GiB available
    assert fastload._mem_pressure() is True
    proc(monkeypatch, TEXT.replace("MemFree:         8388608", "MemFree:        16777216"))
    assert fastload._mem_pressure() is False
    for text in (None, "MemTotal: 4 kB\n"):
        proc(monkeypatch, text)
        assert fastload._mem_pressure() is True


def test_device_free_readers_leave_the_allocator_cache_out(monkeypatch):
    rt = types.SimpleNamespace(mem_info=lambda: (10 * GIB, 24 * GIB), cache_bytes=lambda: 3 * GIB, accel=lambda: True)
    monkeypatch.setattr(batch_vram, "_rt", lambda: rt)
    assert batch_vram.dev_free_bytes(False) == 10 * GIB
    assert batch_vram.dev_free_bytes(True, lambda: (6 * GIB, 64 * GIB)) == 6 * GIB
    assert batch_vram.dev_free_bytes(True, lambda: None) == 10 * GIB
    assert batch_vram.device_free() == (10 * GIB, 3 * GIB)             # the cache is reported beside, not added


def test_alloc_free_bytes_counts_the_allocator_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import caps
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (10 * GIB, 24 * GIB))
    monkeypatch.setattr(caps, "allocator_bytes", lambda *a: (1 * GIB, 4 * GIB))
    assert caps.alloc_free_bytes() == 13 * GIB
