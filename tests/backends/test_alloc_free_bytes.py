# SPDX-License-Identifier: MIT
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps

G = 2 ** 30


def test_alloc_free_bytes_counts_cached_unused_blocks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (3 * G, 24 * G))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 5 * G)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 4 * G)
    assert caps.alloc_free_bytes() == 4 * G and caps.free_vram_bytes("cuda") == 4 * G
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 6 * G)     # never below the device's own free memory
    assert caps.alloc_free_bytes() == 3 * G


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an accelerator")
def test_allocator_bytes_reads_the_same_counters_as_torch():
    held = torch.empty(3 << 20, device="cuda", dtype=torch.uint8)
    assert caps.allocator_bytes() == (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
    assert caps.allocator_bytes(None, "peak") == (torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
    del held
