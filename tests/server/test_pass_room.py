"""server/batch_vram.vram_row_cap: the rows a prompt pass may take. A device with its own memory fills it down to the margin; one that shares the
system's RAM takes at most half of what is free above it, because the pass allocates in one burst."""
import types

import pytest

from kyojin_core.server import batch_vram as V

GIB, ROW = 2 ** 30, 1 << 20                                   # 1024 rows a GiB
MARGIN = V.VRAM_ROW_MARGIN_BYTES


def _device(monkeypatch, free, cached=0, host=None):
    state = {"free": int(free * GIB), "cached": int(cached * GIB)}
    rt = types.SimpleNamespace(mem_info=lambda *a: (state["free"], 128 * GIB), cache_bytes=lambda *a: state["cached"])
    monkeypatch.setattr(V, "_rt", lambda: rt)
    return state, lambda: (state["free"] if host is None else int(host * GIB), 128 * GIB)


def _cap(rows, host_fn, unified, flush=None):
    return V.vram_row_cap(rows, 0, ROW, unified=unified, host_mem_fn=host_fn, flush=flush)


def test_own_memory_fills_down_to_the_margin(monkeypatch):
    _, host = _device(monkeypatch, 12.75)
    assert _cap(8192, host, False) == (8192, False)


def test_shared_memory_takes_half_of_the_room(monkeypatch):
    _, host = _device(monkeypatch, 12.75)
    rows, capped = _cap(8192, host, True)
    assert capped and rows == int((12.75 * GIB - MARGIN) // 2 // ROW) == 6144
    assert 12.75 * GIB - rows * ROW >= rows * ROW + MARGIN    # what is left takes the same fall again


@pytest.mark.parametrize("free", [40.0, 100.0])
def test_shared_memory_with_room_reads_the_whole_pass(monkeypatch, free):
    _, host = _device(monkeypatch, free)
    assert _cap(8192, host, True) == (8192, False)


def test_shared_memory_counts_the_allocator_cache_as_free(monkeypatch):
    _, host = _device(monkeypatch, 6.75, cached=6.0)          # after a pass: its blocks are still cached
    assert _cap(8192, host, True)[0] == 6144


def test_shared_memory_is_bounded_by_what_the_host_has(monkeypatch):
    _, host = _device(monkeypatch, 40.0, host=8.75)           # other processes hold the RAM the device still calls free
    assert _cap(8192, host, True) == (4096, True)


def test_a_short_pass_empties_the_cache_and_reads_again(monkeypatch):
    state, host = _device(monkeypatch, 4.75, cached=8.0)
    asked = []

    def flush(short):
        asked.append(short)
        state["free"], state["cached"] = state["free"] + state["cached"], 0
    assert _cap(8192, host, True, flush)[0] == 6144
    assert asked and asked[0] > 0


@pytest.mark.parametrize("shares", [False, True])
def test_a_card_as_large_as_the_ram_is_not_shared_memory(monkeypatch, shares):
    """24 GiB of its own beside 32 GiB of RAM: _unified's size test alone called it shared, and a prompt pass got half of the room"""
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    rt = types.SimpleNamespace(mem_info=lambda *a: (4 * GIB, 24 * GIB), cache_bytes=lambda *a: 0, accel=lambda: True, shares_host_memory=lambda *a: shares)
    monkeypatch.setattr(BE, "_rt", lambda: rt)
    seen = []
    monkeypatch.setattr(V, "vram_row_cap", lambda rows, n_dec, per, **k: (seen.append(k["unified"]), (rows, False))[1])
    eng = object.__new__(BE.BatchGraphEngine)
    eng._host_mem_info = lambda: (20 * GIB, 31 * GIB)
    assert eng._unified() is shares and eng._vram_rows(4096) == 4096
    assert seen == [shares]
