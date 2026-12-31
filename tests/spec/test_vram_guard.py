"""spec/binder.py vram_ok: the MTP / drafter bind is skipped with one clear log line when the free VRAM is below the margin."""
import pytest

pytest.importorskip("torch")

from kyojin_core.spec import binder


def test_low_free_vram_auto_off():
    logs = []
    assert not binder.vram_ok("cuda:0", logs.append, free=int(1.5 * (1 << 30)))
    assert len(logs) == 1 and "spec auto-off: low free VRAM" in logs[0]


def test_enough_free_vram_binds():
    logs = []
    assert binder.vram_ok("cuda:0", logs.append, free=int((binder.MIN_FREE_GIB_DEFAULT + 1) * (1 << 30))) and not logs


def test_unknown_memory_never_blocks():
    assert binder.free_vram_bytes("cpu") is None and binder.free_vram_bytes(None) is None
    assert binder.vram_ok("cpu", lambda m: None)


def test_size_based_floor():
    gib = 1 << 30
    assert binder.size_need_gib(0) == binder.POOL_MARGIN_GIB and binder.size_need_gib(gib // 2) == binder.POOL_MARGIN_GIB + 0.5
    # Inkling2 RTX: 1.78 GiB free, small head KV -> binds (the flat 3.5 floor turned it off)
    assert binder.vram_ok("cuda:0", lambda m: None, free=int(1.78 * gib), head_kv_bytes=gib // 4)
    # a big head KV (many slots x long ctx) still blocks
    logs = []
    assert not binder.vram_ok("cuda:0", logs.append, free=int(1.78 * gib), head_kv_bytes=2 * gib) and len(logs) == 1


def test_reserve_charges_the_pool_margin_once_per_capacity(monkeypatch):
    from types import SimpleNamespace as NS

    from kyojin_core.backends.cuda import graph_decode
    from kyojin_core.spec.graph_spec import GraphSpec
    asked, free = [], [int(1.1 * (1 << 30))]
    monkeypatch.setattr(graph_decode, "reserve", lambda ex, n, lazy=None: None)
    monkeypatch.setattr(binder, "free_vram_bytes", lambda dev: free[0])
    gs = NS(ex=NS(dev="cuda:0"), dr=NS(reserve=asked.append), reserve_floor=100, vdepth=3, _head_cap=0, vram_off=False)
    GraphSpec._reserve(gs, 10)                       # a head on fixed rings declares no KV per token: the margin alone, not the bind-time floor
    assert asked == [105] and not gs.vram_off
    free[0] = 1 << 28                                # its graphs are resident now
    GraphSpec._reserve(gs, 50)
    assert asked == [105, 105] and not gs.vram_off
    GraphSpec._reserve(gs, 200)                      # a larger capacity is judged again
    assert len(asked) == 2 and gs.vram_off
