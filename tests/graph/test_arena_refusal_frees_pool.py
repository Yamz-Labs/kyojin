"""a slot arena refused for VRAM on its attention KV hands back the recurrent-state tensors it had already allocated for the names before it (q27 at 32 slots:
9 GiB of history planes next to per-set graphs, which left room for 8 of 32 users)."""
import types

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402

from kyojin_core.graph.arena import SlotArena  # noqa: E402


def _arena(monkeypatch, free_gib):
    monkeypatch.setenv("KYOJIN_ARENA_MARGIN_GIB", "0.5")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (int(free_gib * 2 ** 30), 24 * 2 ** 30))
    nodes = [types.SimpleNamespace(state="g0", block="gdn"), types.SimpleNamespace(state="a0", block="attn_gqa")]
    ar = SlotArena(types.SimpleNamespace(nodes=nodes), 4, 256, "cpu")
    ar.dev = types.SimpleNamespace(type="cuda")                           # the free-VRAM test runs; tensors below stay on the cpu through _t().zeros(device=...)
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: torch.empty(*a, **{**k, "device": "cpu"}), raising=True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev=None: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    kv = {k: torch.zeros(1, 16, 8, dtype=torch.int32 if k in ("kk", "vv") else torch.half) for k in ("kk", "vv", "sk", "sv")}      # the packed layout [1, cap, words]
    kv["_kvfmt"] = (4, 4)
    st = {"g0": {"conv": torch.zeros(1, 4, 3), "rec": torch.zeros(1, 4, 512, 1024)}, "a0": kv}
    return ar, types.SimpleNamespace(state=st)


def test_refused_pool_holds_no_tensor(monkeypatch):
    ar, ex = _arena(monkeypatch, 0.01)
    assert ar.adopt(1, ex) is False
    assert ar.off_why is not None and "needs" in ar.off_why
    assert ar.t == {}


def test_a_fitting_arena_keeps_both(monkeypatch):
    ar, ex = _arena(monkeypatch, 8.0)
    assert ar.adopt(1, ex) is True
    assert set(ar.t) == {"g0", "a0"}
