"""Round.run of a batch: when the graph is dropped (recapture, failed capture, eager key, new-key warm step) every output it owns (out, outs) must be
dropped with it. A stale outs kept a block of the released graph pool alive; freeing it later hit a released pool (SEGV at N >= 4 on ROCm).
CPU-only: the capture / allocator calls are faked, the outputs are weak-referenceable tracers."""
import gc
import types
import weakref

import pytest
pytest.importorskip("torch")
import torch

import kyojin_core.backends.cuda.graph_decode as gd
from kyojin_core.engine import graph_decode_ops as gdo


class Tracer(dict):
    """weak-referenceable stand-in for a graph output dict / tensor"""


class FakeGraph:
    def replay(self):
        pass


class FakeRD:
    on = False

    def set(self, v):
        pass


def make_bg(monkeypatch, key=("k1",), caps=("k1",)):
    bg = object.__new__(gd.Round)
    bg.execs, bg.N, bg.warm, bg.seen, bg.rows = [types.SimpleNamespace(state={})], 1, 0, 1, 1
    bg._h = torch.zeros(2, 1, dtype=torch.long)
    bg.seg = [1]
    bg.tok, bg.pos = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)
    bg._rd = FakeRD()
    bg._stage, bg._estage = [], None
    bg.kind, bg._owner, bg.pool, bg.wrap = "batch", "BatchGraphDecode", None, None
    bg.n_eager = bg.n_replay = bg.n_capture = 0
    bg._eager_keys, bg._warm_keys = set(), {}
    bg.cur = caps
    bg._caps = lambda: bg.cur
    bg._eager = lambda: (Tracer(), Tracer())
    bg.key = key
    stale = {"out": Tracer(), "outs": Tracer()}
    bg.g, bg.out, bg.outs = FakeGraph(), stale["out"], stale["outs"]
    refs = {k: weakref.ref(v) for k, v in stale.items()}
    monkeypatch.setattr(gdo, "pos_tables", lambda: ())
    monkeypatch.setattr(gdo.Round, "_warm", lambda self, fn: fn())
    monkeypatch.setattr(gdo.Round, "_new_graph", lambda self: FakeGraph())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda *a, **k: None)
    del stale
    return bg, refs


def gone(refs):
    gc.collect()
    return {k: r() is None for k, r in refs.items()}


def test_eager_key_drops_stale_outputs(monkeypatch):
    bg, refs = make_bg(monkeypatch)
    bg.cur = ("k2",)
    bg._eager_keys.add(("k2",))                                       # this key's capture failed once -> eager
    bg.run([1], [0])
    assert bg.g is None and bg.out is None
    assert all(gone(refs).values()), gone(refs)


def test_new_key_warm_step_drops_stale_outputs(monkeypatch):
    bg, refs = make_bg(monkeypatch)
    bg.cur = ("k2",)
    monkeypatch.setattr(gdo.Round, "_may_warm", lambda self: True)
    bg.run([1], [0])
    assert bg.g is None and bg.out is None
    assert all(gone(refs).values()), gone(refs)


def test_recapture_drops_stale_outputs_before_capture(monkeypatch):
    bg, refs = make_bg(monkeypatch)
    bg.cur = ("k2",)
    monkeypatch.setattr(gdo.Round, "_may_warm", lambda self: False)
    seen = {}

    def cap(o, g, fn, pool, owner, states=()):
        seen.update(gone(refs))                                       # the old pool must be free of its outputs BEFORE the new capture
        return Tracer(), Tracer()

    monkeypatch.setattr(gdo, "capture_into", cap)
    bg.run([1], [0])
    assert all(seen.values()), seen
    assert bg.n_capture == 1 and bg.outs is not None


def test_failed_capture_drops_everything(monkeypatch):
    bg, refs = make_bg(monkeypatch)
    bg.cur = ("k2",)
    monkeypatch.setattr(gdo.Round, "_may_warm", lambda self: False)
    monkeypatch.setattr(gdo, "capture_into", lambda *a, **k: None)
    bg.run([1], [0])
    assert bg.g is None
    assert bg.out is None
    assert ("k2",) in bg._eager_keys
    assert all(gone(refs).values()), gone(refs)
