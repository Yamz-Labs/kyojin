# SPDX-License-Identifier: MIT
"""a row bucket of the slot arena lives as long as the server: it keeps no executor of a session (whose own K/V stores would stay with it after the close)"""
import gc
import types
import weakref

import pytest

pytest.importorskip("torch")

from kyojin_core.engine import graph_decode_ops as G  # noqa: E402


class _Ex:
    def __init__(self):
        self.g, self.w, self.state = object(), {}, {"a": {"kk": object()}}


def test_a_bucket_keeps_the_graph_and_no_session(monkeypatch):
    def layout(self, execs, seg, wrap, total=None):
        self.execs, self.seg, self.N, self.rows = list(execs), seg, len(execs), seg[0]
        self._stage = ["row stage of the template"]                  # what a layout builds for a graph with host-read rows
        return self

    monkeypatch.setattr(G.Round, "_layout", layout)
    monkeypatch.setattr(G.Round, "_step_graph", lambda self, *a, **k: ((1, {}), False))
    ops = types.SimpleNamespace(slots=lambda *a: None, pinned_i32=lambda n: None, feed=lambda self, toks, poss, **k: poss)
    ex, arena = _Ex(), types.SimpleNamespace(dummy=2, stores={}, lone=lambda n, s: None, sync=lambda *a: None, mark=lambda *a: None, version=0)
    init = G.Round.__init__
    monkeypatch.setattr(G.Round, "__init__", lambda self, *a, **k: (init(self, *a, **k), setattr(self, "o", ops))[0])
    r = G.Round.slot_arena(ex, arena, 2)
    assert [e.g for e in r.execs] == [ex.g] * 2 and ex.state["a"]
    assert r._stage == []                                              # the template shares session 0's n-gram history: staging through it hashed every row there
    r._estage, r.graphs = None, {}
    r.rows_meta = ([ex], [0], [0])
    r.run([5], [3])
    seen = weakref.ref(ex)
    del ex
    gc.collect()
    assert seen() is None
