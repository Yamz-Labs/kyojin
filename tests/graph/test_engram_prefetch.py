from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.engine.host_rows import HostRows
from kyojin_core.engine.ngram_hash import engram_compute_ids

P = dict(ngram=3, heads=2, mult=[3, 5, 7], primes=[1009, 1013, 1019, 1021], offs=[0, 1009, 2022, 3041], token_map=np.arange(500), pad_id=0)


class _Tab:
    def __init__(self):
        self.got = []

    def prefetch(self, ids):
        self.got.append(np.asarray(ids).copy())


def _ex(state):
    tab = _Tab()
    node = SimpleNamespace(id="l1.engram", block="engram", params=dict(P), weights={"table": "t"}, state="s1")
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[node]), be=TorchRef, w=lambda name: tab, state={"s1": state})
    return ex, tab


def test_prefetch_ids_match_the_sequential_pass_and_leave_state_alone():
    rng = np.random.default_rng(0)
    c0, c1, c2 = (rng.integers(1, 500, 37) for _ in range(3))
    st = {}
    engram_compute_ids(c0, st, **P)                # chunk 0 already ran
    snap = st["toks"].copy()
    ex, tab = _ex(st)
    HostRows(ex).read_ahead(c1, c2)                         # chunk 1 about to run, chunk 2 after it
    assert np.array_equal(st["toks"], snap) and len(tab.got) == 2
    ref = dict(st)
    ref["toks"] = snap.copy()
    ids1, _ = engram_compute_ids(c1, ref, **P)
    ids2, _ = engram_compute_ids(c2, ref, **P)
    assert np.array_equal(tab.got[0], ids1) and np.array_equal(tab.got[1], ids2)


def test_first_chunk():
    rng = np.random.default_rng(1)
    c0 = rng.integers(1, 500, 20)
    ex, tab = _ex({})
    HostRows(ex).read_ahead(c0)
    ids0, _ = engram_compute_ids(c0, {}, **P)
    assert len(tab.got) == 1 and np.array_equal(tab.got[0], ids0)


def test_lookahead_is_submitted_in_consumption_order():
    """chunk-major, then layer order: a one-worker (FIFO) prefetch pool must read the first chunk of every layer before any later chunk"""
    got = []

    class Tab:
        def __init__(self, name):
            self.name = name

        def prefetch(self, ids):
            got.append((self.name, np.asarray(ids).copy()))
    tabs = {"ta": Tab("a"), "tb": Tab("b")}
    nodes = [SimpleNamespace(id=f"l{i}.engram", block="engram", params=dict(P), weights={"table": t}, state=f"s{i}") for i, t in enumerate(("ta", "tb"))]
    ex = SimpleNamespace(g=SimpleNamespace(nodes=nodes), be=TorchRef, w=lambda name: tabs[name], state={"s0": {}, "s1": {}})
    rng = np.random.default_rng(2)
    c0, c1 = rng.integers(1, 500, 30), rng.integers(1, 500, 30)
    HostRows(ex).read_ahead(c0, c1)
    ref = {}
    i0, _ = engram_compute_ids(c0, ref, **P)
    i1, _ = engram_compute_ids(c1, ref, **P)
    assert [n for n, _ in got] == ["a", "b", "a", "b"]
    assert all(np.array_equal(g, r) for (_, g), r in zip(got, (i0, i0, i1, i1)))
