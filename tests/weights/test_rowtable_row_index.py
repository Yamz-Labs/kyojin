"""The row cache's index: exact LRU, the C one (rowtable_io.c) against the numpy fallback and against a plain list model."""
import threading
import time

import numpy as np
import pytest

from kyojin_core.weights import rowtable as RT
from kyojin_core.weights.native_io import native_io

ROW = 16


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    RT.clear_row_cache()
    RT._CACHE_TABLES.clear()
    monkeypatch.setattr(RT, "ROW_CACHE_BYTES", 1 << 26)
    yield
    RT.clear_row_cache()
    RT._CACHE_TABLES.clear()


@pytest.fixture(params=["native", "fallback"])
def make(request, monkeypatch):
    if request.param == "native" and native_io() is None:
        pytest.skip("no compiler")
    if request.param == "fallback":
        monkeypatch.setattr(RT, "native_io", lambda: None)

    def _make(cap):
        c = RT._TableRowCache(ROW, max_rows=cap)
        assert c.cap == cap
        assert isinstance(c._index, RT._NativeRowIndex if request.param == "native" else RT._SortedRowIndex)
        return c
    return _make


def _bytes(rows):
    return (np.asarray(rows, np.int64)[:, None] * 31 + np.arange(ROW)).astype(np.uint8)


def _put(c, rows):
    rows = np.asarray(rows, np.int64)
    c.put(rows, _bytes(rows))


def _held(c, universe):
    hit, vals = c.get(np.asarray(universe, np.int64))
    rows = np.asarray(universe, np.int64)[hit]
    if len(rows):
        assert np.array_equal(vals, _bytes(rows))
    return rows.tolist()


@pytest.mark.parametrize("cap", [0, 1, 2, 64, 97])
def test_exact_lru_against_a_list_model(make, cap):
    c, model = make(cap), []                                     # model: least recent first
    rng = np.random.default_rng(cap)
    for _ in range(300):
        u = np.unique(rng.integers(0, 3 * cap + 5, int(rng.integers(1, cap + 8))))
        hit, vals = c.get(u)
        assert u[hit].tolist() == [r for r in u.tolist() if r in model]
        if hit.any():
            assert np.array_equal(vals, _bytes(u[hit]))
        for r in u[hit].tolist():
            model.remove(r)
            model.append(r)
        miss = u[~hit]
        _put(c, miss)
        if cap:
            model = (model + miss[-cap:].tolist())[-cap:]
        assert len(c._index) == len(model)


def test_repeated_and_already_cached_rows_keep_the_first_bytes(make):
    c = make(8)
    rows = np.array([3, 3, 5, 3], np.int64)
    arr = np.arange(4 * ROW, dtype=np.uint8).reshape(4, ROW)
    c.put(rows, arr)
    c.put(np.array([5], np.int64), arr[:1])                      # a concurrent insert of a cached row is dropped
    assert len(c._index) == 2
    hit, vals = c.get(np.array([3, 5], np.int64))
    assert hit.all() and np.array_equal(vals, arr[[0, 2]])


def test_clear_then_reuse(make):
    c = make(4)
    _put(c, range(10))
    assert _held(c, range(10)) == [6, 7, 8, 9]
    c.clear()
    assert _held(c, range(10)) == [] and len(c._index) == 0
    _put(c, range(20, 26))
    assert _held(c, range(30)) == [22, 23, 24, 25]


def test_several_slab_blocks(make, monkeypatch):
    monkeypatch.setattr(RT, "ROW_CACHE_BLOCK_ROWS", 7)
    c = make(20)
    _put(c, range(50))
    _put(c, range(100, 105))
    assert _held(c, range(200)) == [*range(35, 50), *range(100, 105)]


def test_threads_never_read_another_rows_bytes(make):
    c, bad = make(128), []

    def work(seed):
        rng = np.random.default_rng(seed)
        for _ in range(300):
            u = np.unique(rng.integers(0, 600, 40))
            hit, vals = c.get(u)
            if hit.any() and not np.array_equal(vals, _bytes(u[hit])):
                bad.append(seed)
            _put(c, u[~hit])

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not bad and len(c._index) == 128


@pytest.mark.parametrize("cap", [1, 1024, 1025, 100_000])
def test_native_metadata_is_at_most_32_bytes_a_row(cap):
    lib = native_io()
    if lib is None:
        pytest.skip("no compiler")
    ix = RT._NativeRowIndex(lib, cap)
    meta = sum(a.nbytes for a in (ix.keys, ix.prev, ix.next, ix.chain, ix.bucket))
    assert meta <= 28 * cap


@pytest.mark.parametrize("n,limit_ms", [(288, 0.3), (98_000, 60.0)])
def test_put_into_a_full_cache_stays_in_budget(n, limit_ms):
    """median of fresh-row puts (each evicts n rows) at 131072 rows x 264 bytes"""
    if native_io() is None:
        pytest.skip("no compiler")
    cap = 1 << 17
    RT.ROW_CACHE_BYTES = cap * (264 + RT.ROW_CACHE_META_BYTES)     # restored by the fixture
    c = RT._TableRowCache(264, max_rows=cap)
    c.put(np.arange(cap, dtype=np.int64), np.zeros((cap, 264), np.uint8))
    assert len(c._index) == cap
    arr, ms = np.ones((n, 264), np.uint8), []
    for i in range(1, 10):
        rows = np.arange(n, dtype=np.int64) + i * cap
        t = time.perf_counter()
        c.put(rows, arr)
        ms.append(1e3 * (time.perf_counter() - t))
    assert len(c._index) == cap and c.get(rows)[0].all()
    assert sorted(ms)[len(ms) // 2] <= limit_ms
