"""Cold Engram reads (DS4.1 Mac: cold 8192-row chunk ~7 s vs V1 3.85 s, the first Engram layer's read on the critical path):
  * the C reader takes wide parts on an F_NOCACHE fd; a narrow part (`.scale`, 8 bytes per row) stays on the map (V1 engram_rows ROWREAD_MIN_WIDTH), cached in app memory after the first read;
  * 64 native threads on macOS (V1 ROWREAD_THREADS), 32 elsewhere;
  * the Engram tables of a model share ONE prefetch worker: the jobs of a chunk run layer after layer in submit order (V1 EngramTables._pre),
    so the first layer is not slowed by the later layers' reads.
CPU only."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from kyojin_core.weights import rowtable as RT
from kyojin_core.weights.rowtable import Segment, SsdRowTable


def _table(tmp_path, n=5000, wide=256, narrow=8, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 256, (n, wide), dtype=np.uint8)
    s = rng.integers(0, 256, (n, narrow), dtype=np.uint8)
    f = tmp_path / "t.bin"
    f.write_bytes(b"\x00" * 13 + w.tobytes() + s.tobytes())
    parts = {"weight": [Segment(0, n, str(f), 13, wide)], "scale": [Segment(0, n, str(f), 13 + w.nbytes, narrow)]}
    return SsdRowTable(parts, threads=4), w, s


def _need_native():
    from kyojin_core.weights import native_io as nio
    if nio.native_io() is None:
        pytest.skip("no native reader (gcc)")


@pytest.mark.parametrize("mw,want", [(None, {"weight"}), ("64", {"weight"}), ("0", {"weight", "scale"}), ("9", {"weight"}), ("8", {"weight", "scale"})])
def test_native_big_min_width_filters_parts(tmp_path, monkeypatch, mw, want):
    _need_native()
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    if mw is not None:
        monkeypatch.setattr(RT, "NATIVE_MIN_WIDTH", int(mw))
    tb, w, s = _table(tmp_path)
    seen = []
    real = tb._native_big
    monkeypatch.setattr(tb, "_native_big", lambda u, out: seen.append(real(u, out)) or seen[-1])
    rows = np.random.default_rng(1).integers(0, 5000, 7000)
    got = tb.read(rows)
    assert seen == [want]
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])     # native mix: same bytes


def test_hot_request_reads_no_part_natively(tmp_path, monkeypatch):
    monkeypatch.setattr(RT, "NOCACHE", False)                 # compatibility mode: page-cache map allowed (not the macOS default)
    tb, w, s = _table(tmp_path)
    monkeypatch.setattr(tb, "_mostly_hot", lambda u: True)
    monkeypatch.setattr(tb, "_native_big", lambda u, out: pytest.fail("hot request must stay on the map"))
    rows = np.arange(4999, -1, -2)
    got = tb.read(rows)
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])


def test_no_native_reader_falls_back_to_the_map(tmp_path, monkeypatch):
    tb, w, s = _table(tmp_path)
    monkeypatch.setattr(tb, "_mostly_hot", lambda u: False)
    from kyojin_core.weights import native_io as nio
    saved = list(nio._NIO)
    nio._NIO[0], nio._NIO[1] = None, True                      # tried, no native reader (as without gcc)
    try:
        rows = np.random.default_rng(2).integers(0, 5000, 6000)
        got = tb.read(rows)
    finally:
        nio._NIO[:] = saved
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])


@pytest.mark.parametrize("plat,want", [("darwin", 64), ("linux", 128)])
def test_native_threads(monkeypatch, plat, want):
    monkeypatch.setattr(RT.sys, "platform", plat)
    assert RT.native_threads() == want


def test_native_reader_gets_the_thread_count(tmp_path, monkeypatch):
    """the C call receives native_threads()"""
    tb, w, s = _table(tmp_path)
    got_nt = []

    class Lib:
        def rowtable_read(self, fd, off, loc, n, rb, dst, nt):
            got_nt.append(nt)
            import ctypes
            idx = np.ctypeslib.as_array(ctypes.cast(loc, ctypes.POINTER(ctypes.c_int64)), (n,))
            out = np.ctypeslib.as_array(ctypes.cast(dst, ctypes.POINTER(ctypes.c_uint8)), (n, rb))
            out[:] = w[idx]
            return 0
    from kyojin_core.weights import native_io as nio
    monkeypatch.setattr(nio, "native_io", lambda: Lib())
    monkeypatch.setattr(RT, "native_threads", lambda: 77)
    monkeypatch.setattr(tb, "_mostly_hot", lambda u: False)
    rows = np.random.default_rng(4).integers(0, 5000, 6000)
    got = tb.read(rows)
    assert got_nt == [77] and np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])


def test_nocache_table_reads_wide_parts_natively_and_only_maps_narrow_parts(tmp_path, monkeypatch):
    """macOS default: wide Engram rows take the C pread reader on an F_NOCACHE fd (the map would fill the unified buffer cache with a second
    resident copy); the narrow scale part stays on the map and is cached in app memory after the first read; bytes are identical."""
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    tb, w, s = _table(tmp_path)
    assert tb.nocache
    monkeypatch.setattr(tb, "_mostly_hot", lambda u: True)              # stale hot page cache must not route the wide part to the map
    seen, maps = [], []
    real_native, real_mm = tb._native_big, tb._mm
    def spy_native(u, out):
        done = real_native(u, out)
        seen.append(done)
        return done
    def spy_mm(k, seg):
        maps.append(k)
        return real_mm(k, seg)
    monkeypatch.setattr(tb, "_native_big", spy_native)
    monkeypatch.setattr(tb, "_mm", spy_mm)
    rows = np.random.default_rng(5).integers(0, 5000, 7000)
    got = tb.read(rows)
    assert seen == [{"weight"}] and "weight" not in maps and "scale" in maps
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    tb.close()


def test_nocache_fd_sets_f_nocache_on_darwin(tmp_path, monkeypatch):
    import fcntl
    if not hasattr(fcntl, "F_NOCACHE"):
        pytest.skip("F_NOCACHE not available")
    monkeypatch.setattr(RT, "NOCACHE", True)
    tb, w, s = _table(tmp_path)
    calls = []
    real = fcntl.fcntl
    def spy(fd, cmd, *a):
        calls.append(cmd)
        return real(fd, cmd, *a)
    monkeypatch.setattr(fcntl, "fcntl", spy)
    tb._fd(tb.parts["weight"][0].path)
    assert fcntl.F_NOCACHE in calls
    tb.close()


def test_nocache_off_keeps_the_page_cache_map_path(tmp_path, monkeypatch):
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", False)
    tb, w, s = _table(tmp_path)
    assert not tb.nocache
    monkeypatch.setattr(tb, "_mostly_hot", lambda u: True)
    monkeypatch.setattr(tb, "_native_big", lambda u, out: pytest.fail("hot request must stay on the map"))
    rows = np.arange(4999, -1, -2)
    got = tb.read(rows)
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    tb.close()


# ------------------------------------------------------------------------------------------------ one prefetch queue for the Engram group
class SlowTable:
    """stands in for SsdRowTable: prefetch runs a timed job on its pool, records start / end"""

    def __init__(self, name, log, dt=0.05):
        from concurrent.futures import ThreadPoolExecutor
        self.name, self.log, self.dt = name, log, dt
        self._pre_pool = ThreadPoolExecutor(max_workers=2)

    def share_prefetch(self, pool):
        self._pre_pool = pool

    def prefetch(self, rows):
        def run():
            self.log.append(("start", self.name, time.perf_counter()))
            time.sleep(self.dt)
            self.log.append(("end", self.name, time.perf_counter()))
            return self.name
        return self._pre_pool.submit(run)


def _engram_cls():
    pytest.importorskip("mlx.core")                  # backends.mlx imports mlx: skipped where mlx is absent
    import kyojin_core.backends.mlx  # noqa: F401  (production import order: backends.mlx first, mlx_engram imports it back)
    from kyojin_core.backends.mlx_engram import SsdEngramTable
    return SsdEngramTable


def _group(n, monkeypatch):
    SsdEngramTable = _engram_cls()
    log, group = [], []
    tabs = [SsdEngramTable(SlowTable(f"L{i}", log), i, group) for i in range(n)]
    return tabs, log, group


def test_group_reads_one_table_after_the_other(monkeypatch):
    tabs, log, group = _group(3, monkeypatch)
    pools = {id(t.rows._pre_pool) for t in tabs}
    assert len(pools) == 1 and tabs[0].rows._pre_pool._max_workers == 1 and group == tabs
    futs = [t.rows.prefetch(None) for t in tabs]
    assert [f.result() for f in futs] == ["L0", "L1", "L2"]
    assert [e[:2] for e in log] == [(w, n) for n in ("L0", "L1", "L2") for w in ("start", "end")]      # the first table has the drive for itself


def test_a_read_still_queued_is_done_by_the_caller(tmp_path):
    """a decode step's rows asked for while the worker reads a whole prompt: the caller does not wait for the queue"""
    tb, w, s = _table(tmp_path)
    gate = threading.Event()
    tb._pre_pool.shutdown(wait=False)
    tb.share_prefetch(ThreadPoolExecutor(max_workers=1))
    tb._pre_pool.submit(gate.wait, 30)                         # the prompt read under way
    rows, h0 = np.array([7, 3, 4999, 3]), RT.STATS.get("queue_skips", 0)
    fut = tb.prefetch(rows)
    try:
        got = tb.read(rows)
        assert not gate.is_set() and fut.cancelled() and RT.STATS["queue_skips"] == h0 + 1
    finally:
        gate.set()
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    assert not tb.pending(rows)


def test_native_calls_side_by_side_read_their_own_rows(tmp_path):
    """a small read inside a large one shares the C threads: both get their bytes, whatever the piece and thread counts; a short read is an error"""
    _need_native()
    from kyojin_core.weights.native_io import native_io
    tb, w, _ = _table(tmp_path)
    seg, lib, bad = tb.parts["weight"][0], native_io(), []

    def read(seed, n, nt):
        rng = np.random.default_rng(seed)
        for _ in range(20):
            u = np.unique(rng.integers(0, 5000, n)).astype(np.int64)
            out = np.zeros((len(u), 256), np.uint8)
            rc = lib.rowtable_read(tb._fd(seg.path), seg.offset, u.ctypes.data, len(u), 256, out.ctypes.data, nt)
            if rc or not np.array_equal(out, w[u]):
                bad.append((n, nt, rc))
    ths = [threading.Thread(target=read, args=a) for a in ((1, 6000, 64), (2, 24, 12), (3, 33, 2), (4, 3000, 7), (5, 1, 4))]
    [t.start() for t in ths]
    [t.join(60) for t in ths]
    assert not bad and not any(t.is_alive() for t in ths)
    u, out = np.arange(10 ** 6, 10 ** 6 + 500, dtype=np.int64), np.zeros((500, 256), np.uint8)
    assert lib.rowtable_read(tb._fd(seg.path), seg.offset, u.ctypes.data, 500, 256, out.ctypes.data, 8) != 0


def test_two_models_do_not_share_a_queue(monkeypatch):
    a, _, _ = _group(2, monkeypatch)
    b, _, _ = _group(2, monkeypatch)
    assert a[0].rows._pre_pool is a[1].rows._pre_pool and a[0].rows._pre_pool is not b[0].rows._pre_pool


def test_shared_queue_prefetch_hit_same_bytes(tmp_path, monkeypatch):
    """real SsdRowTables on the shared worker: the read of the prefetched rows takes the future (prefetch_hits) and returns the right rows"""
    SsdEngramTable = _engram_cls()
    group = []
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    t1, w1, s1 = _table(tmp_path / "a", seed=5)
    t2, w2, s2 = _table(tmp_path / "b", seed=6)
    e1, e2 = SsdEngramTable(t1, 1, group), SsdEngramTable(t2, 7, group)
    assert t1._pre_pool is t2._pre_pool
    r1 = np.ascontiguousarray(np.random.default_rng(7).integers(0, 5000, (300, 16)))
    r2 = np.ascontiguousarray(np.random.default_rng(8).integers(0, 5000, (300, 16)))
    h0 = RT.STATS["prefetch_hits"]
    t1.prefetch(r1)
    t2.prefetch(r2)
    g1, g2 = t1.read(r1), t2.read(r2)
    assert RT.STATS["prefetch_hits"] - h0 == 2
    assert np.array_equal(g1["weight"], w1[r1.reshape(-1)]) and np.array_equal(g2["scale"], s2[r2.reshape(-1)])


def test_native_part_is_not_read_again_from_the_map(tmp_path, monkeypatch):
    _need_native()
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    tb, w, s = _table(tmp_path)
    mapped = []
    real = tb._mm
    monkeypatch.setattr(tb, "_mm", lambda key, seg: mapped.append(key) or real(key, seg))
    rows = np.random.default_rng(9).integers(0, 5000, 7000)
    got = tb.read(rows)
    assert mapped == ["scale"]
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
