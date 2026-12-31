"""Bounded app-level hot-row cache for prefill-sized F_NOCACHE row reads (CPU only).

The cache keeps repeated prefill rows off NVMe while keeping one resident copy (the F_NOCACHE fd bypasses the OS page cache) and a fixed budget
counted by the server memory plan. Exact bytes must match the uncached path; the cache must never grow past ROW_CACHE_BYTES."""
import os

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


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch):
    RT.clear_row_cache()
    RT._CACHE_TABLES.clear()
    yield
    RT.clear_row_cache()
    RT._CACHE_TABLES.clear()


def test_prefill_repeat_hits_row_cache_without_native_read(tmp_path, monkeypatch):
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    tb, w, s = _table(tmp_path)
    rows = np.random.default_rng(1).integers(0, 5000, 7000)
    u = np.unique(rows)
    calls = []
    real = tb._native_big
    monkeypatch.setattr(tb, "_native_big", lambda uu, out: calls.append(len(uu)) or real(uu, out))
    h0, m0 = RT.STATS["cache_hits"], RT.STATS["cache_misses"]
    got1 = tb.read(rows)
    assert calls == [len(u)]
    assert np.array_equal(got1["weight"], w[rows]) and np.array_equal(got1["scale"], s[rows])
    assert RT.STATS["cache_hits"] - h0 == 0 and RT.STATS["cache_misses"] - m0 == len(u)
    got2 = tb.read(rows)
    assert calls == [len(u)]                                      # every row came from the app cache, no second NVMe read
    assert RT.STATS["cache_hits"] - h0 == len(u) and RT.STATS["cache_misses"] - m0 == len(u)
    assert np.array_equal(got2["weight"], w[rows]) and np.array_equal(got2["scale"], s[rows])
    tb.close()


def test_partial_hit_reads_only_missing_rows(tmp_path, monkeypatch):
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    tb, w, s = _table(tmp_path)
    rows1 = np.arange(0, 3000)
    rows2 = np.arange(1500, 4500)                                 # 1500 rows cached by the first read, 1500 new
    calls = []
    real = tb._native_big
    monkeypatch.setattr(tb, "_native_big", lambda uu, out: calls.append(len(uu)) or real(uu, out))
    tb.read(rows1)
    calls.clear()
    h0, m0 = RT.STATS["cache_hits"], RT.STATS["cache_misses"]
    got = tb.read(rows2)
    assert calls == [1500]                                        # only the uncached rows hit the C reader
    assert np.array_equal(got["weight"], w[rows2]) and np.array_equal(got["scale"], s[rows2])
    assert RT.STATS["cache_hits"] - h0 == 1500 and RT.STATS["cache_misses"] - m0 == 1500
    tb.close()


def test_cache_budget_bounds_lru(tmp_path, monkeypatch):
    monkeypatch.setattr(RT, "ROW_CACHE_BYTES", 20 * (64 + RT.ROW_CACHE_META_BYTES))
    RT.clear_row_cache()
    RT._CACHE_TABLES.clear()
    c = RT._TableRowCache(64)
    assert c.cap == 20 and c.budget_bytes <= RT.ROW_CACHE_BYTES
    rows = np.arange(25, dtype=np.int64)
    arr = np.random.default_rng(2).integers(0, 256, (25, 64), dtype=np.uint8)
    c.put(rows[:10], arr[:10])
    c.put(rows[10:20], arr[10:20])
    assert c.size() <= RT.ROW_CACHE_BYTES
    hit, vals = c.get(rows[:10])                                  # refresh the older half: rows 10..19 become the LRU half
    assert vals is not None and hit.all() and np.array_equal(vals, arr[:10])
    c.put(rows[20:25], arr[20:25])                                # evicts the 5 oldest stamps = rows 10..14
    assert c.size() <= RT.ROW_CACHE_BYTES
    hit, vals = c.get(rows)
    assert hit[:10].all() and not hit[10:15].any() and hit[15:25].all()
    assert vals is not None and np.array_equal(vals, np.concatenate([arr[:10], arr[15:25]]))
    RT.clear_row_cache()


def test_rowtable_stats_reports_hits_misses_and_rate():
    s = RT.rowtable_stats()
    assert {"cache_hits", "cache_misses", "cache_hit_rate", "cache_bytes", "cache_budget_bytes"} <= set(s)
    assert 0.0 <= s["cache_hit_rate"] <= 1.0 and s["cache_budget_bytes"] == RT.ROW_CACHE_BYTES


def test_row_cache_preallocates_slabs_before_first_read(tmp_path, monkeypatch):
    monkeypatch.setattr(RT, "NOCACHE", True)
    tb, _, _ = _table(tmp_path)
    assert tb._row_cache_obj is None                          # lazy table: not allocated until the load-time prewarm call
    assert RT.row_cache_budget_bytes() == RT.ROW_CACHE_BYTES
    c = tb._row_cache_obj
    assert c is not None and len(c._blocks) == len(range(0, c.cap, RT.ROW_CACHE_BLOCK_ROWS))
    assert all(b.nbytes > 0 for b in c._blocks) and len(c._index) == 0
    tb.close()


def test_row_cache_budget_is_counted_for_live_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(RT, "NOCACHE", True)
    tb, _, _ = _table(tmp_path)
    assert RT.row_cache_budget_bytes() == RT.ROW_CACHE_BYTES
    tb.close()
    assert RT.row_cache_budget_bytes() == 0
    monkeypatch.setattr(RT, "NOCACHE", False)
    tb0, _, _ = _table(tmp_path)
    assert not tb0.nocache and RT.row_cache_budget_bytes() == 0
    tb0.close()


def test_decode_small_reads_hit_row_cache_bitwise(tmp_path, monkeypatch):
    """Decode-sized requests (< 2048 unique rows, e.g. K=32) check and populate the bounded F_NOCACHE row cache:
    the 2nd read of the same rows hits RAM with 0 native preads and 0 misses, returning bit-exact bytes vs uncached."""
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    tb, w, s = _table(tmp_path, n=4096)
    rows = np.array([5, 6, 7, 100, 101, 5, 2048, 3000, 100, 4095, 0, 1, 2, 3,
                     40, 41, 42, 43, 999, 1000, 1001, 1500, 1501, 2500, 2501,
                     3500, 3501, 3999, 4000, 4001, 4094, 7], dtype=np.int64)
    u = np.unique(rows)
    assert len(u) < tb._BIG_MMAP
    calls = []
    real = tb._native_parts

    def counted(uu, out, min_width, *a, **k):
        """every native read of the wide parts that gave rows, threaded or a decode step's (a file system without RWF_NOWAIT, tmpfs, refuses the latter
        once a table); the narrow parts are read beside it (min_width 0)"""
        done = real(uu, out, min_width, *a, **k)
        if done and min_width:
            calls.append(len(uu))
        return done
    monkeypatch.setattr(tb, "_native_parts", counted)
    h0, m0 = RT.STATS["cache_hits"], RT.STATS["cache_misses"]
    got1 = tb.read(rows)
    assert calls == [len(u)]
    assert RT.STATS["cache_hits"] - h0 == 0 and RT.STATS["cache_misses"] - m0 == len(u)
    assert np.array_equal(got1["weight"], w[rows]) and np.array_equal(got1["scale"], s[rows])
    got2 = tb.read(rows)
    assert calls == [len(u)]                                      # 0 preads / native calls on 2nd read
    assert RT.STATS["cache_hits"] - h0 == len(u) and RT.STATS["cache_misses"] - m0 == len(u)
    assert np.array_equal(got2["weight"], w[rows]) and np.array_equal(got2["scale"], s[rows])
    # Partial hit: half cached, half new
    extra = np.arange(500, 516, dtype=np.int64)
    mixed = np.concatenate([u[:16], extra])
    calls.clear()
    h1, m1 = RT.STATS["cache_hits"], RT.STATS["cache_misses"]
    got3 = tb.read(mixed)
    assert calls == [len(extra)]
    assert RT.STATS["cache_hits"] - h1 == 16 and RT.STATS["cache_misses"] - m1 == len(extra)
    assert np.array_equal(got3["weight"], w[mixed]) and np.array_equal(got3["scale"], s[mixed])
    tb.close()


def test_native_coalesced_adjacent_rows_bitwise(tmp_path, monkeypatch):
    """Coalescing contiguous row runs inside rowtable_io.c produces bit-exact output across run boundaries and sparse gaps."""
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    monkeypatch.setattr(RT, "HOT_SAMPLE", 0)
    tb, w, s = _table(tmp_path, n=512)
    rows = np.concatenate([
        np.arange(0, 64, dtype=np.int64),
        np.array([70, 72, 74, 76], dtype=np.int64),
        np.arange(100, 180, dtype=np.int64),
        np.array([255, 256, 257, 400, 511], dtype=np.int64),
    ])
    got = tb.read(rows)
    assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    tb.close()


def test_resolve_row_cache_bytes_dynamic_and_env(monkeypatch):
    monkeypatch.delenv(RT.ROW_CACHE_ENV, raising=False)
    floor = RT.ROW_CACHE_DEFAULT_BYTES
    cap = RT.ROW_CACHE_MAX_BYTES
    # (1) Low or unknown free RAM keeps the 448 MiB floor
    monkeypatch.setattr(RT, "_free_ram_bytes", lambda: None)
    assert RT.resolve_row_cache_bytes() == floor
    assert RT.resolve_row_cache_bytes(free_bytes=0) == floor
    assert RT.resolve_row_cache_bytes(free_bytes=2 * 2 ** 30) == floor
    # (2) High free RAM scales up to min(4 GiB, 10% free)
    assert RT.resolve_row_cache_bytes(free_bytes=34 * 2 ** 30) == int(0.10 * 34 * 2 ** 30)
    assert RT.resolve_row_cache_bytes(free_bytes=40 * 2 ** 30) == cap
    assert RT.resolve_row_cache_bytes(free_bytes=128 * 2 ** 30) == cap
    # (3) KYOJIN_ROW_CACHE_MB env override honored (both below floor and above cap)
    monkeypatch.setenv(RT.ROW_CACHE_ENV, "256")
    assert RT.resolve_row_cache_bytes(free_bytes=64 * 2 ** 30) == 256 * 2 ** 20
    monkeypatch.setenv(RT.ROW_CACHE_ENV, "0")
    assert RT.resolve_row_cache_bytes(free_bytes=64 * 2 ** 30) == 0


def test_decode_small_reads_never_touch_the_map(tmp_path, monkeypatch):
    """a cold narrow part on the map is one page fault behind the other, on the step's critical path: the C reader takes it with the wide part"""
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    tb, w, s = _table(tmp_path)
    monkeypatch.setattr(tb, "_map_part_into", lambda *a: pytest.fail("read from the map"))
    for rows in ([7], [4999, 3, 3, 0], np.random.default_rng(5).integers(0, 5000, 40)):
        got = tb.read(np.asarray(rows))
        assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    tb.close()


@pytest.mark.parametrize("free_mib, env_mb, want", [
    (36.9, None, int(0.10 * 36.9 * 2 ** 20)),       # 10 % of the free memory
    (128, None, 4 << 20),                           # the cap
    (36.9, "2", 2 << 20), (36.9, "0", 0)])          # KYOJIN_ROW_CACHE_MB wins over the probe's floor too
def test_probe_read_before_budget_rebuilds_cache_to_postload_size(tmp_path, monkeypatch, free_mib, env_mb, want):
    """a probe reads the table before the load-time budget exists: that floor-sized cache is replaced, its slabs and reservation freed.
    Floor, cap and free memory are scaled by 1/1024 (448 KiB, 4 MiB) so the real cache is allocated."""
    from kyojin_core.engine import kv_budget as KB
    floor = 448 << 10
    monkeypatch.setattr(KB, "ROW_CACHE_DEFAULT_BYTES", floor)
    monkeypatch.setattr(KB, "ROW_CACHE_MAX_BYTES", 4 << 20)
    monkeypatch.setattr(RT, "ROW_CACHE_BYTES", floor)
    monkeypatch.setattr(RT, "_ROW_CACHE_AUTO_BYTES", [floor])
    monkeypatch.setattr(RT, "_free_ram_bytes", lambda: int(free_mib * 2 ** 20))
    monkeypatch.setattr(RT, "NOCACHE", True)
    if env_mb is None:
        monkeypatch.delenv(RT.ROW_CACHE_ENV, raising=False)
    else:
        monkeypatch.setenv(RT.ROW_CACHE_ENV, env_mb)
    tb, _, _ = _table(tmp_path, n=20000)
    slot = 256 + 8 + RT.ROW_CACHE_META_BYTES
    probe = tb._get_row_cache("weight")
    assert probe.cap == floor // slot and probe._blocks and not probe.planned
    assert RT.row_cache_budget_bytes() == want
    c = tb._row_cache_obj
    assert c is not probe and probe._blocks == [] and c.planned
    assert c.cap == want // slot and RT._CACHE_RESERVED[0] == c.budget_bytes <= want
    monkeypatch.setattr(RT, "_free_ram_bytes", lambda: 8 << 20)
    assert RT.row_cache_budget_bytes() == want and tb._row_cache_obj is c      # sized once: a later plan keeps the warm cache
    tb.close()
    assert RT._CACHE_RESERVED[0] == 0


def test_probe_rows_are_read_again_after_the_rebuild(tmp_path, monkeypatch):
    _need_native()
    monkeypatch.setattr(RT, "NOCACHE", True)
    monkeypatch.setenv(RT.ROW_CACHE_ENV, "1")
    tb, w, s = _table(tmp_path)
    rows = np.arange(0, 3000, 3)
    tb.read(rows)
    probe = tb._row_cache_obj
    RT.prewarm_row_caches()
    assert tb._row_cache_obj is not probe and len(tb._row_cache_obj._index) == 0
    for _ in range(2):
        got = tb.read(rows)
        assert np.array_equal(got["weight"], w[rows]) and np.array_equal(got["scale"], s[rows])
    tb.close()


def test_native_piece_is_short_for_prefill_sized_calls_only():
    _need_native()
    from kyojin_core.weights.native_io import native_io
    piece = native_io().rowtable_piece
    for n, nt, want in [(1, 1, 1), (32, 64, 1), (512, 64, 8), (512, 8, 32), (513, 8, 8), (98304, 64, 8), (98304, 32, 8), (600, 256, 3)]:
        assert piece(n, nt, 0) == want, (n, nt)
    assert piece(98304, 64, 1) == 32                              # rowtable_touch: neighbouring pages keep the long piece


@pytest.mark.parametrize("n_rows", [1, 511, 512, 513, 519, 20000])
@pytest.mark.parametrize("threads", [1, 7, 64])
def test_native_read_is_exact_on_both_piece_sizes(tmp_path, n_rows, threads):
    """sparse rows and long runs, pieces cutting the runs anywhere: the same bytes, nothing written past the last row"""
    _need_native()
    from kyojin_core.weights.native_io import native_io
    total, rb, base = 40000, 96, 13
    w = np.random.default_rng(3).integers(0, 256, (total, rb), dtype=np.uint8)
    f = tmp_path / "r.bin"
    f.write_bytes(b"\x00" * base + w.tobytes())
    run = np.arange(n_rows // 2, dtype=np.int64) + 100
    sparse = np.random.default_rng(n_rows).choice(np.arange(20000, total), n_rows - len(run), replace=False)
    rows = np.ascontiguousarray(np.concatenate([run, sparse]), np.int64)
    out = np.full((n_rows + 1, rb), 0xA5, np.uint8)
    fd = os.open(f, os.O_RDONLY)
    try:
        assert native_io().rowtable_read(fd, base, rows.ctypes.data, n_rows, rb, out.ctypes.data, threads) == 0
    finally:
        os.close(fd)
    assert np.array_equal(out[:-1], w[rows]) and (out[-1] == 0xA5).all()
