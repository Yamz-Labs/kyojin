"""SsdRowTable prefill-sized reads through the C reader (weights/native_io.py), torch-free: runs on MLX hosts too."""
import ctypes
import os
import subprocess
import sys

import numpy as np
import pytest


def test_native_io_path_imports_no_torch():
    """rowtable + native_io never import torch (the Mac MLX venv has none: a torch import there silently dropped the native reader)"""
    code = ("import sys; from kyojin_core.weights import rowtable, native_io; native_io.native_io(); "
            "assert 'torch' not in sys.modules, 'torch imported'; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr[-800:]


def test_ssd_rowtable_big_reads_native_bitwise(tmp_path, monkeypatch):
    """prefill-sized SsdRowTable reads (>= _BIG_MMAP unique rows) through the C reader: same bytes as the memmap path, shards merged per file"""
    from kyojin_core.weights import native_io as nio
    from kyojin_core.weights.rowtable import Segment, SsdRowTable
    if nio.native_io() is None:
        pytest.skip("no native reader (gcc)")
    rng = np.random.default_rng(0)
    rb, n_a, n_b = 82, 3000, 2500
    blob = rng.integers(0, 256, (7 + (n_a + n_b) * rb + 5,), dtype=np.uint8)
    f = tmp_path / "t.bin"
    f.write_bytes(blob.tobytes())
    g = tmp_path / "u.bin"                                       # a second file: a run boundary
    blob2 = rng.integers(0, 256, (n_b * rb,), dtype=np.uint8)
    g.write_bytes(blob2.tobytes())
    segs = [Segment(0, n_a, str(f), 7, rb), Segment(n_a, n_b, str(f), 7 + n_a * rb, rb), Segment(n_a + n_b, n_b, str(g), 0, rb)]
    import kyojin_core.weights.rowtable as _rt
    monkeypatch.setattr(_rt, "NOCACHE", False)                           # compatibility mode: map path allowed (not the macOS default)
    monkeypatch.setattr(_rt, "HOT_SAMPLE", 0)                           # the residency check off: the C reader serves every big request
    tb = SsdRowTable({"weight": segs}, threads=4)
    assert len(tb._runs("weight")) == 2
    rows = rng.integers(0, n_a + 2 * n_b, 6000)
    calls = []
    real = tb._native_big
    def spy(u, out):
        ok = real(u, out)
        calls.append(ok)
        return ok
    monkeypatch.setattr(tb, "_native_big", spy)
    got = tb.read(rows)["weight"]
    assert calls == [{"weight"}]                                 # the C reader served it (no silent memmap fallback)
    nio._NIO[0], nio._NIO[1] = None, True
    ref = SsdRowTable({"weight": segs}, threads=4).read(rows)["weight"]
    nio._NIO[1] = False
    full = np.concatenate([blob[7:7 + (n_a + n_b) * rb].reshape(-1, rb), blob2.reshape(-1, rb)])
    assert np.array_equal(got, ref) and np.array_equal(got, full[rows])


def test_ssd_rowtable_big_reads_hot_rows_take_the_map(tmp_path, monkeypatch):
    """a request whose sampled rows are resident goes through the memmap; reported cold (mincore stub) it goes through the C reader; same bytes"""
    from kyojin_core.weights import native_io as nio
    from kyojin_core.weights import rowtable as RT
    if nio.native_io() is None:
        pytest.skip("no native reader")
    monkeypatch.setattr(RT, "NOCACHE", False)                            # compatibility mode: map path allowed (not the macOS default)
    rng = np.random.default_rng(3)
    rb, n = 40, 9000
    blob = rng.integers(0, 256, (n * rb,), dtype=np.uint8)
    f = tmp_path / "h.bin"
    f.write_bytes(blob.tobytes())
    full = blob.reshape(n, rb)
    rows = rng.integers(0, n, 5000)
    tb = RT.SsdRowTable({"weight": [RT.Segment(0, n, str(f), 0, rb)]}, threads=4)
    tb._mm("weight", tb.parts["weight"][0])[:].sum()                   # fault every page in: the table is resident
    calls = []
    real = tb._native_big
    monkeypatch.setattr(tb, "_native_big", lambda u, out: calls.append(1) or real(u, out))
    assert np.array_equal(tb.read(rows)["weight"], full[rows]) and calls == []
    def cold(addr, ln, vec):
        vec[0] = 0
        return 0
    monkeypatch.setattr(RT, "_mincore", lambda: cold)
    assert np.array_equal(tb.read(rows + 0)["weight"], full[rows]) and calls == [1]


@pytest.mark.parametrize("few,rest", [(True, 0), (False, 0), (True, 1 << 16)])
def test_cold_pages_of_a_narrow_part_are_read_together(tmp_path, monkeypatch, few, rest):
    """a prompt-sized take from the map: the cold pages it needs are asked for in one call first (all the cold ones when it, with the `rest` still to come, needs a quarter of them),
    resident pages are not, and the rows are the file's"""
    from kyojin_core.weights import native_io as nio
    from kyojin_core.weights import rowtable as RT
    lib = nio.native_io()
    if lib is None:
        pytest.skip("no native reader (gcc)")
    pg, rb, off = RT._PAGE, 8, RT._PAGE + 664                         # the part starts inside a page
    n = 64 * pg // rb
    full = np.random.default_rng(1).integers(0, 256, (n, rb), dtype=np.uint8)
    f = tmp_path / "s.bin"
    f.write_bytes(bytes(off) + full.tobytes())
    tb = RT.SsdRowTable({"scale": [RT.Segment(0, n, str(f), off, rb)]}, threads=4)
    s = tb.parts["scale"][0]
    base = tb._mm("scale", s).ctypes.data - off % pg

    def odd_pages_cold(addr, ln, vec):
        a = int(getattr(addr, "value", addr))
        for i in range((int(getattr(ln, "value", ln)) + pg - 1) // pg):
            vec[i] = ((a - base) // pg + i) % 2 == 0
        return 0
    asked = []

    class Lib:
        def __getattr__(self, k):
            return getattr(lib, k)

        def rowtable_touch(self, fd, pages, k, size, nt):
            asked.append(np.ctypeslib.as_array((ctypes.c_int64 * k).from_address(pages)).copy())
            return lib.rowtable_touch(fd, pages, k, size, nt)
    monkeypatch.setattr(RT, "_mincore", lambda: odd_pages_cold)
    monkeypatch.setattr(nio, "native_io", lambda: Lib())
    rows = np.arange(0, 6 * pg // rb) if few else np.arange(0, n, 7)
    out = np.empty((len(rows), rb), np.uint8)
    tb._map_part_into("scale", rows, out, rest)
    assert np.array_equal(out, full[rows])
    assert len(asked) == 1 and np.array_equal(asked[0], np.arange(2, 8 if few and not rest else 66, 2))     # page numbers of the file: the part starts in page 1
    tb.close()


@pytest.mark.skipif(sys.platform != "linux", reason="RWF_NOWAIT")
@pytest.mark.parametrize("cold", ["none", "some", "all"])
def test_decode_sized_reads_take_cached_rows_and_ask_for_the_others(tmp_path, monkeypatch, cold):
    """rowtable_step_first / _rest: the bytes of the file whatever part of it the page cache holds, with no threaded read; a file too short is an error"""
    from kyojin_core.weights import native_io as nio
    from kyojin_core.weights.rowtable import Segment, SsdRowTable
    if nio.native_io() is None:
        pytest.skip("no native reader (gcc)")
    n, rb, base = 20000, 72, 13
    data = np.random.default_rng(3).integers(0, 256, (n, rb), dtype=np.uint8)
    f = tmp_path / "t.bin"
    with open(f, "wb") as h:
        h.write(b"x" * base + data.tobytes())
        h.flush()
        os.fsync(h.fileno())
    tb = SsdRowTable({"weight": [Segment(0, n, str(f), base, rb)]}, threads=4)
    rows = np.concatenate([np.random.default_rng(4).integers(0, n, 300), np.arange(50, 60), [n - 1]])
    fd = os.open(f, os.O_RDONLY)
    for _ in range(3):
        if cold != "none":
            os.posix_fadvise(fd, 0, 0 if cold == "all" else n * rb // 2, os.POSIX_FADV_DONTNEED)
        assert np.array_equal(tb.read(rows)["weight"], data[rows])
        if cold != "none":
            os.posix_fadvise(fd, 0, 0 if cold == "all" else n * rb // 2, os.POSIX_FADV_DONTNEED)
        begun = tb.begin(rows)                                   # another read between the two halves changes nothing
        assert np.array_equal(tb.read(rows[:7])["weight"], data[rows[:7]]) and tb.pending(rows) is begun
        assert np.array_equal(tb.read(rows)["weight"], data[rows]) and not tb.pending(rows)
    os.close(fd)
    if tb._step_read:                                            # False: this file system has no such read, the threaded one served
        monkeypatch.setattr(tb, "_native_big", lambda *a, **k: pytest.fail("threaded read"))
        assert np.array_equal(tb.read(rows)["weight"], data[rows])
    short = SsdRowTable({"weight": [Segment(0, n + 5, str(f), base, rb)]}, threads=4)
    with pytest.raises(IOError):
        short.read(np.array([3, n + 2]))


def test_a_read_ahead_lets_the_read_somebody_waits_for_pass(tmp_path):
    """two equal calls: the one of a read-ahead thread is asked for last and ends last (the newest call goes first between the others)"""
    import threading
    import time

    from kyojin_core.weights import native_io as nio
    lib = nio.native_io()
    if lib is None:
        pytest.skip("no native reader (gcc)")
    n, rb = 300000, 64
    f = tmp_path / "t.bin"
    f.write_bytes(np.random.default_rng(0).integers(0, 256, n * rb, dtype=np.uint8).tobytes())
    rows, fd = np.arange(0, n, 2, dtype=np.int64), os.open(f, os.O_RDONLY)          # no two neighbours: one pread a row

    def last(ahead):
        ended, begun = [], threading.Event()

        def read(name, on):
            lib.rowtable_ahead(on)
            out = np.empty((len(rows), rb), np.uint8)
            if name == "second":
                begun.wait()
                time.sleep(0.005)
            begun.set()
            assert lib.rowtable_read(fd, 0, rows.ctypes.data, len(rows), rb, out.ctypes.data, 8) == 0
            ended.append(name)
        ts = [threading.Thread(target=read, args=a) for a in (("first", 0), ("second", ahead))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return ended[-1]
    got = [last(1) for _ in range(5)]
    os.close(fd)
    assert got.count("second") >= 4


def test_a_caller_that_comes_while_the_library_loads_gets_it(tmp_path, monkeypatch):
    """the two threads of a read-ahead pool ask for it at once: told there is none, one of them never marks itself as reading ahead"""
    import shutil
    import threading
    import time

    from kyojin_core.weights import native_io as nio
    if shutil.which("gcc") is None:
        pytest.skip("no gcc")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    src = tmp_path / "one.c"
    src.write_text("int one(void) { return 1; }\n")
    cache, inside, got = [None, False], threading.Event(), []

    def slow_bind(lib):
        inside.set()
        time.sleep(0.2)

    def ask():
        got.append(nio.host_lib(cache, str(src), ("-O1",), slow_bind))

    first = threading.Thread(target=ask)
    first.start()
    assert inside.wait(30)
    ask()
    first.join(30)
    assert len(got) == 2 and got[0] is got[1] is cache[0] and cache[0].one() == 1
