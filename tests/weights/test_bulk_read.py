"""_FdPool.read_ranges: many unaligned byte ranges of one file -> one buffer, C threads (bulk_read) and the Python fallback, F_NOCACHE on and off."""
import os

import numpy as np
import pytest

from kyojin_core.weights import pack_bind as MP
from kyojin_core.weights import native_io as NIO


def _file(tmp_path, size=3_000_000):
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size, dtype=np.uint8)
    p = tmp_path / "shard.bin"
    p.write_bytes(data.tobytes())
    return str(p), data


def _ranges(size, n=57):
    rng = np.random.default_rng(3)
    lens = rng.integers(1, 200_000, n).astype(np.int64)
    lens[::7] = rng.integers(1, 40, len(lens[::7]))                      # tiny ranges (suh / svh sized) next to big ones
    offs = rng.integers(0, size - lens.max(), n).astype(np.int64)
    dsts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    return offs, lens, dsts


@pytest.mark.parametrize("nocache", [True, False])
@pytest.mark.parametrize("native", [True, False])
def test_read_ranges_equals_slices(tmp_path, monkeypatch, nocache, native):
    path, data = _file(tmp_path)
    monkeypatch.setattr(MP, "_NOCACHE", nocache)
    if not native:
        monkeypatch.setattr(NIO, "_NIO", [None, True])
    elif NIO.native_io() is None or not hasattr(NIO.native_io(), "bulk_read"):
        pytest.skip("no C compiler")
    offs, lens, dsts = _ranges(len(data))
    out = np.zeros(int(lens.sum()) + 5, np.uint8)
    pool = MP._FdPool()
    try:
        pool.read_ranges(path, offs, lens, out, dsts, threads=6)
    finally:
        pool.close()
    for o, ln, d in zip(offs, lens, dsts):
        assert np.array_equal(out[d:d + ln], data[o:o + ln])
    assert not out[int(lens.sum()):].any()                                 # nothing written past the last range


def test_read_ranges_reports_a_short_read(tmp_path):
    path, data = _file(tmp_path, 100_000)
    out = np.zeros(1000, np.uint8)
    pool = MP._FdPool()
    try:
        with pytest.raises(OSError):
            pool.read_ranges(path, np.array([len(data) - 10]), np.array([1000]), out, np.array([0]), threads=2)
    finally:
        pool.close()


@pytest.mark.parametrize("nocache", [True, False])
def test_pread_and_prefetch_equal_slices(tmp_path, monkeypatch, nocache):
    monkeypatch.setattr(MP, "_NOCACHE", nocache)
    path, data = _file(tmp_path)
    pool = MP._FdPool()
    try:
        spans = [(5, 100_000), (123_457, 777), (1_000_003, 400_000), (2_999_000, 1000)]
        assert bytes(pool.pread(path, 5, 0)) == b""
        for o, n in spans[:2]:
            pool.prefetch(path, o, n)
        pool.prefetch(path, spans[2][0], spans[2][1])
        pool.drop_ahead([(path, spans[2][0], spans[2][1])])                 # dropped: never taken, the read is inline
        assert not any(k[1] == spans[2][0] for k in pool._ahead)
        for o, n in spans:
            assert bytes(pool.pread(path, o, n)) == data[o:o + n].tobytes()
        assert not pool._ahead                                              # taken ranges leave the read-ahead table
    finally:
        pool.close()


def test_moe_read_keeps_two_sets_in_flight(monkeypatch):
    """the expert read-ahead holds MOE_AHEAD sets queued behind the one taken (FIFO reader): the disk never waits for the device copy of a layer"""
    import numpy as np
    from kyojin_core.weights import pack_bind, read_ahead
    W = pack_bind._PackWeightsBase.__new__(pack_bind._PackWeightsBase)
    W.ws = None
    W.cache, W.load_prof, W.names = {}, {}, lambda: {f"layers.{i}.moe.experts.0.gate.weight" for i in range(5)}
    monkeypatch.setattr(pack_bind, "exl3_expert_prefix", lambda ws, n: "x")
    seen = []
    W._read_exl3_moe = lambda pre: (seen.append(pre), [{"buf": np.zeros(8, np.uint32)}])[1]
    order = [f"layers.{i}.moe.experts" for i in range(5)]
    monkeypatch.setattr(read_ahead, "physical_ram_bytes", lambda: 800)
    monkeypatch.setattr(read_ahead, "reclaimable_bytes", lambda: 1000)
    W._moe_read(order[0])
    W._moe_ahead.ex.shutdown(wait=True)
    assert seen == order[:3] and set(W._moe_ahead.fut) == set(order[1:3])
    assert W.load_prof["moe_bytes"] == 32


def test_read_ahead_shrinks_with_the_memory_left(monkeypatch):
    """a pack that fills the machine: the sets waiting in host memory must not push the bound weights out"""
    import numpy as np
    from kyojin_core.weights import pack_bind, read_ahead
    order = [f"layers.{i}.moe.experts" for i in range(5)]
    for room, want in ((1000, 2), (100 + 32 * 3, 2), (100 + 32 * 2, 1), (100 + 32, 0), (10, 0)):      # margin 800 // 8, sets of 32 bytes, one being copied
        W = pack_bind._PackWeightsBase.__new__(pack_bind._PackWeightsBase)
        W.ws, W.cache, W.load_prof = None, {}, {}
        W.names = lambda: {f"{p}.0.gate.weight" for p in order}
        monkeypatch.setattr(pack_bind, "exl3_expert_prefix", lambda ws, n: "x")
        monkeypatch.setattr(read_ahead, "physical_ram_bytes", lambda: 800)
        monkeypatch.setattr(read_ahead, "reclaimable_bytes", lambda: room)
        W._read_exl3_moe = lambda pre: [{"buf": np.zeros(8, np.uint32)}]
        W._moe_read(order[0])
        W._moe_ahead.ex.shutdown(wait=True)
        assert list(W._moe_ahead.fut) == order[1:1 + want], room
