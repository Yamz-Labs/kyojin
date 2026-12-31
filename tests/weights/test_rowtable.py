import json

import numpy as np
import pytest

from kyojin_core.weights import open_weights, rowtable
from kyojin_core.weights.rowtable import SsdRowTable, Segment, STATS
from .synth import write_st


def _toy(tmp_path, rows=1000):
    rng = np.random.default_rng(1)
    w = rng.integers(0, 256, (rows, 16), dtype=np.uint8)
    s = rng.integers(0, 256, (rows, 2), dtype=np.uint8)
    p = tmp_path / "m"
    p.mkdir()
    write_st(str(p / "a.safetensors"), {"pad": ("U8", (7,), b"x" * 7), "t.w": ("F8_E4M3", (rows, 16), w.tobytes()),
                                         "t.s": ("F8_E8M0", (rows, 2), s.tobytes()), "dense": ("F32", (2,), np.zeros(2, "<f4").tobytes())})
    tdir = tmp_path / "tab"
    tdir.mkdir()
    # a NEW model: only marks its tensors
    (tdir / "newm.json").write_text(json.dumps({"family": "newm", "hf": [["t.w", "ngram.table.weight"], ["t.s", "ngram.table.scale"], ["dense", "dense"]],
                                                "ssd_rows": ["ngram.table.weight", "ngram.table.scale"]}))
    return str(p), str(tdir), w, s


def test_flag_never_mapped_and_rows_by_pread(tmp_path):
    p, tdir, w, s = _toy(tmp_path)
    ws = open_weights(p, family="newm", table_dir=tdir)
    assert ws.ssd_tables() == ["ngram.table.weight", "ngram.table.scale"]
    assert not ws.get("dense").ssd
    with pytest.raises(ValueError, match="SSD-resident"):
        ws.get("ngram.table.weight").view()
    tb = SsdRowTable.from_source(ws, "ngram.table.weight", threads=4)
    assert tb.n_rows == 1000 and set(tb.parts) == {"weight", "scale"}
    ids = np.array([[5, 6, 7, 5], [999, 0, 6, 500]])
    u0 = STATS["uniq"]
    r = tb.read(ids)
    assert STATS["uniq"] - u0 == 6                      # dedup: 8 asked, 6 distinct
    np.testing.assert_array_equal(r["weight"], w[ids.reshape(-1)])
    np.testing.assert_array_equal(r["scale"], s[ids.reshape(-1)])
    big = np.random.default_rng(2).integers(0, 1000, 5000)
    np.testing.assert_array_equal(tb.read(big)["weight"], w[big])
    with pytest.raises(IndexError):
        tb.read([1000])
    with pytest.raises(IndexError):
        tb.read([-1])
    tb.close()


def test_prefetch_ahead_and_out_buffer(tmp_path):
    p, tdir, w, s = _toy(tmp_path)
    ws = open_weights(p, family="newm", table_dir=tdir)
    tb = SsdRowTable.from_source(ws, "ngram.table.weight")
    fn = lambda tok: (tok.astype(np.int64) * 7 + np.arange(3)[:, None]).reshape(-1) % 1000     # block-supplied row-id function
    toks = np.arange(40)
    fut = tb.prefetch_ids(fn, toks)
    fut.result()
    h = STATS["prefetch_hits"]
    buf = {"weight": np.zeros((200, 16), np.uint8), "scale": np.zeros((200, 2), np.uint8)}      # stands in for a pinned buffer
    r = tb.read(fn(toks), out=buf)
    assert STATS["prefetch_hits"] == h + 1
    assert r["weight"].base is buf["weight"] or np.shares_memory(r["weight"], buf["weight"])
    np.testing.assert_array_equal(r["weight"], w[fn(toks)])
    tb.close()


def test_unconsumed_read_aheads_are_bounded_in_bytes(tmp_path, monkeypatch):
    p, tdir, w, s = _toy(tmp_path)
    ws = open_weights(p, family="newm", table_dir=tdir)
    tb = SsdRowTable.from_source(ws, "ngram.table.weight")
    per_row = 16 + 2 + 8
    monkeypatch.setattr(rowtable, "_PENDING_BYTES", 250 * per_row)
    asks = [np.arange(100) + 100 * i for i in range(4)]
    for a in asks:
        tb.prefetch(a).result()
    assert [tb.pending(a) for a in asks] == [False, False, True, True]      # the oldest nobody took are dropped
    np.testing.assert_array_equal(tb.read(asks[0])["weight"], w[asks[0]])   # a dropped one is read again
    big = np.arange(600)
    tb.prefetch(big).result()
    assert tb.pending(big) and not tb.pending(asks[3])                      # one request over the cap is still kept
    tb.close()


def test_segments_shards(tmp_path):
    rows = np.arange(30, dtype=np.uint8).reshape(10, 3)
    (tmp_path / "f").write_bytes(b"\0" * 5 + rows[:4].tobytes() + b"\1" * 9 + rows[4:].tobytes())
    f = str(tmp_path / "f")
    tb = SsdRowTable({"weight": [Segment(4, 6, f, 5 + 12 + 9, 3), Segment(0, 4, f, 5, 3)]}, threads=2)
    np.testing.assert_array_equal(tb.read([9, 0, 4, 3, 9])["weight"], rows[[9, 0, 4, 3, 9]])
    tb.close()


def test_real_tables_flag_ds41_hy4():
    from kyojin_core.weights.names import load_table
    t = load_table("ds41")
    assert t.is_ssd("layers.1.engram.table.weight") and t.is_ssd("layers.14.engram.table.scale") and not t.is_ssd("layers.1.engram.q.weight")
    assert load_table("hy4").is_ssd("engram.table.weight")


def test_from_shards_named_tensors(tmp_path):
    rng = np.random.default_rng(3)
    a, b = rng.integers(0, 256, (6, 5), dtype=np.uint8), rng.integers(0, 256, (4, 5), dtype=np.uint8)
    p = tmp_path / "m"
    p.mkdir()
    write_st(str(p / "n.safetensors"), {"s0": ("U8", a.shape, a.tobytes()), "s1": ("U8", b.shape, b.tobytes())})
    td = tmp_path / "t"
    td.mkdir()
    (td / "q.json").write_text(json.dumps({"family": "q", "hf": [["s0", "ngram.shard_0"], ["s1", "ngram.shard_1"]], "ssd_rows": ["ngram.shard_0", "ngram.shard_1"]}))
    ws = open_weights(str(p), family="q", table_dir=str(td))
    tb = SsdRowTable.from_shards(ws, {"weight": ["ngram.shard_0", "ngram.shard_1"]})
    assert tb.n_rows == 10
    np.testing.assert_array_equal(tb.read([9, 0, 6, 5])["weight"], np.concatenate([a, b])[[9, 0, 6, 5]])


def test_prefetch_same_rows_is_not_read_twice(tmp_path):
    rows = np.arange(60, dtype=np.uint8).reshape(20, 3)
    f = tmp_path / "f"
    f.write_bytes(rows.tobytes())
    tb = SsdRowTable({"weight": [Segment(0, 20, str(f), 0, 3)]}, threads=2)
    calls = []
    orig = tb._read_uniq
    tb._read_uniq = lambda u: (calls.append(len(u)), orig(u))[1]
    ids = np.array([5, 3, 5, 9])
    f1 = tb.prefetch(ids)
    f2 = tb.prefetch(ids.copy())                      # same rows again (look-ahead of the previous chunk): same future, no second read
    assert f2 is f1
    f1.result()
    np.testing.assert_array_equal(tb.read(ids)["weight"], rows[ids])
    assert calls == [3]                               # one read of the 3 unique rows in total
    tb.close()


def test_prefetch_keeps_every_request_of_a_batched_step(tmp_path):
    """a batched decode step prefetches lanes x layers requests on one table before its first read: every one is a hit, read once (an evicted
    request was read again, synchronously, on the step's critical path)"""
    rows = np.arange(600, dtype=np.uint8).reshape(200, 3)
    f = tmp_path / "f"
    f.write_bytes(rows.tobytes())
    tb = SsdRowTable({"weight": [Segment(0, 200, str(f), 0, 3)]}, threads=2)
    calls = []
    orig = tb._read_uniq
    tb._read_uniq = lambda u: (calls.append(len(u)), orig(u))[1]
    reqs = [np.array([lane * 40 + layer * 7 + j for j in range(3)]) for lane in range(4) for layer in range(4)]
    futs = [tb.prefetch(r) for r in reqs]
    for fu in futs:
        fu.result()
    h = STATS["prefetch_hits"]
    for r in reqs:
        np.testing.assert_array_equal(tb.read(r)["weight"], rows[r])
    assert STATS["prefetch_hits"] - h == len(reqs)
    assert len(calls) == len(reqs)                    # each request read once (by its prefetch)
    tb.close()


def test_rowmap_peek_does_not_advance_history():
    import numpy as np
    from kyojin_core.ext.mlx import engram_rows as ER
    rm = ER.RowMap.__new__(ER.RowMap)
    rm.history = np.arange(3, dtype=np.int64)
    calls = []
    rm.__class__ = type("RM", (ER.RowMap,), {"__call__": lambda self, t, start_pos=None: (calls.append(1), setattr(self, "history", np.append(self.history, t)), "rows")[2]})
    assert rm.peek(np.array([7, 8])) == "rows"
    assert list(rm.history) == [0, 1, 2]


@pytest.mark.parametrize("fmt", ("bf16", "f16", "f32"))
def test_step_rows_are_the_rows_of_a_prompt(fmt, monkeypatch):
    """a decode step gathers and widens its few rows on one thread: the bits of the prompt path, repeats and shape kept"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import torch_weights_backend as B
    from kyojin_core.weights import array_bind as A
    from kyojin_core.weights.tensor import Tensor
    dt = {"bf16": torch.bfloat16, "f16": torch.float16, "f32": torch.float32}[fmt]
    w = torch.randn(50, 24, generator=torch.Generator().manual_seed(1)).to(dt)
    raw = w.view(torch.uint8).numpy().copy()
    table = B.embed_table(Tensor("embed.weight", "embed.weight", fmt, (50, 24), raw.nbytes, lambda: raw), torch.device("cpu"))
    for ids in ([7], [3, 3, 49, 0], torch.tensor([[5, 1], [1, 5]])):
        got = table.rows(ids)
        assert got.dtype == torch.float32 and torch.equal(got, w.float()[torch.as_tensor(ids)])
        with monkeypatch.context() as m:
            m.setattr(A, "STEP_ROWS", 0)
            assert torch.equal(got, table.rows(ids))


@pytest.mark.parametrize("platform, refuse, want", [("linux", False, 1), ("linux", True, 1), ("darwin", False, 0)])
def test_a_linux_table_map_is_advised_random(tmp_path, monkeypatch, platform, refuse, want):
    """a fault on the map must not read read_ahead_kb around a random row; a kernel that refuses the advice still reads"""
    import mmap
    advised = []

    class Recorded(mmap.mmap):
        def madvise(self, option, *span):
            advised.append((option, *span))
            if refuse:
                raise OSError("madvise refused")

    p, tdir, w, _ = _toy(tmp_path)
    tb = SsdRowTable.from_source(open_weights(p, family="newm", table_dir=tdir), "ngram.table.weight")
    monkeypatch.setattr(mmap, "mmap", Recorded)                      # np.memmap builds its map with it
    monkeypatch.setattr(rowtable.sys, "platform", platform)
    rows, out = np.array([3, 500, 999]), np.zeros((3, 16), np.uint8)
    for _ in range(2):                                               # one advice per map, not per read
        tb._map_part_into("weight", rows, out)
    np.testing.assert_array_equal(out, w[rows])
    assert advised == [(mmap.MADV_RANDOM,)] * want
    tb.close()
