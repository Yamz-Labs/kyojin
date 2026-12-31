"""Batched decode Engram prefetch: one request per table of the lanes' concatenated prepared ids (engine/host_rows.read_ahead_lanes),
read back by SsdEngramTable.read_row_parts as ONE prefetch hit, bit-identical to the per-lane reads; per-lane fallback otherwise."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.engine.host_rows import read_ahead_lanes  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu():
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


def _table(tmp_path, n=512, seed=1):
    from kyojin_core.backends import mlx as _mlx  # noqa: F401
    from kyojin_core.backends.mlx_engram import SsdEngramTable
    from kyojin_core.weights.rowtable import Segment, SsdRowTable
    rs = np.random.RandomState(seed)
    w = rs.randint(0, 120, (n, 256)).astype(np.uint8)                  # e4m3 bytes < 0x78: finite
    s = rs.randint(120, 134, (n, 8)).astype(np.uint8)                  # e8m0 scales around 1
    (tmp_path / "w").write_bytes(w.tobytes())
    (tmp_path / "s").write_bytes(s.tobytes())
    rt = SsdRowTable({"weight": [Segment(0, n, str(tmp_path / "w"), 0, 256)], "scale": [Segment(0, n, str(tmp_path / "s"), 0, 8)]}, threads=2)
    return rt, SsdEngramTable(rt, 1, [])


def test_one_concatenated_prefetch_is_one_hit_and_bit_identical(tmp_path):
    from kyojin_core.weights.rowtable import STATS
    rt, tb = _table(tmp_path)
    rs = np.random.RandomState(2)
    parts = [np.ascontiguousarray(rs.randint(0, 512, (R, 4)).astype(np.int64)) for R in (1, 1, 3, 1, 1, 1, 1, 1, 1, 1)]
    ref = tb.read_row_parts(parts)                                    # nothing pending: per-lane reads
    cat = np.concatenate(parts)
    assert not rt.pending(cat)
    rt.prefetch(cat).result()
    assert rt.pending(cat) and not rt.pending(parts[0])
    h = STATS["prefetch_hits"]
    got = tb.read_row_parts(parts)
    assert STATS["prefetch_hits"] - h == 1 and not rt.pending(cat)
    assert got.shape == ref.shape == (12, 4, 256)
    assert mx.array_equal(got, ref).item()
    rt.close()


def test_per_lane_prefetches_still_hit_per_lane(tmp_path):
    from kyojin_core.weights.rowtable import STATS
    rt, tb = _table(tmp_path)
    rs = np.random.RandomState(3)
    parts = [np.ascontiguousarray(rs.randint(0, 512, (1, 4)).astype(np.int64)) for _ in range(3)]
    for p in parts:
        rt.prefetch(p).result()
    h = STATS["prefetch_hits"]
    tb.read_row_parts(parts)
    assert STATS["prefetch_hits"] - h == 3
    rt.close()


class _Rows:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def prefetch(self, rows):
        self.log.append((self.name, np.asarray(rows).copy()))


class _State:
    layer_ids = [2, 5]

    def __init__(self, lane):
        self.lane, self.calls = lane, []

    def prepare(self, toks, token_map):
        self.calls.append(list(toks))
        t = np.asarray(toks, np.int64).reshape(-1)
        return np.stack([np.stack([t * 10 + self.lane, t * 10 + self.lane + 1000 * (j + 1)], -1) for j in range(2)], 1)   # [T, 2 layers, 2 cols]


def _lanes(n, log, tables=None, ngram=()):
    """n executors of one graph with two engram_qk nodes"""
    tables = tables or {"tA": SimpleNamespace(rows=_Rows(log, "tA"), token_map=None), "tB": SimpleNamespace(rows=_Rows(log, "tB"), token_map=None)}
    nodes = [SimpleNamespace(block="engram_qk", state=s, params={"layer": layer}, weights={"table": t}) for s, layer, t in (("sA", 2, "tA"), ("sB", 5, "tB"))]
    return [SimpleNamespace(g=SimpleNamespace(nodes=nodes + list(ngram)), state={"sA": _State(i), "sB": _State(i)}, w=tables.get) for i in range(n)]


def test_lanes_prefetch_one_request_per_table_in_layer_order():
    log = []
    lanes = _lanes(3, log)
    read_ahead_lanes(lanes, [[7], [8], [9]])
    assert [n for n, _ in log] == ["tA", "tB"]                         # one job per table, first Engram layer first
    want_a = np.concatenate([lanes[i].state["sA"].prepare([t], None)[:, 0] for i, t in enumerate((7, 8, 9))])
    want_b = np.concatenate([lanes[i].state["sB"].prepare([t], None)[:, 1] for i, t in enumerate((7, 8, 9))])
    assert np.array_equal(log[0][1], want_a) and np.array_equal(log[1][1], want_b)
    assert all(ln.state["sA"].calls[0] == [t] for ln, t in zip(lanes, (7, 8, 9)))   # every lane prepared once per site, its own tokens


def test_verify_rows_concatenate_per_lane_blocks():
    log = []
    lanes = _lanes(2, log)
    read_ahead_lanes(lanes, [[1, 2, 3], [4, 5, 6]])
    assert log[0][1].shape == (6, 2) and list(log[0][1][:, 0]) == [10, 20, 30, 41, 51, 61]


@pytest.mark.parametrize("case", ["one_lane", "ngram", "unshared_table"])
def test_fallback_is_the_per_lane_prefetch(case):
    log = []
    if case == "one_lane":
        lanes = _lanes(1, log)
    elif case == "ngram":
        lanes = _lanes(2, log, ngram=[SimpleNamespace(block="engram", state="none", params={}, weights={"table": "none"})])
    else:
        lanes = _lanes(2, log)
        lanes[1].w = {"tA": SimpleNamespace(rows=_Rows(log, "other"), token_map=None), "tB": lanes[0].w("tB")}.get
    read_ahead_lanes(lanes, [[3]] * len(lanes))
    assert len(log) == 2 * len(lanes) and all(r.shape == (1, 2) for _, r in log)     # each executor asks for its own rows
