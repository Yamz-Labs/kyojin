"""SsdEngramTable.read_row_parts (engram_qk_batch's read): every lane's ids are its own prefetch key -> K prefetch hits, and the block is
bit-identical to read_rows of the concatenated ids (the read the hook did before: never a prefetch hit, read again on the critical path)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_read_row_parts_hits_every_lane_prefetch_and_equals_concat(tmp_path):
    from kyojin_core.backends import mlx as _mlx  # noqa: F401
    from kyojin_core.backends.mlx_engram import SsdEngramTable
    from kyojin_core.weights.rowtable import STATS, Segment, SsdRowTable
    n = 512
    rs = np.random.RandomState(1)
    w = rs.randint(0, 120, (n, 256)).astype(np.uint8)                  # e4m3 bytes < 0x78: finite
    s = rs.randint(120, 134, (n, 8)).astype(np.uint8)                  # e8m0 scales around 1
    (tmp_path / "w").write_bytes(w.tobytes())
    (tmp_path / "s").write_bytes(s.tobytes())
    rt = SsdRowTable({"weight": [Segment(0, n, str(tmp_path / "w"), 0, 256)], "scale": [Segment(0, n, str(tmp_path / "s"), 0, 8)]}, threads=2)
    tb = SsdEngramTable(rt, 1, [])
    parts = [np.ascontiguousarray(rs.randint(0, n, (R, 4)).astype(np.int64)) for R in (1, 1, 3, 1)]     # lanes x [rows, n_cols]
    for p in parts:
        rt.prefetch(p).result()
    h = STATS["prefetch_hits"]
    got = tb.read_row_parts(parts)
    assert STATS["prefetch_hits"] - h == len(parts)
    ref = tb.read_rows(np.concatenate(parts, axis=0))
    assert got.shape == ref.shape == (6, 4, 256)
    assert mx.array_equal(got, ref).item()
    rt.close()


def test_read_row_parts_miss_dedups_into_one_read_and_matches_parity(tmp_path):
    from kyojin_core.backends import mlx as _mlx  # noqa: F401
    from kyojin_core.backends.mlx_engram import SsdEngramTable
    from kyojin_core.weights.rowtable import STATS, Segment, SsdRowTable
    n = 64
    rs = np.random.RandomState(4)
    w = rs.randint(0, 120, (n, 256)).astype(np.uint8)
    s = rs.randint(120, 134, (n, 8)).astype(np.uint8)
    (tmp_path / "w").write_bytes(w.tobytes())
    (tmp_path / "s").write_bytes(s.tobytes())
    rt = SsdRowTable({"weight": [Segment(0, n, str(tmp_path / "w"), 0, 256)], "scale": [Segment(0, n, str(tmp_path / "s"), 0, 8)]}, threads=2)
    tb = SsdEngramTable(rt, 1, [])
    # Heavy duplication across lanes exercises both the single deduped read_rows path and unique-first dequant.
    parts = [np.ascontiguousarray(rs.randint(0, 4, (1, 4)).astype(np.int64)) for _ in range(8)]
    c0, h0 = STATS["calls"], STATS["prefetch_hits"]
    got = tb.read_row_parts(parts)
    assert STATS["calls"] - c0 == 1
    assert STATS["prefetch_hits"] - h0 == 0
    cat = np.concatenate(parts, axis=0)
    d = rt.read(cat)
    ref = tb.dequant(mx.array(d["weight"]), mx.array(d["scale"]), cat.shape)
    assert got.shape == ref.shape == (8, 4, 256)
    assert mx.array_equal(got, ref).item()
    rt.close()
