import os
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as gt


def _table(tmp_path, fmt="f8_e4m3", n_rows=5000, dim=96, off=123):
    rng = np.random.default_rng(0)
    raw = rng.integers(0, 256, size=(n_rows, dim), dtype=np.uint8)
    raw[raw == 0x7F] = 0x10          # no e4m3 NaN bytes
    raw[raw == 0xFF] = 0x10
    p = tmp_path / "tab.bin"
    with open(p, "wb") as f:
        f.write(b"\0" * off)
        f.write(raw.tobytes())
    t = SimpleNamespace(fmt=fmt, shape=(n_rows, dim), nbytes=raw.nbytes, loc=(str(p), off), view=lambda: raw.reshape(-1))
    return gt.RowTable(t), raw


def test_file_rows_match_the_bytes_through_the_shared_reader(tmp_path):
    """RowTable reads through rowtable.SsdRowTable (one reader): rows, prefetch -> rows, rows_dev, all equal the decoded file bytes"""
    tab, raw = _table(tmp_path)
    assert tab._ssd is not None
    ids = np.random.default_rng(1).integers(0, 5000, size=(64, 16))
    ref = torch.from_numpy(raw[ids.reshape(-1)]).view(torch.float8_e4m3fn).float().reshape(64, 16, 96)
    assert torch.equal(tab.rows(ids), ref)
    tab.prefetch(ids)                                   # prefetched read consumed by rows()
    assert torch.equal(tab.rows(ids), ref)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tab.prefetch(ids)
    out = tab.rows_dev(ids, dev)
    assert out.shape == (64, 16, 96) and torch.equal(out.cpu(), ref)
    tab.close()


def test_bad_row_raises(tmp_path):
    tab, _ = _table(tmp_path)
    with pytest.raises(IndexError):
        tab.rows(np.array([4999, 5000]))
