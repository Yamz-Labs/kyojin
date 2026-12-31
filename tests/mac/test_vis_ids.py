"""vis_ids vs the primitive form (qsa_allow.row_ids). python tests/mac/test_vis_ids.py"""
import pytest

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
pytest.importorskip("mlx")
import mlx.core as mx
from kyojin_core.backends import mlx_mla as M
pytest.importorskip("mlx")
from kyojin_core.ext.mlx import vis_ids as VI


def _lists(vis):
    return M._FlashLists(M._O).lists(vis, 0)[0]


def test():
    for T, S, p in [(5, 100, 0.3), (64, 8192, 0.07), (130, 4099, 0.5), (3, 7, 0.9), (16, 8192, 0.0), (16, 2048, 1.0)]:
        vis = mx.random.uniform(shape=(T, S)) < p
        got = _lists(vis)
        VI.ENABLE = False
        ref = _lists(vis)
        VI.ENABLE = True
        assert got.shape == ref.shape and bool(mx.all(got == ref).item()), (T, S, p)
    print("vis_ids ok")


if __name__ == "__main__":
    test()
