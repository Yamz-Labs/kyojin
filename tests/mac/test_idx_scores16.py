"""idx_scores16 vs the fp32 stock score (top-k set overlap + score error). python tests/mac/test_idx_scores16.py"""
import pytest

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
pytest.importorskip("mlx")
import mlx.core as mx
pytest.importorskip("mlx")
from kyojin_core.ext.mlx import idx_scores16 as I16


def test():
    mx.random.seed(1)
    for T, H, d, P, nt in [(256, 32, 128, 2048, 512), (130, 64, 128, 1024, 256), (64, 16, 64, 4100, 128), (50, 32, 128, 2051, 256)]:
        iq, pk, wt = mx.random.normal((T, H, d)), mx.random.normal((P, d)), mx.random.normal((T, H)) / H ** .5
        ref = (mx.maximum(mx.einsum("thd,pd->thp", iq, pk) * d ** -0.5, 0) * wt[:, :, None]).sum(1)
        got = I16.scores(iq, pk, wt, d)
        rel = float(mx.abs(got - ref).max() / mx.abs(ref).max())
        tr, tg = mx.argpartition(-ref, nt - 1, axis=1)[:, :nt], mx.argpartition(-got, nt - 1, axis=1)[:, :nt]
        z = mx.zeros(ref.shape, dtype=mx.bool_)
        a, b = mx.put_along_axis(z, tr, mx.ones(tr.shape, dtype=mx.bool_), axis=1), mx.put_along_axis(z, tg, mx.ones(tg.shape, dtype=mx.bool_), axis=1)
        ov = float((a & b).sum() / a.sum())
        print(T, H, d, P, "rel err", f"{rel:.1e}", "overlap", f"{ov:.4f}")
        assert rel < 3e-3 and ov > 0.995
    print("idx_scores16 ok")


if __name__ == "__main__":
    test()
