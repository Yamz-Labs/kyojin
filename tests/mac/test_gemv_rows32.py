"""gemv_rows32 vs a float64-free fp32 reference (CPU matmul). Runs without pytest: python tests/mac/test_gemv_rows32.py"""
import pytest

import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
pytest.importorskip("mlx")
import mlx.core as mx
pytest.importorskip("mlx")
from kyojin_core.ext.mlx import gemv_rows32 as GV


def test_gemv():
    for N, K, R in [(512, 4096, 2), (512, 4096, 8), (1000, 2304, 5), (3, 64, 3)]:
        x, w = mx.random.normal((R, K)), mx.random.normal((N, K)) * 0.05
        assert GV.supported(x, w)
        with mx.stream(mx.cpu):
            ref = x @ w.T
            mx.eval(ref)
        e = float(mx.abs(GV.gemv_rows(x, w) - ref).max())
        assert e < 1e-4, (N, K, R, e)
    print("gemv ok")


if __name__ == "__main__":
    test_gemv()
