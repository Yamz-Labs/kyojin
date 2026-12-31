# SPDX-License-Identifier: MIT
"""The folded byte-sum decode of dense mul1 products (metal_src.dense_cb): the lane sum is exact, and a product is no further from the float64 one than the
decode it replaces."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.ext.mlx import kernels as KN, metal_src as S  # noqa: E402


def _book(name):
    """the 65536 values of a decoder as the products use them, affine applied in float64"""
    src = f"y[thread_position_in_grid.x] = float(dec_{name}(thread_position_in_grid.x)){' * 16777216.0f' if S.af_fold(name) else ''};"
    k = mx.fast.metal_kernel(name=f"book_{name}", input_names=["z"], output_names=["y"], header=S.HEADER_ROOF, source=src)
    v = np.array(k(inputs=[mx.zeros((1,))], grid=(65536, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(65536,)], output_dtypes=[mx.float32])[0]).astype(np.float64)
    if not S.af_fold(name):
        return v
    a, b = (float(np.array([c], np.uint16).view(np.float16)[0]) for c in (0x1EEE, 0xC931))
    return a * (v + 1024.0) + b


def test_lane_sum_is_exact():
    s = np.arange(65536, dtype=np.uint64) * 0x83DCD12D & 0xFFFFFFFF
    want = sum((s >> (8 * i)) & 0xFF for i in range(4)).astype(np.float64)
    a, b = (float(np.array([c], np.uint16).view(np.float16)[0]) for c in (0x1EEE, 0xC931))
    assert np.array_equal(_book("mul1fg"), a * (want + 1024.0) + b)
    assert np.abs(_book("mul1fg") - _book("mul1r1")).max() < 2e-3                   # the half rounding of a finished weight


def test_rows_pick_the_decode():
    assert [S.dense_cb("mul1", r) for r in (1, 2, 3, 4, 8)] == ["mul1fg"] * 2 + ["mul1r1"] * 3
    assert S.dense_cb("mcg", 1) == "mcg" and S.dense_cb("mul1") == "mul1r1"


@pytest.mark.parametrize("K", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("rows", [1, 2])
def test_product_error(K, rows, monkeypatch):
    kt, nt = 64, 16
    rng = np.random.default_rng(K)
    tr = rng.integers(0, 2 ** 16, size=(kt, nt, 16 * K), dtype=np.uint16).view(np.int16)
    suh, svh = (rng.choice([-1.0, 1.0], n * 16).astype(np.float16) for n in (kt, nt))
    x = rng.standard_normal((rows, kt * 16)).astype(np.float16)
    w = np.array(KN.decode_wr(KN.to_words(tr), K, kt, nt, "mul1").astype(mx.float32)).astype(np.float64)       # [in, out] or [out, in], fp16 weights
    w = w if w.shape == (kt * 16, nt * 16) else w.T
    n = 128
    H = np.array([[(-1.0) ** bin(i & j).count("1") for j in range(n)] for i in range(n)]) / np.sqrt(n)
    had = lambda a: (a.reshape(rows, -1, n) @ H).reshape(rows, -1)
    ref = had(had(x.astype(np.float64) * suh) @ w) * svh
    err = {}
    for name in ("mul1fg", "mul1r1"):
        monkeypatch.setattr(S, "dense_cb", lambda cb, rows=0: name)
        g = KN.Mul1Gemv(tr, suh, svh, rows=rows, out_dtype=mx.float32, cb="mul1")
        for y in (g.fused(mx.array(x)), g(mx.array(x))):
            err[name] = np.linalg.norm(np.array(y).astype(np.float64) - ref) / np.linalg.norm(ref)
    assert err["mul1r1"] < 1e-5 and err["mul1fg"] < 6e-4, err                    # ref holds the fp16 weights: the fold skips their rounding (2^-11 of a weight)
