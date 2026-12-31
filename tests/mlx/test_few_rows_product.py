"""2..64 rows of one matrix: the k-split and the wide routes give the product of the unsplit / one-row kernels, and the split follows the shape and the core count."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_gguf as GF, foreign_linear as FL, foreign_wide as FW, metal_nax, tuning  # noqa: E402
from kyojin_core.graph import stored_route as SR  # noqa: E402
from tools import few_rows_bench as B  # noqa: E402
from tests.weights.foreign_synth import random_blocks  # noqa: E402

pytestmark = pytest.mark.skipif(not metal_nax.nax_available(), reason="no tensor units")


def rel(a, b):
    a, b = (np.asarray(v.astype(mx.float32)) for v in (a, b))
    return np.abs(a - b).max() / np.abs(b).max()


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("k,n", [(2048, 1024), (5120, 1024), (4096, 5120), (1152, 2048)])
def test_exl3_split_equals_unsplit(k, n, bits):
    """8 and 16 simdgroups reduce a 32-row tile in several passes; 1152 inputs do not divide by the split."""
    be = B.Mlx()
    lin = be.linear(f"exl3k{bits}", k, n)[0]
    for m in (9, 16, 31, 33, 64):
        x = be.rows(m, k)
        lin.NAX_KS = 1
        want = lin(x)
        for ks in (2, 4, 8, 16):
            lin.NAX_KS = ks
            assert lin.route(m) == "ksplit"
            assert rel(lin(x), want) < 2e-3, (m, ks)


def test_exl3_split_follows_shape_and_cores(monkeypatch):
    for cores, k, n, rows, want in ((10, 5120, 1024, 32, 8), (64, 5120, 1024, 32, 16), (64, 5120, 17408, 16, 8), (64, 5120, 17408, 32, 4), (64, 1024, 5120, 16, 4),
                                   (64, 5120, 5120, 32, 8), (64, 2048, 4096, 32, 8), (64, 5120, 8192, 16, 8)):
        lin = B.Mlx().linear("exl3k4", k, n)[0]
        monkeypatch.setattr(tuning, "_chip", dict(mma_max=8, nax_ks_fill=5 * cores, nax_ks_weights=0, cores=cores))
        assert lin._ks_for(rows) == want
        assert lin._ks_for(65) == 1


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("cores", [10, 64])
def test_fp4_wide_equals_one_row(fmt, cores, monkeypatch):
    monkeypatch.setattr(FW, "gpu_cores", lambda: cores)
    be = B.Mlx()
    dev = be.linear(fmt, 4096, 2048)[0].dev
    x = be.rows(100, 4096)
    want = mx.concatenate([dev.apply(x[i:i + 1]) for i in range(100)])
    assert dev.route(32) == dev.route(64) == "_wide"
    for m in (9, 16, 25, 32, 48, 64, 65, 96, 100):
        assert rel(dev._wide(x[:m], share=False), want[:m]) < 2e-3, m


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("rows,k", [(1, 128), (9, 4096), (33, 6656)])
def test_xperm_cols_equals_take(rows, k, dtype):
    """the activation permutation of the stored-weight routes: mx.take's values, from a strided input too"""
    idx = mx.array(np.random.default_rng(k).permutation(k).astype(np.int32))
    x = mx.random.normal((rows, 2 * k)).astype(dtype)
    for v in (x[:, :k], x[:, k:]):
        got = FL.xperm_cols(v, idx)
        assert got.dtype == dtype and mx.array_equal(got, mx.take(v, idx, axis=1)).item()


def test_wide_tiling_follows_rows_shape_format_and_cores(monkeypatch):
    monkeypatch.setattr(FW, "gpu_cores", lambda: 64)
    for fmt, rows, n, k, want in (("q4_k", 64, 17408, 5120, (64, 16, 1)), ("q4_k", 33, 5120, 5120, (48, 16, 4)), ("q4_k", 96, 5120, 5120, (48, 16, 2)),
                                  ("q6_k", 48, 17408, 5120, (48, 16, 2)), ("q6_k", 32, 17408, 5120, (32, 16, 4)), ("iq2_xxs", 64, 17408, 5120, (32, 32, 4)),
                                  ("iq2_xxs", 32, 17408, 5120, (32, 32, 4)), ("iq2_xxs", 32, 5120, 5120, (32, 16, 4)), ("q4_k", 9, 1024, 1024, (16, 16, 8)),
                                  ("nvfp4", 16, 39936, 6656, (16, 16, 4)), ("nvfp4", 16, 202048, 6656, (16, 16, 4)), ("nvfp4", 32, 39936, 6656, (32, 16, 1))):
        assert FW.tiling(fmt, rows, n, k) == want, (fmt, rows, n, k)
    monkeypatch.setattr(FW, "gpu_cores", lambda: 10)
    assert FW.tiling("q4_k", 64, 5120, 5120) == (64, 16, 1)


@pytest.mark.parametrize("fmt", ["q2_k", "iq2_xxs", "iq2_xs", "iq2_s", "iq1_s", "iq1_m"])
def test_low_bit_rows_5_to_8_take_the_wide_product_on_large_matrices(fmt, monkeypatch):
    k, n = 2048, 1024
    dev = FL.ForeignLinear(GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(0)), k)).dev
    x = B.Mlx().rows(8, k)
    want = x.astype(mx.float32) @ dev.dequant().astype(mx.float32).T
    assert dev.route(8) != "_wide"
    monkeypatch.setitem(SR.WIDE_FEW, fmt, ((5, k, k * n),))
    assert dev.route(4) != "_wide"
    for m in (5, 6, 8):
        assert dev.route(m) == "_wide"
        assert rel(dev.apply(x[:m]), want[:m]) < 2e-3, m


@pytest.mark.parametrize("fmt,first", [("q4_k", 3), ("q6_k", 3), ("q3_k", 5), ("iq4_xs", 5)])
def test_few_rows_of_long_rows_take_the_wide_product(fmt, first):
    k, n = 8192, 2048
    dev = FL.ForeignLinear(GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(0)), k)).dev
    x = B.Mlx().rows(8, k)
    want = x.astype(mx.float32) @ dev.dequant().astype(mx.float32).T
    unit = "_fp4_rows" if fmt in SR.BLOCK_ROWS_FMTS else "_wide"      # these: the codes decoded into the operand registers, x not permuted
    assert [m for m in range(1, 9) if dev.route(m) == unit] == list(range(first, 9))
    for m in range(1, 9):
        assert rel(dev.apply(x[:m]), want[:m]) < 2e-3, m


@pytest.mark.parametrize("k,n", [(2048, 1024), (1024, 2048), (6144, 1024)])
@pytest.mark.parametrize("fmt", ["q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_xs"])
def test_ggml_rows_2_to_64_equal_the_fp32_product(fmt, k, n):
    """The served route of every row count is the product of the decoded matrix, and 33..64 rows stay on the stored bytes."""
    dev = FL.ForeignLinear(GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(0)), k)).dev
    x = B.Mlx().rows(64, k)
    want = x.astype(mx.float32) @ dev.dequant().astype(mx.float32).T
    for m in (1, 2, 3, 4, 5, 8, 9, 16, 24, 32, 33, 48, 64):
        assert rel(dev.apply(x[:m]), want[:m]) < 2e-3, (m, dev.route(m))
        assert m <= 32 or dev.route(m) == "_wide", (m, dev.route(m))
