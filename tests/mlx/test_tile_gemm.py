"""65 .. 1024 rows: the product that decodes its weights tile by tile gives the product of the decoded matrix, in every stored format; the decoded EXL3 product with the
output transform in its epilogue gives the two launches' result."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import dense_mm as DMM, foreign_gguf as GF, foreign_linear as FL, metal_nax, tile_gemm as TG  # noqa: E402
from kyojin_core.graph import stored_route as SR  # noqa: E402
from tools import few_rows_bench as B  # noqa: E402
from tests.weights.foreign_synth import random_blocks  # noqa: E402

pytestmark = pytest.mark.skipif(not metal_nax.nax_available(), reason="no tensor units")
FP4 = ("nvfp4", "mxfp4")
GGUF = ("q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq1_s", "iq1_m", "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs")
TOL = 2e-3        # the tolerance of the other stored-bytes products (test_few_rows_product)


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


def rel(a, b):
    a, b = (np.asarray(v.astype(mx.float32)) for v in (a, b))
    assert a.shape == b.shape and np.isfinite(a).all()
    return np.abs(a - b).max() / np.abs(b).max()


def stored(fmt, k, n):
    if fmt in FP4:
        return B.Mlx().linear(fmt, k, n)[0].dev
    return FL.ForeignLinear(GF.to_pack(fmt.upper(), random_blocks(fmt.upper(), n, k, np.random.default_rng(1)), k)).dev


@pytest.mark.parametrize("fmt", FP4 + GGUF)
def test_tile_equals_decoded_product(fmt):
    for k, n in ((2048, 1000), (1280, 544)):          # 1000: the last tile is 8 columns wide
        dev = stored(fmt, k, n)
        w = dev.dequant().astype(mx.float32)
        x = B.Mlx().rows(300, k)
        for m in (65, 128, 161, 300):                 # partial row tiles, idle simdgroups
            assert rel(dev._tile(x[:m]), x[:m].astype(mx.float32) @ w.T) < TOL, (k, n, m)


@pytest.mark.parametrize("K", [2, 3, 4, 5, 6, 8])
def test_trellis_tile_equals_decoded_product(K):
    be = B.Mlx()
    for k, n in ((2048, 1024), (1152, 640)):          # 1152: k has no split in four
        lin = be.linear(f"exl3k{K}", k, n)[0]
        x = be.rows(300, k)
        for m in (33, 64, 65, 128, 161, 300):
            assert lin.route(m) == "tile"
            assert rel(lin(x[:m]), lin.decoded(x[:m], m, False)) < TOL, (k, m)


@pytest.mark.parametrize("fmt", ("q4_k", "nvfp4"))
def test_tile_geometry_follows_rows_and_shape(fmt, monkeypatch):
    monkeypatch.setattr(TG, "gpu_cores", lambda: 64)
    for rows, n, k, want in ((33, 5120, 5120, (2, 64, 4)), (33, 5120, 1152, (2, 64, 2)), (128, 5120, 5120, (2, 64, 2)), (129, 5120, 5120, TG.GEO),
                             (256, 17408, 5120, (2, 64, 2)), (257, 17408, 5120, TG.GEO)):
        assert TG.geo_for(rows, n, k) == want, (rows, n, k)
    dev = stored(fmt, 1280, 544)
    monkeypatch.setattr(TG, "WIDE_N", 544)
    w, x = dev.dequant().astype(mx.float32), B.Mlx().rows(200, 1280)
    assert rel(dev._tile(x), x.astype(mx.float32) @ w.T) < TOL


@pytest.mark.parametrize("dt", [mx.float16, mx.float32])
def test_output_transform_in_the_epilogue(dt):
    be = B.Mlx()
    lin = be.linear("exl3k4", 1024, 640)[0]
    lin.out_dtype = dt
    x = be.rows(200, 1024)
    want = lin.decoded(x, 200, False)
    lin.DENSE_FIN_MIN = 1
    assert lin.dense_fin_ok(200) and rel(lin.decoded(x, 200, False), want) < TOL
    assert lin.decoded(x, 200, False).dtype == dt


def test_rows_and_shapes_of_the_tile_route(monkeypatch):
    r = stored("q6_k", 1024, 1024).route
    assert r(128) != "_tile"                          # a small matrix: the decode costs less than the tile's barriers
    dev = stored("q6_k", 2048, 4096)
    assert [dev.route(m) == "_tile" for m in (128, 129, 256, 257)] == [False, True, True, False]
    assert dev.route(65) == dev.route(128) == "_wide"
    assert dev.wide_stored(128) and not dev.wide_stored(300)
    fp4 = stored("nvfp4", 2048, 4096)
    assert fp4.route(33) == fp4.route(128) == "_wide" and fp4.route(129) == "_tile"
    monkeypatch.setattr(SR, "TILE_WIDE_N", 4096)      # a wide output
    assert [fp4.route(m) for m in (96, 97, SR.MQ_MAX, SR.MQ_MAX + 1)] == ["_wide", "_zq", "_zq", "_tile"]
    assert [dev.route(m) for m in (96, 97)] == ["_wide", "_tile"]
    assert set(FP4 + GGUF) <= set(dev.tile_fmts)


def test_a_group_on_one_input_is_its_members():
    dev = stored("q4_k", 2048, 8192)
    x = B.Mlx().rows(160, 2048)
    parts = dev.apply_split(x, [0, 4096, 8192])
    assert dev.route(160) == "_tile"
    assert mx.array_equal(mx.concatenate(list(parts), axis=-1), dev._tile(x)).item()


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16])
def test_dense_product_near_512_rows_is_the_stock_one(dt):
    w, x = (mx.random.normal(s).astype(dt) * 0.05 for s in ((256, 384), (1024, 384)))
    for m, stock in ((300, False), (440, False), (480, True), (512, True), (520, False), (1000, True), (1024, True)):
        assert DMM.nt_ok(x[:m], w) is not stock, m
        assert mx.array_equal(DMM.mm(x[:m], w), x[:m] @ w.T).item(), m


@pytest.mark.parametrize("fmt", ("q4_k", "iq4_xs", "nvfp4", "q8_0"))
def test_short_decodes_take_the_split_tile_from_97_rows(fmt):
    dev = stored(fmt, 4096, 4096)
    assert [dev.route(m) for m in (96, 97, 128)] == ["_wide", "_tile", "_tile"]
    x = B.Mlx().rows(128, 4096)
    assert rel(dev.apply(x), x.astype(mx.float32) @ dev.dequant().astype(mx.float32).T) < TOL
    assert stored("q6_k", 4096, 4096).route(128) == "_wide"


@pytest.mark.parametrize("fmt", ("q4_k", "iq2_xxs", "nvfp4", "q8_0"))
def test_small_matrix_decodes_above_16_rows(fmt):
    dev = stored(fmt, 1024, 1024)
    assert dev.route(16) != "_decode" and dev.route(17) == dev.route(64) == "_decode" and not dev.wide_stored(17)
    assert stored(fmt, 2048, 1024).route(33) == "_wide"
