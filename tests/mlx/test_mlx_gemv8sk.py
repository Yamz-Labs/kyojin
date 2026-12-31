"""Split-K one-row GEMV of the one-byte stored formats (ext/mlx/gemv8sk, routed by gemv8sk.use from DevPack.apply): matches the float64 math on the stored
bytes (q8_0 / fp8 with a per-row scale / fp8b), any R 1..8, row-invariant (a row's output bits do not depend on R), K not a multiple of 512, N not a multiple
of the rows per threadgroup; the routing takes long-K dense matrices only and keeps the stock GEMV below MIN_K and for stacked experts."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_linear as FL, foreign_metal as FM, foreign_pack as FP, gemv8sk as SK  # noqa: E402
from tests import pack_ref  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")


def _pack(fmt, n, k, rng):
    if fmt == "q8_0":
        return FP.Pack("q8_0", n, k, rng.integers(0, 256, (n, k), dtype=np.uint8), (rng.random((n, k // 32)) * 2e-3 + 1e-4).astype(np.float16))
    q = rng.integers(0, 256, (n, k), dtype=np.uint8)
    q[(q & 0x7F) == 0x7F] = 0                                              # no E4M3 NaN codes
    if fmt == "fp8":
        return FP.Pack("fp8", n, k, q, None, (rng.random(n) * 1e-2 + 1e-3).astype(np.float32))
    return FP.Pack("fp8b", n, k, q, (rng.random((n, k // 32)) * 1e-2 + 1e-3).astype(np.float16))


@pytest.mark.parametrize("fmt", ["q8_0", "fp8", "fp8b"])
@pytest.mark.parametrize("n,k", [(512, 3072), (136, 2080), (64, 4096), (131, 12288)])
def test_matches_reference_and_row_invariant(fmt, n, k):
    rng = np.random.default_rng(n + k)
    p = _pack(fmt, n, k, rng)
    dp = FL.DevPack(p)
    w = pack_ref.dequant(p).astype(np.float64)                                   # gscale (fp8 per-row scale) applied
    x = mx.array(rng.standard_normal((8, k)).astype(np.float16))
    with mx.stream(mx.gpu):
        ys = {R: SK.gemv(dp, x[:R], *SK.SHAPE[fmt][:2]) for R in (1, 2, 4, 8)}
        mx.eval(list(ys.values()))
    ref = np.array(x).astype(np.float64) @ w.T
    got = np.array(ys[8]).astype(np.float64)
    assert np.isfinite(got).all() and np.abs(got - ref).max() <= 2e-3 * np.abs(ref).max()
    for R, y in ys.items():
        assert np.array_equal(np.array(y).view(np.uint16), np.array(ys[8][:R]).view(np.uint16)), R


@pytest.mark.parametrize("fmt", ["fp8", "fp8b"])
def test_every_byte_decodes_to_its_value(fmt):
    """one weight at a time (x = a unit vector): the 254 finite e4m3 codes, subnormals and signs included"""
    k, codes = 2048, np.array([c for c in range(256) if c & 127 != 127], np.uint8)
    q = np.zeros((2, k), np.uint8)
    q[:, :len(codes)] = codes
    dp = FL.DevPack(FP.Pack("fp8", 2, k, q, None, np.ones(2, np.float32)) if fmt == "fp8" else FP.Pack("fp8b", 2, k, q, np.ones((2, k // 32), np.float16)))
    with mx.stream(mx.gpu):
        y = mx.concatenate([SK.gemv(dp, mx.eye(k, dtype=mx.float16)[a:a + 8], *SK.SHAPE[fmt][:2]) for a in range(0, 256, 8)])
        mx.eval(y)
    want = np.zeros(256, np.float32)
    want[:len(codes)] = np.asarray(FM.E4M3_TABLE, np.float32)[codes]
    assert np.array_equal(np.array(y)[:, 0].astype(np.float32), want) and np.array_equal(np.array(y)[:, 1], np.array(y)[:, 0])


@pytest.mark.parametrize("fmt", ["fp8", "fp8b"])
@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16, mx.float32])
def test_every_input_dtype_takes_it(fmt, dt, monkeypatch):
    """the linear of a bf16 / fp32 stream runs the same launch as an fp16 one"""
    calls, real = [], SK.gemv
    monkeypatch.setattr(SK, "gemv", lambda *a: calls.append(1) or real(*a))
    mx.set_default_device(mx.gpu)
    lin = FL.ForeignLinear(_pack(fmt, 256, 3072, np.random.default_rng(5)))
    x = mx.random.normal((2, 3072), key=mx.random.key(1)).astype(mx.bfloat16)
    mx.eval(y := lin(x.astype(dt)), want := real(lin.dev, x.astype(mx.float16), *SK.SHAPE[fmt][:2]))
    assert calls and mx.array_equal(y, want).item()


def test_routing(monkeypatch):
    rng = np.random.default_rng(3)
    calls = []
    real = SK.gemv
    monkeypatch.setattr(SK, "gemv", lambda *a: calls.append(a[0].k) or real(*a))
    mx.set_default_device(mx.gpu)                                          # tests/mlx conftest runs on cpu; the fixture restores it
    for k in (1024, 3072, 16384):                                          # 4 rows: one and two rows of q8_0 are stored_one's
        dp = FL.DevPack(_pack("q8_0", 256, k, rng))
        mx.eval(dp.apply(mx.array(rng.standard_normal((4, k)).astype(np.float16))))
    assert calls == [3072]
    st = FL.DevPack([_pack("q8_0", 256, 3072, rng) for _ in range(2)])
    assert not SK.use(st, 1) and not SK.use(FL.DevPack(_pack("q8_0", 256, 3072, rng)), 9)
