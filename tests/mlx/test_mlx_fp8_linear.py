import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.weights import fp8_block  # noqa: E402
from kyojin_core.weights.fp8_block import Fp8BlockWeight  # noqa: E402
from kyojin_core.backends import mlx_linear_merge as MLM  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


def _w(N, K, seed):
    rng = np.random.default_rng(seed)
    w8 = rng.integers(0, 256, size=(N, K), dtype=np.uint8)
    w8[(w8 & 0x7F) == 0x7F] = 0                                  # no NaN codes
    sc = (2.0 ** rng.integers(-12, -6, size=(N // 128, K // 128))).astype(np.float32)
    return Fp8BlockWeight(get_ops('mlx'), mx.array(w8), mx.array(sc))


@pytest.mark.parametrize("N,K", [(512, 4096), (8192, 1024), (4096, 2048)])
@pytest.mark.parametrize("rows", [1, 3, 8])
def test_fp8_linear_decode_rows_in_place(N, K, rows):
    """<= TMAX rows: the in-place kernel, fp32 x, close to the exact fp32 product; output dtype = the bf16-widened path's (bf16 for fp32 x)"""
    w = _w(N, K, N + K)
    x = mx.random.normal((rows, K), key=mx.random.key(rows))
    y = MLXBackend()._linear_single(x, w)
    ref = x @ fp8_block.dequant(get_ops('mlx'), w.w8, w.scale).T
    assert y.dtype == mx.bfloat16 and y.shape == (rows, N)
    err = float(mx.max(mx.abs(y.astype(mx.float32) - ref)) / mx.max(mx.abs(ref)))
    assert err < 8e-3
    one = MLXBackend()._linear_single(x[:1], w)                 # batch-invariant: row 0 alone has the same bits as inside a 1..8 row launch
    assert mx.array_equal(one[0], y[0]).item()


def test_fp8_linear_prompt_rows_match_the_widened_path():
    """> TMAX rows: the per-call bf16 widening through the dense path = the bits of the load-time bf16 matrix it replaces"""
    w = _w(1024, 4096, 1)
    x = mx.random.normal((40, 4096), key=mx.random.key(2))
    wide = fp8_block.dequant(get_ops('mlx'), w.w8, w.scale, mx.bfloat16)
    assert mx.array_equal(MLXBackend()._linear_single(x, w), MLXBackend()._linear_single(x, wide)).item()


def test_fp8_merge_concatenates_rows_and_scales():
    a, b = _w(1024, 4096, 3), _w(512, 4096, 4)
    ka, na, _ = MLM._weight_key(a, mx)
    kb, nb, _ = MLM._weight_key(b, mx)
    assert ka == kb == ("fp8blk", 4096) and (na, nb) == (1024, 512)
    m = MLM._merge_weights(ka, [a, b], mx)
    x = mx.random.normal((1, 4096), key=mx.random.key(5))
    be = MLXBackend()
    y = be._linear_single(x, m)
    assert mx.array_equal(y[:, :1024], be._linear_single(x, a)).item() and mx.array_equal(y[:, 1024:], be._linear_single(x, b)).item()
