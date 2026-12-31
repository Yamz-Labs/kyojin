import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import dense_mm as D  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("N,K", [(1536, 768), (2304, 512), (3072, 96), (1000, 520)])
@pytest.mark.parametrize("R", [65, 100, 200])
def test_nt_order_is_bit_identical_above_rows(dt, N, K, R):
    mx.random.seed(N + K + R)
    w = (mx.random.normal((N, K)) * 0.05).astype(dt)
    x = (mx.random.normal((R, K)) * 0.5).astype(dt)
    mx.eval(w, x)
    stock = x @ w.T
    assert D.nt_ok(x, w)
    y = D.mm(x, w)
    assert y.shape == stock.shape and y.dtype == stock.dtype
    assert mx.array_equal(y, stock).item()                      # zero bits of difference, not a tolerance


def test_rows_threshold_and_stock_path_unchanged():
    mx.random.seed(5)
    w = (mx.random.normal((512, 256)) * 0.05).astype(mx.float16)
    for R in (1, 8, 64):
        x = (mx.random.normal((R, 256)) * 0.5).astype(mx.float16)
        mx.eval(x)
        assert not D.nt_ok(x, w)
        assert mx.array_equal(D.mm(x, w), x @ w.T).item()        # <= ROWS: the stock product, unchanged
    x65 = mx.zeros((65, 256), dtype=mx.float16)
    assert D.nt_ok(x65, w) and not D.nt_ok(x65, w.astype(mx.float32))       # dtype mismatch: stock
    assert not D.nt_ok(x65, w[:8])                                          # tiny output (< COLS): the stock kernels
    xr = (mx.random.normal((80, 512)) * 0.5).astype(mx.bfloat16)
    wr = (mx.random.normal((8, 512)) * 0.05).astype(mx.bfloat16)
    mx.eval(xr, wr)
    assert mx.array_equal(D.mm(xr, wr), xr @ wr.T).item()                   # matches the stock product's bits
    assert not D.nt_ok(x65.reshape(65, 1, 256), w)                          # not 2-D: stock
    old = mx.default_device()
    try:
        mx.set_default_device(mx.cpu)
        assert not D.nt_ok(x65, w)                              # CPU: stock
    finally:
        mx.set_default_device(old)


def test_backend_dense_linear_and_lm_head_take_nt_bits():
    from kyojin_core.backend import get_backend
    B = get_backend("mlx")
    mx.random.seed(11)
    w = (mx.random.normal((768, 2304)) * 0.05).astype(mx.float16)
    x = (mx.random.normal((100, 2304)) * 0.5).astype(mx.float16)
    mx.eval(w, x)
    assert mx.array_equal(B._linear_single(x, w), x @ w.T).item()   # R=100 dense linear: same bits as stock
    wl = (mx.random.normal((1024, 128)) * 0.05).astype(mx.float16)
    xl = (mx.random.normal((100, 128)) * 0.5).astype(mx.float32)
    mx.eval(wl, xl)
    y = B.lm_head(xl, vocab=1024, softcap=0.0, weight=wl)
    assert mx.array_equal(y, (xl.astype(mx.float16) @ wl.T).astype(mx.float32)).item()


def test_foreign_decoded_fp16_matmul_takes_nt_bits():
    from kyojin_core.ext.mlx import foreign_linear as FL
    mx.random.seed(13)
    w = (mx.random.normal((512, 384)) * 0.05).astype(mx.float16)
    x = (mx.random.normal((100, 384)) * 0.5).astype(mx.float16)
    mx.eval(w, x)
    ref = (x @ w.T).astype(mx.float16)
    assert mx.array_equal(FL._matmul(x, w), ref).item()
    assert mx.array_equal(FL._mm16(x, w), ref).item()
    x1 = x[:1]
    # <= 64 rows: still the stock product (all a padded path or x @ w.T gives the same arithmetic here for 1 row only if no pad;
    # compare against the pre-change expression)
    mx.eval(x1)
    assert mx.array_equal(FL._mm16(x1, w), (x1 @ w.T).astype(mx.float16)).item()
