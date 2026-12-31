"""MLXBackend._cast_shared: sibling dense linears reading the same x reuse one cast of x (bit-identical to a cast per call)."""
import pytest

mx = pytest.importorskip("mlx.core")


def _be():
    from kyojin_core.backends.mlx import MLXBackend
    return MLXBackend()


def _ws(K, outs, dt):
    return [(mx.random.normal((n, K)) * 0.02).astype(dt) for n in outs]


@pytest.mark.parametrize("xdt", ["float16", "float32"])
def test_siblings_bitwise_and_one_cast(monkeypatch, xdt):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    be = _be()
    x = mx.random.normal((64, 256)).astype(getattr(mx, xdt))
    ws = _ws(256, [96, 32, 24], mx.bfloat16)
    ref = [_be().linear(x, weight=w) for w in ws]                   # a fresh backend per weight: a cast per call
    got = [be.linear(x, weight=w) for w in ws]
    if mx.default_device() == mx.gpu or xdt == "float16":
        c = be.__dict__["_cast_last"]
        assert c.x is x and list(c.made) == [mx.bfloat16]
    for a, b in zip(ref, got):
        assert a.dtype == b.dtype and mx.array_equal(a, b).item()


def test_other_x_not_reused(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    be = _be()
    w = _ws(128, [64], mx.bfloat16)[0]
    x1 = mx.random.normal((32, 128)).astype(mx.float16)
    x2 = x1 + 1                                          # other values, same shape / dtype
    y1 = be.linear(x1, weight=w)
    y2 = be.linear(x2, weight=w)
    assert be.__dict__["_cast_last"].x is x2
    ref2 = (x2.astype(mx.bfloat16) @ w.T).astype(mx.float16)
    assert mx.array_equal(y2, ref2).item() and not mx.array_equal(y1, y2).item()


def test_same_x_other_weight_dtype(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    be = _be()
    x = mx.random.normal((32, 128)).astype(mx.float16)
    wb = _ws(128, [64], mx.bfloat16)[0]
    wf = _ws(128, [64], mx.float32)[0]
    be.linear(x, weight=wb)                               # caches the bf16 cast of x
    y = be.linear(x, weight=wf)                           # same x, fp32 weight: needs the fp32 cast, not the cached bf16 one
    assert mx.array_equal(y, (x.astype(mx.float32) @ wf.T).astype(mx.float16)).item()
    assert list(be.__dict__["_cast_last"].made) == [mx.bfloat16, mx.float32]


def test_decode_rows_not_held(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    be = _be()
    w = _ws(128, [64], mx.bfloat16)[0]
    for rows in (1, 8):
        be.linear(mx.random.normal((rows, 128)).astype(mx.float16), weight=w)
        be.linear(mx.random.normal((1, rows, 128)).astype(mx.float16), weight=w)
    assert "_cast_last" not in be.__dict__                 # decode steps / verify blocks (<= 8 rows) never pin an array


def test_same_dtype_untouched(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    be = _be()
    w = _ws(128, [64], mx.float16)[0]
    x = mx.random.normal((32, 128)).astype(mx.float16)
    assert mx.array_equal(be.linear(x, weight=w), x @ w.T).item() and "_cast_last" not in be.__dict__
