"""_moe_route with an affine4 packed router dict (GLM-fp4): same experts/weights as the dequantised fp32 router. The reference is dequantised with fp32 scales: with fp16
scales it is rounded to fp16, which the quantised product is not, and close experts then swap."""
import pytest

mx = pytest.importorskip("mlx.core")


def test_quantized_dict_router_matches_dequant():
    from kyojin_core.backends import mlx as M
    cls = next(v for v in vars(M).values() if isinstance(v, type) and hasattr(v, "_moe_route"))
    be = cls.__new__(cls)
    mx.random.seed(0)
    with mx.stream(mx.cpu):
        w = (mx.random.normal((16, 128)) * 0.1).astype(mx.float16)
        q, s, b = mx.quantize(w, group_size=64, bits=4)
        d = {"fmt": "affine4", "w": q, "scales": s, "biases": b, "group_size": 64}
        wd = mx.dequantize(q, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=4)
        x = mx.random.normal((5, 128)).astype(mx.float16)
        i1, w1 = be._moe_route(x, top_k=4, score="softmax", norm=True, scale=1.0, router=d)
        i2, w2 = be._moe_route(x, top_k=4, score="softmax", norm=True, scale=1.0, router=wd)
        assert (i1 == i2).all().item()
        assert mx.abs(w1 - w2).max().item() < 2e-3  # summation order only


def test_quantized_dict_router_sqrtsoftplus_with_bias():
    from kyojin_core.backends import mlx as M
    cls = next(v for v in vars(M).values() if isinstance(v, type) and hasattr(v, "_moe_route"))
    be = cls.__new__(cls)
    mx.random.seed(0)
    with mx.stream(mx.cpu):
        w = (mx.random.normal((16, 128)) * 0.1).astype(mx.float16)
        q, s, b = mx.quantize(w, group_size=64, bits=4)
        d = {"fmt": "affine4", "w": q, "scales": s, "biases": b, "group_size": 64}
        wd = mx.dequantize(q, s.astype(mx.float32), b.astype(mx.float32), group_size=64, bits=4)
        bias = mx.random.normal((16,)).astype(mx.float32) * 0.05
        x = mx.random.normal((5, 128)).astype(mx.float16)
        i1, w1 = be._moe_route(x, top_k=4, score="sqrtsoftplus", norm=True, scale=1.0, router=d, bias=bias)
        i2, w2 = be._moe_route(x, top_k=4, score="sqrtsoftplus", norm=True, scale=1.0, router=wd, bias=bias)
        assert (i1 == i2).all().item()
        assert mx.abs(w1 - w2).max().item() < 2e-3
