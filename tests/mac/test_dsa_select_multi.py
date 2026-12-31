"""dsa_decode.select over long key lists (the multi-threadgroup path) returns exactly the indices of the one-threadgroup radix select kernel (the decode
indexer's top-k: K best, ties to the lower index, ascending), and the exact top-k set against numpy; fp16 / fp32 keys, a validity mask, heavy ties."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_topk as D  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")


def _one_tg(sc, n, topk, valid=None):
    has = valid is not None
    key = ("sel0", str(sc.dtype), has)
    k = D._k.get(key)
    if k is None:
        k = D._k[key] = mx.fast.metal_kernel(name="kyojin_dsa_select", input_names=["sc", "n", "vmask"], output_names=["out"], source=D._SELECT, header=D._HEADER)
    return k(inputs=[sc, mx.array([n], dtype=mx.int32), valid if has else D._nomask()],
             template=[("T", sc.dtype), ("K", topk), ("MODE", 0), ("NP", 4 if sc.dtype == mx.float32 else 2), ("HASV", has), ("FIN", False)],
             grid=(1024, 1, 1), threadgroup=(1024, 1, 1), output_shapes=[(min(topk, n),)], output_dtypes=[mx.int32])[0]


def _ref(a, topk, valid):
    v = np.ones(len(a), bool) if valid is None else valid
    a = np.where(v, a, 0.0)                                              # an invalid key ranks below every valid one, ties among them by index
    return np.sort(np.lexsort((np.arange(len(a)), -a, ~v))[:min(topk, len(a))])


@pytest.mark.parametrize("n", [1, 7, 4095, 4097, 70001, 262090])
@pytest.mark.parametrize("dist", ["normal", "few", "equal", "masked"])
@pytest.mark.parametrize("dt", ["float16", "float32"])
@pytest.mark.parametrize("use_valid", [False, True])
def test_select_multi_equals_one_threadgroup(n, dist, dt, use_valid):
    rng = np.random.default_rng(n)
    a = {"normal": lambda: rng.normal(size=n), "few": lambda: rng.integers(0, 50, size=n) * 0.25, "equal": lambda: np.full(n, 1.5),
         "masked": lambda: np.where(rng.random(n) < 0.06, rng.normal(size=n), -np.inf)}[dist]()
    sc = mx.array(a.astype(np.float32)).astype(getattr(mx, dt))
    valid = rng.random(n) < 0.7 if use_valid else None
    v = mx.array(valid) if use_valid else None
    for topk in (512, 2048):
        got = D.select_multi(sc, mx.array([n], dtype=mx.int32), n, topk, v)
        assert np.array_equal(np.array(got), np.array(_one_tg(sc, n, topk, v))), (n, dist, dt, use_valid, topk)
        if dt == "float32" and dist != "masked":
            assert np.array_equal(np.array(got), _ref(np.array(sc), topk, valid)), (n, dist, use_valid, topk)


def test_select_dispatch():
    """select() takes the multi-threadgroup path from SEL_MULTI_MIN keys, the one-threadgroup kernel below: same indices either way"""
    n = D.SEL_MULTI_MIN + 3
    sc = mx.array(np.random.default_rng(1).normal(size=n).astype(np.float16))
    nn = mx.array([n], dtype=mx.int32)
    assert np.array_equal(np.array(D.select(sc, nn, n, 512)), np.array(_one_tg(sc, n, 512)))
    assert np.array_equal(np.array(D.select(sc[:4096], mx.array([4096], dtype=mx.int32), 4096, 512)), np.array(_one_tg(sc[:4096], 4096, 512)))
