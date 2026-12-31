"""MlxPackWeights.set_dense_dtype (V1 load_foreign on a 16-bit stream): bound dense bf16 tensors become fp16 ONCE, replacing the stored array (one
resident copy), aliases keep sharing one object, other dtypes / non-array bindings and tensors beyond fp16's range are kept, later binds convert too,
and a dense linear on the fp16 stream then runs without any cast around its product."""
import re

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402


def _bare():
    w = MlxPackWeights.__new__(MlxPackWeights)                # the cache logic only: no weight source
    w.cache, w.bound, w._aliases = {}, {}, {}
    return w


def test_bf16_dense_tensors_become_fp16_once():
    rng = np.random.default_rng(0)
    big = mx.array(rng.standard_normal((64, 32)).astype(np.float32)).astype(mx.bfloat16)
    norm = mx.array(rng.standard_normal(32).astype(np.float32)).astype(mx.bfloat16)
    f32 = mx.array(rng.standard_normal(8).astype(np.float32))
    huge = mx.array(np.array([1.0, 7.0e4], np.float32)).astype(mx.bfloat16)   # beyond fp16's finite range: kept
    other = object()
    W = _bare()
    W.cache.update({"embed": big, "head": big, "norm": norm, "bias32": f32, "huge": huge, "obj": other})
    n = W.set_dense_dtype(mx.float16)
    assert n == 2                                             # big (once for both names) + norm
    assert W.cache["embed"] is W.cache["head"] and W.cache["embed"].dtype == mx.float16
    assert np.array_equal(np.array(W.cache["embed"]), np.array(big.astype(mx.float16)))
    assert W.cache["norm"].dtype == mx.float16
    assert W.cache["bias32"] is f32 and W.cache["huge"] is huge and W.cache["obj"] is other
    later = mx.ones((4, 4), dtype=mx.bfloat16)                # a later bind (W.__call__ runs _dense_cast on it)
    assert W._dense_cast(later).dtype == mx.float16


def test_no_target_keeps_everything():
    W = _bare()
    a = mx.ones((4, 4), dtype=mx.bfloat16)
    W.cache["a"] = a
    assert W._dense_cast(a) is a                              # set_dense_dtype never called: binds untouched
    assert W.set_dense_dtype(mx.bfloat16) == 0 and W.cache["a"] is a      # non-fp16 targets: untouched


def _casts(arr, d):
    f = str(d / "g.dot")
    mx.export_to_dot(f, arr)
    return len(re.findall(r'label ="AsType"', open(f).read()))


def test_fp16_stream_linear_has_no_cast_after_conversion(tmp_path):
    rng = np.random.default_rng(1)
    be = MLXBackend()
    be.__dict__["_stream"] = mx.float16
    x = mx.array(rng.standard_normal((1, 32)).astype(np.float32)).astype(mx.float16)
    w16 = mx.array(rng.standard_normal((48, 32)).astype(np.float32)).astype(mx.bfloat16)
    mx.eval(x, w16)                                           # the inputs' own construction casts stay out of the counted graphs
    W = _bare()
    W.cache["w"] = w16
    y_bf = be._linear_single(x, w16)                          # stored bf16: x cast to bf16, product cast back
    W.set_dense_dtype(mx.float16)
    y_16 = be._linear_single(x, W.cache["w"])
    assert _casts(y_bf, tmp_path) == 2 and _casts(y_16, tmp_path) == 0
    assert y_16.dtype == mx.float16
    assert np.array_equal(np.array(y_16), np.array(x @ w16.astype(mx.float16).T))   # = V1's fp16 GEMV on the converted weight


def _fp32_x_fp16_w(seed):
    rng = np.random.default_rng(seed)
    x = mx.array(rng.standard_normal((2, 32)).astype(np.float32) * 4)
    x = mx.concatenate([x, mx.full((1, 32), 1.0e6)])              # a row beyond fp16's range: saturates, never inf
    w = mx.array(rng.standard_normal((48, 32)).astype(np.float32)).astype(mx.float16)
    mx.eval(x, w)
    x16 = mx.clip(x, -65504.0, 65504.0).astype(mx.float16)
    return x, w, x16


@pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")
def test_fp32_x_with_fp16_weight_stays_a_16bit_product():
    """an fp32 input to a converted (fp16) dense weight: x is brought to fp16 (saturated), the weight is never promoted to fp32 per call (the
    16-bit routes are GPU ones; the conftest puts tests on the CPU, its fixture restores the device)"""
    mx.set_default_device(mx.gpu)
    x, w, x16 = _fp32_x_fp16_w(2)
    be = MLXBackend()
    be.__dict__["_stream"] = mx.float16
    y = be._linear_single(x, w)
    assert y.dtype == mx.float16                                   # a promoted weight would give an fp32 product
    assert np.array_equal(np.array(y), np.array(x16 @ w.T))
    lg = be.lm_head(x, vocab=40, softcap=None, weight=w)
    assert lg.dtype == mx.float32 and lg.shape == (3, 40)
    assert np.array_equal(np.array(lg), np.array((x16 @ w[:40].T).astype(mx.float32)))
