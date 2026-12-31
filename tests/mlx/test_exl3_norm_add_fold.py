# SPDX-License-Identifier: MIT
"""The residual add and the RMSNorm around a one-row trellis product run inside the products' launches (graph/lazy_fold "plus" and "norm"): h = y + r in the tail of the
product before, n = rms_norm(h) * w in the rotation of the product after. The bits are those of the add + norm launch, and every other reader of n or y sees plain arrays."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu or not mx.metal.is_available(), reason="needs the Metal kernels")

from kyojin_core.backends import mlx_mla_dsa as MD  # noqa: E402
from kyojin_core.ext.mlx import decfuse as DF, fused_group as G, gpu_port_glue as GP, metal_src as S, norm_fold as NF, rowinv as RI  # noqa: E402
from kyojin_core.graph import lazy_fold as LF  # noqa: E402
from kyojin_core.graph.lazy_fold import _lazy_get  # noqa: E402
from tests.mlx.test_exl3_glu_launch import _linear, _on_the_gpu, _x  # noqa: E402, F401

EPS = 1e-6


def _norm(rng, k):
    return NS(weight=mx.array(rng.uniform(0.2, 2.0, k).astype(np.float16)), eps=EPS)


@pytest.mark.parametrize("cb, K, k, n", [("mul1", 4, 5120, 1024), ("mcg", 3, 2048, 768), ("mcg", 4, 384, 1024), ("mul1", 6, 1024, 2048)])
def test_same_bits_as_the_add_and_norm_launch(cb, K, k, n):
    rng = np.random.default_rng(k)
    group, one, down, norm = G.Exl3Group([_linear(rng, cb, K, k, n) for _ in range(2)]), _linear(rng, cb, K, k, n), _linear(rng, cb, K, n, k), _norm(rng, k)
    for i in range(12):
        r, s = _x(rng, 1, k), _x(rng, 1, n)
        y = down(s)
        assert _lazy_get(y, "plus") is not None
        h, v = DF.add_rms(*((y, r) if i % 2 else (r, y)), norm)
        h0, v0 = GP.add_rmsnorm(down(s), r, norm.weight, EPS)
        plain = mx.array(np.array(v0))                                          # no operands noted: the products read the norm's output
        assert _lazy_get(v, "norm") is not None and _lazy_get(plain, "norm") is None
        for got, want in ((h, h0), (v, v0), (group.glu(v), group.glu(plain)), (one(v), one(plain)), *zip(group.fused(v), group.fused(plain))):
            assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("D, N", [(128, 6), (384, 64), (2048, 32), (2560, 65), (4096, 12), (4224, 8), (5120, 96), (8192, 16), (9216, 24)])
def test_a_small_dense_product_computes_the_norm_with_the_bits_of_the_stored_one(D, N):
    """the squares per 128 columns, the norm made of them alone, and the dense product that folds it: rows of one piece per simdgroup and rows that wrap"""
    rng = np.random.default_rng(D)
    down, norm = _linear(rng, "mul1", 4, 256, D), _norm(rng, D)
    m = mx.array((rng.standard_normal((N, D)) * 0.05).astype(np.float16))
    for i in range(6):
        r, s = _x(rng, 1, D) * (10.0 ** (i - 3)), _x(rng, 1, 256)
        h, v = DF.add_rms(down(s), r.astype(mx.float16), norm)
        want = mx.fast.rms_norm(h, norm.weight, EPS)
        note = _lazy_get(v, "norm")
        assert mx.array_equal(v, want).item() and mx.abs(want).max().item() > 0
        assert mx.array_equal(NF.product(note, m), (want[None] @ m.T)[0]).item()
        for g in (m, m.astype(mx.float32)):                                     # the router's product
            assert mx.array_equal(RI.rowdot(v, g, mx.float32), RI.rowdot(want, g, mx.float32)).item()
    assert NF.product(None, m) is None and NF.product(note, m.astype(mx.bfloat16)) is None and NF.product(note, m[:3]) is None


def test_a_chain_of_layers_and_two_rows():
    """the add of a product whose own input is a pending norm; two rows keep the add + norm launch"""
    rng = np.random.default_rng(3)
    a, b, norm = _linear(rng, "mcg", 4, 512, 512), _linear(rng, "mcg", 4, 512, 512), _norm(rng, 512)
    r = _x(rng, 1, 512)
    h = h0 = v = v0 = r
    for f in (a, b, a, b):
        h, v = DF.add_rms(f(v), h, norm)
        h0, v0 = GP.add_rmsnorm(f(mx.array(np.array(v0))), h0, norm.weight, EPS)
    assert mx.array_equal(h, h0).item() and mx.array_equal(v, v0).item()
    y = a(_x(rng, 2, 512))
    assert _lazy_get(y, "plus") is None and _lazy_get(DF.add_rms(y, _x(rng, 2, 512), norm)[1], "norm") is None


@pytest.mark.parametrize("K, k, n", [(5, 1280, 4096), (5, 5120, 1280), (3, 512, 1024)])
def test_the_norm_under_an_fp8_input_has_the_bits_of_its_own_launch(K, k, n):
    """the fp8 fake quant of a product's input reads the row its launch has normed; so does the writer of the KV ring"""
    rng = np.random.default_rng(K + k)
    one, group, w = _linear(rng, "mul1", K, k, n), G.Exl3Group([_linear(rng, "mul1", K, k, n) for _ in range(2)]), _norm(rng, k).weight
    for scale in (1.0, 0.01, 30.0):
        h = _x(rng, 1, k) * scale
        v, plain = MD._rms_norm(h[None], w, EPS), mx.array(np.array(mx.fast.rms_norm(h, w, EPS)))
        assert _lazy_get(v, "norm") is not None and mx.array_equal(v[0], plain).item()
        v = LF.carry_norm(v, v.reshape(1, k))
        gate = _x(rng, 3, k).astype(mx.float32)
        assert mx.array_equal(RI.rowdot(v, gate, mx.float32), RI.rowdot(plain, gate, mx.float32)).item()
        assert _lazy_get(v, "norm") is not None
        r = _x(rng, 1, n)
        for got, want in ((one(v, fq8=True), one(plain, fq8=True)), *zip(group.fused(v, True), group.fused(plain, True)),
                          (_lazy_get(one(v, fq8=True), "plus")[0](r)[0], one(plain, fq8=True) + r)):
            assert mx.array_equal(got, want).item()
    assert _lazy_get(MD._rms_norm(_x(rng, 2, k), w, EPS), "norm") is None


def test_the_ring_writer_norms_its_row():
    from kyojin_core.ext.mlx import fuse_attn as FA
    rng, D, W, RD = np.random.default_rng(11), 512, 128, 64
    w, a = _norm(rng, D).weight, rng.uniform(0, 6.28, RD // 2).astype(np.float32)
    rt = mx.array(np.stack([np.cos(a), np.sin(a)], -1).reshape(-1))
    for pos, scale in ((0, 1.0), (127, 0.01), (300, 30.0)):
        ring, h = _x(rng, W, D)[None], _x(rng, 1, D)[None] * scale
        v = MD._rms_norm(h, w, EPS)
        plain = mx.array(np.array(mx.fast.rms_norm(h, w, EPS)))
        assert _lazy_get(v, "norm") is not None and _lazy_get(plain, "norm") is None
        at = mx.array([pos], dtype=mx.int32)
        got, want = FA.kv_ring(v, ring, rt, at, RD), FA.kv_ring(plain, ring, rt, at, RD)
        assert mx.array_equal(got, want).item() and not mx.array_equal(got, ring).item()


def test_the_source_edits_fail_on_a_changed_template():
    src = S.fused_source(4, 1, "mcg", True, False, 512)
    assert "nw + bb" in S.with_norm(src, EPS) and "rs + blk" in S.with_add(src)
    with pytest.raises(Exception):
        S.with_add(src.replace("OT, 4>(o4)", "OT, 4>(o5)"))
