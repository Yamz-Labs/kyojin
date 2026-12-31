"""Per-block parity: MLX backend block vs the direct kyojin_mlx call it wraps (and vs the independent oracle where one exists).
GPU kernels are tiny shapes (safe next to the DS4.1 lane). The tests against kyojin_mlx / mlx_lm are skipped when that package is not installed."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.kv import tq_format as F  # noqa: E402
from kyojin_core.backend import get_backend  # noqa: E402
from tests.mlx.attn_oracles import mla_decode  # noqa: E402

B = get_backend("mlx")
rng = np.random.default_rng(0)


def cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_catalog_complete():
    assert set(B.blocks()) >= {"rmsnorm", "rope", "dense_mlp", "attn_gqa_bias_sink", "attn_mla_absorbed",
                               "moe_route", "moe_experts", "kv_tq_write", "kv_tq_read"}


def test_rmsnorm_rope_mlp_exact():
    x = mx.array(rng.standard_normal((3, 64)).astype(np.float32)); w = mx.array(rng.standard_normal(64).astype(np.float32))
    assert mx.array_equal(B.rmsnorm(x, eps=1e-6, weight=w), mx.fast.rms_norm(x, w, 1e-6)).item()
    xr = mx.array(rng.standard_normal((1, 2, 3, 64)).astype(np.float32))
    assert mx.array_equal(B.rope(xr, dims=64, base=1e4, offset=5), mx.fast.rope(xr, 64, traditional=False, base=1e4, scale=1.0, offset=5)).item()
    g, u, d = (mx.array(rng.standard_normal(s).astype(np.float32)) for s in ((32, 64), (32, 64), (64, 32)))
    import mlx.nn as nn
    assert cos(B.dense_mlp(x, act="swiglu", gate=g, up=u, down=d), (nn.silu(x @ g.T) * (x @ u.T)) @ d.T) >= 0.99999


@pytest.mark.parametrize("T,S,NKV", [(1, 300, 2), (4, 700, 1)])
def test_attn_gqa_bias_sink(T, S, NKV):
    NH, HD, ext = 3 * NKV, 128, 64
    f = np.float32
    q = mx.array(rng.standard_normal((T, NH, HD)).astype(f)); k = mx.array(rng.standard_normal((S, NKV, HD)).astype(f)); v = mx.array(rng.standard_normal((S, NKV, HD)).astype(f))
    rel = mx.array((rng.standard_normal((T, NH, ext)) * 2).astype(f)); sink = mx.array(rng.standard_normal((T, NH)).astype(f))
    pos = mx.array(np.arange(S - T, S).astype(f))
    out = B.attn_gqa_bias_sink(q.reshape(T, -1), k[S - T:].reshape(T, -1), v[S - T:].reshape(T, -1), rel, sink, pos, n_head=NH, n_kv=NKV,
                               head_dim=HD, glob=True, window=0, ext=ext, state={"k": k[:S - T], "v": v[:S - T], "start": 0})
    av = pytest.importorskip("kyojin_mlx.attn_relbias_sink_vec")
    direct = av.attend(q, k, v, rel, sink, pos, 0, ext, True, 0)
    stock = pytest.importorskip("kyojin_mlx.inkling2").attn_core(q, k, v, rel, sink, pos, 0, ext, True, 0)
    assert mx.array_equal(out, direct).item()                       # wrapper == kernel, bit exact
    assert cos(out, stock) >= 0.99999                               # kernel vs the current Inkling core


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("ks", [1, 4])
def test_attn_relbias_vec_native_rel_dtype(dt, ks):
    """rel / sink read in their stored 16-bit dtype == the same values cast to fp32 on the host, bit exact (single launch and split + combine)"""
    mx.set_default_device(mx.gpu)                                        # Metal kernel; restored by the conftest autouse fixture
    T, S, NKV, NH, HD, ext = 2, 900, 2, 6, 128, 64
    f = np.float32
    q = mx.array(rng.standard_normal((T, NH, HD)).astype(f)).astype(dt)
    k, v = (mx.array(rng.standard_normal((S, NKV, HD)).astype(f)).astype(dt) for _ in range(2))
    rel = mx.array((rng.standard_normal((T, NH, ext)) * 2).astype(f)).astype(dt); sink = mx.array(rng.standard_normal((T, NH)).astype(f)).astype(dt)
    pos = mx.array(np.arange(S - T, S).astype(f))
    av = __import__("kyojin_core.ext.mlx.attn_relbias_sink_vec", fromlist=["x"])        # the in-tree module the backend dispatches to
    assert av.eligible(q, k, v, rel, sink, pos, 0, ext)
    nat = av.attend(q, k, v, rel, sink, pos, 0, ext, True, 0, ks=ks)
    ref = av.attend(q, k, v, rel.astype(mx.float32), sink.astype(mx.float32), pos, 0, ext, True, 0, ks=ks)
    assert nat.dtype == mx.float32 and mx.array_equal(nat, ref).item()


@pytest.mark.parametrize("L", [1, 3])
def test_attn_mla_absorbed(L):
    mv = pytest.importorskip("kyojin_mlx.mla_decode_vec")
    nh, C = 8, 256
    qa = mx.array(rng.standard_normal((1, nh, L, 512)).astype(np.float32)); qp = mx.array(rng.standard_normal((1, nh, L, 64)).astype(np.float32))
    buf = mx.array(rng.standard_normal((1, 1, C, 576)).astype(np.float32)); off = mx.array([100], dtype=mx.int32)
    sk = mx.array(rng.standard_normal(nh).astype(np.float32))
    out = B.attn_mla_absorbed(qa, qp, buf, off, kind=0, extra=None, sinks=sk, scale=0.0625, window=64)
    ref = mla_decode(qa, qp, buf, off, 0, None, sk, 0.0625, 64)
    assert cos(out, ref) >= 0.99999
    assert mx.array_equal(out, mv.attend(qa, qp, buf, off, 0, None, sk, 0.0625, 64)).item()


def test_moe_route():
    fr = pytest.importorskip("kyojin_mlx.fuse_router")
    x = mx.array(rng.standard_normal((2, 256)).astype(np.float32)).astype(mx.float16); w = mx.array(rng.standard_normal((64, 256)).astype(np.float32))
    bias = mx.array(rng.standard_normal(64).astype(np.float32))
    ids, wt = B.moe_route(x, top_k=6, score="sigmoid", norm=True, scale=2.5, router=w, bias=bias)
    rid, rw = fr.route_ref(x, w, bias, 6, True, 2.5)
    assert np.array_equal(np.sort(np.array(ids), 1), np.sort(np.array(rid), 1))
    assert cos(np.take_along_axis(np.array(wt), np.argsort(np.array(ids), 1), 1), np.take_along_axis(np.array(rw), np.argsort(np.array(rid), 1), 1)) >= 0.99999


@pytest.mark.parametrize("bits", [4, 5, 6])
def test_kv_tq(bits):
    tq = pytest.importorskip("kyojin_mlx.tq")
    d = 128
    y = mx.array(rng.standard_normal((16, d)).astype(np.float32))
    words, scale = B.kv_tq_write(y, bits=bits)
    ew, es = tq.tq_write(y, bits)
    assert mx.array_equal(words, ew).item() and mx.array_equal(scale, es).item()
    back = B.kv_tq_read(words, scale, bits=bits, dim=d)
    ref = F.tq_dequant(np.array(words), np.array(scale), bits, d)           # independent numpy oracle
    assert cos(np.array(back, dtype=np.float32), ref) >= 0.99999
