"""V1 kyojin-mac's gated-delta mixer on V2 (backends/mlx_gdn_v1.py, hooked at the top of GqaGdnBlocks.gdn): with a 16-bit stream, V2's `gdn` block ==
kmlx-public (kyojin-mac 1.9.8) = mlx-lm's GatedDeltaNet with V1's gdn_pf.install(prefill=True, dec=True) (what its load_foreign installs), BITWISE, over
prefill chunks (>= 64 rows), decode / verify rows (1..8) and a carried conv + recurrent state; the rows V1 leaves to the stock mixer (9..63) and the fp32
stream stay on V2's own path. Toy layer: 2 key heads / 4 value heads of 128 (V1's kernels need head dim 128 and conv 4), fp16, weights as bf16 like a
checkpoint (V1 casts them to fp16 at load). The projections use exactly representable values so every matmul kernel gives the same bits (the mixer is
what is compared). V1's own gate needs the default device to be the GPU: the test runs these tiny kernels there."""
import functools
import os
import sys
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends import mlx_gdn_v1 as G  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.graph import rec_rows as RR  # noqa: E402

V1_ROOT = os.path.expanduser("~/work/kmlx-public")
NK, NV, D, H, C = 2, 4, 128, 512, 2 * 2 * 128 + 4 * 128          # H = NV * D: out_proj = identity, exact on any matmul kernel
EPS = 1e-6


def _exact(rs, shape, scale):
    """values k * scale, k in -1..1: products and sums are exact in fp16 for these sizes (|sum| <= 2048 * 2^-9 steps of 2^-9)"""
    return (rs.randint(-1, 2, size=shape) * scale).astype(np.float32)


def _weights(seed=0):
    rs = np.random.RandomState(seed)
    bf = lambda a: mx.array(a).astype(mx.bfloat16)
    return dict(qkv=bf(_exact(rs, (C, H), 2.0 ** -6)), z=bf(_exact(rs, (NV * D, H), 2.0 ** -6)), a=bf(_exact(rs, (NV, H), 2.0 ** -6)),
                b=bf(_exact(rs, (NV, H), 2.0 ** -6)), conv=bf(rs.normal(0, 0.3, (C, 1, 4)).astype(np.float32)),
                A_log=bf(rs.normal(0, 0.5, (NV,)).astype(np.float32)), dt_bias=bf(rs.normal(0, 0.5, (NV,)).astype(np.float32)),
                norm=bf(1.0 + rs.normal(0, 0.1, (D,)).astype(np.float32)), o=bf(np.eye(H, NV * D, dtype=np.float32)))


@pytest.fixture
def v1(monkeypatch):
    """kmlx 1.9.8 gdn_pf installed on mlx-lm's GatedDeltaNet for the test only (the class patch is undone)"""
    if not os.path.isdir(os.path.join(V1_ROOT, "kyojin_mlx")):
        pytest.skip("no kyojin-mac 1.9.8 checkout")
    from mlx_lm.models import qwen3_5 as Q5
    cls = Q5.GatedDeltaNet
    saved = (cls.__call__, cls.__dict__.get("_kyojin_pf"))
    sys.path.insert(0, V1_ROOT)
    try:
        import kyojin_mlx.gdn_pf as PF1
    finally:
        sys.path.remove(V1_ROOT)
    dec0 = PF1.DEC
    L = G._km("linattn_delta")                                                  # V1's core (MLX's chunked NAX scan) is linattn_delta at p = 1, dvt = 8, bit for bit
    monkeypatch.setattr(L, "gated_delta_chunked", functools.partial(L.gated_delta_chunked, p=1, dvt=8))
    cls.__dict__.get("_kyojin_pf") and delattr(cls, "_kyojin_pf")
    assert PF1.install(prefill=True, dec=True)
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield Q5
    mx.set_default_device(dev0)
    cls.__call__ = saved[0]
    if "_kyojin_pf" in cls.__dict__:
        delattr(cls, "_kyojin_pf")
    if saved[1] is not None:
        cls._kyojin_pf = saved[1]
    PF1.DEC = dec0


def _v1_layer(Q5, w):
    cfg = types.SimpleNamespace(hidden_size=H, linear_num_value_heads=NV, linear_num_key_heads=NK, linear_key_head_dim=D, linear_value_head_dim=D,
                                linear_conv_kernel_dim=4, rms_norm_eps=EPS)
    m = Q5.GatedDeltaNet(cfg)
    f16 = lambda t: t.astype(mx.float16)                                         # V1 load_foreign: bf16 -> fp16
    m.in_proj_qkv.weight, m.in_proj_z.weight, m.in_proj_a.weight, m.in_proj_b.weight = f16(w["qkv"]), f16(w["z"]), f16(w["a"]), f16(w["b"])
    m.out_proj.weight = f16(w["o"])
    m.conv1d.weight = f16(w["conv"]).transpose(0, 2, 1)                          # mlx-lm sanitize: HF [C, 1, K] -> [C, K, 1]
    m.A_log, m.dt_bias, m.norm.weight = f16(w["A_log"]), f16(w["dt_bias"]), f16(w["norm"])
    mx.eval(m.parameters())
    m.eval()                                                                     # load_foreign: model.eval() (gdn_pf's gate needs not self.training)
    return m


def _v2_call(be, w, x, state):
    """qkv / z / o in fp16: in a real foreign pack they are stored-format linears with fp16 outputs (a bf16 dense weight would round x through bf16 on V2)"""
    f16 = lambda t: t.astype(mx.float16)
    return be.gdn(x, n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=f16(w["qkv"]), z=f16(w["z"]), a=w["a"], b=w["b"], conv=w["conv"], A_log=w["A_log"],
                  dt_bias=w["dt_bias"], norm=w["norm"], o=f16(w["o"]), state=state)


def v1_rows(be, x, *, states, rows, **kw):
    """the layer on the V1 kernel set, None when it declines the rows"""
    dims = {k: kw[k] for k in ("n_k", "n_v", "dk", "dv", "conv_k")}
    proj = {k: kw[k] for k in ("qkv", "z", "a", "b", "o")}
    ks = be.gdn_kernels(x, states, rows, **kw)
    return None if ks is None else RR.kernel_layer(RR.ValueKern(be, be.gdn_ops, RR.StreamRec), ks, x, states, rows, **proj, **dims)


def v1_gdn(be, x, *, state, **kw):
    return v1_rows(be, x, states=[state], rows=x.shape[0], **kw)


def _x(rs, T):
    return mx.array(_exact(rs, (T, H), 2.0 ** -3)).astype(mx.float16)


@pytest.mark.parametrize("chunks", [(64,), (80,), (64, 1, 1, 3, 8), (1, 2, 8), (70, 4, 64)], ids=["pf64", "pf80", "pf+dec+verify", "decode-only", "pf+v+pf"])
def test_v2_gdn_equals_kyojin_mac_198(v1, monkeypatch, chunks):
    from mlx_lm.models.cache import ArraysCache
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    w = _weights()
    m1, c1 = _v1_layer(v1, w), ArraysCache(size=2)
    be = MLXBackend()
    st = types.SimpleNamespace(hist=None, S=None)
    calls, fused = [], []
    orig = G.v1_stages
    monkeypatch.setattr(G, "v1_stages", lambda *a, **k: calls.append(1) or orig(*a, **k))
    FU = G._km("gdn_fuse")
    fs = FU.fused_step
    monkeypatch.setattr(FU, "fused_step", lambda *a, **k: fused.append(a[0].shape[1]) or fs(*a, **k))
    rs = np.random.RandomState(1)
    for T in chunks:
        x = _x(rs, T)
        y1 = m1(x[None], cache=c1)[0]
        y2 = _v2_call(be, w, x, st)
        assert y1.dtype == y2.dtype == mx.float16
        assert np.array_equal(np.asarray(y1), np.asarray(y2)), f"T={T} max abs {np.abs(np.asarray(y1, np.float32) - np.asarray(y2, np.float32)).max():.3e}"
        assert np.array_equal(np.asarray(c1[1]), np.asarray(st.S)) and np.array_equal(np.asarray(c1[0][0]), np.asarray(st.hist))
    assert len(calls) == len(chunks)
    assert fused == [T for T in chunks if T <= 8]                              # V1's decode / verify rows: the one-launch fused mixer


def test_rows_with_gdn_fuse_off_take_the_step_core(v1, monkeypatch):
    """gdn_fuse ENABLED=False (both sides): decode / verify rows run pre + mlx-lm's step kernel + gated_norm, like V1"""
    from mlx_lm.models.cache import ArraysCache
    sys.path.insert(0, V1_ROOT)
    try:
        import kyojin_mlx.gdn_fuse as FU1
    finally:
        sys.path.remove(V1_ROOT)
    monkeypatch.setattr(FU1, "ENABLED", False)
    monkeypatch.setattr(G._km("gdn_fuse"), "ENABLED", False)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    w = _weights()
    m1, c1 = _v1_layer(v1, w), ArraysCache(size=2)
    be, st, rs = MLXBackend(), types.SimpleNamespace(hist=None, S=None), np.random.RandomState(3)
    for T in (64, 1, 4, 8):
        x = _x(rs, T)
        assert np.array_equal(np.asarray(m1(x[None], cache=c1)[0]), np.asarray(_v2_call(be, w, x, st))), T
        assert np.array_equal(np.asarray(c1[1]), np.asarray(st.S))


def test_ba_projection_is_v1s(v1, monkeypatch):
    """b | a on non-exact rows: what V2 hands to gdn_pf.pre == V1's proj_ba (one GEMV over [b | a] in the model dtype), bitwise"""
    sys.path.insert(0, V1_ROOT)
    try:
        import kyojin_mlx.gdn_pf as PF1
    finally:
        sys.path.remove(V1_ROOT)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    rs = np.random.RandomState(5)
    w = _weights()
    w["a"] = mx.array(rs.normal(0, 0.05, (NV, H)).astype(np.float32)).astype(mx.bfloat16)
    w["b"] = mx.array(rs.normal(0, 0.05, (NV, H)).astype(np.float32)).astype(mx.bfloat16)
    m = _v1_layer(v1, w)
    x = mx.array(rs.normal(0, 1, (64, H)).astype(np.float32)).astype(mx.float16)
    PF = G._km("gdn_pf")
    seen = {}
    pre = PF.pre
    monkeypatch.setattr(PF, "pre", lambda qkv, cs, cw, a, b, *r: seen.update(a=a, b=b) or pre(qkv, cs, cw, a, b, *r))
    _v2_call(MLXBackend(), w, x, types.SimpleNamespace(hist=None, S=None))
    b1, a1 = PF1.proj_ba(m, x[None])
    assert np.array_equal(np.asarray(seen["b"]), np.asarray(b1)) and np.array_equal(np.asarray(seen["a"]), np.asarray(a1))


@pytest.mark.parametrize("case", ["rows9..63", "fp32_stream", "cpu"])
def test_v1_path_declines_like_v1(monkeypatch, case):
    """the cases kyojin-mac leaves to the stock mixer: V2's own path runs (no kernel set, nothing computed)"""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32" if case == "fp32_stream" else "fp16")
    monkeypatch.setattr(G, "on_gpu", lambda: case != "cpu")
    w = _weights()
    be = MLXBackend()
    st = types.SimpleNamespace(hist=None, S=None)
    rs = np.random.RandomState(2)
    x = _x(rs, 20 if case == "rows9..63" else 4)
    if case == "fp32_stream":
        x = x.astype(mx.float32)
    out = v1_gdn(be, x, n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=w["qkv"], z=w["z"], a=w["a"], b=w["b"], conv=w["conv"], A_log=w["A_log"],
                dt_bias=w["dt_bias"], norm=w["norm"], o=w["o"], state=st)
    assert out is None and st.hist is None and st.S is None


def test_gguf_f32_dt_bias_takes_the_v1_kernels(monkeypatch):
    """a GGUF pack keeps dt_bias F32 under the fp16 stream: the V1 kernels run on its fp16 cast"""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    monkeypatch.setattr(G, "on_gpu", lambda: True)
    w = _weights()
    dt16 = w["dt_bias"].astype(mx.float16)
    kw = dict(n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=w["qkv"].astype(mx.float16), z=w["z"].astype(mx.float16), a=w["a"], b=w["b"], conv=w["conv"], A_log=w["A_log"], norm=w["norm"],
              o=w["o"].astype(mx.float16))
    x = _x(np.random.RandomState(5), 4)
    st32, st16 = types.SimpleNamespace(hist=None, S=None), types.SimpleNamespace(hist=None, S=None)
    out32 = v1_gdn(MLXBackend(), x, dt_bias=dt16.astype(mx.float32), state=st32, **kw)
    out16 = v1_gdn(MLXBackend(), x, dt_bias=dt16, state=st16, **kw)
    assert out32 is not None and np.array_equal(np.asarray(out32), np.asarray(out16))


class _Stored:
    """a stored-format projection (a GGUF q8_0 DevPack in a real pack): not an mx.array, applied through the backend's _linear"""
    def __init__(self, w):
        self.w = w


def test_stored_format_a_b_take_the_v1_kernels(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    monkeypatch.setattr(G, "on_gpu", lambda: True)
    w = _weights()
    f16 = lambda t: t.astype(mx.float16)
    kw = dict(n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=f16(w["qkv"]), z=f16(w["z"]), conv=w["conv"], A_log=w["A_log"], dt_bias=w["dt_bias"], norm=w["norm"], o=f16(w["o"]))
    x = _x(np.random.RandomState(6), 4)
    be = MLXBackend()
    lin = be._linear
    monkeypatch.setattr(be, "_linear", lambda x_, w_, *a, **k: lin(x_, w_.w if isinstance(w_, _Stored) else w_, *a, **k), raising=False)
    st_s, st_p = types.SimpleNamespace(hist=None, S=None), types.SimpleNamespace(hist=None, S=None)
    out_s = v1_gdn(be, x, a=_Stored(f16(w["a"])), b=_Stored(f16(w["b"])), state=st_s, **kw)
    out_p = v1_gdn(MLXBackend(), x, a=w["a"], b=w["b"], state=st_p, **kw)
    assert out_s is not None
    np.testing.assert_allclose(np.asarray(out_s, dtype=np.float32), np.asarray(out_p, dtype=np.float32), atol=2e-2, rtol=2e-2)


def test_gdn_v1_sigmoid_gate_parity(monkeypatch):
    """gate_act='sigmoid' takes the fused Metal V1 path for decode (T=1,4), prefill (T=64), and batched decode."""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        w = _weights(seed=11)
        f16 = lambda t: t.astype(mx.float16)
        kw = dict(n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=EPS, qkv=f16(w["qkv"]), z=f16(w["z"]), a=w["a"], b=w["b"],
                  conv=w["conv"], A_log=w["A_log"], dt_bias=w["dt_bias"], norm=w["norm"], o=f16(w["o"]), gate_act="sigmoid")
        be = MLXBackend()
        rs = np.random.RandomState(13)
        for T in (1, 4, 64):
            x = _x(rs, T)
            st_v1 = types.SimpleNamespace(hist=None, S=None)
            st_ref = types.SimpleNamespace(hist=None, S=None)
            got = v1_gdn(be, x, state=st_v1, **kw)
            assert got is not None
            monkeypatch.setattr(G, "v1_stages", lambda *a, **k: None)
            ref = be.gdn(x, state=st_ref, **kw)
            monkeypatch.undo()
            monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
            mx.eval(got, ref, st_v1.S, st_ref.S)
            np.testing.assert_allclose(np.asarray(got, dtype=np.float32), np.asarray(ref, dtype=np.float32), atol=2e-2, rtol=2e-2)
            np.testing.assert_allclose(np.asarray(st_v1.S, dtype=np.float32), np.asarray(st_ref.S, dtype=np.float32), atol=2e-2, rtol=2e-2)
        # gdn_batch with gate_act='sigmoid'
        x2 = _x(rs, 2)
        sb_v1 = [types.SimpleNamespace(hist=None, S=None), types.SimpleNamespace(hist=None, S=None)]
        sb_ref = [types.SimpleNamespace(hist=None, S=None), types.SimpleNamespace(hist=None, S=None)]
        got_b = v1_rows(be, x2, states=sb_v1, rows=1, **kw)
        assert got_b is not None
        with monkeypatch.context() as mp:
            mp.setattr(G, "v1_stages", lambda *a, **k: None)
            ref_b = be.gdn_batch(x2, states=sb_ref, rows=1, **kw)
        mx.eval(got_b, ref_b)
        np.testing.assert_allclose(np.asarray(got_b, dtype=np.float32), np.asarray(ref_b, dtype=np.float32), atol=2e-2, rtol=2e-2)
    finally:
        mx.set_default_device(dev0)


def test_gated_norm_takes_any_row_count_with_one_pipeline(monkeypatch):
    """the row count is an input, not a template: a new prompt length builds nothing, and each row keeps the bits it has alone"""
    import mlx.core as mx
    import pytest
    from kyojin_core.ext.mlx import gpu_port_glue as G
    if not mx.metal.is_available():
        pytest.skip("Metal")
    mx.set_default_device(mx.gpu)
    seen, run = [], G._run
    monkeypatch.setattr(G, "_run", lambda name, ins, grid, tg, o, tmpl, *a, **k: (seen.append((name, str(tmpl))), run(name, ins, grid, tg, o, tmpl, *a, **k))[1])
    heads, D = 4, 64
    mx.random.seed(3)
    h, z = (mx.random.normal((130, heads, D)).astype(mx.bfloat16) for _ in range(2))
    w = mx.random.normal((heads * D,)).astype(mx.float32)
    whole = G.gated_norm(h, z, w, 1e-6, wmod=heads)                      # one weight row a head
    for T in (1, 17, 41):
        assert mx.array_equal(G.gated_norm(h[:T], z[:T], w, 1e-6, wmod=heads).reshape(-1), whole.reshape(130, -1)[:T].reshape(-1)).item()
    assert len(set(seen)) == 1 and len(seen) == 4
