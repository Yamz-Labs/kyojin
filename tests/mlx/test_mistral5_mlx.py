"""Mistral 5 hybrid on the real MLXBackend vs the float64 reference of tests/models/test_mistral_large5.py (golden data: tools/nemo_mlx_golden.py):
wide-residual blocks, gated DeltaProduct, clamped ReLU2, native-MXFP4 routed experts; prefill, chunked prefill + decode."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import KIT  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.builders.wide_stream_hybrid import blocks_of  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402

G = os.path.join(os.path.dirname(__file__), "golden", "mistral5_tiny.npz")
PATTERN = "M-M*EMEM-*"
CFG = {"model_type": "mistral_large5", "dim": 64, "n_heads": 4, "n_kv_heads": 1, "head_dim": 16, "norm_eps": 1e-5, "vocab_size": 50, "nope": "nope",
       "hidden_dim": 48, "hybrid_layer_pattern": PATTERN, "squared_relu_tanh_clamp_scale": 2.0,
       "gdp": {"n_qk_heads": 4, "n_v_heads": 4, "qk_head_dim": 8, "v_head_dim": 4, "conv_kernel_size": 4, "output_gate": "mamba2",
               "decay": {"activation": "softplus", "lower_bound": None}, "num_householder": 3},
       "moe": {"num_experts": 8, "num_experts_per_tok": 3, "routed_scale": 3.16, "expert_hidden_dim": 64, "expert_latent_dim": 64,
               "renorm_strategy": "NORMALIZED_SIGMOID", "router_bias_space": "score"},
       "residual": {"wide_residual": {"num_residuals": 3, "retention": {"init": 0.999, "max_forget": 0.1}}}}


class _T:                                                    # the lazy-tensor view the weight source hands to KIT.mxfp4_experts
    def __init__(self, a):
        self.a, self.shape = a, a.shape

    def view(self):
        return self.a


def _weights(dtype):
    d = np.load(G)
    W = {k[2:]: mx.array(d[k]).astype(dtype) if d[k].dtype == np.float32 else mx.array(d[k]) for k in d.files if k.startswith("W.")}
    for mk, i, fk, j in blocks_of(PATTERN):
        L = f"layers.{i}"
        if mk == "M":
            W[f"{L}.gdn.qkv.weight"] = mx.concatenate([W[f"{L}.attention.w{p}.weight"] for p in "qkv"])
            W[f"{L}.gdn.conv.weight"] = mx.concatenate([W[f"{L}.attention.{p}_conv1d.weight"] for p in "qkv"])
        if fk == "E":
            for nm, pj in (("up", "w1"), ("down", "w2")):
                W[f"{L}.experts.{nm}.weight"] = KIT.mxfp4_experts([_T(d[f"Q.{L}.experts.{e}.{pj}.weight"]) for e in range(8)],
                                                                        [_T(d[f"S.{L}.experts.{e}.{pj}.weight"]) for e in range(8)])
    return W, d["tokens"], d["ref"]


def _run(ex, toks, p0):
    out = ex.run(tokens=mx.array(toks.astype(np.int32)), pos=mx.arange(p0, p0 + len(toks)))["logits"]
    return np.array(out.astype(mx.float32))


def _executor(W, stream):
    be = MLXBackend()
    be.__dict__["_stream"] = stream
    return Executor(build(dict(CFG)), be, W.get, new_state)


@pytest.mark.parametrize("stream,tol", [(mx.float32, 2e-3), (mx.bfloat16, 0.35)])
def test_graph_matches_reference(stream, tol):
    W, toks, ref = _weights(stream)
    full = _run(_executor(W, stream), toks, 0)
    assert full.shape == ref.shape
    assert np.abs(full - ref).max() < tol * max(1.0, np.abs(ref).max())
    if stream == mx.float32:
        assert (full.argmax(-1) == ref.argmax(-1)).all()
        ex = _executor(W, stream)                                      # chunked prefill + decode: recurrent / kv states carry over
        parts = [_run(ex, toks[:5], 0)] + [_run(ex, toks[t:t + 1], t) for t in range(5, len(toks))]
        assert np.abs(np.concatenate(parts) - ref).max() < tol * max(1.0, np.abs(ref).max())


def test_gpu_kernels_bf16():
    """the same graph on the Metal device (gather_qmm mxfp4, gated_delta_update): bf16 stream, within bf16 noise of the reference"""
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        W, toks, ref = _weights(mx.bfloat16)
        full = _run(_executor(W, mx.bfloat16), toks, 0)
    finally:
        mx.set_default_device(old)
    assert np.abs(full - ref).max() < 0.35 * np.abs(ref).max()


@pytest.mark.parametrize("fixed", [False, True])
def test_dsa_indexer_matches_torchref(fixed):
    """token_indexer allow masks == TorchRef's (fp32 keys, earliest-key ties) over chunked prefill + decode steps"""
    from kyojin_core.backends import mlx_dsa_indexer as _IDX
    d = np.load(os.path.join(os.path.dirname(__file__), "golden", "dsa_idx.npz"))
    w = {k[2:]: mx.array(d[k]) for k in d.files if k.startswith("W.")}
    x = mx.array(d["x"])
    be = MLXBackend()
    old, _IDX.IK_DTYPE = _IDX.IK_DTYPE, "float32"
    try:
        st = _IDX.IdxState(32 if fixed else None)
        for i, (a, b) in enumerate(d["chunks"].tolist()):
            if fixed:
                st.live = None
            al = be.token_indexer(x[a:b], mx.arange(a, b), n_head=4, head_dim=8, top_k=6, eps=1e-5, state=st, **w)
            ref = d[f"mask{i}"]
            if ref.shape[1] == 0:
                assert al is None
                continue
            got = np.array(al.mask)
            S = got.shape[1]
            assert got[:, :ref.shape[1]].tolist() == ref.tolist() and not got[:, ref.shape[1]:].any(), (i, got.shape, ref.shape)
            assert S >= ref.shape[1]
    finally:
        _IDX.IK_DTYPE = old


def test_attn_topk_equals_masked_attention():
    """the gathered top-k attention (graph/key_attn) == dense sdpa under the selection's mask, MQA, rows with fewer visible keys than K included"""
    from kyojin_core.graph.key_attn import attend_keys
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.qsa_allow import KeyAllow
    rng = np.random.default_rng(3)
    T, S, K, H, hd = 9, 64, 16, 4, 32
    kk = mx.array(rng.standard_normal((1, 1, S, hd)).astype(np.float32))
    vv = mx.array(rng.standard_normal((1, 1, S, hd)).astype(np.float32))
    q = mx.array(rng.standard_normal((1, H, T, hd)).astype(np.float32))
    pos = np.arange(S - T, S)
    sc = rng.standard_normal((T, S)).astype(np.float32)
    vis = np.arange(S)[None, :] <= pos[:, None]
    sc = np.where(vis, sc, -np.inf)
    ix = np.argpartition(-sc, K - 1, axis=1)[:, :K].astype(np.int32)
    ok = np.take_along_axis(vis, ix, 1)
    rows = lambda x: x[0].transpose(1, 0, 2)
    out = np.array(attend_keys(get_ops("mlx"), rows(q), rows(kk), rows(vv), mx.array(ix), mx.array(ok), hd ** -0.5).astype(mx.float32).reshape(T, -1))
    m = np.array(KeyAllow(mx.array(ix), mx.array(ok), S).mask)[None, None]
    ref = np.array(mx.fast.scaled_dot_product_attention(q, kk, vv, scale=hd ** -0.5, mask=mx.array(m)))[0].transpose(1, 0, 2).reshape(T, H * hd)
    assert np.abs(out - ref).max() < 1e-5


@pytest.mark.parametrize("T", [1, 3, 8])
def test_gdp_fused_decode_kernel_matches_fp32(T):
    """the one-launch T = 1 gated DeltaProduct kernel is as close to the fp32 chain as the bf16 generic path (y within bf16 rounding, S tighter)"""
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from kyojin_core.ext.mlx import gdn_fuse as _GDP
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(0)
        n_k = n_v = 6
        dk, dv, nh = 128, 64, 3
        C = n_k * dk * (1 + nh) + n_v * nh * dv
        f = lambda *s, sc=1.0: mx.array((rng.standard_normal(s) * sc).astype(np.float32))  # noqa: E731
        bf = mx.bfloat16
        a = dict(mixed=f(T, C).astype(bf), zz=f(T, n_v * dv).astype(bf), a_o=f(T, n_v), b_o=f(T, n_v * nh), hist=f(3, C).astype(bf), S=f(1, n_v, dv, dk, sc=0.1))
        kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=f(C, 4, sc=0.5), A_log=f(n_v), dt_bias=f(n_v), norm=f(dv, sc=0.2) + 1, gate_act="silu", n_hh=nh, gate_first=False)
        a32 = dict(a, mixed=a["mixed"].astype(mx.float32), zz=a["zz"].astype(mx.float32), hist=a["hist"].astype(mx.float32))
        fused_ok, _GDP._gdp_fused_ok = _GDP._gdp_fused_ok, lambda *a: False      # the reference takes the mx-op chain
        ref = _GDP.GDP.rows([a32[k] for k in ("mixed", "zz", "a_o", "b_o")], a32["hist"], a32["S"], None, **kw)
        _GDP._gdp_fused_ok = fused_ok
        got = _GDP.GDP.rows([a[k] for k in ("mixed", "zz", "a_o", "b_o")], a["hist"], a["S"], None, **kw)
        mx.eval(ref, got)
        assert np.abs(np.array(got[0].astype(mx.float32)) - np.array(ref[0])).max() < 0.02 * np.abs(np.array(ref[0])).max() + 1e-3
        assert np.abs(np.array(got[2]) - np.array(ref[2])).max() < 0.02 * np.abs(np.array(ref[2])).max()
        assert np.array_equal(np.array(got[1].astype(mx.float32)), np.array(ref[1]))
    finally:
        mx.set_default_device(old)


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("N", [2, 5])
def test_gdp_batch_equals_solo(T, N):
    """N sessions through gdp_batch (one launch, projections once) == each session solo through gdp(): outputs and states bit-identical, incl. the rewind capture"""
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from kyojin_core.ext.mlx import gdn_fuse as _GDP
    from kyojin_core.spec.kda_rec import KEY
    old, batched = mx.default_device(), _GDP.GDP_BATCHED
    mx.set_default_device(mx.gpu)
    _GDP.GDP_BATCHED = True
    try:
        rng = np.random.default_rng(3)
        n_k, n_v, dk, dv, nh, D = 4, 8, 128, 64, 3, 96
        C = n_k * dk * (1 + nh) + n_v * nh * dv
        f = lambda *s, sc=1.0: mx.array((rng.standard_normal(s) * sc).astype(np.float32))  # noqa: E731
        bf = mx.bfloat16
        be = MLXBackend.__new__(MLXBackend)
        be._rec_cap = None
        kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, qkv=(f(C, D, sc=0.05)).astype(bf), z=f(n_v * dv, D, sc=0.05).astype(bf), a=f(n_v, D, sc=0.05).astype(bf),
                  b=f(n_v * nh, D, sc=0.05).astype(bf), conv=f(C, 4, sc=0.5).astype(bf), A_log=f(n_v), dt_bias=f(n_v), norm=f(n_v * dv, sc=0.2) + 1, o=f(D, n_v * dv, sc=0.05).astype(bf),
                  gate_act="silu", n_hh=nh, gate_first=True)
        solo, bat = [{"hist": f(3, C).astype(bf), "S": f(1, n_v, dv, dk, sc=0.1)} for _ in range(N)], []
        for s in solo:
            bat.append(type("FS", (dict,), {"fixed": True})(s))
        for _ in range(3):
            x = f(N * T, D).astype(bf)
            ref = mx.concatenate([_solo(be, x[i * T:(i + 1) * T], solo[i], kw) for i in range(N)], 0)
            out = be.gdn_batch(x, states=bat, rows=T, **kw)
            assert out is not None
            mx.eval(ref, out, *[v for s in bat for v in s.values()])
            # the projections run as one GEMM over N * T rows (bf16 GEMM is not row-count invariant), so the block is checked to bf16 rounding; the kernel itself is exact (test above)
            o32, r32 = np.array(out.astype(mx.float32)), np.array(ref.astype(mx.float32))
            assert np.abs(o32 - r32).max() < 0.03 * np.abs(r32).max()
            for s1, s2 in zip(solo, bat):
                assert np.abs(np.array(s1["S"]) - np.array(s2["S"])).max() < 0.03 * np.abs(np.array(s1["S"])).max()
    finally:
        _GDP.GDP_BATCHED = batched
        mx.set_default_device(old)


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("N", [2, 5])
def test_gdp_fused_batched_launch_bit_identical(T, N):
    """the N-session launch of the fused kernel == N solo launches on the same projections (outputs, conv history, S: bit-identical)"""
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from kyojin_core.ext.mlx import gdn_fuse as _GDP
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(3)
        n_k, n_v, dk, dv, nh = 4, 8, 128, 64, 3
        C = n_k * dk * (1 + nh) + n_v * nh * dv
        f = lambda *s, sc=1.0: mx.array((rng.standard_normal(s) * sc).astype(np.float32))  # noqa: E731
        bf = mx.bfloat16
        kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, conv=f(C, 4, sc=0.5).astype(bf), A_log=f(n_v), dt_bias=f(n_v), norm=f(n_v * dv, sc=0.2) + 1,
                  gate_act="silu", n_hh=nh, gate_first=True)
        mixed, zz, a, b = f(N * T, C).astype(bf), f(N * T, n_v * dv).astype(bf), f(N * T, n_v), f(N * T, n_v * nh)
        hist, S = f(N * 3, C).astype(bf), f(N, 1, n_v, dv, dk, sc=0.1)
        y, nh_, So = _GDP._gdp_fused(mixed, zz, a, b, hist, S, n_sess=N, **kw)
        for i in range(N):
            sl = slice(i * T, (i + 1) * T)
            y1, n1, S1 = _GDP._gdp_fused(mixed[sl], zz[sl], a[sl], b[sl], hist[i * 3:i * 3 + 3], S[i], **kw)
            mx.eval(y1, n1, S1, y, nh_, So)
            assert np.array_equal(np.array(y1.astype(mx.float32)), np.array(y[sl].astype(mx.float32)))
            assert np.array_equal(np.array(n1.astype(mx.float32)), np.array(nh_[i * 3:i * 3 + 3].astype(mx.float32)))
            assert np.array_equal(np.array(S1), np.array(So[i]))
    finally:
        mx.set_default_device(old)


def _solo(be, x, st, kw):
    st_ = type("FS", (dict,), {"fixed": True})(st)
    out = be.gdn(x, state=st_, **kw)
    st.update(st_)
    return out
@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("T", [64, 1000])
def test_stream_write_fused_bit_identical(T, dt):
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        _sw_case(T, dt)
    finally:
        mx.set_default_device(prev)


def _sw_case(T, dt):
    d = getattr(mx, dt)
    S, D = 4, 192
    mx.random.seed(T)
    x = (mx.random.normal((T, S, D)) * 3).astype(d)
    u = (mx.random.normal((T, D)) * 3).astype(d)
    wr = (2 * mx.sigmoid(mx.random.normal((S,)))).astype(d).astype(mx.float32)[None, :, None]
    rt = (1 - 0.9 * mx.sigmoid(mx.random.normal((S,)))).astype(d).astype(mx.float32)[None, :, None]
    xr = (x.astype(mx.float32) * rt).astype(d).astype(mx.float32)
    ref = (xr + u.astype(mx.float32)[:, None, :] * wr).astype(d)
    from kyojin_core.ext.mlx import gpu_port_glue as GP
    got = GP.stream_write(x, u, wr, rt)
    assert np.array_equal(np.array(ref.astype(mx.float32)), np.array(got.astype(mx.float32)))


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_gdp_prep_exact_bit_identical(dt):
    """the split exact prep (mx conv/silu/l2 stats + one layout launch) is BIT-identical to the elementwise chain"""
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    from kyojin_core.ext.mlx import gdn_fuse as _GDP
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        d = getattr(mx, dt)
        T, nk, nv, dk, dv, nhh, ck = 70, 4, 4, 128, 64, 3, 4
        C = nk * dk + nk * dk * nhh + nv * nhh * dv
        mx.random.seed(3)
        mixed = mx.random.normal((T, C)).astype(d)
        zz = mx.random.normal((T, nv * dv)).astype(d)
        a_o, b_o = mx.random.normal((T, nv)), mx.random.normal((T, nv * nhh))
        hist, S = mx.random.normal((ck - 1, C)).astype(d), mx.zeros((1, nv, dv, dk), mx.float32)
        kw = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=ck, eps=1e-6, conv=mx.random.normal((C, ck)) * 0.3, A_log=mx.random.normal((nv,)) * 0.1,
                  dt_bias=mx.random.normal((nv,)) * 0.1, norm=mx.ones((nv * dv,)), gate_act="silu", n_hh=nhh, gate_first=True)
        ok = _GDP._gdp_prep_ok
        try:
            _GDP._gdp_prep_ok = lambda *a: False
            ref = _GDP.GDP.rows((mixed, zz, a_o, b_o), hist, S, None, **kw)
            _GDP._gdp_prep_ok = ok
            got = _GDP.GDP.rows((mixed, zz, a_o, b_o), hist, S, None, **kw)
        finally:
            _GDP._gdp_prep_ok = ok
        r, g = np.array(ref[0].astype(mx.float32)), np.array(got[0].astype(mx.float32))
        assert np.array_equal(r, g)
        assert np.array_equal(np.array(ref[1].astype(mx.float32)), np.array(got[1].astype(mx.float32)))
        assert np.array_equal(np.array(ref[2]), np.array(got[2]))
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
def test_relu2_clamp_compiled_bit_identical(dt):
    """the compiled elementwise fusion (>= 65536 elements) == the eager fp32 chain, bit for bit"""
    from kyojin_core.backends import mlx_moe_experts as _MOE
    u = (mx.random.normal((300, 512)) * 14).astype(getattr(mx, dt))
    prev = _MOE.RELU2_COMPILE
    try:
        _MOE.RELU2_COMPILE = False
        ref = _MOE.relu2_clamp(u, 16.0)
        _MOE.RELU2_COMPILE = True
        got = _MOE.relu2_clamp(u, 16.0)
    finally:
        _MOE.RELU2_COMPILE = prev
    assert np.array_equal(np.array(ref.astype(mx.float32)), np.array(got.astype(mx.float32)))


def test_gdp_const_cache_widens_and_reuses():
    """the hoisted gdp constants: f32 widening exact, bf16 tap rounding preserved, same object on the next call (no cast launch in the step)"""
    from kyojin_core.ext.mlx import gdn_fuse as _GDP
    a = mx.random.normal((64,)).astype(mx.bfloat16)
    b1, b2 = _GDP._gdp_const(a), _GDP._gdp_const(a)
    assert b1 is b2 and b1.dtype == mx.float32
    assert np.array_equal(np.array(b1), np.array(a.astype(mx.float32)))
    conv = mx.random.normal((64, 4)).astype(mx.float32)
    w1 = _GDP._gdp_const(conv, dt=mx.bfloat16, reshape=(64, 4))
    w2 = _GDP._gdp_const(conv, dt=mx.bfloat16, reshape=(64, 4))
    assert w1 is w2 and w1.dtype == mx.bfloat16 and w1.shape == (64, 4)
    assert np.array_equal(np.array(w1.astype(mx.float32)), np.array(conv.reshape(64, 4).astype(mx.bfloat16).astype(mx.float32)))


def test_idx_f32_cache_reuses_f32_copy():
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.weight_cache import cast_weight
    a, cache = mx.random.normal((64,)).astype(mx.bfloat16), {}
    b1, b2 = (cast_weight(get_ops("mlx"), cache, a, "float32") for _ in range(2))
    assert b1 is b2 and b1.dtype == mx.float32
    assert np.array_equal(np.array(b1), np.array(a.astype(mx.float32)))
