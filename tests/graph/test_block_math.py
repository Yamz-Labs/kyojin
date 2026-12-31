"""graph/block_math.py: one body per block, mlx table == torch table == a numpy reference on tiny fixed-seed tensors (no model)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import block_math as BM  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

M, T = get_ops("mlx"), get_ops("torch")
R = np.random.default_rng(3)


@pytest.fixture(autouse=True)
def _reseed():
    """every test draws the same numbers whatever the selection / order"""
    R.bit_generator.state = np.random.default_rng(3).bit_generator.state


def _np(o, a):
    return o.to_numpy(a)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _ref_pick(sc, bias, k, norm, scale, eps):
    sel = np.argsort(-(sc + (0 if bias is None else bias)), axis=-1, kind="stable")[:, :k]
    w = np.take_along_axis(sc, sel, -1)
    if norm:
        w = w / (w.sum(-1, keepdims=True) + eps)
    return sel, w * (scale[sel] if isinstance(scale, np.ndarray) else scale)


@pytest.mark.parametrize("eps_mode", ["inside", "outside_sqrt"])
@pytest.mark.parametrize("iters", [1, 3])
def test_mhc_gates(eps_mode, iters):
    hc, D, Tn = 4, 8, 3
    x = R.standard_normal((Tn, hc, D)).astype(np.float32)
    fn = (R.standard_normal(((2 + hc) * hc, hc * D)) * 0.1).astype(np.float32)
    base = R.standard_normal((2 + hc) * hc).astype(np.float32)
    scale = np.array([0.5, 0.7, 0.9], dtype=np.float32)
    xf = x.reshape(Tn, -1)
    ms = (xf * xf).mean(-1, keepdims=True)
    fac = 1 / np.sqrt(ms + 1e-6) if eps_mode == "inside" else 1 / (np.sqrt(ms) + 1e-6)
    mix = (xf @ fn.T) * fac
    pre = _sig(mix[:, :hc] * scale[0] + base[:hc]) + 1e-3
    post = 2.0 * _sig(mix[:, hc:2 * hc] * scale[1] + base[hc:2 * hc])
    c = mix[:, 2 * hc:].reshape(Tn, hc, hc) * scale[2] + base[2 * hc:].reshape(hc, hc)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + 1e-3
    c = c / (c.sum(-2, keepdims=True) + 1e-3)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdims=True) + 1e-3)
        c = c / (c.sum(-2, keepdims=True) + 1e-3)
    for o in (M, T):
        p, q, cm = BM.mhc_gates(o, o.asarray(x), hc=hc, eps=1e-6, hc_eps=1e-3, magnitude=2.0, iters=iters, fn=o.asarray(fn), base=o.asarray(base),
                                scale=o.asarray(scale), eps_mode=eps_mode)
        for got, ref in ((p, pre), (q, post), (cm, c)):
            tol = 2e-4 if o is T else 2e-3                                 # metal fp32 matmul is not bit-equal to cpu
            np.testing.assert_allclose(_np(o, got), ref, rtol=tol, atol=tol)
    with pytest.raises(ValueError):
        BM.mhc_gates(T, T.asarray(x), hc=hc, eps=1e-6, hc_eps=1e-3, magnitude=2.0, iters=1, fn=T.asarray(fn), base=T.asarray(base), scale=T.asarray(scale), eps_mode="x")


def _erf_free_gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


@pytest.mark.parametrize("act,kw", [("silu", {}), ("swiglu", {}), ("swiglu", {"limit": 0.7}), ("swiglu_clamp@0.7", {}), ("geglu", {}), ("geglu", {"limit": 0.7}),
                                    ("situ", {"beta": 2.0, "linear_beta": 1.5}), ("situ", {"beta": 2.0}), ("relu2_clamp@3.0", {})])
def test_glu_act(act, kw):
    g = R.standard_normal((4, 10)).astype(np.float32)
    u = R.standard_normal((4, 10)).astype(np.float32)
    lim = kw.get("limit", float(act.split("@")[1]) if act.startswith("swiglu_clamp@") else 0.0)
    if act.startswith("relu2_clamp@"):
        c = 3.0
        ref = np.maximum(c * np.tanh(u / c), 0) ** 2
    elif act == "geglu":
        gg, uu = (np.minimum(g, lim), np.clip(u, -lim, lim)) if lim else (g, u)
        ref = _erf_free_gelu_tanh(gg) * uu
    elif act == "situ":
        b, lb = kw["beta"], kw.get("linear_beta", 0.0)
        ref = b * np.tanh(g / b) * _sig(g) * (lb * np.tanh(u / lb) if lb > 0 else u)
    else:
        gg, uu = (np.minimum(g, lim), np.clip(u, -lim, lim)) if lim else (g, u)
        ref = gg * _sig(gg) * uu
    for o in (M, T):
        got = BM.glu_act(o, None if act.startswith("relu2") else o.asarray(g), o.asarray(u), act, **kw)
        np.testing.assert_allclose(_np(o, got), ref, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        BM.glu_act(T, T.asarray(g), T.asarray(u), "nope")


def test_glu_act_dtype_follows_g():
    g = T.asarray(R.standard_normal((2, 6)).astype(np.float32), "bfloat16")
    assert str(BM.glu_act(T, g, g, "situ", beta=2.0).dtype) == "torch.bfloat16"
    assert str(BM.glu_act(M, M.asarray(np.ones((2, 6), np.float32), "bfloat16"), M.asarray(np.ones((2, 6), np.float32), "bfloat16"), "geglu").dtype) == "mlx.core.bfloat16"


def _rms_np(x, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def test_small_blocks_vs_numpy():
    x, m = R.standard_normal((5, 16)).astype(np.float32), R.standard_normal((5, 16)).astype(np.float32)
    down, gain, forget = (R.standard_normal(s).astype(np.float32) * .3 for s in ((8, 32), (16, 8), (16, 8)))
    h = np.concatenate([_rms_np(x, 1e-6), _rms_np(m, 1e-6)], -1) @ down.T
    ref_lc = (1 - np.tanh(h @ forget.T)) * x + np.tanh(h @ gain.T) * m
    xh = R.standard_normal((5, 32)).astype(np.float32)
    sc = R.standard_normal(8).astype(np.float32)
    x3 = xh.reshape(5, 4, 8)
    ref_l2 = (x3 * sc) * np.clip(1.5 / (np.sqrt(((x3 * sc) ** 2).sum(-1, keepdims=True)) + 1e-6), 0, 1)
    pos = np.arange(3, 8)
    xp = R.standard_normal((5, 2, 8)).astype(np.float32)
    ref_ps = xp * (1 + 0.3 * np.log(np.maximum((pos + 1) / 4.0, 1.0)))[:, None, None]
    g = R.standard_normal((5, 16)).astype(np.float32)
    for o in (M, T):
        lin = lambda v, w, o=o: o.mm32(v, w)
        np.testing.assert_allclose(_np(o, BM.loop_control(o, lin, o.asarray(x), o.asarray(m), 1e-6, o.asarray(down), o.asarray(gain), o.asarray(forget))), ref_lc, rtol=2e-3 if o is T else 2e-2, atol=2e-3 if o is T else 1e-2)       # mlx gpu fp32 matmul is not exact
        np.testing.assert_allclose(_np(o, BM.loop_extrapolate(o, o.asarray(x), o.asarray(m), 0.7)), x + 0.7 * (x - m), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(_np(o, BM.head_norm_clip(o, o.asarray(xh), 4, 8, "scale_l2clip", 1.5, o.asarray(sc))), ref_l2, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_np(o, BM.head_norm_clip(o, o.asarray(xh), 4, 8, "rms", 1e-6)), _rms_np(x3, 1e-6), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_np(o, BM.pos_scale(o, o.asarray(xp), o.asarray(pos), 0.3, 4.0)), ref_ps, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(_np(o, BM.sigmoid_gate(o, o.asarray(x), o.asarray(g))), x * _sig(g), rtol=1e-5, atol=1e-6)
        q, gt = BM.split_gate(o.asarray(xh), 2, 8)
        np.testing.assert_array_equal(_np(o, q), xh.reshape(5, 2, 16)[..., :8].reshape(5, -1))
        np.testing.assert_array_equal(_np(o, gt), xh.reshape(5, 2, 16)[..., 8:].reshape(5, -1))
        with pytest.raises(ValueError):
            BM.head_norm_clip(o, o.asarray(xh), 4, 8, "nope", 1.0)


def test_hc_gated_mix_vs_numpy():
    hc, D, Tn, r = 4, 8, 3, 6
    x = R.standard_normal((Tn, hc, D)).astype(np.float32)
    nrm, dw, uw, iw = (R.standard_normal(s).astype(np.float32) * .2 for s in ((hc * D,), (r, hc * D), (hc * D, r), (hc, hc * D)))
    normed = _rms_np(x, 1e-6) * (1 + nrm.reshape(hc, D))
    nf = normed.reshape(Tn, -1)
    z = nf @ dw.T / hc
    up = _sig(z / (1 + np.exp(-z)) @ uw.T).reshape(Tn, hc, D)
    ref, ref_inj = (up * normed).mean(1), 2 * _sig(nf @ iw.T / hc)
    for o in (M, T):
        lin = lambda v, w, o=o: o.mm32(v, w)
        mixed, inj = BM.hc_gated_mix(o, lin, o.asarray(x), hc, 1e-6, True, o.asarray(nrm), o.asarray(dw), o.asarray(uw), o.asarray(iw))
        np.testing.assert_allclose(_np(o, mixed), ref, rtol=2e-3 if o is T else 2e-2, atol=2e-3 if o is T else 1e-2)
        np.testing.assert_allclose(_np(o, inj), ref_inj, rtol=2e-3 if o is T else 2e-2, atol=2e-3 if o is T else 1e-2)


def _np_delta(q, k, v, g, beta, S):
    outs = []
    for t in range(q.shape[0]):
        S = S * np.exp(g[t])[:, None, None]
        for j in range(k.shape[2]):
            kj = k[t, :, j]
            delta = (v[t, :, j] - (S * kj[:, :, None]).sum(1)) * beta[t, :, j][:, None]
            S = S + kj[:, :, None] * delta[:, None, :]
        outs.append((S * q[t][:, :, None]).sum(1))
    return np.stack(outs), S


@pytest.mark.parametrize("n_hh", [1, 2])
@pytest.mark.parametrize("gate_act,gate_first", [("silu", False), ("sigmoid", False), ("silu", True)])
def test_gdn_blocks(n_hh, gate_act, gate_first):
    Tn, n_k, n_v, dk, dv, ck = 4, 2, 4, 8, 6, 3
    C = n_k * dk * (1 + n_hh) + n_v * n_hh * dv
    ext = R.standard_normal((Tn + ck - 1, C)).astype(np.float32)
    taps = (R.standard_normal((C, ck)) * .5).astype(np.float32)
    g = -np.abs(R.standard_normal((Tn, n_v))).astype(np.float32)
    beta = _sig(R.standard_normal((Tn, n_v, n_hh))).astype(np.float32)
    S0 = (R.standard_normal((n_v, dk, dv)) * .1).astype(np.float32)
    zz = R.standard_normal((Tn, n_v * dv)).astype(np.float32)
    norm = (R.standard_normal(dv) * .2 + 1).astype(np.float32)
    y = sum(ext[j:j + Tn] * taps[:, j] for j in range(ck))
    y = y / (1 + np.exp(-y))
    rep = n_v // n_k
    q = np.repeat(y[:, :n_k * dk].reshape(Tn, n_k, dk), rep, 1)
    k = np.repeat(y[:, n_k * dk:n_k * dk * (1 + n_hh)].reshape(Tn, n_k, n_hh, dk), rep, 1)
    v = y[:, n_k * dk * (1 + n_hh):].reshape(Tn, n_v, n_hh, dv)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) * dk ** -.5
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    out, S1 = _np_delta(q, k, v, g, beta, S0)
    gz = zz.reshape(Tn, n_v, dv)
    gate = _sig(gz) if gate_act == "sigmoid" else gz * _sig(gz)
    rms = lambda a: a / np.sqrt((a * a).mean(-1, keepdims=True) + 1e-6)   # noqa: E731
    ref = rms(out * gate) * norm if gate_first else rms(out) * norm * gate
    for o in (M, T):
        qq, kk, vv = BM.gdn_qkv(o, BM.conv_silu(o, o.asarray(ext), o.asarray(taps), Tn, ck), Tn, n_k, n_v, dk, dv, n_hh)
        np.testing.assert_allclose(_np(o, qq), q, rtol=1e-4, atol=1e-5)
        got, S = BM.delta_rule(o, qq, kk, vv, o.asarray(g), o.asarray(beta), o.asarray(S0))
        np.testing.assert_allclose(_np(o, got), out, rtol=2e-3, atol=2e-4)
        np.testing.assert_allclose(_np(o, S), S1, rtol=2e-3, atol=2e-4)
        np.testing.assert_allclose(_np(o, BM.gated_rmsnorm(o, got, o.asarray(zz), o.asarray(norm), 1e-6, gate_act, gate_first)), ref, rtol=3e-3, atol=3e-4)


@pytest.mark.parametrize("glob,window", [(True, 0), (False, 4)])
def test_relbias_attend_vs_numpy(glob, window):
    Tn, H, nkv, hd, S, ext = 3, 4, 2, 8, 9, 6
    q = R.standard_normal((Tn, H, hd)).astype(np.float32)
    K, V = (R.standard_normal((nkv, S, hd)).astype(np.float32) for _ in range(2))
    tab = R.standard_normal((Tn, H, ext)).astype(np.float32)
    sinks = R.standard_normal((Tn, H)).astype(np.float32)
    pos, kpos = np.arange(S - Tn, S), np.arange(S)
    ref = np.zeros((Tn, H, hd), np.float32)
    for t in range(Tn):
        for h in range(H):
            d = pos[t] - kpos
            b = np.where((d < 0) | (d >= ext), 0.0, tab[t, h, np.clip(d, 0, ext - 1)])
            s = q[t, h] @ K[h // (H // nkv)].T * hd ** -.5 + b
            s = np.where((d < 0) | ((not glob) and window > 0 and d >= window), -np.inf, s)
            e = np.exp(np.concatenate([s, [sinks[t, h]]]) - max(s.max(), sinks[t, h]))
            ref[t, h] = (e[:-1] / e.sum()) @ V[h // (H // nkv)]
    for o in (M, T):
        got = BM.relbias_attend(o, o.asarray(q), o.asarray(K), o.asarray(V), o.asarray(tab), o.asarray(sinks), o.asarray(pos), o.asarray(kpos), ext, glob, window, hd ** -.5)
        np.testing.assert_allclose(_np(o, got), ref.reshape(Tn, -1), rtol=1e-4 if o is T else 1e-2, atol=1e-5 if o is T else 5e-3)    # mlx matmul on the gpu stream is not exact fp32


def test_np_ops_rms_norm_matches_dflash2_formula():
    eps = 1e-6
    x = R.standard_normal((4, 3, 16)).astype(np.float32)
    w = R.standard_normal(16).astype(np.float32)
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    ref = (x * inv * w).astype(np.float32, copy=False)
    got = BM.rms_norm(BM.NP_OPS, x, w, eps, cast_f32=True, mul_in_x_dtype=False)
    np.testing.assert_allclose(got, ref, rtol=0, atol=0)
