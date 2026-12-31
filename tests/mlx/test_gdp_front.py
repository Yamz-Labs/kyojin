# SPDX-License-Identifier: MIT
"""gated DeltaProduct prompt rows, one front launch + the delta scan with n_hh steps per row at the real value width (gdn_fuse._gdp_front, linattn_delta steps=):
against an fp64 step-by-step reference, and no less exact than the expanded-timeline launches it replaces."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import gdn_fuse as GF, linattn_delta as LD  # noqa: E402

DK, CK = 128, 4
pytestmark = pytest.mark.skipif(not LD.chunk_ok(DK, 64), reason="needs the M5 tensor units")
f64 = lambda a: np.array(a.astype(mx.float32)).astype(np.float64)


def _case(T, nk, nv, dv, hh, seed):
    r = np.random.default_rng(seed)
    C = nk * DK * (1 + hh) + nv * hh * dv
    b = lambda *s, sc=1.0: mx.array((r.normal(0, sc, s)).astype(np.float32)).astype(mx.bfloat16)
    p = (b(T, C), b(T, nv * dv), b(T, nv), b(T, nv * hh))
    w = dict(conv=b(C, CK, sc=0.5), norm=b(nv * dv, sc=0.1) + 1, A_log=b(nv), dt_bias=b(nv))
    return p, w, b(3, C), mx.array(r.normal(0, 0.05, (1, nv, dv, DK)).astype(np.float32))


def _ref(p, w, hist, S, nk, nv, dv, hh, eps):
    """conv and silu in fp64, then n_hh updates per row; rows of the output before the gated norm are not needed: the norm is applied here too"""
    mixed, z, a, b = map(f64, p)
    T, C = mixed.shape
    ext, taps, S = np.concatenate([f64(hist), mixed]), f64(w["conv"]), f64(S)[0].copy()
    y = sum(ext[j:j + T] * taps[:, j] for j in range(4))
    y = y / (1 + np.exp(-y))
    q, k = y[:, :nk * DK].reshape(T, nk, DK), y[:, nk * DK:nk * DK * (1 + hh)].reshape(T, nk, hh, DK)
    v = y[:, nk * DK * (1 + hh):].reshape(T, nv, hh, dv)
    q, k = q / np.sqrt((q ** 2).sum(-1, keepdims=True) + 1e-6) * DK ** -0.5, k / np.sqrt((k ** 2).sum(-1, keepdims=True) + 1e-6)
    g, beta = np.exp(-np.exp(f64(w["A_log"])) * np.log1p(np.exp(a + f64(w["dt_bias"])))), (1 / (1 + np.exp(-b))).reshape(T, nv, hh)
    out, rep = np.zeros((T, nv, dv)), nv // nk
    for t in range(T):
        S *= g[t][:, None, None]
        for j in range(hh):
            kk = np.repeat(k[t, :, j], rep, 0)
            d = v[t, :, j] - np.einsum("hvk,hk->hv", S, kk)
            S += beta[t, :, j][:, None, None] * d[:, :, None] * kk[:, None, :]
        out[t] = np.einsum("hvk,hk->hv", S, np.repeat(q[t], rep, 0))
    return out, S


@pytest.mark.parametrize("T,nk,nv,dv,hh", [(64, 2, 2, 64, 3), (101, 2, 4, 64, 3), (96, 2, 2, 128, 2), (75, 4, 4, 32, 3), (130, 2, 2, 64, 1)])
def test_scan_and_front_against_fp64(monkeypatch, T, nk, nv, dv, hh):
    if nv * hh * dv % 128:
        pytest.skip("value channels do not fill the groups: the expanded launches serve it")
    with mx.stream(mx.gpu):
        monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
        p, w, hist, S = _case(T, nk, nv, dv, hh, T)
        kw = dict(n_k=nk, n_v=nv, dk=DK, dv=dv, conv_k=CK, eps=1e-5, n_hh=hh, gate_act="silu", gate_first=True, **w)

        def go():
            seq, nh = GF.GDP.front(p, hist, None, T, 1, **kw)
            out, S1 = GF.GDP.rule(seq, S, None, T, 1, **kw)
            mx.eval(out, S1, nh)
            return seq, f64(out).reshape(T, nv, dv), f64(S1)[0], f64(nh)
        seq, y, S1, nh = go()
        assert seq[0].shape == (1, T, nk, DK) and seq[1].shape == (1, T * hh, nk, DK)
        monkeypatch.setattr(GF, "_gdp_front_ok", lambda *a: False)
        old_seq, y0, S0, nh0 = go()
        assert old_seq[1].shape[2] == nv
    ry, rS = _ref(p, w, hist, S, nk, nv, dv, hh, 1e-5)
    rms = lambda a, b: np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())
    assert np.array_equal(nh, nh0) and np.array_equal(nh, f64(p[0])[-3:])
    assert rms(y, ry) <= max(1.1 * rms(y0, ry), 2e-3) and rms(S1, rS) <= max(1.1 * rms(S0, rS), 2e-3), (rms(y, ry), rms(y0, ry), rms(S1, rS), rms(S0, rS))
    assert rms(y, ry) < 2e-2 and rms(S1, rS) < 2e-2


def test_chunks_join():
    """two calls, the state and history handed over = one call"""
    with mx.stream(mx.gpu):
        nk, nv, dv, hh, T = 2, 2, 64, 3, 160
        p, w, hist, S = _case(T, nk, nv, dv, hh, 9)
        kw = dict(n_k=nk, n_v=nv, dk=DK, dv=dv, conv_k=CK, eps=1e-5, n_hh=hh, gate_act="silu", gate_first=True, **w)
        y, h, s = GF.GDP.rows(p, hist, S, None, **kw)
        y1, h1, s1 = GF.GDP.rows(tuple(a[:80] for a in p), hist, S, None, **kw)
        y2, h2, s2 = GF.GDP.rows(tuple(a[80:] for a in p), h1, s1, None, **kw)
        assert np.array_equal(f64(h), f64(h2))
        a, b = f64(y), np.concatenate([f64(y1), f64(y2)])
        assert np.abs(a - b).max() <= 2e-2 * np.abs(a).max() and np.abs(f64(s) - f64(s2)).max() <= 1e-2 * np.abs(f64(s)).max()
