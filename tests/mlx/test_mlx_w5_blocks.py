import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.backend import get_backend
from kyojin_core.backends.mlx_mla import new_state


def test_rope_heads_matches_formula():
    be = get_backend("mlx")
    T, H, hd, dims, base = 6, 3, 16, 8, 1e4
    x = np.random.RandomState(0).randn(T, H * hd).astype(np.float32)
    y = np.array(be.rope_heads(mx.array(x), mx.arange(T), dims=dims, base=base, head_dim=hd, mode="norm"))
    xh = x.reshape(T, H, hd)
    th = np.arange(T)[:, None] * base ** (-2.0 * np.arange(dims // 2) / dims)[None]
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    t0, t1 = xh[..., hd - dims::2], xh[..., hd - dims + 1::2]
    ref = xh.copy()
    ref[..., hd - dims::2], ref[..., hd - dims + 1::2] = t0 * c - t1 * s, t0 * s + t1 * c
    assert np.abs(y - ref.reshape(T, -1)).max() < 1e-5


def test_split_gate_per_head():
    be = get_backend("mlx")
    x = mx.arange(2 * 3 * 8, dtype=mx.float32).reshape(2, 24)
    q, g = be.split_gate(x, n_head=3, head_dim=4)
    xn = np.array(x).reshape(2, 3, 8)
    assert (np.array(q) == xn[..., :4].reshape(2, -1)).all() and (np.array(g) == xn[..., 4:].reshape(2, -1)).all()


def test_attn_gqa_chunked_equals_one_shot():
    be = get_backend("mlx")
    T, H, KV, hd = 7, 4, 2, 8
    r = np.random.RandomState(1)
    q, k, v = (mx.array(r.randn(T, n * hd).astype(np.float32)) for n in (H, KV, KV))
    kw = dict(n_head=H, n_kv=KV, head_dim=hd, window=0)
    full = be.attn_gqa(q, k, v, mx.arange(T), state=new_state("s", {"kind": "kv"}), **kw)
    st = new_state("s", {"kind": "kv"})
    a = be.attn_gqa(q[:4], k[:4], v[:4], mx.arange(4), state=st, **kw)
    b = be.attn_gqa(q[4:], k[4:], v[4:], mx.arange(4, T), state=st, **kw)
    assert np.abs(np.array(mx.concatenate([a, b], 0)) - np.array(full)).max() < 1e-5


def test_gdn_chunked_equals_one_shot():
    be = get_backend("mlx")
    T, nk, nv, dk, dv, K, D = 6, 2, 4, 8, 8, 4, 16
    r = np.random.RandomState(2)
    C = 2 * nk * dk + nv * dv
    w = dict(qkv=mx.array(r.randn(C, D).astype(np.float32) * .3), z=mx.array(r.randn(nv * dv, D).astype(np.float32) * .3),
             a=mx.array(r.randn(nv, D).astype(np.float32) * .3), b=mx.array(r.randn(nv, D).astype(np.float32) * .3),
             conv=mx.array(r.randn(C, 1, K).astype(np.float32) * .3), A_log=mx.array(r.randn(nv).astype(np.float32)),
             dt_bias=mx.array(r.randn(nv).astype(np.float32)), norm=mx.ones((dv,)), o=mx.array(r.randn(D, nv * dv).astype(np.float32) * .3))
    kw = dict(n_k=nk, n_v=nv, dk=dk, dv=dv, conv_k=K, eps=1e-6, **w)
    x = mx.array(r.randn(T, D).astype(np.float32))
    full = be.gdn(x, state=new_state("s", {"kind": "recurrent"}), **kw)
    st = new_state("s", {"kind": "recurrent"})
    out = mx.concatenate([be.gdn(x[:2], state=st, **kw), be.gdn(x[2:], state=st, **kw)], 0)
    assert np.abs(np.array(out) - np.array(full)).max() < 1e-4
