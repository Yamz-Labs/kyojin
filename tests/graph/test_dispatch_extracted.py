# SPDX-License-Identifier: MIT
"""CPU parity (and kernel_load / tq shell checks) for the compositions extracted out of backends/mlx.py: the MLX ones
(backends/mlx_{dense_ops,moe_dispatch,hybrid_ops,relbias_attn}.py) run through MLXBackend on the mlx CPU device against a numpy
reference; the neutral ones (graph/block_math.py) bind no framework name."""
import ast
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

def test_neutral_blocks_bind_no_framework_name():
    for path in ("graph/block_math.py", "engine/kernel_load.py"):
        for n in ast.walk(ast.parse((ROOT / "kyojin_core" / path).read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not [m for m in names if m.split(".")[0] in ("torch", "mlx")], (path, n.lineno)
            bound = n.id if isinstance(n, ast.Name) else n.arg if isinstance(n, ast.arg) else n.attr if isinstance(n, ast.Attribute) else ""
            assert bound not in ("mx", "torch", "mlx", "triton", "_mx", "xp"), (path, n.lineno, bound)


mx = pytest.importorskip("mlx.core")
from kyojin_core.graph import block_math as BM  # noqa: E402
RNG = np.random.default_rng(7)


@pytest.fixture(autouse=True)
def _cpu():
    mx.set_default_device(mx.cpu)


@pytest.fixture
def be():
    from kyojin_core.backends.mlx import MLXBackend
    b = MLXBackend()
    b.__dict__["_stream"] = mx.float32
    return b


def f32(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def np_rms(x, w=None, eps=1e-6):
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return y if w is None else y * w


def close(a, b, tol=1e-5):
    assert np.abs(np.array(a, dtype=np.float32) - b).max() <= tol


def test_rmsnorm_variants(be):
    x, w = f32(5, 16), f32(16)
    close(be.rmsnorm(mx.array(x), eps=1e-6, weight=mx.array(w), weight_offset=1.0), np_rms(x, w + 1.0))
    close(be.rmsnorm(mx.array(x), eps=1e-6, scale=2.0), 2.0 * np_rms(x))
    s = be.rmsnorm(mx.array(x), eps=1e-6, split=8)
    close(s, np.concatenate([np_rms(x[:, :8]), x[:, 8:]], -1))
    h = be.rmsnorm(mx.array(x), eps=1e-6, weight=mx.array(w[:8]))
    close(h, np_rms(x.reshape(5, 2, 8), w[:8]).reshape(5, 16))


def test_add_keeps_the_stream_dtype(be):
    be.__dict__["_stream"] = mx.float16
    a, b = mx.array(f32(4, 8)).astype(mx.float16), mx.array(f32(4, 8))
    y = be.add(a, b)
    assert y.dtype == mx.float16
    close(y, np.array(a.astype(mx.float32)) + np.array(b), 2e-2)


def test_dense_mlp_swiglu_and_linear(be):
    x, g, u, d = f32(3, 8), f32(12, 8), f32(12, 8), f32(8, 12)
    h = (x @ g.T)
    ref = ((h / (1 + np.exp(-h))) * (x @ u.T)) @ d.T
    close(be.dense_mlp(mx.array(x), act="swiglu", gate=mx.array(g), up=mx.array(u), down=mx.array(d)), ref, 1e-4)
    w, bias = f32(6, 8), f32(6)
    close(be.linear(mx.array(x), weight=mx.array(w), bias=mx.array(bias)), x @ w.T + bias, 1e-5)


def test_lm_head_mult_softcap_and_vocab_slice(be):
    x, w = f32(2, 8), f32(10, 8)
    ref = 3.0 * np.tanh((x @ w[:7].T) * 0.5 / 3.0)
    close(be.lm_head(mx.array(x), vocab=7, softcap=3.0, weight=mx.array(w), mult=0.5), ref, 1e-5)


def test_attn_sdpa_causal_and_window_masks(be):
    q, k, v = f32(1, 2, 5, 8), f32(1, 2, 5, 8), f32(1, 2, 5, 8)
    sc = np.einsum("bhtd,bhsd->bhts", q, k) / np.sqrt(8)
    for win in (0, 2):
        i, j = np.arange(5)[:, None], np.arange(5)[None]
        ok = (j <= i) & ((j > i - win) if win else True)
        s = np.where(ok, sc, -np.inf)
        p = np.exp(s - s.max(-1, keepdims=True))
        ref = np.einsum("bhts,bhsd->bhtd", p / p.sum(-1, keepdims=True), v)
        close(be.attn_sdpa(mx.array(q), mx.array(k), mx.array(v), scale=8 ** -0.5, window=win), ref, 1e-5)


def test_rope_tables_plain(be):
    cos, sin = be.rope_tables("plain", rope_dim=8, length=6, theta=10000.0)
    f = 1.0 / (10000.0 ** (np.arange(0, 8, 2) / 8))
    ang = np.arange(6)[:, None] * f[None]
    close(cos, np.cos(ang), 1e-6)
    close(sin, np.sin(ang), 1e-6)


def test_embed_gather_scale_norm(be):
    tab, ids = f32(9, 8), [3, 1, 3]
    rows = tab[ids] * 2.0
    close(be.embed(mx.array(ids, dtype=mx.int32), norm_eps=1e-6, table=mx.array(tab), scale=2.0), rows, 1e-6)
    close(be.embed(mx.array(ids, dtype=mx.int32), norm_eps=1e-6, table=mx.array(tab), embed_norm=True), np_rms(tab[ids]), 1e-5)


def test_depth_mix(be):
    st = [f32(4, 16) for _ in range(3)]
    q = f32(16)
    S = np.stack([np_rms(s) for s in st])
    sc = np.einsum("d,std->ts", q, S) / 4.0
    p = np.exp(sc - sc.max(-1, keepdims=True))
    ref = np.einsum("ts,std->td", p / p.sum(-1, keepdims=True), S)
    close(be.depth_mix(*[mx.array(s) for s in st], n_query=1, eps=1e-6, query=mx.array(q)), ref, 1e-5)


def test_short_conv_streaming_equals_one_shot(be):
    k, C = 3, 8
    x, taps = f32(6, C), f32(C, k)
    kw = dict(k=k, channels=C, dynamic=False, off=0, heads=1)
    one = be.short_conv(mx.array(x), taps=mx.array(taps), state={"spec": {"channels": C}}, **kw)
    st = {"spec": {"channels": C}}
    parts = [be.short_conv(mx.array(x[a:b]), taps=mx.array(taps), state=st, **kw) for a, b in ((0, 2), (2, 3), (3, 6))]
    close(np.concatenate([np.array(p) for p in parts]), np.array(one), 1e-6)
    pad = np.concatenate([np.zeros((k - 1, C), np.float32), x])
    ref = (x + sum(pad[j:j + 6] * taps[:, j] for j in range(k))) / (k + 1) ** 0.5
    close(one, ref, 1e-5)


def test_head_norm_clip_rms(be):
    x = f32(3, 16)
    y = be.head_norm_clip(mx.array(x), heads=2, dim=8, mode="rms", clip=0.0)
    close(np.array(y).reshape(3, 2, 8), np_rms(x.reshape(3, 2, 8), eps=1e-6), 1e-4)


def test_gated_short_conv_state_carry(be):
    D, k = 4, 3
    x, ip, cv, op = f32(5, D), f32(3 * D, D), f32(D, k), f32(D, D)
    mk = lambda a: mx.array(a)
    full = be.gated_short_conv(mk(x), k=k, in_proj=mk(ip), conv=mk(cv), out_proj=mk(op), state={})
    st = {}
    a = be.gated_short_conv(mk(x[:2]), k=k, in_proj=mk(ip), conv=mk(cv), out_proj=mk(op), state=st)
    b = be.gated_short_conv(mk(x[2:]), k=k, in_proj=mk(ip), conv=mk(cv), out_proj=mk(op), state=st)
    close(np.concatenate([np.array(a), np.array(b)]), np.array(full), 1e-5)
    bcx = x @ ip.T
    b_, c_, xv = bcx[:, :D], bcx[:, D:2 * D], bcx[:, 2 * D:]
    bx = np.concatenate([np.zeros((k - 1, D), np.float32), b_ * xv])
    y = sum(bx[j:j + 5] * cv[:, j] for j in range(k))
    close(full, (c_ * y) @ op.T, 1e-4)


def test_route_select_topk_weights(be):
    x, r = f32(3, 8), f32(10, 8)
    sel, w = be.moe_route(mx.array(x), top_k=3, score="softmax", norm=True, scale=1.0, router=mx.array(r))
    lg = x @ r.T
    p = np.exp(lg - lg.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    order = np.argsort(-p, axis=-1, kind="stable")[:, :3]
    assert (np.array(sel) == order).all()
    top = np.take_along_axis(p, order, -1)
    close(w, top / top.sum(-1, keepdims=True), 1e-5)


def test_dense_stacked_experts_sorted_equals_gathered(be):
    from kyojin_core.backends import mlx_moe_dispatch as MD
    E, H, I, T, K = 5, 8, 6, 40, 2
    x, g, u, d = f32(T, H), f32(E, I, H), f32(E, I, H), f32(E, H, I)
    sel = RNG.integers(0, E, (T, K)).astype(np.uint32)
    w = RNG.random((T, K)).astype(np.float32)
    assert sel.size >= MD.DENSE_MOE_SORT_ROWS
    y = be.moe_experts(mx.array(x), mx.array(sel), mx.array(w), act="swiglu", n_expert=E, down=mx.array(d), gate=mx.array(g), up=mx.array(u))
    ref = np.zeros((T, H), np.float32)
    for t in range(T):
        for j in range(K):
            e = sel[t, j]
            a = g[e] @ x[t]
            ref[t] += w[t, j] * (d[e] @ ((a / (1 + np.exp(-a))) * (u[e] @ x[t])))
    close(y, ref, 1e-4)
    with pytest.raises(Exception):
        be.moe_experts(mx.array(x), mx.array(sel), mx.array(w), act="swiglu", n_expert=E, down=None)


def test_relbias_growing_state_chunked_equals_one_shot(be):
    H, KV, HD, EXT, T = 4, 2, 8, 16, 6
    q, k, v = f32(T, H * HD), f32(T, KV * HD), f32(T, KV * HD)
    tab, sk = f32(T, H, EXT), f32(T, H)
    kw = dict(n_head=H, n_kv=KV, head_dim=HD, glob=True, window=0, ext=EXT)
    pos = mx.arange(T, dtype=mx.int32)
    one = be.attn_gqa_bias_sink(mx.array(q), mx.array(k), mx.array(v), mx.array(tab), mx.array(sk), pos, state={}, **kw)
    st, parts = {}, []
    for a, b in ((0, 4), (4, 5), (5, 6)):
        parts.append(np.array(be.attn_gqa_bias_sink(mx.array(q[a:b]), mx.array(k[a:b]), mx.array(v[a:b]), mx.array(tab[a:b]), mx.array(sk[a:b]),
                                                    pos[a:b], state=st, **kw)))
    close(np.concatenate(parts), np.array(one), 1e-5)
    # reference: causal softmax with the rel-bias lookup and a zero-valued sink logit
    qh, kh, vh = q.reshape(T, H, HD), k.reshape(T, KV, HD), v.reshape(T, KV, HD)
    ref = np.zeros((T, H, HD), np.float32)
    for t in range(T):
        for h in range(H):
            s = np.array([qh[t, h] @ kh[j, h // (H // KV)] * HD ** -0.5 + tab[t, h, t - j] for j in range(t + 1)] + [sk[t, h]])
            p = np.exp(s - s.max())
            p /= p.sum()
            ref[t, h] = sum(p[j] * vh[j, h // (H // KV)] for j in range(t + 1))
    close(one, ref.reshape(T, H * HD), 1e-4)


def test_sparse_prefill_reference(be):
    from kyojin_core.backends import mlx_hybrid_ops as HD
    H, T, D = 2, 3, 4
    q, win, pool, sk = f32(1, H, T, D), f32(5, D), f32(2, D), f32(H)
    ids = np.array([[0, -1, -1], [0, 1, 5], [1, 2, 6]], np.int32)
    y = HD.sparse_prefill_reference(be, mx.array(q), (mx.array(win),), (mx.array(pool),), mx.array(ids), mx.array(sk), scale=0.5)
    tab = np.concatenate([win, pool])
    ref = np.zeros((1, H, T, D), np.float32)
    for h in range(H):
        for t in range(T):
            kk = tab[ids[t][ids[t] >= 0]]
            s = np.append(kk @ q[0, h, t] * 0.5, sk[h])
            p = np.exp(s - s.max())
            ref[0, h, t] = (p / p.sum())[:-1] @ kk
    close(y, ref)


def test_hc_mixes_reference(be):
    x, fn = f32(3, 2, 8), f32(5, 16)
    close(BM.hc_mixes(be.OPS, mx.array(x), mx.array(fn), norm_eps=1e-6), np_rms(x.reshape(3, 16)) @ fn.T, 1e-5)


@pytest.mark.parametrize("sink_n,ring", [(2, ("rk", "rv")), (0, (None, None))])
def test_tq_decode_cache_shell(sink_n, ring):
    from types import SimpleNamespace

    class Cache:
        def __init__(self, *a):
            self.init = a

        def tiled(self, w):
            return "tiled", w

        def _decode(self, q, scale):
            return self, q, scale

    tq = SimpleNamespace(TQKVCache=Cache)
    c, q, scale = BM.tq_decode(tq, "q", ("kw", "ks"), ["vw", "vs"], ("sk", "sv"), ring, length=7.0, scale=0.5, window=16, sink_n=sink_n, kbits=4, vbits=8)
    assert (c.init, q, scale, c.offset) == ((4, 8, sink_n, 16), "q", 0.5, 7)
    assert (c.kq, c.vq) == ((("tiled", "kw"), "ks"), ("vw", "vs"))
    assert (c.sk, c.sv) == (("sk", "sv") if sink_n else (None, None))
    assert (c.rk, c.rv) == ring


def test_rel_bias_table_both_layouts(be):
    R, tab = f32(3, 2, 4), f32(6, 4)
    for table in (tab, tab.T):
        close(be.rel_bias_table(mx.array(R), extent=6, table=mx.array(table)), R @ tab.T)


def test_default_stream_for():
    from types import SimpleNamespace as N
    from kyojin_core.graph.block_math import default_stream_for
    assert default_stream_for(N(nodes=[N(block="linear")])) == "fp16"
    assert default_stream_for(N(nodes=[N(block="stream_read")])) == "bf16"


def test_load_kernel_native_then_guarded_external(monkeypatch, tmp_path):
    from kyojin_core import identity
    from kyojin_core.engine.kernel_load import load_kernel
    (tmp_path / "extk").mkdir()
    (tmp_path / "extk" / "__init__.py").write_text("")
    (tmp_path / "extk" / "probe.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    kw = dict(native="kyojin_core.engine", external="extk", path=str(tmp_path))
    assert load_kernel("kernel_load", **kw).load_kernel is load_kernel
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    with pytest.raises(identity.NativeOnlyError):
        load_kernel("probe", **kw)
    seen = []
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "0")
    monkeypatch.setattr(identity, "record_external", lambda name, src: seen.append(name))
    assert load_kernel("probe", **kw).VALUE == 1 and seen == ["extk"]
