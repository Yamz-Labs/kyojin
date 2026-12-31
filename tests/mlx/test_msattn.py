"""Fused multi-slot decode attention (ext/mlx/msattn) + attn_gqa_batch hook: unit and bit-exact parity against the per-slot kernels
(sdpa_len / sdpa_blocks), hook state parity, and a small microbench."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_gqa_gdn as GG  # noqa: E402
from kyojin_core.backends.mlx_hc_qsa_ple import _OPS  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV  # noqa: E402
from kyojin_core.ext.mlx import msattn as MS  # noqa: E402
from kyojin_core.ext.mlx import sdpa_len as SL  # noqa: E402


def _gpu():
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    mx.set_default_device(mx.gpu)


def _bits(a, b):
    return bool(np.array_equal(np.asarray(a.view(mx.uint16)), np.asarray(b.view(mx.uint16))))


def _err(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


def _qkv(S, H, KV, D, cap, seed=0, dtype=mx.float16):
    rng = np.random.default_rng(seed)
    q = mx.array((rng.normal(size=(S, H, 1, D)) * 0.6).astype(np.float32)).astype(dtype)
    ks = [mx.array((rng.normal(size=(1, KV, cap, D)) * 0.6).astype(np.float32)).astype(dtype) for _ in range(S)]
    vs = [mx.array((rng.normal(size=(1, KV, cap, D)) * 0.8).astype(np.float32)).astype(dtype) for _ in range(S)]
    return q, ks, vs


@pytest.mark.parametrize("N,H,KV,D,cap", [(12, 16, 2, 128, 1024), (4, 8, 2, 256, 1024), (2, 8, 2, 64, 1024)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_dense_sessions_bit_exact_vs_per_slot(N, H, KV, D, cap, dtype):
    _gpu()
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=10 + N, dtype=dtype)
    scale = D ** -0.5
    lens = np.array([1 + (i * 197) % cap for i in range(N)], dtype=np.int32)
    got = MS.sdpa_len_sessions(q, ks, vs, scale, mx.array(lens))
    mx.eval(got)
    assert got.shape == q.shape and got.dtype == q.dtype
    for i in range(N):
        ref = SL.sdpa_len(q[i:i + 1], ks[i], vs[i], scale, mx.array([int(lens[i])], dtype=mx.int32))
        mx.eval(ref)
        assert _bits(got[i:i + 1], ref), (i, _err(got[i:i + 1], ref))


def test_dense_sessions_strided_live_bucket_bit_exact():
    """Fixed-state buffers are cap-wide views; attn_gqa passes [:, :, :live, :]. The multi-slot kernel reads the same strides through CAP."""
    _gpu()
    N, H, KV, D, cap, live = 4, 16, 2, 128, 2048, 1536
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=21)
    scale = D ** -0.5
    lens = np.array([live - 37, live, 1, 900], dtype=np.int32)
    got = MS.sdpa_len_sessions(q, ks, vs, scale, mx.array(lens))
    mx.eval(got)
    for i in range(N):
        kv, vv = ks[i][:, :, :live], vs[i][:, :, :live]
        ref = SL.sdpa_len(q[i:i + 1], kv, vv, scale, mx.array([int(lens[i])], dtype=mx.int32))
        mx.eval(ref)
        assert _bits(got[i:i + 1], ref), (i, _err(got[i:i + 1], ref))


@pytest.mark.parametrize("N,H,KV,D", [(8, 32, 2, 128), (32, 32, 8, 128), (3, 8, 2, 256)])
@pytest.mark.parametrize("window", [512, 1000])
def test_window_rows_of_n_users_in_one_launch_have_the_bits_of_one_user(N, H, KV, D, window):
    """attn_gqa_batch under a window: no per-session loop, each row over the last `window` keys of its own store (shorter prefixes: all of them)"""
    _gpu()
    cap, be = 2048, GG.GqaGdnBlocks()
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=50 + N)
    rng = np.random.default_rng(3)
    row = lambda n: mx.array(rng.normal(size=(N, n * D)).astype(np.float32)).astype(mx.float16)
    k, v, q = row(KV), row(KV), q.reshape(N, H * D)
    pos = mx.array([(5 + i * 611) % cap for i in range(N)], dtype=mx.int32)
    kw = dict(n_head=H, n_kv=KV, head_dim=D, window=window)

    def stores():
        out = [FixedMlaKV(cap) for _ in range(N)]
        for s, a, b in zip(out, ks, vs):
            s["k"], s["v"] = a + 0, b + 0
        return out
    got = be.attn_gqa_batch(q, k, v, pos, None, states=stores(), rows=1, **kw)
    assert got is not None
    nax = MS._nax_takes(q.reshape(N, H, 1, D)[:MS.MS_SLOTS], ks[:MS.MS_SLOTS], window)   # many sessions on matrix units: other accumulation order
    ref = mx.concatenate([be.attn_gqa(q[i:i + 1], k[i:i + 1], v[i:i + 1], pos[i:i + 1], None, state=s, **kw) for i, s in enumerate(stores())])
    assert _err(got, ref) < 2e-3 if nax else _bits(got, ref)
    keys, i = mx.arange(cap), N - 1
    a, b = (s.astype(mx.float32) for s in (ks[i], vs[i]))
    a[:, :, pos[i]], b[:, :, pos[i]] = k[i].reshape(1, KV, D), v[i].reshape(1, KV, D)
    dense = mx.fast.scaled_dot_product_attention(q[i].reshape(1, H, 1, D).astype(mx.float32), a, b, scale=D ** -0.5, mask=((keys <= pos[i]) & (keys > pos[i] - window))[None])
    assert _err(got[i:i + 1], dense.reshape(1, -1)) < 2e-3


@pytest.mark.parametrize("H,KV,D", [(16, 2, 256), (32, 8, 128), (32, 8, 64), (8, 8, 128), (40, 2, 128)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_window_rows_on_matrix_units_match_the_reference(H, KV, D, dtype):
    """short prefixes (1 key, a partial tile, under one split), a full window and a longer prefix; 8 or 12 sessions give a row the same bits"""
    _gpu()
    cap, window, lens = 2048, 1024, [1, 5, 17, 33, 255, 257, 511, 1000, 1024, 1025, 1531, 2048]
    q, ks, vs = _qkv(len(lens), H, KV, D, cap, seed=70, dtype=dtype)
    if not MS._nax_takes(q, ks, window):
        pytest.skip("no matrix units")
    scale, n = D ** -0.5, mx.array(lens, dtype=mx.int32)
    got = MS.sdpa_len_sessions(q, ks, vs, scale, n, window=window)
    eight = MS.sdpa_len_sessions(q[:8], ks[:8], vs[:8], scale, n[:8], window=window)
    assert got.shape == q.shape and got.dtype == q.dtype and _bits(got[:8], eight)
    for i, m in enumerate(lens):
        a, b = (x[:, :, max(0, m - window):m].astype(mx.float32) for x in (ks[i], vs[i]))
        ref = mx.fast.scaled_dot_product_attention(q[i:i + 1].astype(mx.float32), a, b, scale=scale)
        assert _err(got[i:i + 1], ref) < (2e-2 if dtype == mx.bfloat16 else 2e-3), (m, _err(got[i:i + 1], ref))


def _block_desc(P, bsel, r, cc, qe, seed):
    rng = np.random.default_rng(seed)
    sc = rng.normal(size=P).astype(np.float32)
    sc[cc:] = -np.inf
    top = mx.array(np.argpartition(-sc, kth=bsel - 1)[:bsel].astype(np.int32))
    return BlockRows(_OPS, top[None], mx.array([qe], dtype=mx.int32), P, r, S=P * r, cc=mx.array([cc], dtype=mx.int32)), top


@pytest.mark.parametrize("N", [2, 5, 12])
def test_block_sparse_mixed_dense_sessions_bit_exact_vs_per_slot(N):
    _gpu()
    H, KV, D, cap, r, bsel = 16, 2, 128, 1024, 4, 32
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=30 + N)
    scale = D ** -0.5
    P = cap // r
    modes, blks, metas, qpos = [], [], [], []
    for i in range(N):
        qpos.append(min(43 + i * 101, cap - 5))
        if i % 3 == 1:                                                         # dense lane in a block batch (allow is None)
            a = None
            modes.append(None)
            blks.append(mx.zeros((bsel,), dtype=mx.int32))
            metas.append([cap, 0, min(qpos[-1] + 1, cap)])
        else:
            cc, qe = qpos[-1] // r, qpos[-1] + 1
            a, top = _block_desc(P, bsel, r, cc, qe, seed=100 + i)
            modes.append(a)
            blks.append(top)
            metas.append([cap, cc, min(qe, cap)])
    blks = mx.stack(blks, axis=0)
    meta = mx.array(np.asarray(metas, dtype=np.int32))
    got = MS.sdpa_blocks_sessions(q, ks, vs, scale, blks, meta, r)
    mx.eval(got)
    assert got.shape == q.shape
    for i in range(N):
        if modes[i] is None:
            ref = SL.sdpa_len(q[i:i + 1], ks[i], vs[i], scale, mx.array([qpos[i] + 1], dtype=mx.int32))
        else:
            a = modes[i]
            ref = SL.sdpa_blocks(q[i:i + 1], ks[i], vs[i], scale, a.top_b[0], a.cc, a.q_ends, r)
        mx.eval(ref)
        assert _bits(got[i:i + 1], ref), (i, _err(got[i:i + 1], ref))


def _state(cap, KV, D, k0, v0, live):
    st = FixedMlaKV(cap)
    st["k"], st["v"] = mx.array(k0), mx.array(v0)
    st.live = live
    return st


@pytest.mark.parametrize("kind,N", [("dense", 12), ("block", 8), ("dense", 17), ("block", 17)])     # 17 > MS_SLOTS: one launch pair per group of <= 12
def test_attn_gqa_batch_matches_per_session(kind, N):
    _gpu()
    H, KV, D, cap, r, bsel = 16, 2, 128, 1024, 4, 32
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=50 + N)
    pos = np.array([(700 + 17 * i) if kind == "block" else (1 + 83 * i) for i in range(N)], dtype=np.int32)
    pos = np.minimum(pos, cap - 1)
    modes = [None] * N
    if kind == "block":
        P = cap // r
        for i in range(N):
            if i % 4 != 0:
                modes[i], _ = _block_desc(P, bsel, r, int(pos[i]) // r, int(pos[i]) + 1, seed=200 + i)
    rng = np.random.default_rng(77)
    qr = mx.array((rng.normal(size=(N, H * D)) * 0.5).astype(np.float32)).astype(mx.float16)
    kn = mx.array((rng.normal(size=(N, KV * D)) * 0.5).astype(np.float32)).astype(mx.float16)
    vn = mx.array((rng.normal(size=(N, KV * D)) * 0.8).astype(np.float32)).astype(mx.float16)
    st_ref = [_state(cap, KV, D, ks[i], vs[i], cap) for i in range(N)]
    st_got = [_state(cap, KV, D, ks[i], vs[i], cap) for i in range(N)]
    p = mx.array(pos, dtype=mx.int32)

    refs = []
    for i in range(N):
        o = GG.GqaGdnBlocks().attn_gqa(qr[i:i + 1], kn[i:i + 1], vn[i:i + 1], p[i:i + 1], allow=modes[i],
                                      n_head=H, n_kv=KV, head_dim=D, window=0, state=st_ref[i])
        refs.append(o)
        mx.eval(o)
    allow = modes if kind == "block" else None
    got = GG.GqaGdnBlocks().attn_gqa_batch(qr, kn, vn, p, allow, n_head=H, n_kv=KV, head_dim=D, window=0, states=st_got, rows=1)
    assert got is not None
    mx.eval(got)
    ref = mx.concatenate(refs, axis=0)
    assert got.shape == ref.shape and got.dtype == qr.dtype
    for i in range(N):
        assert _bits(got[i:i + 1], ref[i:i + 1]), (i, _err(got[i:i + 1], ref[i:i + 1]))
        assert _bits(st_got[i]["k"], st_ref[i]["k"]) and _bits(st_got[i]["v"], st_ref[i]["v"])


def test_attn_gqa_batch_falls_back_off_gpu():
    if mx.metal.is_available():
        mx.set_default_device(mx.cpu)
        try:
            st = [FixedMlaKV(1024), FixedMlaKV(1024)]
            q = mx.zeros((2, 16 * 128), dtype=mx.float16)
            k = mx.zeros((2, 2 * 128), dtype=mx.float16)
            out = GG.GqaGdnBlocks().attn_gqa_batch(q, k, k, mx.zeros((2,), dtype=mx.int32), None, n_head=16, n_kv=2,
                                                   head_dim=128, window=0, states=st, rows=1)
            assert out is None
        finally:
            mx.set_default_device(mx.gpu)


def test_attn_gqa_batch_compiled_matches_eager():
    """The batch hook runs inside mx.compile (compile_safe): same output and state update as the eager hook, including the
    per-session slice_update state writes."""
    _gpu()
    N, H, KV, D, cap = 4, 16, 2, 128, 1024
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=61)
    pos = np.array([17, 55, 91, 123], dtype=np.int32)
    rng = np.random.default_rng(62)
    qr = mx.array((rng.normal(size=(N, H * D)) * 0.5).astype(np.float32)).astype(mx.float16)
    kn = mx.array((rng.normal(size=(N, KV * D)) * 0.5).astype(np.float32)).astype(mx.float16)
    vn = mx.array((rng.normal(size=(N, KV * D)) * 0.8).astype(np.float32)).astype(mx.float16)
    p = mx.array(pos, dtype=mx.int32)
    st_e = [_state(cap, KV, D, ks[i], vs[i], cap) for i in range(N)]
    st_c = [_state(cap, KV, D, ks[i], vs[i], cap) for i in range(N)]
    be = GG.GqaGdnBlocks()
    got_e = be.attn_gqa_batch(qr, kn, vn, p, None, n_head=H, n_kv=KV, head_dim=D, window=0, states=st_e, rows=1)

    def fn(qv, kv, vv, pv):
        return be.attn_gqa_batch(qv, kv, vv, pv, None, n_head=H, n_kv=KV, head_dim=D, window=0, states=st_c, rows=1)
    prog = mx.compile(fn, inputs=st_c, outputs=st_c)
    got_c = prog(qr, kn, vn, p)
    mx.eval(got_e, got_c)
    assert _bits(got_e, got_c), _err(got_e, got_c)
    for i in range(N):
        assert _bits(st_e[i]["k"], st_c[i]["k"]) and _bits(st_e[i]["v"], st_c[i]["v"])


def test_batch_decode_fused_matches_per_session_gpu(monkeypatch):
    """The real mlx_batch_decode.batch_step picks attn_gqa_batch on GPU and gives bit-identical logits / K,V states as the per-session path."""
    _gpu()
    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph import Executor
    from kyojin_core.graph.spec import Graph, Node
    D, NH, NKV, HD, V, cap = 32, 4, 2, 64, 32, 1024
    nodes = [Node("e", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed"}),
             Node("q", "linear", ("e",), ("q",), {}, {"weight": "wq"}),
             Node("k", "linear", ("e",), ("k",), {}, {"weight": "wk"}),
             Node("v", "linear", ("e",), ("v",), {}, {"weight": "wv"}),
             Node("a", "attn_gqa", ("q", "k", "v", "pos"), ("a",),
                  {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": 0}, {}, state="kv0"),
             Node("o", "linear", ("a",), ("o",), {}, {"weight": "wo"}),
             Node("h", "lm_head", ("o",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "wh"})]
    g = Graph("g", {}, ("tokens", "pos"), ("logits",), nodes, {"kv0": {"kind": "kv", "n_kv": NKV, "head_dim": HD}})
    rs = np.random.RandomState(7)
    W = {"embed": mx.array(rs.normal(0, .2, (V, D)).astype(np.float32)).astype(mx.float16),
         "wq": mx.array(rs.normal(0, .1, (NH * HD, D)).astype(np.float32)).astype(mx.float16),
         "wk": mx.array(rs.normal(0, .1, (NKV * HD, D)).astype(np.float32)).astype(mx.float16),
         "wv": mx.array(rs.normal(0, .1, (NKV * HD, D)).astype(np.float32)).astype(mx.float16),
         "wo": mx.array(rs.normal(0, .1, (D, NH * HD)).astype(np.float32)).astype(mx.float16),
         "wh": mx.array(rs.normal(0, .2, (V, D)).astype(np.float32)).astype(mx.float16)}

    def lane():
        st = Stepper(Executor(g, MLXBackend(), W.get, new_state_fixed(cap)), chunk=8, compile=False)
        st.prefill([1] * 800)
        return st
    toks = [int(rs.randint(0, V)) for _ in range(2)]
    calls = []
    orig = MS.sdpa_len_sessions

    def wrap(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(MS, "sdpa_len_sessions", wrap)
    fused = [lane(), lane()]
    a = BD.batch_step(fused, toks)
    mx.eval(a[0], a[1], [ln.ex.state for ln in fused])
    assert len(calls) == 1
    monkeypatch.setattr(MS, "ENABLE", False)
    per = [lane(), lane()]
    b = BD.batch_step(per, toks)
    mx.eval(b[0], b[1], [ln.ex.state for ln in per])
    assert a[0].tolist() == b[0].tolist()
    assert _bits(a[1], b[1]), _err(a[1], b[1])
    for x, y in zip(fused, per):
        assert _bits(x.ex.state["kv0"]["k"], y.ex.state["kv0"]["k"])
        assert _bits(x.ex.state["kv0"]["v"], y.ex.state["kv0"]["v"])


def test_batch_decode_qsa_block_fused_matches_per_session_gpu(monkeypatch):
    """QSA: real qsa_indexer_batch returns one BlockRows per session; attn_gqa_batch's block-sparse multi-slot path equals the
    per-session sdpa_blocks path bit-for-bit (logits and attention K/V)."""
    _gpu()
    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph import Executor
    from kyojin_core.graph.spec import Graph, Node
    D, NH, NKV, HD, QNH, QHD, V, cap = 32, 4, 2, 64, 2, 64, 32, 1024
    nodes = [Node("e", "embed", ("tokens",), ("e",), {"norm_eps": 0.0}, {"table": "embed"}),
             Node("qsa", "qsa_indexer", ("e", "pos"), ("allow",),
                  {"n_head": QNH, "head_dim": QHD, "budget": 64, "compress_ratio": 4, "rope_dim": 16, "rope_base": 10000.0, "eps": 1e-6},
                  {"qk": "qk", "q_norm": "qn", "k_norm": "kn"}, state="qsa0"),
             Node("q", "linear", ("e",), ("q",), {}, {"weight": "wq"}),
             Node("k", "linear", ("e",), ("k",), {}, {"weight": "wk"}),
             Node("v", "linear", ("e",), ("v",), {}, {"weight": "wv"}),
             Node("a", "attn_gqa", ("q", "k", "v", "pos", "allow"), ("a",),
                  {"n_head": NH, "n_kv": NKV, "head_dim": HD, "window": 0}, {}, state="kv0"),
             Node("o", "linear", ("a",), ("o",), {}, {"weight": "wo"}),
             Node("h", "lm_head", ("o",), ("logits",), {"vocab": V, "softcap": 0.0}, {"weight": "wh"})]
    g = Graph("gq", {}, ("tokens", "pos"), ("logits",), nodes, {"qsa0": {"kind": "qsa"}, "kv0": {"kind": "kv", "n_kv": NKV, "head_dim": HD}})
    rs = np.random.RandomState(7)

    def A(shape, s=.1):
        return mx.array(rs.normal(0, s, shape).astype(np.float32)).astype(mx.float16)
    W = {"embed": A((V, D), .2), "qk": A(((QNH + 1) * QHD, D)), "qn": A((QHD,)), "kn": A((QHD,)),
         "wq": A((NH * HD, D)), "wk": A((NKV * HD, D)), "wv": A((NKV * HD, D)), "wo": A((D, NH * HD)), "wh": A((V, D), .2)}

    def lane():
        st = Stepper(Executor(g, MLXBackend(), W.get, new_state_fixed(cap)), chunk=64, compile=False)
        st.prefill([1] * 800)
        return st
    toks = [3, 7]
    calls = []
    orig = MS.sdpa_blocks_sessions

    def wrap(*a, **k):
        calls.append(1)
        return orig(*a, **k)
    monkeypatch.setattr(MS, "sdpa_blocks_sessions", wrap)
    fused = [lane(), lane()]
    a = BD.batch_step(fused, toks)
    mx.eval(a[0], a[1], [ln.ex.state for ln in fused])
    assert len(calls) == 1
    monkeypatch.setattr(MS, "ENABLE", False)
    per = [lane(), lane()]
    b = BD.batch_step(per, toks)
    mx.eval(b[0], b[1], [ln.ex.state for ln in per])
    assert a[0].tolist() == b[0].tolist()
    assert _bits(a[1], b[1]), _err(a[1], b[1])
    for x, y in zip(fused, per):
        assert _bits(x.ex.state["kv0"]["k"], y.ex.state["kv0"]["k"])
        assert _bits(x.ex.state["kv0"]["v"], y.ex.state["kv0"]["v"])


def test_microbench_fused_vs_per_session(capsys):
    _gpu()
    import time
    N, H, KV, D, cap = 8, 16, 2, 128, 4096
    q, ks, vs = _qkv(N, H, KV, D, cap, seed=9)
    scale = D ** -0.5
    lens = np.full((N,), 3500, dtype=np.int32)
    lens_a = mx.array(lens)

    def fused():
        return MS.sdpa_len_sessions(q, ks, vs, scale, lens_a)

    def per_slot():
        return mx.concatenate([SL.sdpa_len(q[i:i + 1], ks[i], vs[i], scale, mx.array([int(lens[i])], dtype=mx.int32))
                               for i in range(N)], axis=0)

    for fn in (fused, per_slot):
        for _ in range(3):
            mx.eval(fn())
    R = 20
    t0 = time.perf_counter()
    for _ in range(R):
        mx.eval(fused())
    tf = (time.perf_counter() - t0) / R * 1e3
    t0 = time.perf_counter()
    for _ in range(R):
        mx.eval(per_slot())
    tp = (time.perf_counter() - t0) / R * 1e3
    with capsys.disabled():
        print(f"microbench msattn N={N} cap={cap} live={int(lens[0])}: fused={tf:.3f} ms, per-slot={tp:.3f} ms, speedup={tp / max(tf, 1e-9):.2f}x")
    assert tf > 0 and tp > 0 and _bits(fused(), per_slot())

    # block-sparse QSA microbench (one shared block size / selected count across the slots)
    r, bsel, pos = 4, 32, 3500
    P = cap // r
    modes = [_block_desc(P, bsel, r, pos // r, pos + 1, seed=300 + i)[0] for i in range(N)]
    blks = mx.stack([a.top_b[0] for a in modes], axis=0)
    meta = mx.array(np.tile(np.array([cap, pos // r, pos + 1], dtype=np.int32), (N, 1)))
    lens_b = mx.full((N,), 3500, dtype=mx.int32)

    def fused_b():
        return MS.sdpa_blocks_sessions(q, ks, vs, scale, blks, meta, r)

    def per_b():
        return mx.concatenate([SL.sdpa_blocks(q[i:i + 1], ks[i], vs[i], scale, modes[i].top_b[0], modes[i].cc, modes[i].q_ends, r)
                               for i in range(N)], axis=0)

    for fn in (fused_b, per_b):
        for _ in range(3):
            mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(R):
        mx.eval(fused_b())
    tfb = (time.perf_counter() - t0) / R * 1e3
    t0 = time.perf_counter()
    for _ in range(R):
        mx.eval(per_b())
    tpb = (time.perf_counter() - t0) / R * 1e3
    with capsys.disabled():
        print(f"microbench msattn block N={N} cap={cap} sel={bsel}: fused={tfb:.3f} ms, per-slot={tpb:.3f} ms, speedup={tpb / max(tfb, 1e-9):.2f}x")
    assert tfb > 0 and tpb > 0 and _bits(fused_b(), per_b())
