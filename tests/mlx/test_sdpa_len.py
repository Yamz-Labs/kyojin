"""one-row decode attention over the live prefix of a fixed-shape KV buffer (ext/mlx/sdpa_len): values vs an fp32 reference, the live length moving
under one compiled program, and attn_gqa's fixed-store decode routed there (same output as the bool-mask path it replaces)."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_gqa_gdn as GG  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV  # noqa: E402
from kyojin_core.ext.mlx import sdpa_len as SL  # noqa: E402


def _ref(q, k, v, n, scale):
    G = q.shape[1] // k.shape[1]
    K = mx.repeat(k[0, :, :n].astype(mx.float32), G, axis=0)
    V = mx.repeat(v[0, :, :n].astype(mx.float32), G, axis=0)
    return (mx.softmax((q[0].astype(mx.float32) @ K.swapaxes(-1, -2)) * scale, axis=-1, precise=True) @ V)[None]


def _qkv(H, KV, D, S, dtype=mx.float16, seed=0):
    mx.random.seed(seed)
    q = (mx.random.normal((1, H, 1, D)) * 0.6).astype(dtype)
    k = (mx.random.normal((1, KV, S, D)) * 0.6).astype(dtype)
    v = mx.random.normal((1, KV, S, D)).astype(dtype)
    return q, k, v


def _err(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


@pytest.mark.parametrize("H,KV,D,S,n", [(16, 2, 256, 4096, 3317), (24, 4, 256, 2048, 2048), (32, 8, 128, 1024, 1),
                                        (8, 8, 64, 1024, 517), (12, 4, 128, 3000, 2999)])
def test_matches_fp32_reference(H, KV, D, S, n):
    q, k, v = _qkv(H, KV, D, S)
    got = SL.sdpa_len(q, k, v, D ** -0.5, mx.array([n], dtype=mx.int32))
    assert got.shape == q.shape and got.dtype == q.dtype
    assert _err(got, _ref(q, k, v, n, D ** -0.5)) < 4e-3


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32])
def test_dtypes(dtype):
    q, k, v = _qkv(16, 2, 256, 2048, dtype)
    got = SL.sdpa_len(q, k, v, 256 ** -0.5, mx.array([1500], dtype=mx.int32))
    assert _err(got, _ref(q, k, v, 1500, 256 ** -0.5)) < (2e-2 if dtype == mx.bfloat16 else 1e-4)


@pytest.mark.parametrize("nb,hpt", [(32, 1), (64, 2), (128, 4)])
def test_block_and_head_splits_agree(nb, hpt):
    q, k, v = _qkv(16, 4, 128, 4096)
    n = mx.array([4001], dtype=mx.int32)
    assert _err(SL.sdpa_len(q, k, v, 128 ** -0.5, n, nb=nb, hpt=hpt), _ref(q, k, v, 4001, 128 ** -0.5)) < 4e-3


def test_strided_bucket_view_and_moving_length_one_program():
    q, k, v = _qkv(16, 2, 256, 6144)
    kb, vb = k[:, :, :5120], v[:, :, :5120]                          # a bucket view of a larger buffer (strided along the keys)
    traces = []

    def f(q, n):
        traces.append(1)
        return SL.sdpa_len(q, kb, vb, 256 ** -0.5, n)
    cf = mx.compile(f)
    for n in (1, 2, 33, 1700, 5119, 5120):
        assert _err(cf(q, mx.array([n], dtype=mx.int32)), _ref(q, kb, vb, n, 256 ** -0.5)) < 4e-3, n
    assert len(traces) == 1, "the live length is data: one trace for every length"


def test_rows_past_the_live_length_are_never_read():
    q, k, v = _qkv(16, 2, 256, 2048)
    poison = mx.concatenate([k[:, :, :1000], mx.full((1, 2, 1048, 256), mx.nan, dtype=k.dtype)], axis=2)
    vpo = mx.concatenate([v[:, :, :1000], mx.full((1, 2, 1048, 256), mx.nan, dtype=v.dtype)], axis=2)
    got = SL.sdpa_len(q, poison, vpo, 256 ** -0.5, mx.array([1000], dtype=mx.int32))
    assert not bool(mx.any(mx.isnan(got))) and _err(got, _ref(q, k, v, 1000, 256 ** -0.5)) < 4e-3


def test_routing_rules(monkeypatch):
    q, k, v = _qkv(16, 2, 256, 2048)
    assert SL.routes(q, k, v)
    assert not SL.routes(q, k[:, :, :512], v[:, :, :512])               # short buffers: stock
    q3, k3, v3 = _qkv(6, 2, 128, 2048)
    assert not SL.routes(q3, k3, v3)                                    # odd group: stock
    assert not SL.routes(mx.zeros((1, 16, 2, 256), mx.float16), k, v)  # verify rows: sdpa_dec / stock
    monkeypatch.setattr(SL, "ENABLE", False)
    assert not SL.routes(q, k, v)
    assert SL.nblocks(1, 2, 8) == 128 and SL.nblocks(1, 4, 6) == 64 and SL.nblocks(1, 8, 4) == 64 and SL.nblocks(4, 8, 8) == 32


def _decode(H, KV, D, cap, live, pos, enable, monkeypatch, compiled=False):
    """attn_gqa on a fixed store prefilled with random rows (rows past pos are stale garbage the mask / length must hide), one decode row at pos"""
    monkeypatch.setattr(SL, "ENABLE", enable)
    mx.random.seed(1)
    st = FixedMlaKV(cap)
    st["k"] = (mx.random.normal((1, KV, cap, D)) * 0.6).astype(mx.float16)
    st["v"] = mx.random.normal((1, KV, cap, D)).astype(mx.float16)
    st.live = live
    q = (mx.random.normal((1, H * D)) * 0.6).astype(mx.float16)
    kn = (mx.random.normal((1, KV * D)) * 0.6).astype(mx.float16)
    vn = mx.random.normal((1, KV * D)).astype(mx.float16)
    calls = []
    orig = SL.sdpa_len
    monkeypatch.setattr(SL, "sdpa_len", lambda *a, **kw: (calls.append(1), orig(*a, **kw))[1])

    def step(q, kn, vn, p):
        return GG.GqaGdnBlocks().attn_gqa(q, kn, vn, p, n_head=H, n_kv=KV, head_dim=D, window=0, state=st)
    f = mx.compile(step) if compiled else step
    return f(q, kn, vn, mx.array([pos], dtype=mx.int32)), calls


@pytest.mark.parametrize("H,KV,D,cap,live,pos", [(16, 2, 256, 12288, 10240, 8297), (24, 4, 256, 4096, 4096, 4095), (32, 8, 128, 2048, 1536, 700)])
def test_attn_gqa_fixed_decode_routed_same_output(monkeypatch, H, KV, D, cap, live, pos):
    new, c1 = _decode(H, KV, D, cap, live, pos, True, monkeypatch)
    old, c0 = _decode(H, KV, D, cap, live, pos, False, monkeypatch)
    assert c1 and not c0
    assert _err(new, old) < 4e-3


def test_attn_gqa_short_bucket_stays_on_the_mask(monkeypatch):
    _, c = _decode(16, 2, 256, 1024, 512, 300, True, monkeypatch)
    assert not c                                                       # bucket under MIN_KEYS


@pytest.mark.parametrize("S,pos,bsel,r", [(8192, 6003, 512, 4), (8192, 1201, 512, 4), (4096, 4095, 256, 4)])
def test_sdpa_blocks_exact_sparse_and_dense(monkeypatch, S, pos, bsel, r):
    from kyojin_core.backends.mlx_hc_qsa_ple import _OPS, DenseAllow
    from kyojin_core.graph.qsa_allow import BlockRows
    H, KV, D = 16, 2, 256
    mx.random.seed(7)
    st0, st1 = FixedMlaKV(S), FixedMlaKV(S)
    k = (mx.random.normal((1, KV, S, D)) * 0.5).astype(mx.float16)
    v = (mx.random.normal((1, KV, S, D)) * 0.5).astype(mx.float16)
    st0["k"], st0["v"] = mx.array(k), mx.array(v)
    st1["k"], st1["v"] = mx.array(k), mx.array(v)
    st0.live = st1.live = S
    q = (mx.random.normal((1, H * D)) * 0.5).astype(mx.float16)
    kn = (mx.random.normal((1, KV * D)) * 0.5).astype(mx.float16)
    vn = (mx.random.normal((1, KV * D)) * 0.5).astype(mx.float16)
    P = S // r
    cc = mx.array(pos // r, dtype=mx.int32)
    qe = mx.array(pos + 1, dtype=mx.int32)
    sc = mx.where(mx.arange(P, dtype=mx.int32) < cc, mx.random.normal((P,)), -mx.inf)
    top = mx.argpartition(-sc, kth=bsel - 1)[:bsel].astype(mx.int32)
    ba = BlockRows(_OPS, top[None], qe.reshape(1), P, r, S=S, cc=cc.reshape(1))
    da = DenseAllow(ba.mask)
    p = mx.array([pos], dtype=mx.int32)
    calls = []
    orig = SL.sdpa_blocks
    monkeypatch.setattr(SL, "sdpa_blocks", lambda *a, **kw: (calls.append(1), orig(*a, **kw))[1])
    y_blk = GG.GqaGdnBlocks().attn_gqa(q, kn, vn, p, allow=ba, n_head=H, n_kv=KV, head_dim=D, window=0, state=st1)
    y_ref = GG.GqaGdnBlocks().attn_gqa(q, kn, vn, p, allow=da, n_head=H, n_kv=KV, head_dim=D, window=0, state=st0)
    assert calls
    assert _err(y_blk, y_ref) < 4e-3
