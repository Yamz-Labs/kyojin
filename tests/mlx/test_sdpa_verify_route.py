"""gqa decode attention: spec verify rows (2 <= T <= 8, up to 32 under a mask) take the split-K NAX kernel (sdpa_dec) where it
is the faster one; one row, and few rows on short keys, stay on stock."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_gqa_gdn as G  # noqa: E402
from kyojin_core.ext.mlx import sdpa_dec  # noqa: E402


def _qkv(T, S, H=16, KV=2, D=256, seed=0):
    mx.random.seed(seed)
    q = (mx.random.normal((1, H, T, D)) * 0.6).astype(mx.float16)
    k = (mx.random.normal((1, KV, S, D)) * 0.6).astype(mx.float16)
    v = mx.random.normal((1, KV, S, D)).astype(mx.float16)
    qi = mx.arange(T)[:, None] + (S - T)
    return q, k, v, (mx.arange(S)[None, :] <= qi)[None, None]


def _spy(monkeypatch):
    calls = []
    orig = sdpa_dec.route

    def route(q, *a, **kw):
        out = orig(q, *a, **kw)
        calls.append((q.shape[2], out is not None))
        return out
    monkeypatch.setattr(sdpa_dec, "route", route)
    return calls


@pytest.mark.parametrize("T", [2, 4, 5])
def test_verify_rows_routed_and_match_stock(monkeypatch, T):
    calls = _spy(monkeypatch)
    q, k, v, m = _qkv(T, 8192)
    got = G._sdpa_dec(q, k, v, scale=256 ** -0.5, mask=m)
    ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=256 ** -0.5, mask=m)
    assert calls and calls[0][0] == T, "verify rows must reach sdpa_dec.route"
    if sdpa_dec.nax_ok():
        assert calls[0][1], "the split-K kernel must serve the call on NAX hardware"
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 2e-2


@pytest.mark.parametrize("T,S", [(1, 8192), (4, 1024)])
def test_single_row_and_short_keys_stay_stock(monkeypatch, T, S):
    calls = _spy(monkeypatch)
    q, k, v, m = _qkv(T, S)
    G._sdpa_dec(q, k, v, scale=256 ** -0.5, mask=m)
    assert not calls


@pytest.mark.parametrize("T,S,routed", [(2, 2048, False), (3, 512, False), (3, 1024, True), (4, 1024, True), (4, 2048, True), (8, 1024, True), (9, 2048, True), (16, 2048, True), (32, 3072, True)])
def test_wide_passes_leave_stock_on_shorter_keys(monkeypatch, T, S, routed):
    if not sdpa_dec.nax_ok():
        pytest.skip("no matrix units")
    calls = _spy(monkeypatch)
    q, k, v, m = _qkv(T, S, H=32, KV=2, D=128)
    got = G._sdpa_dec(q, k, v, scale=128 ** -0.5, mask=m)
    ref = mx.fast.scaled_dot_product_attention(*(x.astype(mx.float32) for x in (q, k, v)), scale=128 ** -0.5, mask=m)
    assert calls == ([(T, True)] if routed else [])
    assert float(mx.abs(got.astype(mx.float32) - ref).max()) < 2e-2


@pytest.mark.parametrize("H,KV,D,S,T", [(16, 2, 256, 4096, 9), (16, 2, 256, 4096, 10), (32, 2, 256, 4096, 5), (16, 2, 256, 4096, 16), (32, 2, 128, 1024, 9),
                                        (32, 2, 128, 2048, 32), (32, 8, 128, 2048, 13)])
def test_masked_rows_equal_the_exact_softmax(H, KV, D, S, T):
    """every row group count, 5 of them included (65 .. 80 folded rows: the head's slices must stay whole)"""
    mx.set_default_device(mx.gpu)                                  # tests/mlx/conftest.py pins mx.cpu and restores it
    q, k, v, m = _qkv(T, S, H, KV, D)
    if not sdpa_dec.nax_ok():
        pytest.skip("no NAX hardware")
    y = sdpa_dec.route(q, k, v, D ** -0.5, m)
    assert y is not None and mx.array_equal(G._sdpa_dec(q, k, v, scale=D ** -0.5, mask=m), y)
    K, V = (mx.repeat(x.astype(mx.float32), H // KV, 1) for x in (k, v))
    ref = mx.softmax(mx.where(m, (q.astype(mx.float32) @ K.swapaxes(-1, -2)) * D ** -0.5, -mx.inf), -1) @ V
    assert float(mx.abs(y.astype(mx.float32) - ref).max()) < 1e-3


def test_attn_gqa_uses_the_routed_sdpa():
    import inspect
    src = inspect.getsource(G._GqaKern.sdpa)
    assert src.count("_sdpa_dec(") == 1 and "mx.fast.scaled_dot_product_attention(" in src       # the one masked decode / verify site; the causal prefill one stays stock


@pytest.mark.parametrize("T,window", [(9, 0), (16, 0), (32, 0), (16, 4100), (32, 4100)])
def test_few_causal_rows_take_the_split_k_kernel(T, window, monkeypatch):
    """causal / windowed rows 9 .. 32 without a mask argument run the split-K kernel and give the fp32 masked softmax"""
    from kyojin_core.backends.mlx_dense_ops import causal_sdpa
    mx.set_default_device(mx.gpu)                                  # tests/mlx/conftest.py pins mx.cpu and restores it
    if not sdpa_dec.nax_ok():
        pytest.skip("no NAX hardware")
    H, KV, D, S = 32, 2, 128, 4224
    q, k, v, _ = _qkv(T, S, H, KV, D)
    seen, real = [], sdpa_dec.sdpa_decode
    monkeypatch.setattr(sdpa_dec, "sdpa_decode", lambda q, *a, **kw: seen.append(q.shape[2]) or real(q, *a, **kw))
    y = causal_sdpa(q, k, v, D ** -0.5, window)
    assert sum(seen) == T
    qi, kj = mx.arange(S - T, S)[:, None], mx.arange(S)[None, :]
    m = kj <= qi
    if window:
        m = m & (kj > qi - window)
    K, V = (mx.repeat(x.astype(mx.float32), H // KV, 1) for x in (k, v))
    ref = mx.softmax(mx.where(m, (q.astype(mx.float32) @ K.swapaxes(-1, -2)) * D ** -0.5, -mx.inf), -1) @ V
    assert float(mx.abs(y.astype(mx.float32) - ref).max()) < 1e-3
