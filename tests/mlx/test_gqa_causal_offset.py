"""Prompt chunks at an offset (off > 0) of a full causal GQA attention take MLX's fused causal SDPA (mask "causal", bottom-right aligned)
instead of a bool [T, S] mask: same rows as the fp32 masked reference, on the three KV stores (growing in-place buffer, growing concat,
fixed capacity), hd 128 and 256; and the backend's attn_sdpa at T < S."""
import contextlib

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_gqa_gdn import GqaGdnBlocks  # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV, MlaKV  # noqa: E402


def _rows(T, H, KVH, HD, seed):
    r = np.random.default_rng(seed)
    f = lambda n: mx.array(r.standard_normal((T, n)).astype(np.float32)).astype(mx.bfloat16)  # noqa: E731
    return f(H * HD), f(KVH * HD), f(KVH * HD)


@contextlib.contextmanager
def _without(obj, name):
    """reference arm: the feature `name` of `obj` is absent (the code takes its generic path)"""
    saved = getattr(obj, name)
    delattr(obj, name)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def _run(kind, chunks, H, KVH, HD, sdpa, window=0):
    with contextlib.ExitStack() as es:
        if not sdpa:
            es.enter_context(_without(mx.fast, "scaled_dot_product_attention"))
        if kind == "concat":
            es.enter_context(_without(MlaKV, "gqa_write"))              # no in-place rows hook: the per-call concat store
        be = GqaGdnBlocks()
        st = FixedMlaKV(512, {"kind": "kv"}) if kind == "fixed" else MlaKV({"kind": "kv", "n_kv": KVH, "head_dim": HD})
        outs, p0 = [], 0
        for i, T in enumerate(chunks):
            q, k, v = _rows(T, H, KVH, HD, seed=i)
            pos = mx.arange(p0, p0 + T, dtype=mx.int32)
            outs.append(be.attn_gqa(q, k, v, pos, n_head=H, n_kv=KVH, head_dim=HD, window=window, state=st).astype(mx.float32))
            mx.eval(outs[-1])
            p0 += T
        return outs


@pytest.mark.parametrize("kind", ["kvbuf", "concat", "fixed"])
@pytest.mark.parametrize("HD", [128, 256])
def test_offset_chunk_causal_matches_reference(kind, HD):
    with mx.stream(mx.gpu):
        H, KVH = 6, 2
        chunks = [40, 75, 33]                      # chunks 2 and 3 start at off 40 / 115 (T > 8: the "causal" path)
        got = _run(kind, chunks, H, KVH, HD, sdpa=True)
        ref = _run(kind, chunks, H, KVH, HD, sdpa=False)
        for g, r in zip(got, ref):
            err = float(mx.max(mx.abs(g - r)))
            assert err <= 3e-2 * max(float(mx.max(mx.abs(r))), 1.0), err


def test_attn_sdpa_offset_causal():
    from kyojin_core.backends.mlx import MLXBackend
    with mx.stream(mx.gpu):
        mx.random.seed(3)
        H, T, S, D = 4, 50, 130, 128
        q = mx.random.normal((1, H, T, D)).astype(mx.bfloat16)
        k = mx.random.normal((1, H, S, D)).astype(mx.bfloat16)
        v = mx.random.normal((1, H, S, D)).astype(mx.bfloat16)
        out = MLXBackend.attn_sdpa(None, q, k, v, scale=D ** -0.5, causal=True)
        vis = mx.arange(S)[None, :] <= mx.arange(S - T, S)[:, None]
        sc = (q.astype(mx.float32) @ k.astype(mx.float32).swapaxes(-1, -2)) * D ** -0.5
        ref = mx.softmax(mx.where(vis, sc, -mx.inf), axis=-1) @ v.astype(mx.float32)
        assert float(mx.max(mx.abs(out.astype(mx.float32) - ref))) < 3e-2


def test_qsa_dense_allow_wider_than_the_kv_live_bound_is_clamped():
    """qwen4 verify rows (T 2..8) below n = 4096: the fixed QSA indexer keeps its configured cap (live bucket 4096) while the grown
    KV state holds cap_bucket(n) = 1024 rows -> the allow mask is 4096 columns wide against 1024 keys: the broadcast raised. The mask
    is clamped to the keys the attention reads (columns >= S are all False: qe <= S) and the result is the mask sliced by hand."""
    from kyojin_core.backends.mlx_hc_qsa_ple import DenseAllow
    with mx.stream(mx.gpu):
        H, KVH, HD, S_wide = 4, 2, 64, 4096
        q, k, v = _rows(2, H, KVH, HD, seed=7)
        pos = mx.array([18, 19], dtype=mx.int32)
        j = mx.arange(S_wide, dtype=mx.int32)[None, :]
        mask = j <= pos[:, None]                                   # [2, S_wide] causal over the wide bound
        outs = []
        for m in (mask, mask[:, :1024]):
            st = FixedMlaKV(1024, {"kind": "kv"})
            o = GqaGdnBlocks().attn_gqa(q, k, v, pos, DenseAllow(m), n_head=H, n_kv=KVH, head_dim=HD, window=0, state=st)
            mx.eval(o)
            outs.append(np.array(o.astype(mx.float32)))
        assert np.array_equal(outs[0], outs[1])                    # same mask -> same kernel call, bit-identical


@pytest.mark.parametrize("kind", ["kvbuf", "concat", "fixed"])
def test_window_prompt_chunks_slice_keys_matches_full_mask(kind):
    """sliding-window prompt chunks (T > 8) attend over keys [off - window + 1, S) only; same rows as the fp32 full-mask reference"""
    with mx.stream(mx.gpu):
        H, KVH, HD, W = 6, 2, 128, 48
        chunks = [40, 75, 33, 60]                  # off 0 / 40 / 115 / 148: windows cut at 0, 0, 68, 101
        got = _run(kind, chunks, H, KVH, HD, sdpa=True, window=W)
        ref = _run(kind, chunks, H, KVH, HD, sdpa=False, window=W)
        for g, r in zip(got, ref):
            err = float(mx.max(mx.abs(g - r)))
            assert err <= 3e-2 * max(float(mx.max(mx.abs(r))), 1.0), err


@pytest.mark.parametrize("kind", ["kvbuf", "concat", "fixed"])
@pytest.mark.parametrize("H,KVH,HD,window", [(6, 2, 128, 50), (8, 1, 64, 17), (4, 4, 256, 100), (6, 3, 96, 33)])
def test_window_chunks_match_reference_without_a_mask(kind, H, KVH, HD, window, monkeypatch):
    """sliding-window prompt chunks (window shorter than, near and longer than a chunk) run the window argument of the fused kernel: no masked launch,
    the rows of the fp32 masked reference"""
    from kyojin_core.backends import mlx_dense_ops as DD, mlx_gqa_gdn as GG
    if not DD._window_arg():
        pytest.skip("this MLX has no window argument")
    chunks = [40, 200, 33]
    with mx.stream(mx.gpu):
        ref = _run(kind, chunks, H, KVH, HD, sdpa=False, window=window)
        monkeypatch.setattr(GG, "_sdpa_dec", lambda *a, **k: pytest.fail("masked launch"))
        got = _run(kind, chunks, H, KVH, HD, sdpa=True, window=window)
        for g, r in zip(got, ref):
            err = float(mx.max(mx.abs(g - r)))
            assert err <= 2e-2 * max(float(mx.max(mx.abs(r))), 1.0), err


@pytest.mark.parametrize("dt", [mx.float16, mx.bfloat16, mx.float32])
def test_causal_sdpa_window_is_the_masked_sdpa(dt):
    """the window argument sees the keys of the mask, on every float type, at a chunk of many tiles"""
    from kyojin_core.backends.mlx_dense_ops import _window_arg, causal_sdpa
    if not _window_arg():
        pytest.skip("this MLX has no window_size argument (causal_sdpa answers None, the caller builds the mask)")
    with mx.stream(mx.gpu):
        mx.random.seed(1)
        T, S, W = 700, 1100, 257
        q, k, v = ((mx.random.normal((1, h, n, 128)) * 0.7).astype(dt) for h, n in ((8, T), (2, S), (2, S)))
        qi, kj = mx.arange(S - T, S)[:, None], mx.arange(S)[None]
        m = (kj <= qi) & (qi - kj < W)
        y, r = (x.astype(mx.float32) for x in (causal_sdpa(q, k, v, 128 ** -0.5, W), mx.fast.scaled_dot_product_attention(q, k, v, scale=128 ** -0.5, mask=m)))
        assert float(mx.abs(y - r).max()) <= (4e-3 if dt == mx.bfloat16 else 5e-4)
