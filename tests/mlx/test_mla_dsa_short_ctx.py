# SPDX-License-Identifier: MIT
"""Parity tests for SP10 short-context MLA-DSA optimizations:
1. `_run_indexer` short-circuit when `n <= idx_topk` (and `n <= cand_topk_blocks * cand_block_size` on `is_cand_src`).
2. `DsaBlock._session_rows` batched `compressor_kv` / `compressor_gate` (1x instead of Nx) and skipped `indexer_q_b` / `indexer_proj` on short-ctx.
"""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


def _idx_layer(cand_src=False, uses_cand=False, topk=64, cand_topk_blocks=16, cand_block_size=8, ratio=4):
    rng = np.random.default_rng(7)
    w = {
        "indexer_q_b": mx.array((rng.standard_normal((32 * 128, 96)) * 0.1).astype(np.float16)),
        "indexer_proj": mx.array((rng.standard_normal((32, 192)) * 0.1).astype(np.float16)),
    }
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaAttn
    layer = object.__new__(_MlaDsaAttn)
    layer.__dict__.update(
        layer_idx=0,
        compress_ratio=ratio,
        is_kv_source=False,
        rope_dim=64,
        compress_theta=160000.0,
        yarn=(1.0, 32.0, 1.0, 0),
        idx_n_heads=32,
        idx_head_dim=128,
        w=w,
        idx_scale=(128 ** -0.5) * (32 ** -0.5),
        is_cand_src=cand_src,
        uses_cand=uses_cand,
        cand_topk_blocks=cand_topk_blocks,
        cand_block_size=cand_block_size,
        idx_topk=topk,
    )
    return layer


def _ref_run_indexer_decode(layer, x, qr, start_pos, cache):
    """Exact pre-SP10 decode indexer path using Metal score + select + candidate_mask."""
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import idx_score as IS, idx_topk as D, pf_idx_scores as DI

    end_pos = start_pos + 1
    n = end_pos // layer.compress_ratio
    cos, sin = mod._DSA.index_cos_sin(end_pos, layer.rope_dim, layer.compress_theta, layer.yarn)
    q = mod._apply_lin_fq8(qr, layer.w["indexer_q_b"]).reshape(1, 1, layer.idx_n_heads, layer.idx_head_dim)
    q = DI.fq4_rot(q, cos[start_pos:end_pos], sin[start_pos:end_pos], layer.rope_dim)
    weights = (mod._apply_lin(x, layer.w["indexer_proj"]) * layer.idx_scale).astype(q.dtype)
    nn = mx.array([n], dtype=mx.int32)
    cand = cache.candidates.reshape(-1) if (layer.uses_cand and cache.candidates is not None) else None
    sc = IS.score_rows(q.reshape(32, 128), weights.reshape(32), cache.index_k[0, :n], lens=n, t_max=n, cand=cand)[0]
    if layer.is_cand_src:
        cache.candidates = D.candidate_mask(sc, nn, n, layer.cand_topk_blocks, layer.cand_block_size).reshape(1, 1, n)
        cache.cand_ids = None
    return D.select(sc, nn, n, layer.idx_topk).reshape(1, 1, -1)


def _ref_run_indexer_prefill(layer, x, qr, start_pos, cache):
    """Exact pre-SP10 stock prefill indexer path (`_index_scores` + `_select_candidate_blocks` + argsort)."""
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.graph import mla_dsa as MD

    batch, seqlen = x.shape[0], x.shape[1]
    ratio, end_pos = layer.compress_ratio, start_pos + seqlen
    cos, sin = mod._DSA.index_cos_sin(end_pos, layer.rope_dim, layer.compress_theta, layer.yarn)
    positions = mx.arange(start_pos, end_pos)
    q = mod._apply_lin_fq8(qr, layer.w["indexer_q_b"]).reshape(batch, seqlen, layer.idx_n_heads, layer.idx_head_dim)
    q = mod._DSA.fq4_keys(mod._apply_index_rotary(q, cos[positions][None, :, None, :], sin[positions][None, :, None, :], layer.rope_dim))
    index_k = cache.index_k[:batch, :end_pos // ratio]
    weights = mod._apply_lin(x, layer.w["indexer_proj"]) * layer.idx_scale
    compress_lens = (mx.arange(start_pos + 1, end_pos + 1) // ratio)[:, None]
    scores = MD.index_scores(mod._DSA, q, index_k, weights, compress_lens, cache.candidates if layer.uses_cand else None)
    if layer.is_cand_src:
        cache.candidates = MD.select_candidate_blocks(mod._DSA, scores, compress_lens, layer.cand_topk_blocks, layer.cand_block_size)
    topk = min(layer.idx_topk, end_pos // ratio)
    idxs = mx.sort(mx.argsort(-scores, axis=-1)[..., :topk], axis=-1).astype(mx.int32)
    return mx.where(idxs < compress_lens, idxs, -1).astype(mx.int32)


@pytest.mark.parametrize("start_pos,cand_src", [(3, False), (3, True), (127, False), (127, True), (255, False), (255, True)])
def test_run_indexer_decode_short_ctx_bit_exact(monkeypatch, start_pos, cand_src):
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import idx_score as IS, idx_topk as D

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(100 + start_pos)
        keys = mx.array((rng.standard_normal((1, 128, 128)) * 0.2).astype(np.float16))
        x = mx.array((rng.standard_normal((1, 1, 192)) * 0.2).astype(np.float16))
        qr = mx.array((rng.standard_normal((1, 1, 96)) * 0.2).astype(np.float16))
        layer = _idx_layer(cand_src=cand_src, uses_cand=False, topk=64, cand_topk_blocks=16, cand_block_size=8, ratio=4)

        c_ref = SimpleNamespace(index_k=keys, candidates=None, cand_ids=None)
        ref = _ref_run_indexer_decode(layer, x, qr, start_pos, c_ref)

        # Ensure score_rows / select / candidate_mask are NOT called on the short-circuit path
        called = []
        monkeypatch.setattr(IS, "score_rows", lambda *a, **k: called.append("score_rows"))
        monkeypatch.setattr(D, "select", lambda *a, **k: called.append("select"))
        monkeypatch.setattr(D, "candidate_mask", lambda *a, **k: called.append("candidate_mask"))

        c_got = SimpleNamespace(index_k=keys, candidates=None, cand_ids=None)
        got = mod._MlaDsaAttn._run_indexer(layer, x, qr, None, start_pos, c_got)
        mx.eval(ref, got)
        if cand_src:
            mx.eval(c_ref.candidates, c_got.candidates)

        assert not called, f"short-circuit unexpectedly called {called}"
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert np.array_equal(np.array(got), np.array(ref)), f"start_pos={start_pos} idx mismatch"
        if cand_src:
            assert c_got.cand_ids is None
            assert c_got.candidates.shape == c_ref.candidates.shape
            assert c_got.candidates.dtype == c_ref.candidates.dtype
            assert np.array_equal(np.array(c_got.candidates), np.array(c_ref.candidates))
    finally:
        mx.set_default_device(prev_dev)


def test_run_indexer_decode_cand_src_still_masks_when_n_gt_cand_budget(monkeypatch):
    """When n <= idx_topk but n > cand_topk_blocks * cand_block_size, must NOT skip candidate mask."""
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import idx_topk as D

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(42)
        keys = mx.array((rng.standard_normal((1, 128, 128)) * 0.2).astype(np.float16))
        x = mx.array((rng.standard_normal((1, 1, 192)) * 0.2).astype(np.float16))
        qr = mx.array((rng.standard_normal((1, 1, 96)) * 0.2).astype(np.float16))
        # n = 32 <= topk(64), but n = 32 > cand_topk_blocks(2) * 8 = 16
        layer = _idx_layer(cand_src=True, topk=64, cand_topk_blocks=2, cand_block_size=8, ratio=4)
        called = []
        orig_cm = D.candidate_mask
        monkeypatch.setattr(D, "candidate_mask", lambda *a, **k: called.append("cm") or orig_cm(*a, **k))

        c_got = SimpleNamespace(index_k=keys, candidates=None, cand_ids=None)
        got = mod._MlaDsaAttn._run_indexer(layer, x, qr, None, 127, c_got)
        mx.eval(got, c_got.candidates)
        assert called == ["cm"], "candidate_mask must run when n > cand_topk_blocks * cand_block_size"
        assert c_got.candidates.shape == (1, 1, 32)
        assert int(mx.sum(c_got.candidates.astype(mx.int32)).item()) == 16
    finally:
        mx.set_default_device(prev_dev)


@pytest.mark.parametrize("start_pos,seqlen,cand_src", [(0, 128, False), (0, 128, True), (0, 16, True), (12, 32, True)])
def test_run_indexer_prefill_short_ctx_bit_exact(monkeypatch, start_pos, seqlen, cand_src):
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import pf_idx_scores as DI

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(200 + start_pos + seqlen)
        keys = mx.array((rng.standard_normal((1, 128, 128)) * 0.2).astype(np.float16))
        x = mx.array((rng.standard_normal((1, seqlen, 192)) * 0.2).astype(np.float16))
        qr = mx.array((rng.standard_normal((1, seqlen, 96)) * 0.2).astype(np.float16))
        layer = _idx_layer(cand_src=cand_src, uses_cand=False, topk=64, cand_topk_blocks=16, cand_block_size=8, ratio=4)

        c_ref = SimpleNamespace(index_k=keys, candidates=None, cand_ids=None)
        ref = _ref_run_indexer_prefill(layer, x, qr, start_pos, c_ref)

        called = []
        monkeypatch.setattr(DI, "fq4_rot", lambda *a, **k: called.append("fq4_rot"))
        monkeypatch.setattr(DI, "scores_range", lambda *a, **k: called.append("scores_range"))

        c_got = SimpleNamespace(index_k=keys, candidates=None, cand_ids=None)
        got = mod._MlaDsaAttn._run_indexer(layer, x, qr, None, start_pos, c_got)
        mx.eval(ref, got)
        if cand_src:
            mx.eval(c_ref.candidates, c_got.candidates)

        assert not called, f"short-circuit unexpectedly called {called}"
        assert got.shape == ref.shape and got.dtype == ref.dtype
        assert np.array_equal(np.array(got), np.array(ref)), f"prefill ({start_pos},{seqlen}) idx mismatch"
        if cand_src:
            assert c_got.cand_ids is None
            assert c_got.candidates.shape == c_ref.candidates.shape
            assert c_got.candidates.dtype == c_ref.candidates.dtype
            assert np.array_equal(np.array(c_got.candidates), np.array(c_ref.candidates))
    finally:
        mx.set_default_device(prev_dev)


def test_batch_decode_rows_batches_compressor_and_skips_short_indexer():
    """In `DsaBlock._session_rows` (rows==1, N=8), `compressor_kv`/`compressor_gate` are called once (not 8x),
    and `indexer_q_b`/`indexer_proj` are called 0x when all sessions have `n <= idx_topk`."""
    from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache, MlaDsaState, MlxAttnMlaDsa

    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        cfg = {
            "compress_ratios": [4],
            "kv_source_layer_ids": [0],
            "index_source_layer_ids": [0],
            "num_attention_heads": 16,
            "head_dim": 512,
            "o_groups": 4,
            "sliding_window": 128,
            "qk_rope_head_dim": 64,
            "rms_norm_eps": 1e-6,
            "compress_rope_theta": 10000.0,
            "rope_theta": 10000.0,
            "rope_scaling": None,
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 64,
            "candidate_source_layer_id": -1,
        }
        rng = np.random.default_rng(303)
        D, q_rank, H, HD, G, g_out = 256, 128, 16, 512, 4, 128
        g_in = (H // G) * HD
        idx_h, idx_d = 32, 128

        def arr(shape, scale=0.04, dtype=np.float16):
            return mx.array((rng.standard_normal(shape) * scale).astype(dtype))

        counts = {}

        def wrap(name, w):
            def fn(x):
                counts[name] = counts.get(name, 0) + 1
                return x @ w.T
            return fn

        o_a_w = arr((G, g_out, g_in), scale=0.02)

        def o_a_fn(x):
            return mx.einsum("bgtf,gof->bgto", x, o_a_w)

        def make_kw(counting):
            w_ckv = arr((HD, D), dtype=np.float32)
            w_cgt = arr((HD, D), dtype=np.float32)
            w_iqb = arr((idx_h * idx_d, q_rank), scale=0.02)
            w_ipj = arr((idx_h, D))
            return dict(
                n_head=H, head_dim=HD, rope_dim=64, window=128, ratio=4, eps=1e-6,
                q_a=arr((q_rank, D)), q_a_norm=mx.ones((q_rank,), dtype=mx.float16),
                q_b=arr((H * HD, q_rank), scale=0.02), kv=arr((HD, D)),
                kv_a_norm=mx.ones((HD,), dtype=mx.float16),
                sinks=arr((H,), scale=0.1, dtype=np.float32),
                o_a=o_a_fn, o_b=arr((D, G * g_out), scale=0.02),
                compressor_kv=wrap("compressor_kv", w_ckv) if counting else w_ckv,
                compressor_gate=wrap("compressor_gate", w_cgt) if counting else w_cgt,
                compressor_norm=mx.ones((HD,), dtype=mx.float16),
                indexer_k=arr((idx_d, HD)), indexer_k_norm=mx.ones((idx_d,), dtype=mx.float16),
                indexer_proj=wrap("indexer_proj", w_ipj) if counting else w_ipj,
                indexer_q_b=wrap("indexer_q_b", w_iqb) if counting else w_iqb,
            )

        kw_ref = make_kw(False)
        kw_bat = dict(kw_ref)
        kw_bat["compressor_kv"] = wrap("compressor_kv", kw_ref["compressor_kv"])
        kw_bat["compressor_gate"] = wrap("compressor_gate", kw_ref["compressor_gate"])
        kw_bat["indexer_proj"] = wrap("indexer_proj", kw_ref["indexer_proj"])
        kw_bat["indexer_q_b"] = wrap("indexer_q_b", kw_ref["indexer_q_b"])

        def make_state():
            st = MlaDsaState.__new__(MlaDsaState)
            st.spec = {"mla_dsa": cfg, "layer": 0}
            st.layer = 0
            st.n = 0
            st.attn = None
            st.cache = MlaDsaCache(1, [4], 128)
            return st

        N = 8
        be = MlxAttnMlaDsa()
        ref_states = [make_state() for _ in range(N)]
        bat_states = [make_state() for _ in range(N)]

        # Prefill 16 tokens per session (n = 4 <= idx_topk=64)
        xp = mx.array((rng.standard_normal((16, D)) * 0.2).astype(np.float16))
        pp = mx.arange(16, dtype=mx.int32)
        for i in range(N):
            be.attn_mla_dsa(xp, pp, **kw_ref, state=ref_states[i])
            be.attn_mla_dsa(xp, pp, **kw_bat, state=bat_states[i])

        counts.clear()
        xd = mx.array((rng.standard_normal((N, D)) * 0.2).astype(np.float16))
        pd = mx.full((N,), 16, dtype=mx.int32)
        ref_y = mx.concatenate([be.attn_mla_dsa(xd[i:i + 1], pd[i:i + 1], **kw_ref, state=ref_states[i]) for i in range(N)], axis=0)
        bat_y = be.attn_mla_dsa_batch(xd, pd, states=bat_states, rows=1, **kw_bat)
        mx.eval(ref_y, bat_y)

        assert counts.get("compressor_kv", 0) == 1, f"compressor_kv called {counts.get('compressor_kv', 0)}x"
        assert counts.get("compressor_gate", 0) == 1, f"compressor_gate called {counts.get('compressor_gate', 0)}x"
        assert counts.get("indexer_q_b", 0) == 0, f"indexer_q_b called {counts.get('indexer_q_b', 0)}x"
        assert counts.get("indexer_proj", 0) == 0, f"indexer_proj called {counts.get('indexer_proj', 0)}x"

        max_diff = float(mx.max(mx.abs(bat_y.astype(mx.float32) - ref_y.astype(mx.float32))).item())
        assert max_diff <= 1e-2, f"batched decode rows max_diff={max_diff}"
    finally:
        mx.set_default_device(prev_dev)
