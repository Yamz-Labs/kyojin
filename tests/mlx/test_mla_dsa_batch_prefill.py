# SPDX-License-Identifier: MIT
"""Parity test for batched MLA-DSA prefill projections (rows > 1) in mlx_mla_dsa.py."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


def _make_cfg():
    return {
        "compress_ratios": [4, 4],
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
        "index_topk": 16,
        "candidate_source_layer_id": -1,
    }


def _make_weights(cfg, seed, *, counting=False):
    rng = np.random.default_rng(seed)
    D = 256
    q_rank = 128
    H = cfg["num_attention_heads"]
    HD = cfg["head_dim"]
    G = cfg["o_groups"]
    g_in = (H // G) * HD
    g_out = 128
    idx_h = cfg["index_n_heads"]
    idx_d = cfg["index_head_dim"]

    def arr(shape, scale=0.04, dtype=np.float16):
        return mx.array((rng.standard_normal(shape) * scale).astype(dtype))

    counts = {}

    def wrap(name, w):
        if not counting:
            return w

        def fn(x):
            counts[name] = counts.get(name, 0) + 1
            return x @ w.T

        return fn

    def o_a_fn(x):
        if counting:
            counts["o_a"] = counts.get("o_a", 0) + 1
        return mx.einsum("bgtf,gof->bgto", x, o_a_w)

    o_a_w = arr((G, g_out, g_in), scale=0.02)
    kw = dict(
        n_head=H,
        head_dim=HD,
        rope_dim=cfg["qk_rope_head_dim"],
        window=cfg["sliding_window"],
        ratio=4,
        eps=cfg["rms_norm_eps"],
        q_a=wrap("q_a", arr((q_rank, D))),
        q_a_norm=mx.ones((q_rank,), dtype=mx.float16),
        q_b=wrap("q_b", arr((H * HD, q_rank), scale=0.02)),
        kv=wrap("kv", arr((HD, D))),
        kv_a_norm=mx.ones((HD,), dtype=mx.float16),
        sinks=arr((H,), scale=0.1, dtype=np.float32),
        o_a=o_a_fn,
        o_b=wrap("o_b", arr((D, G * g_out), scale=0.02)),
        compressor_kv=wrap("compressor_kv", arr((HD, D), dtype=np.float32)),
        compressor_gate=wrap("compressor_gate", arr((HD, D), dtype=np.float32)),
        compressor_norm=mx.ones((HD,), dtype=mx.float16),
        indexer_k=arr((idx_d, HD)),
        indexer_k_norm=mx.ones((idx_d,), dtype=mx.float16),
        indexer_proj=wrap("indexer_proj", arr((idx_h, D))),
        indexer_q_b=wrap("indexer_q_b", arr((idx_h * idx_d, q_rank), scale=0.02)),
    )
    return kw, counts


def _make_lane_states(cfg):
    from kyojin_core.backends.mlx_mla_dsa import MlaDsaCache, MlaDsaState

    cache = MlaDsaCache(len(cfg["compress_ratios"]), cfg["compress_ratios"], cfg["sliding_window"])
    s0 = MlaDsaState.__new__(MlaDsaState)
    s0.spec = {"mla_dsa": cfg, "layer": 0}
    s0.layer = 0
    s0.n = 0
    s0.attn = None
    s0.cache = cache

    s1 = MlaDsaState.__new__(MlaDsaState)
    s1.spec = {"mla_dsa": cfg, "layer": 1}
    s1.layer = 1
    s1.n = 0
    s1.attn = None
    s1.cache = cache
    return s0, s1


def _assert_cache_close(c_bat, c_ref, label, atol=5e-2, rtol=5e-2):
    assert c_bat.offset == c_ref.offset, f"{label}: offset {c_bat.offset} != {c_ref.offset}"
    for li in range(c_ref.n_layers):
        wb, wr = c_bat.window[li], c_ref.window[li]
        if wr is None:
            assert wb is None, f"{label} L{li}: unexpected window"
        else:
            mx.eval(wb, wr)
            diff = float(mx.max(mx.abs(wb.astype(mx.float32) - wr.astype(mx.float32))).item())
            assert diff <= atol, f"{label} L{li} window max_diff={diff}"
        if c_ref.kv_state[li] is not None:
            mx.eval(c_bat.kv_state[li], c_ref.kv_state[li])
            diff = float(mx.max(mx.abs(c_bat.kv_state[li] - c_ref.kv_state[li])).item())
            assert diff <= atol, f"{label} L{li} kv_state max_diff={diff}"
        if c_ref.score_state[li] is not None:
            sb, sr = c_bat.score_state[li], c_ref.score_state[li]
            mx.eval(sb, sr)
            fin = mx.isfinite(sr)
            assert bool(mx.all(mx.isfinite(sb) == fin).item()), f"{label} L{li} score_state inf mismatch"
            if bool(mx.any(fin).item()):
                diff = float(mx.max(mx.where(fin, mx.abs(sb - sr), 0.0)).item())
                assert diff <= atol, f"{label} L{li} score_state max_diff={diff}"
        for attr in ("compress", "keys"):
            vb = getattr(c_bat, attr + "_view")(li)
            vr = getattr(c_ref, attr + "_view")(li)
            if vr is None:
                assert vb is None, f"{label} L{li} {attr}: unexpected"
            else:
                db = vb.dense() if hasattr(vb, "codes") else vb
                dr = vr.dense() if hasattr(vr, "codes") else vr
                mx.eval(db, dr)
                assert db.shape == dr.shape, f"{label} L{li} {attr} shape {db.shape} != {dr.shape}"
                diff = float(mx.max(mx.abs(db.astype(mx.float32) - dr.astype(mx.float32))).item())
                assert diff <= atol, f"{label} L{li} {attr} max_diff={diff}"


@pytest.mark.parametrize("N,R,seed", [(4, 8, 101), (2, 128, 202)])
def test_mla_dsa_batch_prefill_parity(N, R, seed):
    prev_dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        _run_parity(N, R, seed)
    finally:
        mx.set_default_device(prev_dev)


def _run_parity(N, R, seed):
    from kyojin_core.backends.mlx_mla_dsa import MlxAttnMlaDsa

    cfg = _make_cfg()
    be = MlxAttnMlaDsa()
    kw0_ref, _ = _make_weights(cfg, seed + 0, counting=False)
    kw1_ref, _ = _make_weights(cfg, seed + 1, counting=False)
    kw0_bat, cnt0 = _make_weights(cfg, seed + 0, counting=True)
    kw1_bat, cnt1 = _make_weights(cfg, seed + 1, counting=True)

    ref_lanes = [_make_lane_states(cfg) for _ in range(N)]
    bat_lanes = [_make_lane_states(cfg) for _ in range(N)]

    rng = np.random.default_rng(seed + 10)
    x_all = mx.array((rng.standard_normal((N * R, 256)) * 0.2).astype(np.float16))
    pos = mx.arange(N * R, dtype=mx.int32)

    # Layer 0 (source layer: kv_source + index_source)
    ref_y0 = mx.concatenate([be.attn_mla_dsa(x_all[i * R:(i + 1) * R], pos[i * R:(i + 1) * R], **kw0_ref, state=ref_lanes[i][0]) for i in range(N)], axis=0)
    bat_y0 = be.attn_mla_dsa_batch(x_all, pos, states=[ln[0] for ln in bat_lanes], rows=R, **kw0_bat)
    assert bat_y0 is not None

    # Layer 1 (shared/consumer layer)
    ref_y1 = mx.concatenate([be.attn_mla_dsa(x_all[i * R:(i + 1) * R], pos[i * R:(i + 1) * R], **kw1_ref, state=ref_lanes[i][1]) for i in range(N)], axis=0)
    bat_y1 = be.attn_mla_dsa_batch(x_all, pos, states=[ln[1] for ln in bat_lanes], rows=R, **kw1_bat)
    assert bat_y1 is not None

    mx.eval(ref_y0, bat_y0, ref_y1, bat_y1)
    diff0 = float(mx.max(mx.abs(bat_y0.astype(mx.float32) - ref_y0.astype(mx.float32))).item())
    diff1 = float(mx.max(mx.abs(bat_y1.astype(mx.float32) - ref_y1.astype(mx.float32))).item())
    assert diff0 <= 5e-2, f"N={N}, R={R} L0 output max_diff={diff0}"
    assert diff1 <= 5e-2, f"N={N}, R={R} L1 output max_diff={diff1}"

    # Verify each projection weight was read ONCE on source & consumer layers
    for name in ("q_a", "q_b", "kv", "o_a", "o_b", "compressor_kv", "compressor_gate", "indexer_q_b", "indexer_proj"):
        want = 0 if name.startswith("indexer_") and R // cfg["compress_ratios"][0] <= cfg["index_topk"] else 1       # every row selected: no scoring
        assert cnt0.get(name, 0) == want, f"N={N}, R={R} L0 projection {name} called {cnt0.get(name, 0)} times"
    for name in ("q_a", "q_b", "kv", "o_a", "o_b"):
        assert cnt1.get(name, 0) == 1, f"N={N}, R={R} L1 projection {name} called {cnt1.get(name, 0)} times"
    for name in ("compressor_kv", "compressor_gate", "indexer_q_b", "indexer_proj"):
        assert cnt1.get(name, 0) == 0, f"N={N}, R={R} L1 consumer projection {name} called {cnt1.get(name, 0)} times"

    # Verify per-lane state and caches match
    for i in range(N):
        assert bat_lanes[i][0].n == ref_lanes[i][0].n == R
        assert bat_lanes[i][1].n == ref_lanes[i][1].n == R
        _assert_cache_close(bat_lanes[i][0].cache, ref_lanes[i][0].cache, f"N={N},R={R},lane={i}")
