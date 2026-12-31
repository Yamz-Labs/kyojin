# SPDX-License-Identifier: MIT
"""Wiring test for O(1) pooled KV/indexer kernels inside kyojin_core/backends/mlx_mla_dsa.py.
Verifies that at nj = 16 and nj = 32:
  1. score_waiting executes 1 single scores_pooled launch (0 chunked fallback) and matches the per-session launches bit-exactly (dense & packed fp4, masked & unmasked).
  2. DsaBlock._session_rows executes 1 single kv_ring_pooled + 1 single attend_pooled launch (0 chunked fallback) and matches the chunked SESS_MAX=11 path bit-exactly (dense & fp4 e4m3/b16)."""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)


def _make_idx_reqs(S: int, packed: bool, masked: bool, seed: int):
    from kyojin_core.backends import mlx_mla_dsa as M
    from kyojin_core.ext.mlx import fp4pack
    from kyojin_core.graph.mla_dsa_rows import WaitingRow

    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    topk = 64
    is_cand_src = not masked
    attn = SimpleNamespace(idx_topk=topk, is_cand_src=is_cand_src, cand_topk_blocks=16, cand_block_size=8)
    reqs_pool, reqs_chunk = [], []
    for r in range(S):
        n = int(rng.integers(topk + 8, 512))
        cap = n + int(rng.integers(0, 32))
        q = f16(32, 128)
        w = f16(32)
        k_dense = f16(cap, 128)
        if packed:
            c, sc = fp4pack.pack(k_dense, 32, False)
            keys = SimpleNamespace(codes=c[None], scales=sc[None], n=n)
        else:
            keys = k_dense[:n]
        cand = mx.array(np.repeat(rng.random(-(-n // 8)) < 0.7, 8)[:n]) if masked else None
        c1 = SimpleNamespace(topk_idxs=None, candidates=None)
        c2 = SimpleNamespace(topk_idxs=None, candidates=None)
        r1, r2 = (WaitingRow(M._DecodeRow(attn, q, keys, w, None, n), c, cand) for c in (c1, c2))
        c1.topk_idxs = r1
        c2.topk_idxs = r2
        reqs_pool.append(r1)
        reqs_chunk.append(r2)
    return reqs_pool, reqs_chunk


@pytest.mark.parametrize("S", [16, 32])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_idx_req_resolve_uses_single_scores_pooled(monkeypatch, S, packed, masked):
    from kyojin_core.backends.mlx_mla_dsa import _DSA
    from kyojin_core.ext.mlx import idx_score as IS
    from kyojin_core.graph.mla_dsa_rows import score_waiting

    reqs_pool, reqs_chunk = _make_idx_reqs(S, packed, masked, seed=1000 + S * 7 + packed * 3 + masked)

    # Reference: launches of at most index_sessions sessions
    for c0 in range(0, S, _DSA.index_sessions):
        score_waiting(_DSA, reqs_chunk[c0:c0 + _DSA.index_sessions])

    calls = {"pooled": 0, "chunked": 0}
    orig_pooled, orig_rows = IS.scores_pooled, IS.score_rows

    def _spy_pooled(*args, **kwargs):
        calls["pooled"] += 1
        return orig_pooled(*args, **kwargs)

    def _spy_rows(*args, **kwargs):
        calls["chunked"] += 1
        return orig_rows(*args, **kwargs)

    monkeypatch.setattr(IS, "scores_pooled", _spy_pooled)
    monkeypatch.setattr(IS, "score_rows", _spy_rows)

    score_waiting(_DSA, reqs_pool)
    assert calls["pooled"] == 1, f"expected 1 scores_pooled launch, got {calls}"
    assert calls["chunked"] == 0, f"expected 0 chunked fallback launches, got {calls}"

    mx.eval([r.ids for r in reqs_pool + reqs_chunk])
    for i, (rp, rc) in enumerate(zip(reqs_pool, reqs_chunk)):
        assert np.array_equal(np.array(rp.ids), np.array(rc.ids)), f"idx mismatch at session {i}"
        if not masked:
            assert np.array_equal(np.array(rp.cache.candidates), np.array(rc.cache.candidates)), f"cand mismatch at session {i}"


def _make_joined_states(S: int, fp4: bool, seed: int):
    from kyojin_core.ext.mlx import fuse_attn as fa, fp4pack

    rng = np.random.default_rng(seed)
    H, D, W, RD, K = 16, 512, 128, 64, 64
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))

    class _FakeRope:
        def __init__(self):
            self.dims = RD
            self._kfa_key = f"fake_{seed}"
            ang = rng.standard_normal(RD // 2).astype(np.float32)
            self._rt = mx.array(np.stack([np.cos(ang), np.sin(ang)], 1).reshape(-1))
            self._it = mx.array(np.stack([np.cos(-ang), np.sin(-ang)], 1).reshape(-1))

    rope = _FakeRope()
    orig_rt = fa.rope_tables

    def _fake_rt(r, p):
        if r is rope:
            return r._rt, r._it
        return orig_rt(r, p)

    # Dummy projections (x dim = 64 -> q_a/q_b/kv/o_a/o_b)
    q_a_w = f16(64, 64)
    q_b_w = f16(64, H * D)
    kv_w = f16(64, D)
    q_a_n = mx.ones((64,), dtype=mx.float16)
    kv_a_n = mx.ones((D,), dtype=mx.float16)
    sinks = mx.array(rng.standard_normal(H).astype(np.float32))

    class _FakeAttn:
        def __init__(self):
            self.layer_idx = 0
            self.compress_ratio = 4
            self.is_kv_source = False
            self.is_index_source = False
            self.is_cand_src = False
            self.uses_cand = False
            self.n_heads = H
            self.head_dim = D
            self.o_groups = 1
            self.scale = 0.0441941738
            self.eps = 1e-5
            self.rope = rope
            self._comp32 = None
            self.w = {
                "q_a": lambda x: mx.matmul(x, q_a_w),
                "q_b": lambda x: mx.matmul(x, q_b_w),
                "kv": lambda x: mx.matmul(x, kv_w),
                "q_a_norm": q_a_n,
                "kv_a_norm": kv_a_n,
                "sinks": sinks,
                "o_a": lambda z: z.reshape(z.shape[0], z.shape[2], 1, -1),
                "o_b": lambda z: z[..., :64],
            }

        def step_inputs(self, x, qr, q_raw, cache, comp_res, join=False, **pre):
            return (cache.window[0], cache.pool[0], cache.idx_fixed), None

    attn = _FakeAttn()
    states_pool, states_chunk = [], []
    for r in range(S):
        n = int(rng.integers(K, 3 * K + 13))
        pos = int(rng.integers(0, W - 1)) if r % 3 == 0 else int(rng.integers(W, 9000))
        ring = f16(1, W, D)
        pool_arr = f16(1, n, D)
        idx = mx.array(np.sort(rng.choice(n, K, replace=False)).astype(np.int32))
        if fp4:
            c, sc = fp4pack.pack(pool_arr.reshape(n, D), 16, True)
            pv = SimpleNamespace(codes=c, scales=sc, block=16, e4m3=True, n=n)
            pool_obj = pv
        else:
            pool_obj = pool_arr
        c1, c2 = (SimpleNamespace(window={0: ring}, pool={0: pool_obj}, idx_fixed=idx, offset=pos) for _ in range(2))
        for c in (c1, c2):                                   # a row call leaves the ring behind its last row (graph/mla_dsa_state.put_rings)
            c.put_rings = lambda i, rings, window=c.window: window.__setitem__(i, rings[-1:])
        states_pool.append(SimpleNamespace(attn=attn, cache=c1, n=pos))
        states_chunk.append(SimpleNamespace(attn=attn, cache=c2, n=pos))

    x = f16(S, 64)
    return attn, x, states_pool, states_chunk, _fake_rt


@pytest.mark.parametrize("S", [16, 32])
@pytest.mark.parametrize("fp4", [False, True])
def test_session_rows_use_single_pooled_kv_and_attend(monkeypatch, S, fp4):
    from kyojin_core.backends import mlx_mla_dsa as M
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as DA

    attn, x, states_pool, states_chunk, fake_rt = _make_joined_states(S, fp4, seed=2000 + S * 13 + fp4)
    monkeypatch.setattr(fa, "rope_tables", fake_rt)

    inst = object.__new__(M.MlxAttnMlaDsa)

    # Pooled path with launch counters
    calls = {"kv_pooled": 0, "attn_pooled": 0, "kv_sess": 0, "attn_sess": 0}
    orig_kvp = fa.kv_ring_pooled
    orig_ap = DA.attend_pooled
    orig_kvs = fa.kv_ring_sessions
    orig_as = DA.attend_sessions

    def _spy_kvp(*a, **kw):
        calls["kv_pooled"] += 1
        return orig_kvp(*a, **kw)

    def _spy_ap(*a, **kw):
        calls["attn_pooled"] += 1
        return orig_ap(*a, **kw)

    def _spy_kvs(*a, **kw):
        calls["kv_sess"] += 1
        return orig_kvs(*a, **kw)

    def _spy_as(*a, **kw):
        calls["attn_sess"] += 1
        return orig_as(*a, **kw)

    monkeypatch.setattr(fa, "kv_ring_pooled", _spy_kvp)
    monkeypatch.setattr(DA, "attend_pooled", _spy_ap)
    monkeypatch.setattr(fa, "kv_ring_sessions", _spy_kvs)
    monkeypatch.setattr(DA, "attend_sessions", _spy_as)

    out_pool = inst._session_rows(x, x, states_pool, 1)
    assert calls["kv_pooled"] == 1, f"expected 1 kv_ring_pooled launch, got {calls}"
    assert calls["attn_pooled"] == 1, f"expected 1 attend_pooled launch, got {calls}"
    assert calls["kv_sess"] == 0, f"expected 0 kv_ring_sessions fallback launches, got {calls}"
    assert calls["attn_sess"] == 0, f"expected 0 attend_sessions fallback launches, got {calls}"

    # Reference: launches of at most attend_sessions sessions (no concatenated pool allowed)
    monkeypatch.setattr(M.MlxDsaOps, "pool_rows_max", 0)
    out_chunk = inst._session_rows(x, x, states_chunk, 1)
    assert calls["kv_sess"] == -(-S // M._DSA.attend_sessions)
    assert calls["attn_sess"] == -(-S // M._DSA.attend_sessions)

    mx.eval(out_pool, out_chunk)
    assert np.array_equal(np.array(out_pool).view(np.uint16), np.array(out_chunk).view(np.uint16)), (
        f"output mismatch max_diff={np.max(np.abs(np.array(out_pool) - np.array(out_chunk)))}"
    )
    for i, (sp, sc) in enumerate(zip(states_pool, states_chunk)):
        wp = np.array(sp.cache.window[0]).view(np.uint16)
        wc = np.array(sc.cache.window[0]).view(np.uint16)
        assert np.array_equal(wp, wc), f"window ring mismatch at session {i}"
