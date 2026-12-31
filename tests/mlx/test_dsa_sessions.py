# SPDX-License-Identifier: MIT
"""Batched DSA decode kernels of S sessions (fuse_attn.kv_ring_sessions, dsa_attend.attend_sessions): row r is bit-identical to the one-session kernels
(fuse_attn.kv_ring, dsa_attend.attend) run on session r alone. Sessions differ in position (inside and past the window), pool length and top-k list."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

H, D, W, RD = 16, 512, 128, 64


def _sessions(S, K, seed):
    from kyojin_core.ext.mlx import fuse_attn as fa
    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    out = []
    for r in range(S):
        n = int(rng.integers(K, 4 * K + 7))
        pos = int(rng.integers(0, W - 1)) if r % 3 == 0 else int(rng.integers(W, 9000))
        idx = np.sort(rng.choice(n, K, replace=False)).astype(np.int32)
        idx[rng.random(K) < 0.1] = -1                                         # padded / masked entries of the top-k list
        ang = rng.standard_normal(RD // 2).astype(np.float32)
        rt = np.stack([np.cos(ang), np.sin(ang)], 1).reshape(-1)
        it = np.stack([np.cos(-ang), np.sin(-ang)], 1).reshape(-1)
        out.append(dict(q=f16(1, 1, H * D), kv=f16(1, 1, D), ring=f16(1, W, D), pool=f16(1, n, D), idx=mx.array(idx),
                        rt=mx.array(rt), it=mx.array(it), pos=fa.pos_array(pos)))
    return out


@pytest.mark.parametrize("S,K", [(2, 40), (5, 512), (8, 72), (11, 72)])
def test_sessions_bitwise_vs_one_session_kernels(S, K):
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as DA
    ss = _sessions(S, K, 7 * S + K)
    sink = mx.array(np.random.default_rng(0).standard_normal(H).astype(np.float32))
    trunc = fa.tensor_unit_trunc()
    rings1 = [fa.kv_ring(s["kv"], s["ring"], s["rt"], s["pos"], RD) for s in ss]
    outs1 = [DA.attend(s["q"], r, s["pool"], s["idx"], sink, s["rt"], s["it"], s["pos"], H, RD, 0.0441941738, trunc) for s, r in zip(ss, rings1)]
    rt_all = mx.stack([s["rt"] for s in ss])
    it_all = mx.stack([s["it"] for s in ss])
    pos_all = mx.concatenate([s["pos"] for s in ss])
    ringsS = fa.kv_ring_sessions(mx.concatenate([s["kv"].reshape(1, D) for s in ss]), [s["ring"] for s in ss], rt_all, pos_all, RD)
    outS = DA.attend_sessions(mx.concatenate([s["q"].reshape(1, H * D) for s in ss]), ringsS, [s["pool"] for s in ss], [s["idx"] for s in ss],
                              sink, rt_all, it_all, pos_all, H, RD, 0.0441941738, trunc)
    mx.eval(rings1, outs1, ringsS, outS)
    for r in range(S):
        assert np.array_equal(np.array(ringsS[r]).view(np.uint16), np.array(rings1[r][0]).view(np.uint16)), f"ring of session {r}"
        assert np.array_equal(np.array(outS[r]).view(np.uint16), np.array(outs1[r].reshape(H, D)).view(np.uint16)), f"attend of session {r}"


@pytest.mark.parametrize("S,masked", [(2, False), (5, True), (8, False), (8, True), (9, False), (9, True)])
def test_indexer_sessions_bitwise_vs_one_row_kernels(S, masked):
    from kyojin_core.ext.mlx import idx_topk as D, idx_score as IS
    rng = np.random.default_rng(11 * S + masked)
    topk = 64
    ns = tuple(int(rng.integers(topk + 1, 3000)) for _ in range(S))
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    qs, ws = f16(S, 32, 128), f16(S, 32)
    keys = [f16(n + int(rng.integers(0, 40)), 128) for n in ns]                     # key buffers longer than n (capacity), as the cache's
    cands = [mx.array(np.repeat(rng.random(-(-n // 8)) < 0.7, 8)[:n]) for n in ns] if masked else None
    lens = mx.array(list(ns), dtype=mx.int32)
    sc, TM = IS.scores_sessions(qs, ws, keys, lens, ns, cands)
    sel = D.select_sessions(sc, TM, lens, S, topk)
    cm = D.candidate_mask_sessions(sc, TM, lens, S, 16)
    mx.eval(sc, sel, cm)
    for r, n in enumerate(ns):
        nn = mx.array([n], dtype=mx.int32)
        s1 = IS.scores(qs[r], ws[r], keys[r][:n], nn, n, None if cands is None else cands[r])
        mx.eval(s1)
        assert np.array_equal(np.array(sc[r * TM:r * TM + n]).view(np.uint16), np.array(s1[:n]).view(np.uint16)), f"scores of session {r}"
        assert np.array_equal(np.array(sel[r]), np.array(D.select(s1, nn, n, topk))), f"select of session {r}"
        assert np.array_equal(np.array(cm[r, :n]), np.array(D.candidate_mask(s1, nn, n, 16))), f"candidate mask of session {r}"
