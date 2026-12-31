"""MLX GLM-5 k-pool indexer (kpool_indexer without a value projection: the glm5_next DSA layers) == an independent numpy model of the HF
reference maths (transformers glm5_next: a block is a candidate once its last row is visible, tail = (pos + 1) % kpool rows) == V1 mlx-vlm 0.7.12
Glm5NextIndexer itself (through KYOJIN_V1_VLM_PY); torch_ref (KYOJIN_TORCH_PY) agrees except on rows that end a block (it forces that block in
through its tail instead of scoring it). Unset or missing interpreters skip their comparison by name. CPU fp32, random weights; prefill then decode pieces through the state, at a context where only some blocks are
selected (allow masks compared bit for bit) and at one where all are (None = the causal mask)."""
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TORCH_PY = os.environ.get("KYOJIN_TORCH_PY", "")
V1_PY = os.environ.get("KYOJIN_V1_VLM_PY", "")


def _inputs(seed=0, D=48, Q=40, H=3, d=16, kp=4, top_k=12, steps=(23, 1, 1, 5, 1), select_tail=True, tie_free=False):
    rng = np.random.default_rng(seed)
    r = lambda *s, sc=1.0: (rng.standard_normal(s) * sc).astype(np.float32)               # noqa: E731
    T = sum(steps)
    if tie_free:                                       # q and keys > 0: no relu zero, so no tied block scores (top-k tie order is unspecified)
        return dict(attn_k=r(d, D, sc=D ** -0.5), k_norm=1 + r(d, sc=0.1), k_norm_bias=3 + r(d, sc=0.1), gate=r(d, D, sc=D ** -0.5), ape=r(kp, d, sc=0.5),
                    attn_q_b=np.abs(r(H * d, Q, sc=Q ** -0.5)), proj=r(H, D, sc=D ** -0.5), cur=r(T, D), qa=np.abs(r(T, Q)), steps=np.array(steps, np.int64),
                    n_head=np.int64(H), head_dim=np.int64(d), top_k=np.int64(top_k), kpool=np.int64(kp), select_tail=np.bool_(select_tail))
    return dict(attn_k=r(d, D, sc=D ** -0.5), k_norm=1 + r(d, sc=0.1), k_norm_bias=r(d, sc=0.1), gate=r(d, D, sc=D ** -0.5), ape=r(kp, d, sc=0.5),
                attn_q_b=r(H * d, Q, sc=Q ** -0.5), proj=r(H, D, sc=D ** -0.5), cur=r(T, D), qa=r(T, Q), steps=np.array(steps, np.int64),
                n_head=np.int64(H), head_dim=np.int64(d), top_k=np.int64(top_k), kpool=np.int64(kp), select_tail=np.bool_(select_tail))


def _numpy_ref(d):
    """the maths, written out per row: LayerNorm keys, gate on the hidden row, softmax(gate + ape) pooling, relu head scores, top blocks + own tail"""
    H, dd, kp, top_k, tail = int(d["n_head"]), int(d["head_dim"]), int(d["kpool"]), int(d["top_k"]), bool(d["select_tail"])
    x = d["cur"].astype(np.float64)
    k = x @ d["attn_k"].T
    k = (k - k.mean(-1, keepdims=True)) / np.sqrt(k.var(-1, keepdims=True) + 1e-6) * d["k_norm"] + d["k_norm_bias"]
    g = x @ d["gate"].T
    q = (d["qa"].astype(np.float64) @ d["attn_q_b"].T).reshape(-1, H, dd)
    wt = (x @ d["proj"].T) * H ** -0.5
    out, off = {}, 0
    for i, T in enumerate(int(v) for v in d["steps"]):
        S = off + T
        P = S // kp
        rows = []
        for t in range(off, S):
            if P <= top_k // kp and tail:
                rows.append(np.arange(S) <= t)
                continue
            pools = []
            for j in range(P):
                lg = g[j * kp:(j + 1) * kp] + d["ape"]
                pr = np.exp(lg - lg.max(0)); pr /= pr.sum(0)
                pools.append((pr * k[j * kp:(j + 1) * kp]).sum(0))
            pk = np.stack(pools)
            sc = (np.maximum(q[t] @ pk.T * dd ** -0.5, 0) * wt[t][:, None]).sum(0)
            sc = np.where(np.arange(P) * kp + kp - 1 <= t, sc, -np.inf)
            a = np.zeros(S, bool)
            for j in np.argsort(-sc, kind="stable")[:top_k // kp]:
                if np.isfinite(sc[j]):
                    a[j * kp:(j + 1) * kp] = True
            if tail:
                a[t + 1 - (t + 1) % kp:t + 1] = True
            rows.append(a)
        out[f"allow_{i}"] = np.stack(rows)
        off = S
    return out


def _cmp(a, b, n):
    for i in range(n):
        assert a[f"allow_{i}"].shape == b[f"allow_{i}"].shape, i
        assert np.array_equal(a[f"allow_{i}"], b[f"allow_{i}"]), (i, np.argwhere(a[f"allow_{i}"] != b[f"allow_{i}"])[:8])


@pytest.mark.parametrize("seed,top_k,tail,tie_free", [(0, 12, True, False), (1, 12, False, True), (3, 12, False, True), (2, 64, True, False), (5, 64, False, True)])
def test_mlx_glm_kpool_indexer_equals_numpy_model(seed, top_k, tail, tie_free):
    pytest.importorskip("mlx.core")
    import _kpool_glm_ref as R
    d = _inputs(seed, top_k=top_k, select_tail=tail, tie_free=tie_free)
    mine = R.run_mlx(d)
    ref = _numpy_ref(d)
    _cmp(mine, ref, len(d["steps"]))
    if top_k == 12:                                    # 31 rows / 4 = 7 blocks > 3 selected: the mask is not the causal one on the last steps
        last = mine[f"allow_{len(d['steps']) - 1}"]
        assert not np.array_equal(last, np.arange(last.shape[1])[None] <= (last.shape[1] - last.shape[0] + np.arange(last.shape[0]))[:, None])


def _sub(py, which, d, tmp_path):
    if not py or not os.path.exists(py):
        pytest.skip(f"{which}: set KYOJIN_V1_VLM_PY / KYOJIN_TORCH_PY to a python for this comparison (got {py!r})")
    src, dst = tmp_path / "in.npz", tmp_path / f"{which}.npz"
    np.savez(src, **d)
    r = subprocess.run([py, os.path.join(HERE, "_kpool_glm_ref.py"), which, str(src), str(dst)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return dict(np.load(dst))


@pytest.mark.parametrize("seed,top_k,tail", [(0, 12, True), (1, 12, False), (3, 12, True), (4, 64, True)])
def test_mlx_glm_kpool_indexer_equals_v1_mlx_vlm(tmp_path, seed, top_k, tail):
    pytest.importorskip("mlx.core")
    import _kpool_glm_ref as R
    d = _inputs(seed, top_k=top_k, select_tail=tail, tie_free=True, steps=(31,) if not tail else (23, 1, 1, 5, 1))
    if not tail:                                       # no tail: V1 / HF leave a row with no full block fully masked; compare from the first full block on
        d["steps"] = np.array((3, 28), np.int64)
    mine, v1 = R.run_mlx(d), _sub(V1_PY, "v1", d, tmp_path)
    for i in range(len(d["steps"])):
        if not tail and i == 0:
            continue
        a, b = mine[f"allow_{i}"], v1[f"allow_{i}"]
        assert np.array_equal(a, b), (i, np.argwhere(a != b)[:8])


@pytest.mark.parametrize("seed,top_k", [(0, 12), (3, 12)])
def test_mlx_glm_kpool_indexer_vs_torch_ref_differs_only_on_block_ends(tmp_path, seed, top_k):
    pytest.importorskip("mlx.core")
    import _kpool_glm_ref as R
    d = _inputs(seed, top_k=top_k, select_tail=True, tie_free=True)
    mine, ref = R.run_mlx(d), _sub(TORCH_PY, "torch", d, tmp_path)
    off, diff_rows = 0, 0
    for i, n in enumerate(int(v) for v in d["steps"]):
        a, b = mine[f"allow_{i}"], ref[f"allow_{i}"]
        for r in range(n):
            p = off + r
            if (p + 1) % int(d["kpool"]):
                assert np.array_equal(a[r], b[r]), (p, np.nonzero(a[r] != b[r]))
            else:
                diff_rows += int(not np.array_equal(a[r], b[r]))
        off += n
    assert diff_rows > 0                               # the documented difference is real on this data (else the test proves nothing)


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("seed,top_k,tail,steps", [(0, 12, True, (23, 1, 1, 5, 1, 3)), (1, 12, False, (12, 1, 2, 7, 1)), (2, 64, True, (9, 1, 4, 1)),
                                                      (3, 8, True, (3, 1, 1, 1, 6, 1, 8, 1))])
def test_mlx_glm_kpool_fixed_state_equals_numpy_model(seed, top_k, tail, steps, compiled):
    """FixedKpoolLn (compiled decode): eager pieces > 8 rows, fixed-shape steps <= 8 rows (optionally through mx.compile): == the HF numpy model"""
    pytest.importorskip("mlx.core")
    import _kpool_glm_ref as R
    d = _inputs(seed, top_k=top_k, select_tail=tail, tie_free=True, steps=steps)
    mine, ref = R.run_mlx(d, fixed=True, compiled=compiled), _numpy_ref(d)
    for i, T in enumerate(steps):
        a, b = mine[f"allow_{i}"], ref[f"allow_{i}"]
        if not tail:                                   # rows with no full block and no tail select nothing (fully masked): compare from the first block on
            keep = np.arange(sum(steps[:i]), sum(steps[:i + 1])) >= int(d["kpool"]) - 1
            a, b = a[keep], b[keep]
        assert np.array_equal(a, b), (i, np.argwhere(a != b)[:8])


def test_mlx_glm_kpool_fixed_state_rewinds_by_rewriting():
    """spec verify: a 5-row step is rejected after 2 rows (rewind = nothing to do on the fixed state), the next steps rewrite from there:
    == a run that never saw the rejected rows"""
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    import _kpool_glm_ref as R
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_sparse_mla import FixedKpoolLn
    d = _inputs(4, top_k=8, select_tail=True, tie_free=True, steps=(17, 6))
    bad = np.random.default_rng(9).standard_normal((5, d["cur"].shape[1])).astype(np.float32)
    be, w = MLXBackend(), {k: mx.array(d[k]) for k in R.NAMES}

    def call(st, sl, cur=None):
        be._cur_pos = mx.arange(sl.start, sl.stop, dtype=mx.int32)
        c = mx.array(d["cur"][sl] if cur is None else cur)
        a = be.kpool_indexer(c, mx.array(d["qa"][sl]), rope_dim=0, rope_base=1e4, eps=1e-5, state=st, **R._kw(d), **w)
        return a.to_dense_mask() if hasattr(a, "to_dense_mask") else a

    a_st, b_st = FixedKpoolLn(64, {}), FixedKpoolLn(64, {})
    call(a_st, slice(0, 17)); call(b_st, slice(0, 17))
    mx.eval(call(a_st, slice(17, 22), cur=np.concatenate([d["cur"][17:19], bad[2:]])))     # rows 19..21 rejected
    got = [np.array(call(a_st, slice(19, 20)))[:, :20], np.array(call(a_st, slice(20, 23)))[:, :23]]
    mx.eval(call(b_st, slice(17, 19)))
    ref = [np.array(call(b_st, slice(19, 20)))[:, :20], np.array(call(b_st, slice(20, 23)))[:, :23]]
    for x, y in zip(got, ref):
        assert np.array_equal(x, y)


def test_glm_kpool_fixed_state_is_default_on():
    """the fixed GLM k-pool state (compiled glm5_next decode) is the default"""
    pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_sparse_mla import FixedKpoolLn
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.graph.spec import Graph
    from kyojin_core.server.mlx_meta import _all_states_fixed
    spec = {"kind": "kpool", "kpool": 4, "form": "ln"}
    g = Graph("t", {}, (), (), [], {"kpool3": spec})
    assert _all_states_fixed(g) and isinstance(new_state_fixed(64)("kpool3", spec), FixedKpoolLn)
    assert not _all_states_fixed(Graph("t", {}, (), (), [], {"kpool3": {"kind": "kpool", "kpool": 4}}))     # Hy4 form: never
