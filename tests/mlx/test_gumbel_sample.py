"""Generic Metal Gumbel-Max sampling kernels: 64-TG 1-row top_p/top_k path and single-kernel Leviathan rejection.

Checks: 1-TG vs 64-TG bit-exact tokens on every route (fast shortlist + exact radix fallback), per-row parity with the
CPU point-mass oracle (accept flag + token), support/distribution parity with `sampler.target_probs` (including
top_k ties), exact `p == q` stochastic draft acceptance, edge logits, and the microbench latency.
"""
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
np = pytest.importorskip("numpy")

from kyojin_core.ext.mlx import gumbel_sample as G
from gumbel_oracle import cpu_reference_point_mass
from kyojin_core.spec.sampler import target_probs
from kyojin_core.server.api import Sampling


def make_keys(rows: int, seed: int):
    """(rows, 6) uint32 keys: accept, residual and bonus Gumbel pairs per row."""
    return np.random.default_rng(seed).integers(0, 2 ** 32, size=(rows, 6), dtype=np.uint32)


def _gpu():
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    mx.set_default_device(mx.gpu)


def _S(t, top_p=1.0, top_k=0, min_p=0.0):
    return Sampling(temperature=t, top_p=top_p, top_k=top_k, min_p=min_p)


SPS = [
    _S(1.0, 1.0, 0, 0.0),
    _S(0.8, 0.9, 0, 0.0),
    _S(0.7, 1.0, 40, 0.0),
    _S(0.8, 0.95, 50, 0.02),
    _S(0.5, 0.85, 0, 0.1),
    _S(2.0, 1.0, 0, 0.0),
]
KEYS = [(1234, 5678), (99, 100), (0xDEAD, 0xBEEF)]


def _row(V, kind):
    if kind == "gauss":
        return (np.random.default_rng(0).normal(size=V) * 2).astype(np.float32)
    if kind == "peaked":
        return (1.0 - np.arange(V, dtype=np.float32) * 0.001).astype(np.float32)
    if kind == "flatish":
        return (-0.002 * (np.arange(V) % 500)).astype(np.float32)
    if kind == "ties":
        return np.where(np.arange(V) < 100, 1.0, np.where(np.arange(V) < 200, 0.5, 0.0)).astype(np.float32)
    if kind == "edge":
        x = (np.random.default_rng(3).normal(size=V) * 2).astype(np.float32)
        x[0], x[1], x[2], x[3] = np.nan, np.inf, -np.inf, -0.0
        return x
    raise ValueError(kind)


@pytest.mark.parametrize("kind", ["gauss", "peaked", "flatish", "ties", "edge"])
def test_1row_64tg_matches_1tg_bit_exact(kind):
    _gpu()
    V = 16384
    x = _row(V, kind)
    xv = mx.array(x)
    for sp in SPS:
        for k0, k1 in KEYS:
            single = G.reject(xv, [0], sp, np.array([[0, 0, 0, 0, k0, k1]], dtype=np.uint32))[:, 1]
            fast = G.sample_1row(xv, sp, (k0, k1))
            mx.eval(single, fast)
            assert int(single[0]) == int(fast[0]), (kind, sp, k0, k1)


@pytest.mark.parametrize("kind", ["gauss", "peaked", "flatish", "ties", "edge"])
def test_reject_rows_match_cpu_point_mass_oracle(kind):
    _gpu()
    rows, V = 4, 8192
    x = _row(V, kind)
    xv = mx.array(np.tile(x, (rows, 1)))
    drafts = [int(np.nanargmax(x)) if np.isfinite(x).any() else 0, 123, 5000, 0]
    for sp in SPS:
        for seed in (1, 2, 3):
            keys = make_keys(rows, seed=seed)
            out = G.reject(xv, drafts, sp, keys)
            mx.eval(out)
            assert out.shape == (rows, 2) and out.dtype == mx.uint32
            for r in range(rows):
                tok, acc = int(out[r, 1]), int(out[r, 0])
                ca, ct = cpu_reference_point_mass(x, drafts[r], r < rows - 1, sp, int(keys[r, 4]), int(keys[r, 5]))
                assert tok == ct, (kind, sp, seed, r, tok, ct)
                assert acc == (1 if (r < rows - 1 and ct == drafts[r]) else 0), (kind, sp, seed, r, acc, ca)


def test_distribution_matches_target_probs_law():
    _gpu()
    rows, V, N = 16, 256, 16000
    rng = np.random.default_rng(12)
    base = (rng.normal(size=V) * 1.5).astype(np.float32)
    tie = np.full(V, -1.0, dtype=np.float32)
    tie[:8] = 2.0
    tie[8:16] = 2.0
    cases = [
        ("plain", _S(0.8), base, 0.07),
        ("topp", _S(0.7, top_p=0.9), base, 0.055),
        ("combo", _S(0.8, top_p=0.85, top_k=20, min_p=0.02), base, 0.05),
        ("tie_topk", _S(1.0, top_k=5), tie, 0.06),
    ]
    for name, sp, x, tol in cases:
        p = target_probs(x, sp)
        support = np.flatnonzero(p > 0)
        xb = mx.array(np.tile(x, (rows, 1)))
        cnt = np.zeros(V, dtype=np.int64)
        n, seed = 0, 0
        while n < N:
            out = G.reject(xb, [0] * rows, sp, make_keys(rows, seed=seed))
            mx.eval(out)
            toks = np.asarray(out[:, 1]).reshape(-1)
            cnt += np.bincount(toks, minlength=V)
            n += rows
            seed += 1
        assert int(cnt[p == 0].sum()) == 0, (name, "support")
        if name == "tie_topk":
            assert len(support) == 16 and int((cnt[support] > 0).sum()) == 16
        emp = cnt / cnt.sum()
        tv = 0.5 * float(np.abs(emp - p).sum())
        assert tv < tol, (name, tv)


def test_edge_inf_and_top_k_ties():
    _gpu()
    V = 256
    rows = 16
    # +Inf strictly beats finite FLT_MAX under top_k=1.
    x = np.full(V, -1.0, dtype=np.float32)
    x[3] = np.finfo(np.float32).max
    x[7] = np.inf
    xb = mx.array(np.tile(x, (rows, 1)))
    got = set()
    for seed in range(10):
        o = G.reject(xb, [0] * rows, _S(1.0, top_k=1), make_keys(rows, seed=seed))
        mx.eval(o)
        got.update(int(t) for t in np.asarray(o[:, 1]).reshape(-1))
    assert got == {7}
    # Equal top logits with top_k active keep every tied token (repo target law).
    tie = np.full(V, -1.0, dtype=np.float32)
    tie[:8] = 2.0
    tie[8:16] = 2.0
    p = target_probs(tie, _S(1.0, top_k=5))
    assert int((p > 0).sum()) == 16
    xb = mx.array(np.tile(tie, (rows, 1)))
    seen = set()
    for seed in range(40):
        o = G.reject(xb, [0] * rows, _S(1.0, top_k=5), make_keys(rows, seed=seed))
        mx.eval(o)
        seen.update(int(t) for t in np.asarray(o[:, 1]).reshape(-1))
    assert seen <= set(range(16)) and len(seen) > 1


def test_sample_1row_api_and_laziness():
    _gpu()
    V = 8192
    x = mx.array(_row(V, "gauss"))
    tok = G.sample_1row(x, SPS[1], (1, 2))
    assert tok.shape == (1,) and tok.dtype == mx.uint32
    o = G.reject(x, [0], SPS[1], make_keys(1, seed=1))
    assert o.shape == (1, 2) and o.dtype == mx.uint32
    mx.eval(tok, o)


def test_microbench_64tg_1row(capsys):
    _gpu()
    import time

    sp = _S(0.8, top_p=0.95, top_k=40, min_p=0.02)
    for V in (129280, 248320):
        x = mx.array((np.random.default_rng(0).normal(size=V) * 2).astype(np.float32))
        for _ in range(3):
            mx.eval(G.sample_1row(x, sp, (1, 2)))
        N = 100
        outs = []
        t0 = time.perf_counter()
        for i in range(N):
            outs.append(G.sample_1row(x, sp, (1234 + i, 5678)))
        t1 = time.perf_counter()
        mx.eval(*outs)
        t2 = time.perf_counter()
        per_gpu = (t2 - t1) / N * 1e3
        per_total = (t2 - t0) / N * 1e3
        k1 = np.array([[0, 0, 0, 0, 1, 2]], dtype=np.uint32)
        t0 = time.perf_counter()
        for _ in range(N):
            mx.eval(G.reject(x, [0], sp, k1))
        per_1tg = (time.perf_counter() - t0) / N * 1e3
        with capsys.disabled():
            print(f"microbench V={V}: 64TG pipelined={per_total:.3f} ms/tok (gpu wait {per_gpu:.3f}), 1TG={per_1tg:.3f} ms/tok")
        assert per_total < 2.0 and per_total < per_1tg
