# SPDX-License-Identifier: MIT
"""The verify rows of several sessions in one launch per kernel (fuse_attn.kv_apply_sessions, sparse_attn.attend_sessions with `rows`, the MLA-DSA
block's batched path): every session's rows and rings are bit-identical to the same session run on its own, whatever its position (before the ring
is full, across its wrap, far past it), its pool length and its top-k lists."""
import os
import sys
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)
sys.path.insert(0, os.path.dirname(__file__))

H, D, W, RD = 16, 512, 128, 64
SCALE = 0.0441941738


@pytest.fixture(autouse=True)
def _gpu(_restore_kernel_switches):
    mx.set_default_device(mx.gpu)


def _bits(x):
    return np.array(x).view(np.uint16)


def _f16(rng, *shape):
    return mx.array((rng.standard_normal(shape) * 0.5).astype(np.float16))


def _positions(S, T):
    """empty ring, wrap of the write slots, ring not yet full, full ring far in"""
    return [(0, W - 2, 5, 3 * W - 1, W - T, 9000, 1, 4 * W, W - 1, 77, 2 * W)[s % 11] for s in range(S)]


@pytest.mark.parametrize("S,T", [(1, 2), (3, 2), (5, 4), (8, 4), (11, 8)])
def test_rings_of_all_sessions_equal_one_session_rings(S, T):
    from kyojin_core.ext.mlx import fuse_attn as fa
    rng = np.random.default_rng(100 * S + T)
    pos = _positions(S, T)
    rings, kvp = [_f16(rng, 1, W, D) for _ in range(S)], _f16(rng, S * T, D)
    at = mx.array([p + j for p in pos for j in range(T)], dtype=mx.int32)
    got = fa.kv_apply_sessions(rings, kvp, at, T)
    want = [fa.kv_apply(rings[s], kvp[s * T:(s + 1) * T], at[s * T:(s + 1) * T]) for s in range(S)]
    mx.eval(got, *want)
    for s in range(S):
        assert np.array_equal(_bits(got[s * T:(s + 1) * T]), _bits(want[s])), f"session {s} at {pos[s]}"


def _sessions(S, T, K, seed, fp4):
    """per session: ring before the rows, the rows, pool (fp4 codes where `fp4[s]`), [T, K] top-k lists (one row of -1 only)"""
    from kyojin_core.ext.mlx import fp4pack
    rng = np.random.default_rng(seed)
    out = []
    for s, p in enumerate(_positions(S, T)):
        n = int(rng.integers(K, 3 * K + 7))
        idx = np.stack([np.sort(rng.choice(n, K, replace=False)) for _ in range(T)]).astype(np.int32)
        idx[rng.random((T, K)) < 0.1] = -1
        if s == 1:
            idx[0] = -1
        raw = _f16(rng, 1, n + int(rng.integers(0, 40)), D)
        if fp4[s]:
            codes, scales = fp4pack.pack(raw, 16, True)
            pool = types.SimpleNamespace(codes=codes, scales=scales, n=n, dtype=mx.float16, block=16, e4m3=True)
        else:
            pool = raw[:, :n]
        out.append(dict(ring=_f16(rng, 1, W, D), pool=pool, idx=mx.array(idx), pos=p))
    return out, _f16(rng, S * T, D), _f16(rng, S * T, H * D)


@pytest.mark.parametrize("S,T,K,form", [(2, 2, 40, "fp4"), (3, 4, 72, "dense"), (8, 2, 512, "fp4"), (8, 4, 512, "fp4"), (11, 4, 72, "fp4"),
                                        (11, 3, 72, "dense"), (5, 4, 72, "mixed")])
def test_rows_of_all_sessions_equal_one_session_rows(S, T, K, form):
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaRoPE
    from kyojin_core.ext.mlx import fuse_attn as fa, sparse_attn as DA
    rope = _MlaDsaRoPE(RD, 10000.0)
    fp4 = [form == "fp4" or form == "mixed" and s % 2 == 0 for s in range(S)]
    ss, kv, q = _sessions(S, T, K, 31 * S + T + K, fp4)
    sink = mx.array(np.random.default_rng(0).standard_normal(H).astype(np.float32))
    trunc = fa.tensor_unit_trunc()
    want, ref_rings, tables = [], [], []
    for s, x in enumerate(ss):
        rt, it = fa.rope_range(rope, x["pos"], T)
        at = fa.pos_range(x["pos"], T)
        rows = slice(s * T, (s + 1) * T)
        rings = fa.kv_apply(x["ring"], fa.kv_proc(kv[rows], rt, RD), at)
        want.append(fa.attend_rows(q[rows], rings, x["pool"], x["idx"], sink, rt, it, at, H, RD, SCALE))
        ref_rings.append(rings)
        tables.append((rt, it, at))
    rt, it, at = (mx.concatenate(t, axis=0) for t in zip(*tables))
    rings = fa.kv_apply_sessions([x["ring"] for x in ss], fa.kv_proc(kv, rt, RD), at, T)
    got = DA.attend_sessions(q, rings, [x["pool"] for x in ss], [x["idx"] for x in ss], sink, rt, it, at, H, RD, SCALE, trunc, T)
    mx.eval(got, rings, *want, *ref_rings)
    for s in range(S):
        assert np.array_equal(_bits(rings[s * T:(s + 1) * T]), _bits(ref_rings[s])), f"rings of session {s}"
        assert np.array_equal(_bits(got[s * T:(s + 1) * T]), _bits(want[s])), f"rows of session {s}"


# ---------------------------------------------------------------- the block: attn_mla_dsa_batch with several rows a session
def _lanes(cfg, lengths, seed):
    """sessions that have read lengths[s] rows: [(state of layer 0, state of layer 1)]"""
    from kyojin_core.backends.mlx_mla_dsa import MlxAttnMlaDsa
    from test_mla_dsa_batch_prefill import _make_lane_states, _make_weights
    be = MlxAttnMlaDsa()
    kws = [_make_weights(cfg, 40 + i)[0] for i in range(2)]
    rng = np.random.default_rng(seed)
    lanes = [_make_lane_states(cfg) for _ in lengths]
    for sts, n in zip(lanes, lengths):
        x = _f16(rng, n, 256) * 0.4
        for i, kw in enumerate(kws):
            x = be.attn_mla_dsa(x.astype(mx.float16), mx.arange(n), **kw, state=sts[i])
        mx.eval(x)
    return be, kws, lanes


@pytest.mark.parametrize("lengths,T", [((40, 200), 2), ((150, 126, 300), 4), ((37, 90, 127, 260, 64, 41, 500, 129), 4),
                                       ((40, 1, 200), 2), (tuple(range(130, 143)), 2)])
def test_block_joins_the_rows_of_all_sessions_with_their_own_bits(monkeypatch, lengths, T):
    """two verify passes of T rows: the joined launch gives the rows and leaves the rings of the per-session path; a session with no compressed
    row yet runs alone beside the joined ones; more sessions than one launch binds take several"""
    from kyojin_core.backends.mlx_mla_dsa import MlxDsaOps
    from test_mla_dsa_batch_prefill import _make_cfg
    S = len(lengths)
    cfg = _make_cfg()
    joined = []
    inner = MlxDsaOps.attend_rows

    def spy(self, a, rows, q, kv, n=1):
        joined.append((len(rows), n))
        return inner(self, a, rows, q, kv, n)

    monkeypatch.setattr(MlxDsaOps, "attend_rows", spy)
    rng = np.random.default_rng(3)
    steps = [_f16(rng, S * T, 256) * 0.4 for _ in range(2)]
    runs = {}
    for join in (False, True):
        monkeypatch.setattr(MlxDsaOps, "joins_rows", join)
        be, kws, lanes = _lanes(cfg, lengths, 9)
        joined.clear()
        out = []
        for x in steps:
            y = x.astype(mx.float16)
            for i, kw in enumerate(kws):
                y = be.attn_mla_dsa_batch(y, mx.arange(S * T), **kw, states=[sts[i] for sts in lanes], rows=T)
                assert y is not None
            out.append(y)
        rings = [(sts[0].cache.window[i], sts[0].cache._rows_of(i)) for sts in lanes for i in range(2)]
        mx.eval(out, [r for pair in rings for r in pair if r is not None])
        runs[join] = out, rings, [sts[i].n for sts in lanes for i in range(2)], list(joined)
    (out0, rings0, n0, joined0), (out1, rings1, n1, joined1) = runs[False], runs[True]
    assert not joined0
    ready = [sum(n + (k + 1) * T >= 4 for n in lengths) for k in range(2)]  # a compressed row exists from 4 rows (ratio 4)
    assert joined1 == [(min(r - a, 11), T) for r in ready for _ in kws for a in range(0, r, 11)]
    assert n0 == n1
    for k, (a, b) in enumerate(zip(out0, out1)):
        assert np.array_equal(_bits(a), _bits(b)), f"pass {k}"
    for k, ((w0, r0), (w1, r1)) in enumerate(zip(rings0, rings1)):
        assert np.array_equal(_bits(w0), _bits(w1)), f"ring {k}"
        assert (r0 is None) == (r1 is None) and (r0 is None or np.array_equal(_bits(r0), _bits(r1))), f"rings behind the rows {k}"
