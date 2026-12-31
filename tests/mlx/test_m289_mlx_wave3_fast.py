# SPDX-License-Identifier: MIT
"""Unit & live Metal GPU tests for m289 (Wave 3 generic MLX/Metal fast path)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.engine import graph_decode_ops as GD  # noqa: E402
from kyojin_core.engine import lone as LN  # noqa: E402
from kyojin_core.ext.mlx import gemv_b8 as B8  # noqa: E402
from kyojin_core.ext.mlx import gemv_bx_rows as GR  # noqa: E402
from kyojin_core.ext.mlx import kernels as KN  # noqa: E402
from kyojin_core.ext.mlx import metal_src as S  # noqa: E402
from kyojin_core.ext.mlx import moe as M  # noqa: E402
from kyojin_core.spec import arm as ARM  # noqa: E402
from tests.mlx.moe_ref import MoeUnfused  # noqa: E402
from tests.mlx.test_moe_wide_gather import _stack  # noqa: E402

_HAS_METAL = mx.metal.is_available()


# ------------------------------------------------------------------ 1. Union MoE counter reset + mv==8 x staging
def test_uch_arrive_resets_counter_before_fence():
    for src in (S.union_chain_gu_source((4,), "mul1r1", 10.0, True, False, 1.0, 0.0, 8, cb1="mul1fdr"),
                S.union_chain_dn_source((4,), "mul1r1", 8, False, 8, cb1="mul1fdr")):
        idx_store = src.index("atomic_store_explicit(((device atomic_uint*)(ctr)) + ")
        idx_done = src.index("done |= 1u << i;")
        idx_fence = src.index("chain_last = done;")
        assert idx_store < idx_done < idx_fence
        assert ", 0u, memory_order_relaxed);" in src[idx_store:idx_done]


def test_union_gemv_has_one_body_per_member_count_and_pages_the_rest():
    src = S.union_gemv_source((4,), 2, "mul1fgr", 16, "mul1fdr")
    P = S._UNION_PASS
    assert [src.count(f"if (m <= {v}u)") for v in range(1, P + 1)] == [1] * (P - 1) + [0]
    assert src.count(f"for (uint c0 = 0u; c0 < m; c0 += {P}u)") == 1 and "uint mem[16];" in src
    assert "c0" not in S.union_gemv_source((4,), 2, "mul1fgr", P, "mul1fdr")
    assert src.count("dec_mul1fdr(") == 32 and src.count("dec_mul1fgr(") == (P - 1) * 32                     # one decode a weight, whatever the rows of the body


@pytest.mark.skipif(not _HAS_METAL, reason="requires Metal GPU")
def test_union_chain_skips_zeroing_counters_launch(monkeypatch):
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        ks = [2, 3, 4, 2] * 4
        g, u, d = _stack(1280, 768, ks, 1), _stack(1280, 768, ks, 2), _stack(768, 1280, ks, 3)
        m = M.MoeGather(g, u, d, 4, union=True, wpre=True)
        calls = []
        orig = m._counters
        monkeypatch.setattr(m, "_counters", lambda *a, **k: (calls.append(a), orig(*a, **k))[1])
        rng = np.random.default_rng(1)
        for rows in (2, 4, 5, 8):
            ids = mx.array(np.stack([rng.choice(16, 4, replace=False) for _ in range(rows)]).astype(np.int32))
            wts = mx.array(np.full((rows, 4), 0.25, dtype=np.float32))
            x = mx.array((rng.standard_normal((rows, 1280)) * 0.5).astype(np.float16))
            y = m(x, ids, wts)
            mx.eval(y)
        assert calls == []
    finally:
        mx.set_default_device(old)


@pytest.mark.skipif(not _HAS_METAL, reason="requires Metal GPU")
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("mode", ["indep", "half_shared", "all_shared"])
def test_union_chain_exact_and_counter_reuse_gpu(monkeypatch, rows, mode):
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        E, topk, H, F = 48, 6, 1280, 768
        ks = [2, 3, 3, 2, 2, 3] * (E // 6)
        g, u, d = _stack(H, F, ks, 11), _stack(H, F, ks, 12), _stack(F, H, ks, 13)
        m = M.MoeGather(g, u, d, topk, union=True, wpre=True)
        rng = np.random.default_rng(100 + rows)
        if mode == "indep":
            ids_np = rng.permutation(E)[:rows * topk].reshape(rows, topk)
        elif mode == "all_shared":
            base = rng.choice(E, topk, replace=False)
            ids_np = np.stack([rng.permutation(base) for _ in range(rows)])
        else:
            out = [rng.choice(E, topk, replace=False)]
            for _ in range(rows - 1):
                keep = out[-1][:topk // 2]
                rest = rng.choice(np.setdiff1d(np.arange(E), keep), topk - len(keep), replace=False)
                out.append(rng.permutation(np.concatenate([keep, rest])))
            ids_np = np.stack(out)
        w_np = rng.uniform(0.1, 1.0, ids_np.shape)
        w_np = (w_np / w_np.sum(-1, keepdims=True)).astype(np.float32)
        x = mx.array((rng.standard_normal((rows, H)) * 1.5).astype(np.float16))
        ids = mx.array(ids_np.astype(np.int32))
        w = mx.array(w_np)

        monkeypatch.setattr(M, "CHAIN", True)
        y_chain = np.array(m(x, ids, w))
        monkeypatch.setattr(M, "CHAIN", False)
        y_sep = np.array(m(x, ids, w))
        monkeypatch.setattr(M, "CHAIN", True)
        assert np.array_equal(y_chain, y_sep)

        ref = np.array(MoeUnfused(g, u, d, topk)(x, ids, w).astype(mx.float32))
        assert np.abs(y_chain - ref).max() < 1e-3 * max(1e-6, np.abs(ref).max())

        # Reuse counters across wraparound (> FUSED_SETS=64 consecutive calls)
        if rows in (4, 8) and mode == "half_shared":
            for _ in range(3):
                ys = [m(x, ids, w) for _ in range(25)]
                mx.eval(ys)
                assert all(np.array_equal(np.array(y), y_chain) for y in ys)
    finally:
        mx.set_default_device(old)


# ------------------------------------------------------------------ 2. Mul1Gemv half-smem budget + gemv_b8 R=6
def test_mul1_can_fuse_budgets_half_smem_bytes(monkeypatch):
    monkeypatch.setattr(KN, "FUSE_ROWS", 8)
    monkeypatch.setattr(S, "HALF_ROWS", 4)
    # K=5120 (kt=320), tgk=4 -> xsr=1280; R=8: half uses 5120 floats (20 KiB <= 28 KiB), fp32 uses 10240 floats (> 28 KiB)
    fake = SimpleNamespace(kt=320, tgk=4, cb="mul1", _cf={}, FUSED_SMEM_FLOATS=KN.Mul1Gemv.FUSED_SMEM_FLOATS)
    for r in (6, 7, 8):
        assert KN.Mul1Gemv.can_fuse(fake, r) is True
    # Flipping HALF_ROWS off must switch back to 4 B/elem budgeting and refuse R=6..8
    monkeypatch.setattr(S, "HALF_ROWS", 0)
    for r in (6, 7, 8):
        assert KN.Mul1Gemv.can_fuse(fake, r) is False

    # fuse_gemv must emit the halved threadgroup array size matching Metal's 32 KiB limit
    s = S.fuse_gemv(S.gemv_source(4, 8, True, "mul1r1", half=True), 8, 1280, True, False,
                    xo="0", suh="suh", ctri="0", pb="0", ks="1", svh="svh", yout="y")
    assert "threadgroup float sm[5120];" in s


@pytest.mark.skipif(not _HAS_METAL, reason="requires Metal GPU")
def test_mul1_fused_k5120_r6_to_r8_gpu(monkeypatch):
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    monkeypatch.setattr(KN, "FUSE_ROWS", 8)
    monkeypatch.setattr(S, "HALF_ROWS", 4)
    try:
        rng = np.random.default_rng(17)
        N, K = 5120, 5120
        tr = rng.integers(-32768, 32767, (K // 16, N // 16, 64), np.int16)
        suh = (rng.standard_normal(K) * 0.1).astype(np.float16)
        svh = (rng.standard_normal(N) * 0.1).astype(np.float16)
        base = KN.Mul1Gemv(tr, suh, svh, rows=1, out_dtype=mx.float16)
        for R in (6, 7, 8):
            tgk_r = KN.rows_tgk(K // 16, base.blocks, R, base.tgk)
            g = base.with_rows(R, tgk=tgk_r)
            assert g.can_fuse(R) is True
            x = mx.array((rng.standard_normal((R, K)) * 0.1).astype(np.float16))
            yf = g.fused(x)
            y3 = g(x)
            mx.eval(yf, y3)
            err = float(mx.abs(yf.astype(mx.float32) - y3.astype(mx.float32)).max().item())
            ref = max(1e-6, float(mx.abs(y3.astype(mx.float32)).max().item()))
            assert err / ref < 2e-3, (R, err, ref)
    finally:
        mx.set_default_device(old)


@pytest.mark.skipif(not _HAS_METAL, reason="requires Metal GPU")
@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
def test_gemv_b8_r6_exact_and_dispatch(monkeypatch, dt):
    from kyojin_core.backend import get_backend
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(23)
        N, K = 3072, 3072  # 18 MiB >= 16 MiB
        w = mx.array((rng.standard_normal((N, K)) * 0.05).astype(np.float32)).astype(mx.bfloat16).astype(dt)
        x = mx.array(rng.standard_normal((7, K)).astype(np.float32)).astype(dt)
        planes = B8.pack(w)
        assert B8.use(x[:1], w) and B8.use(x[:6], w) and not B8.use(x[:7], w)
        assert not B8.use(x[:6], w[:2048])  # 12 MiB < 16 MiB
        assert not GR.use(x[:6], w)  # 11.25-bit stays capped at 5 rows

        y6 = B8.gemv(x[:6], planes)
        one = mx.concatenate([B8.gemv(x[r:r + 1], planes) for r in range(6)])
        assert mx.array_equal(y6, one).item()

        B = get_backend("mlx")
        monkeypatch.setenv("KYOJIN_DENSE_BITS", "8")
        assert mx.array_equal(B._linear_single(x[:6], w), y6).item()
        monkeypatch.setenv("KYOJIN_DENSE_BITS", "12")
        from kyojin_core.backends import mlx_dense_ops as DO
        assert DO.dense_g16(B, x[:6], w) is None
        monkeypatch.setenv("KYOJIN_DENSE_BITS", "8")
        assert DO.dense_g16(B, x[:7], w) is None
    finally:
        mx.set_default_device(old)


# ------------------------------------------------------------------ 3. CompiledRounds VERIFY_COMPILE_AFTER + selective flush_pool
def test_verify_compile_after_and_selective_flush_pool(monkeypatch):
    assert GD.CompiledRounds.COMPILE_AFTER == 8
    assert GD.CompiledRounds.VERIFY_COMPILE_AFTER == 1

    import kyojin_core.backends.mlx_batch_decode as BD
    mx.set_default_device(mx.cpu)
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph import Executor
    from kyojin_core.graph.builders import build
    from tests.graph.test_prefix_snapshot import QCFG, _qweights, _toks

    get, W = _qweights(), {}

    def wget(n):
        if n not in W:
            t = get(n)
            W[n] = None if t is None else mx.array(t.numpy())
        return W[n]

    def mk_lane(p):
        st = Stepper(Executor(build(dict(QCFG), None), MLXBackend(), wget, new_state_fixed(128)), chunk=16, compile=True)
        st.prefill(p)
        return st

    BD.ROUNDS._VPROGS.clear()
    BD.ROUNDS._VSEEN.clear()
    BD.ROUNDS._VNO.clear()
    L = [mk_lane(_toks(21, 1)), mk_lane(_toks(33, 2))]

    flushes = []
    orig_flush = BD.ROUNDS.flush_pool
    monkeypatch.setattr(BD.ROUNDS, "flush_pool", lambda: (flushes.append(1), orig_flush())[1])

    # Disjoint active pool must NOT be flushed by batch_verify
    v0 = BD.ROUNDS.STAT.get("vtraces", 0)
    other_state = object()
    BD.ROUNDS._ACTIVE_POOL = ("other", [], {id(other_state)}, {"rec": {}, "qsa_tail": {}})
    BD.batch_verify(L, [[5, 6], [7, 8]])  # round 1: eager (VERIFY_COMPILE_AFTER == 1)
    assert flushes == [] and not BD.ROUNDS._VPROGS and BD.ROUNDS.STAT.get("vtraces", 0) == v0
    # Overlapping active pool MUST be flushed before verify reads lane states
    BD.ROUNDS._ACTIVE_POOL = ("hit", L, {id(L[0].ex.state)}, {"rec": {}, "qsa_tail": {}})
    BD.batch_verify(L, [[5, 6], [7, 8]])  # round 2: compiles immediately and records STAT["vtraces"]
    assert flushes == [1] and len(BD.ROUNDS._VPROGS) == 1 and not BD.ROUNDS._VNO
    assert BD.ROUNDS.STAT.get("vtraces", 0) == v0 + 1


# ------------------------------------------------------------------ 4. verify_ahead timing attribution
def test_record_spec_round_shifts_ahead_time():
    eng = SimpleNamespace(stats={"spec_draft_ms": 0.0, "spec_verify_ms": 0.0, "spec_feed_ms": 0.0,
                                 "spec_rounds": 0, "spec_drafted": 0, "spec_accepted": 0})
    ARM.record_spec_round(eng, 3, 2, 1.000, 1.012, 1.015, 1.016, ahead_s=0.010)
    assert eng.stats["spec_draft_ms"] == pytest.approx(2.0)
    assert eng.stats["spec_verify_ms"] == pytest.approx(13.0)
    assert eng.stats["spec_feed_ms"] == pytest.approx(1.0)
    # Clamp draft_ms at 0.0 if clock jitter pushes ahead_s slightly above t1 - t0
    ARM.record_spec_round(eng, 1, 1, 2.000, 2.002, 2.004, 2.005, ahead_s=0.005)
    assert eng.stats["spec_draft_ms"] == pytest.approx(2.0)
    assert eng.stats["spec_verify_ms"] == pytest.approx(20.0)


@pytest.mark.parametrize("ctl_lead", [None, 0.0, 0.008])
def test_spec_round_attributes_ahead_and_avoids_double_count(ctl_lead):
    t = [0.0]
    seen = {}

    class FakeDp:
        def __init__(self):
            self.ctl = None if ctl_lead is None else SimpleNamespace(_lead=ctl_lead)

        def round(self, dr, left, hold=False, catch_up=None):
            t[0] += 0.002          # real draft work: 2 ms
            dr.ahead()
            return [10, 11]

        def push(self, em):
            pass

        def observe(self, drafted, emitted, accepted, ms, ctl_ms=None, **note):
            seen.update(ms=ms, ctl_ms=ctl_ms, note=note)

    class FakeRounds(LN.Rounds):
        def __init__(self):
            self.dp = FakeDp()

        def clock(self):
            return t[0]

        def tally(self, n, acc, ver):
            seen["tally"] = (n, acc, self._last_ahead_s)

    rounds = FakeRounds()

    def fake_ahead():
        ta = rounds.clock()
        t[0] += 0.010              # verify_ahead launch wall: 10 ms
        rounds.ahead_s += rounds.clock() - ta

    dr = SimpleNamespace(ahead=fake_ahead)

    def verifier(d):
        tv = rounds.clock()
        t[0] += 0.003              # remaining verify GPU wait: 3 ms
        tc = rounds.clock()
        return SimpleNamespace(t_verify=tv, t_commit=tc)

    # Monkeypatch run_batch so no real backend is needed
    orig_rb = LN.run_batch
    LN.run_batch = lambda ver, *a, **kw: [SimpleNamespace(emitted=[10, 11, 12], accepted=2)]
    try:
        rounds.spec_round(dr, SimpleNamespace(), verifier, 1, 10, room=10)
    finally:
        LN.run_batch = orig_rb

    assert seen["note"]["draft_ms"] == pytest.approx(2.0)
    assert seen["note"]["verify_ms"] == pytest.approx(13.0)
    assert seen["note"]["ahead_ms"] == pytest.approx(10.0)
    assert seen["ms"] == pytest.approx(15.0)
    # Only add ahead_ms to ctl_ms when no controller is attached; any controller already charged draft/ahead inside propose_conf/extend_conf
    assert seen["ctl_ms"] == pytest.approx(13.0 if ctl_lead is None else 3.0)
    assert seen["tally"] == (2, 2, pytest.approx(0.010))
