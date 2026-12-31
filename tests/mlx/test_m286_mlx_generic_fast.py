# SPDX-License-Identifier: MIT
"""Unit & live Metal GPU parity tests for m286 generic MLX/Metal optimizations."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.backends import mlx_memory as MM
from kyojin_core.engine import graph_decode_ops as GD
from kyojin_core.ext.mlx import flags
from kyojin_core.graph import stored_route as SR
from kyojin_core.server import mlx_batch as MB
from kyojin_core.weights import stored_rows as SRW


# ------------------------------------------------------------------ 1. PF_CHUNK, BP_PF_MAX, cache scope
def test_pf_chunk_headroom_aware(monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_CHUNK", raising=False)
    monkeypatch.setattr(MB, "PF_CHUNK", 1024)
    eng = SimpleNamespace(chunk_override=4096, st=SimpleNamespace(engine_chunk=False))

    monkeypatch.setattr(MB, "_pf_headroom_ok", lambda: True)
    assert MB.pf_chunk(eng) == 2048

    monkeypatch.setattr(MB, "_pf_headroom_ok", lambda: False)
    assert MB.pf_chunk(eng) == 1024

    # Smaller chunk_override or pinned engine_chunk or monkeypatched PF_CHUNK keep existing behavior
    monkeypatch.setattr(MB, "_pf_headroom_ok", lambda: True)
    assert MB.pf_chunk(SimpleNamespace(chunk_override=1024, st=SimpleNamespace(engine_chunk=False))) == 1024
    assert MB.pf_chunk(SimpleNamespace(chunk_override=4096, st=SimpleNamespace(engine_chunk=True))) == 4096
    monkeypatch.setattr(MB, "PF_CHUNK", 8)
    assert MB.pf_chunk(eng) == 8


def test_pf_headroom_ok_respects_env_and_pressure(monkeypatch):
    import kyojin_core.engine.kv_budget as KB
    monkeypatch.delenv("KYOJIN_MLX_CHUNK", raising=False)
    rt = SimpleNamespace(device_info=lambda: {"max_recommended_working_set_size": 100 << 30}, active_bytes=lambda: 50 << 30)
    monkeypatch.setattr(MB, "get_runtime", lambda name: rt)
    monkeypatch.setattr(KB, "reclaimable_bytes", lambda: 32 << 30)
    assert MB._pf_headroom_ok() is True

    monkeypatch.setenv("KYOJIN_MLX_CHUNK", "4096")
    assert MB._pf_headroom_ok() is False
    monkeypatch.delenv("KYOJIN_MLX_CHUNK", raising=False)

    monkeypatch.setattr(KB, "reclaimable_bytes", lambda: 8 << 30)
    assert MB._pf_headroom_ok() is False

    monkeypatch.setattr(KB, "reclaimable_bytes", lambda: 32 << 30)
    rt.active_bytes = lambda: 75 << 30
    assert MB._pf_headroom_ok() is False


def test_bp_pf_max_shares_medium_suffixes_without_changing_mix_bp_max(monkeypatch):
    # Mix guard still uses BP_MAX = 512
    g = SimpleNamespace(nodes=[SimpleNamespace(block="attn_gqa", state="kv0"), SimpleNamespace(block="dense_mlp", state=None)])
    ln = SimpleNamespace(st=SimpleNamespace(ex=SimpleNamespace(g=g)), s=SimpleNamespace(ids=[0] * 600), nxt=None, off=0, pos=0)
    w_mix = SimpleNamespace(lone=False, _mix_a=None, lanes={0: ln})
    w_mix._mix_auto = lambda: MB.Wave._mix_auto(w_mix)
    monkeypatch.delenv("KYOJIN_MLX_MIX_ROWS", raising=False)
    assert MB.BP_MAX == 512 and MB.BP_PF_MAX == 2048
    assert MB.Wave._mix_flag(w_mix) == 0

    # _batch_prefill accepts two 1800-row continuations in one pass
    seen = []
    p1 = SimpleNamespace(s=SimpleNamespace(ids=[1] * 1800, vl=False), pos=0, off=0, nxt=None)
    p2 = SimpleNamespace(s=SimpleNamespace(ids=[2] * 1800, vl=False), pos=0, off=0, nxt=None)
    w = MB.Wave.__new__(MB.Wave)
    w.engine = SimpleNamespace(chunk_override=2048, stats={}, pc_on=False)
    w._mix_ok = lambda pres, dec: False
    w._bp_auto = lambda ln_: True
    w._gate_prefills = lambda pres, dec: pres
    w._watch_queue = lambda eng: None
    w._prefill_begin = lambda ln_: None
    w._prefill_end = lambda ln_, budget: 2048
    w._pf_gate = None
    w._run_packed = lambda dec, packed: seen.append([len(p[1]) for p in packed]) or True
    monkeypatch.setattr(MB, "BATCH_PREFILL", "auto")
    assert w._batch_prefill([p1, p2], []) is True
    assert seen == [[1024, 1024]]

    # Test monkeypatching BP_MAX still clamps _batch_prefill
    monkeypatch.setattr(MB, "BP_MAX", 16)
    seen.clear()
    assert w._batch_prefill([p1, p2], []) is False
    assert seen == []


def test_flags_docstrings_match_default_one():
    assert flags.FLAGS["fp8stored"].default == "1"
    assert flags.FLAGS["kstored"].default == "1"
    assert "Value 1 (default)" in flags.FLAGS["fp8stored"].doc
    assert "default 1" in SRW.fp8stored.__doc__
    assert "default 1" in SRW.kstored.__doc__


def test_prefill_cache_scope_clears_dense_memos_and_keeps_empty_cache(monkeypatch):
    import sys
    from kyojin_core.kv import packed_slots as PS
    events = []
    fake_ap = SimpleNamespace(clear_dense_memo=lambda: events.append("ap"))
    fake_dsa = SimpleNamespace(clear_dense_memo=lambda: events.append("dsa"))
    monkeypatch.setitem(sys.modules, "kyojin_core.ext.mlx.attn_prefill", fake_ap)
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.mlx_mla_dsa", fake_dsa)
    rt = SimpleNamespace(empty_cache=lambda: events.append("empty"), set_cache_limit=lambda v: events.append(("lim", v)))
    monkeypatch.setattr(MM, "_rt", lambda: rt)
    monkeypatch.setattr(MM, "prefill_cache_want", lambda mx, pos_end=None: 0)

    assert not PS.dense_memo_active()
    # Even when cache wasn't raised, dense memos are enabled inside scope and cleared on exit (including nested scopes)
    with MM.prefill_cache_scope(mx=object()) as outer:
        assert PS.dense_memo_active() and not outer.raised
        with MM.prefill_cache_scope(mx=object()):
            assert PS.dense_memo_active()
        assert PS.dense_memo_active() and events == []
    assert not PS.dense_memo_active() and events == ["ap", "dsa"]

    # When raised, empty_cache + restore limit still run (ef941aea4 respected)
    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with MM.prefill_cache_scope(mx=object()) as sc:
            sc.raised, sc.saved = True, 1234
            assert PS.dense_memo_active()
            raise RuntimeError("boom")
    assert not PS.dense_memo_active() and events == ["ap", "dsa", "empty", ("lim", 1234)]


def test_msattn_nax_limits_wide_and_narrow(monkeypatch):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import msattn as MA, tuning

    MA._nax_limits.cache_clear()
    monkeypatch.setattr(tuning, "chip", lambda: {"cores": 64})
    assert MA._nax_limits() == (4, 4096)

    MA._nax_limits.cache_clear()
    monkeypatch.setattr(tuning, "chip", lambda: {"cores": 10})
    assert MA._nax_limits() == (8, 2048)

    MA._nax_limits.cache_clear()
    monkeypatch.setattr(tuning, "chip", lambda: {"cores": 64, "sdpa_nax_sessions": 6, "sdpa_nax_window": 3072})
    assert MA._nax_limits() == (6, 3072)

    MA._nax_limits.cache_clear()
    monkeypatch.setattr(tuning, "chip", lambda: {"cores": 64})
    if mx.metal.is_available():
        old = mx.default_device()
        mx.set_default_device(mx.gpu)
        try:
            q_g4 = mx.zeros((4, 32, 1, 128), dtype=mx.float16)
            k_g4 = [mx.zeros((1, 8, 4200, 128), dtype=mx.float16) for _ in range(4)]
            assert MA._nax_takes(q_g4, k_g4, 4096) is True
            assert MA._nax_takes(q_g4, k_g4, 2048) is True
            assert MA._nax_takes(q_g4, k_g4, 8192) is False
            assert MA._nax_takes(q_g4[:3], k_g4[:3], 2048) is False
            q_g2 = mx.zeros((4, 16, 1, 128), dtype=mx.float16)
            k_g2 = [mx.zeros((1, 8, 4200, 128), dtype=mx.float16) for _ in range(4)]
            assert MA._nax_takes(q_g2, k_g2, 2048) is True
            assert MA._nax_takes(q_g2, k_g2, 4096) is False
        finally:
            mx.set_default_device(old)
    MA._nax_limits.cache_clear()


# ------------------------------------------------------------------ 2. Live MLX / Metal GPU tests
def _need_metal():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    return mx


@pytest.mark.parametrize("E,P,topk,B", [
    (1, 32, 1, 16),
    (16, 64, 2, 16),
    (128, 2048, 8, 16),
    (255, 2040, 8, 32),
    (256, 4096, 8, 32),
    (257, 2056, 8, 32),
    (384, 6144, 6, 32),
    (512, 8192, 8, 32),
    (256, 4096, 8, 64),
])
def test_moe_rows_plan_parallel_exact(E, P, topk, B):
    mx = _need_metal()
    from kyojin_core.ext.mlx import moe_rows as MR
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(E * 31 + P + B)
        ids_np = rng.integers(0, E, size=(P,), dtype=np.int32)
        if E > 4:
            ids_np[:P // 4] = 0                                      # skew + potentially empty experts
        wts_np = rng.random(P, dtype=np.float32)
        ids, wts = mx.array(ids_np), mx.array(wts_np)
        tok, ids_s, wts_s, inv, cum, roff, (btab,) = MR.plan(ids, wts, E, topk, (B,))
        mx.eval(tok, ids_s, wts_s, inv, cum, roff, btab)

        counts = np.bincount(ids_np, minlength=E).astype(np.uint32)
        cum_ref = np.concatenate([np.zeros(1, np.uint32), np.cumsum(counts, dtype=np.uint32)])
        roff_ref = np.concatenate([cum_ref[:-1], P + cum_ref[:-1], np.array([2 * P], np.uint32)])
        nb, = MR.block_caps(P, E, (B,))
        bt_ref = np.full((nb,), 0xFFFFFFFF, dtype=np.uint32)
        entries = [(e << 16) | (b * B // 16) for e in range(E) for b in range((int(counts[e]) + B - 1) // B)]
        bt_ref[:len(entries)] = entries

        assert np.array_equal(np.array(cum), cum_ref)
        assert np.array_equal(np.array(roff), roff_ref)
        assert np.array_equal(np.array(btab), bt_ref)
        inv_np = np.array(inv)
        assert np.array_equal(np.sort(inv_np), np.arange(P, dtype=np.uint32))
        assert np.array_equal(np.array(ids_s)[inv_np], ids_np)
        assert np.array_equal(np.array(wts_s)[inv_np], wts_np)
        assert np.array_equal(np.array(tok)[inv_np], np.arange(P, dtype=np.uint32) // topk)
    finally:
        mx.set_default_device(old)


@pytest.mark.parametrize("dt", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("shape,block,e4m3", [
    ((1, 1, 16), 16, True),
    ((1, 3, 32), 32, False),
    ((1, 256, 512), 16, True),
    ((1, 256, 512), 32, False),
])
def test_fp4_blocks_vec4_bitwise_exact(dt, shape, block, e4m3):
    mx = _need_metal()
    from kyojin_core.ext.mlx import fp4_blocks as FB, fp4pack as P4
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.weights import fake_quant as FQ
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(123 + shape[1] + block)
        x = mx.array((rng.standard_normal(shape) * 2.0).astype(np.float32)).astype(getattr(mx, dt))
        y, codes, scales = FB.fp4_rows(x, block, e4m3)
        ref = (FQ.fp4_e4m3 if e4m3 else FQ.fp4_ue8m0)(get_ops("mlx"), x)
        mx.eval(y, codes, scales, ref)
        assert int((y != ref).sum()) == 0
        assert int((P4.unpack(codes, scales, block, e4m3, x.dtype) != y).sum()) == 0
    finally:
        mx.set_default_device(old)


def test_attn_prefill_and_dsa_dense_memo_dedup_and_clear(monkeypatch):
    mx = _need_metal()
    from kyojin_core.backends import mlx_mla_dsa as MD
    from kyojin_core.ext.mlx import attn_prefill as AP, fp4pack as F4, fp4pool as FP, pfnomirror as PNF
    if not AP.available():
        pytest.skip("no NAX matmul on this GPU")
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        AP.clear_dense_memo()
        MD.clear_dense_memo()
        T, H, D, N, W = 128, 64, 512, 300, 128
        raw = (mx.random.normal((1, 512, D), key=mx.random.key(9)) * 0.5).astype(mx.float16)
        codes, scales = F4.pack(raw, 16, True)
        view = FP.PackedView(codes[None], scales[None], N, mx.float16, None, 16, True, True, slots=object, gen=1)
        q = (mx.random.normal((1, H, T, D), key=mx.random.key(10)) * 0.5).astype(mx.float16)
        win = (mx.random.normal((1, W + T, D), key=mx.random.key(11)) * 0.5).astype(mx.float16)
        idxs = mx.random.randint(0, N, (1, T, 96), key=mx.random.key(12))

        calls, real = [], PNF.dense_rows
        monkeypatch.setattr(PNF, "dense_rows", lambda *a: calls.append(a[2]) or real(*a))

        # Outside prefill_cache_scope: never memoizes or pins global RAM
        o_out1 = AP.sparse_attention(q, win, view, idxs, 0.0442, mx.zeros((H,)), W)
        o_out2 = AP.sparse_attention(q, win, view, idxs, 0.0442, mx.zeros((H,)), W)
        assert calls == [N, N] and AP._dense_memo == [] and mx.array_equal(o_out1, o_out2)

        # Inside prefill_cache_scope: dedups across layers sharing the pool and clears on exit
        calls.clear()
        with MM.prefill_cache_scope(mx=mx):
            o1 = AP.sparse_attention(q, win, view, idxs, 0.0442, mx.zeros((H,)), W)
            o2 = AP.sparse_attention(q, win, view, idxs, 0.0442, mx.zeros((H,)), W)
            assert calls == [N] and len(AP._dense_memo) == 1 and mx.array_equal(o1, o2)
        assert AP._dense_memo == []

        # index_k memoization: empty outside scope, deduped inside, cleared on exit
        ik_raw = (mx.random.normal((1, 512, 128), key=mx.random.key(13)) * 0.5).astype(mx.float16)
        ic, isc = F4.pack(ik_raw, 32, False)
        ik_view = FP.PackedView(ic[None], isc[None], 256, mx.float16, None, 32, False, False, slots=SimpleNamespace(codec=F4), gen=2)
        dcalls, dreal = [], MD._DSA.dense
        monkeypatch.setattr(MD._DSA, "dense", lambda pool: dcalls.append(int(pool.n)) or dreal(pool))
        k_out1 = MD._dense_index_k(ik_view)
        k_out2 = MD._dense_index_k(ik_view)
        assert dcalls == [256, 256] and MD._idx_dense_memo == [] and mx.array_equal(k_out1, k_out2)

        dcalls.clear()
        with MM.prefill_cache_scope(mx=mx):
            k1 = MD._dense_index_k(ik_view)
            k2 = MD._dense_index_k(ik_view)
            assert dcalls == [256] and len(MD._idx_dense_memo) == 1 and mx.array_equal(k1, k2)
        assert MD._idx_dense_memo == []
    finally:
        AP.clear_dense_memo()
        MD.clear_dense_memo()
        mx.set_default_device(old)


def test_dense_memo_invalidated_on_rewind_and_in_place_append():
    mx = _need_metal()
    from kyojin_core.backends import mlx_mla_dsa as MD, mlx_mla_dsa_cache as MC
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        MD.clear_dense_memo()
        cache = MC.MlaDsaCache(1)
        sl = cache.keys
        ones = mx.ones((1, 64, 128), dtype=mx.float16)
        twos = mx.full((1, 32, 128), 2.0, dtype=mx.float16)
        mx.eval(ones, twos)
        with MM.prefill_cache_scope(mx=mx):
            sl[0] = ones
            v1 = cache.keys_view(0)
            d1 = MD._dense_index_k(v1)
            mx.eval(d1)
            assert float(mx.max(mx.abs(d1 - ones))) == 0.0

            sl.rewind(0, 32)
            sl.append_rows_tail(0, twos)
            v2 = cache.keys_view(0)
            assert v2.n == v1.n == 64 and v2.gen > v1.gen
            d2 = MD._dense_index_k(v2)
            mx.eval(d2)
            assert float(mx.max(mx.abs(d2[:, :32] - ones[:, :32]))) == 0.0
            assert float(mx.max(mx.abs(d2[:, 32:] - twos))) == 0.0
            assert len(MD._idx_dense_memo) == 1
        assert MD._idx_dense_memo == []
    finally:
        MD.clear_dense_memo()
        mx.set_default_device(old)


def test_stored_route_fp4_rows_min_3_and_qmm_gs_no_pad_above_32(monkeypatch):
    mx = _need_metal()
    from kyojin_core.ext.mlx import foreign_linear as FL, foreign_pack as FP
    from tests import pack_ref
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        assert SR.FP4_ROWS_MIN == 3
        rng = np.random.default_rng(77)
        for fmt in ("nvfp4", "mxfp4"):
            n, k = 4096, 4096
            qs = rng.integers(0, 256, (n, k // 2), np.uint8)
            meta = (rng.integers(0x28, 0x48, (n, k // 16), np.uint8).view(np.uint16).reshape(n, k // 32)
                    if fmt == "nvfp4" else rng.integers(120, 132, (n, k // 32), np.uint8))
            gs = np.float32(0.01 if fmt == "nvfp4" else 1.0)
            pk = FP.Pack(fmt, n, k, qs, meta, gs)
            d = FL.DevPack(pk)
            assert d.route(3) == "_fp4_rows"
            assert d.route(8) == "_fp4_rows"
            assert d.route(9) == "_wide"
            x = mx.array(rng.standard_normal((3, k)).astype(np.float16) * 0.1)
            got = np.array(d.apply(x)).astype(np.float64)
            w = pack_ref.dequant(pk).astype(np.float64)
            ref = np.array(x).astype(np.float64) @ w.T
            assert (np.abs(got - ref) <= 2e-3 * np.abs(ref) + 2e-5 * (np.abs(np.array(x).astype(np.float64)) @ np.abs(w).T) + 1e-4).all()

        # Verify _qmm_gs skips zero-padding for 33 <= R < 48 while keeping it for 16 < R <= 32 when not _good_class()
        n, k = 5120, 4192
        pk = FP.Pack("mxfp4", n, k, rng.integers(0, 256, (n, k // 2), np.uint8), rng.integers(120, 132, (n, k // 32), np.uint8), np.float32(1.0))
        d = FL.DevPack(pk)
        assert not d._good_class()
        seen_rows = []
        real_qmm = mx.quantized_matmul
        monkeypatch.setattr(mx, "quantized_matmul", lambda x_, *a, **kw: seen_rows.append(int(x_.shape[0])) or real_qmm(x_, *a, **kw))
        d._zq(mx.zeros((24, k), dtype=mx.float16))
        d._zq(mx.zeros((40, k), dtype=mx.float16))
        assert seen_rows == [48, 40]
    finally:
        mx.set_default_device(old)


def test_compiled_sampled_batch_verify_matches_eager_and_separates_keys():
    mx = _need_metal()
    from kyojin_core.backends import mlx_batch_decode as BD
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        V, D = 64, 16
        w0 = mx.random.normal((V, D), key=mx.random.key(1))
        w1 = mx.random.normal((D, D), key=mx.random.key(2))
        mx.eval(w0, w1)

        class TinyLane:
            compile = True
            max_rows = 8
            aux = ("tap",)
            aux_mean = False
            drafter = None

            def __init__(self, st):
                self.ex = SimpleNamespace(w=w0, be=None, state=st, vision=None)
                self.n = 0

            def drop_caps(self):
                pass

            def _row_tables(self):
                return ()

            _ple_nodes = ()

            def _set_live(self, n, bmin=0, mincap=0, rows=None):
                return max(bmin, 8)

        def forward(lanes, toks, poss, prof=None, R=1, caps=None, arrays=None, inputs=None, out="logits", head="all", seg_lens=None, flat=None):
            t, p = arrays if arrays is not None else (mx.array(toks, dtype=mx.int32), mx.array(poss, dtype=mx.int32))
            h = mx.take(w0, t, axis=0) @ w1.T + p[:, None].astype(mx.float32) * 0.01
            if caps is not None:
                caps["tap"] = h
            return h @ w0.T

        rounds = GD.CompiledRounds(BD.XP)
        rounds.forward = forward
        rounds.COMPILE_AFTER = 1

        lanes_g = [TinyLane({"k": mx.zeros((1,))}) for _ in range(2)]
        lanes_e = [TinyLane({"k": mx.zeros((1,))}) for _ in range(2)]
        lanes_s = [TinyLane({"k": mx.zeros((1,))}) for _ in range(2)]

        # Equal and ragged verify rows
        for rows in ([[1, 2, 3, 4], [5, 6, 7, 8]], [[1, 2, 3, 4], [5, 6]]):
            rounds.COMPILE = False
            lg_e, tp_e = rounds.batch_verify(lanes_e, rows, greedy=False)
            mx.eval(*lg_e, *tp_e)
            rounds.COMPILE = True
            # First call warms, second traces, third runs compiled (compare at matching lane positions)
            for _ in range(3):
                for le, ls in zip(lanes_e, lanes_s):
                    ls.n = le.n - max(len(r) for r in rows)
                lg_s, tp_s = rounds.batch_verify(lanes_s, rows, greedy=False)
                mx.eval(*lg_s, *tp_s)
            for a, b in zip(lg_s, lg_e):
                assert a.shape == b.shape and mx.allclose(a, b, atol=1e-5)
            for a, b in zip(tp_s, tp_e):
                assert a.shape == b.shape and mx.allclose(a, b, atol=1e-5)

        # Greedy verify also compiles into its own separate key (no "logits")
        am_g, _ = rounds.batch_verify(lanes_g, [[1, 2, 3, 4], [5, 6, 7, 8]], greedy=True)
        am_g, _ = rounds.batch_verify(lanes_g, [[1, 2, 3, 4], [5, 6, 7, 8]], greedy=True)
        assert any("logits" in k for k in rounds._VPROGS)
        assert any("logits" not in k for k in rounds._VPROGS)
        assert [len(x) for x in am_g] == [4, 4]
    finally:
        mx.set_default_device(old)


def test_msattn_live_metal_parity_b4_w4096():
    mx = _need_metal()
    from kyojin_core.ext.mlx import msattn as MA, tuning
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        MA._nax_limits.cache_clear()
        B, Hq, Hk, D, W = 4, 32, 8, 128, 4096
        cap = W + 64
        ks = [(mx.random.normal((1, Hk, cap, D), key=mx.random.key(20 + i)) * 0.1).astype(mx.float16) for i in range(B)]
        vs = [(mx.random.normal((1, Hk, cap, D), key=mx.random.key(30 + i)) * 0.1).astype(mx.float16) for i in range(B)]
        q = (mx.random.normal((B, Hq, 1, D), key=mx.random.key(40)) * 0.1).astype(mx.float16)
        lens = mx.array([W + 32 - i for i in range(B)], dtype=mx.int32)
        scale = float(D ** -0.5)
        if tuning.gpu_cores() >= 32:
            assert MA._nax_takes(q, ks, W) is True
        got = MA.sdpa_len_sessions(q, ks, vs, scale, lens, window=W)
        ref = MA._R.sessions(q, ks, vs, scale, lens=lens, window=W)
        mx.eval(got, ref)
        assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) < 5e-4
    finally:
        mx.set_default_device(old)
