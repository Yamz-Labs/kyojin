"""MlxEngine multi-session batching (server/mlx_batch.py + backends/mlx_batch_decode.py): concurrent greedy requests served in ONE batched decode pass per
token equal the same requests served one after the other (serial engine). Toy qwen3_5_moe graph, MLX CPU, fp32 stream."""
import os
import sys
import threading

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph"))

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.server.mlx_engine import MlxEngine  # noqa: E402

CAP, CHUNK = 96, 8


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


@pytest.fixture(scope="module")
def tw():
    import test_router_fp32 as R
    from test_mlx_rowtable_compile import _weights
    mx.set_default_device(mx.cpu)
    return _weights(R)


def _factory(tw):
    W, TC = tw

    def make():
        mx.set_default_device(mx.cpu)
        g = build(dict(TC), set(W))
        st = Stepper(Executor(g, MLXBackend(), lambda n: W.get(n), new_state_fixed(CAP)), chunk=CHUNK, compile=False)
        st.rebuild = make
        return st
    return make


def _collect(h):
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] != "tok":
            return toks, ev[1]
        toks.append(ev[1])


def _run(tw, prompts, max_new, concurrent, stop=()):
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5])
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        if concurrent:
            hs = []
            with eng.cv:                                   # all queued before the loop pops the first: one batch group
                for ids in prompts:
                    hs.append(eng.submit(list(ids), max_new=max_new, stop_ids=stop))
            res = [_collect(h) for h in hs]
        else:
            res = [_collect(eng.submit(list(ids), max_new=max_new, stop_ids=stop)) for ids in prompts]
        return res, dict(eng.stats)
    finally:
        eng.stop()


def _prompts():
    rs = np.random.RandomState(7)
    return [[int(t) for t in rs.randint(0, 97, n)] for n in (14, 21, 9)]


def test_batched_equals_serial(tw, monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_BATCH", raising=False)
    ref, _ = _run(tw, _prompts(), 12, concurrent=False)
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    got, stats = _run(tw, _prompts(), 12, concurrent=True)
    assert stats["batch_rounds"] > 0 and stats["batch_rows"] > stats["batch_rounds"], stats      # several rows per pass
    assert got == ref


def test_batched_stop_and_length(tw, monkeypatch):
    monkeypatch.delenv("KYOJIN_MLX_BATCH", raising=False)
    ref, _ = _run(tw, _prompts(), 12, concurrent=False)
    stop = (ref[0][0][3],)
    monkeypatch.delenv("KYOJIN_MLX_BATCH", raising=False)
    ref2, _ = _run(tw, _prompts(), 12, concurrent=False, stop=stop)
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    got, _ = _run(tw, _prompts(), 12, concurrent=True, stop=stop)
    assert got == ref2


def test_batch_rows_equal_solo_logits_any_order(tw):
    """row r of a batched step == the same session stepped alone, whatever the order / positions of the sessions (rope offsets are per session)"""
    from kyojin_core.backends.mlx_batch_decode import batch_step
    mk = _factory(tw)
    P = _prompts()
    for order in ((0, 1, 2), (2, 1, 0), (1, 0, 2)):
        ref = [mk() for _ in order]
        lanes = [mk() for _ in order]
        toks = []
        for r, i in enumerate(order):
            lg = ref[r].prefill(P[i])
            lanes[r].prefill(P[i])
            toks.append(int(mx.argmax(lg[-1]).item()))
        solo = []
        for r in range(len(order)):
            o = ref[r].step([toks[r]])
            solo.append((o[0] if isinstance(o, tuple) else o).reshape(-1))
        _, lg = batch_step(lanes, toks)
        for r in range(len(order)):
            assert float(mx.max(mx.abs(solo[r] - lg[r])).item()) < 1e-4, (order, r)


def test_batch_verify_rows_equal_solo(tw):
    """batched SPEC VERIFY (R rows per session, one batched rope with per-session offsets) == each session stepping its R rows alone"""
    from kyojin_core.backends.mlx_batch_decode import batch_verify
    mk = _factory(tw)
    P = _prompts()
    ref, lanes, rows = [mk() for _ in P], [mk() for _ in P], []
    for r, p in enumerate(P):
        lg = ref[r].prefill(p)
        lanes[r].prefill(p)
        t = int(mx.argmax(lg[-1]).item())
        rows.append([t, (t + 7) % 97, (t + 13) % 97])
    solo = []
    for r in range(len(P)):
        o = ref[r].step(rows[r])
        solo.append([int(v) for v in mx.argmax((o[0] if isinstance(o, tuple) else o), axis=-1).reshape(-1).tolist()])
    am, _ = batch_verify(lanes, rows)
    am = am.tolist() if hasattr(am, "tolist") else am
    for r in range(len(P)):
        assert int(am[r][-1]) == solo[r][-1], (r, am, solo)                    # Stepper.step returns the last row's logits
    assert [ln.n for ln in lanes] == [ln.n for ln in ref]


@pytest.mark.parametrize("round_", ["step", "verify"])
@pytest.mark.parametrize("first, then", [((0, 0), (-9, -9)), ((-9, -9), (0, 0)), ((0, 0), (0, -9))])
def test_compiled_rounds_follow_a_new_rope_delta(tw, monkeypatch, round_, first, then):
    """the same lanes over the same state maps, next turn: only the mrope delta changes (an image added or gone). The compiled decode step and the
    compiled verify == each lane alone: the delta is a constant of the trace, so it has to be part of the program key"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W, TC = tw
    wget, verify = W.get, round_ == "verify"                          # one object: lanes compile together only over the same weights

    def mk(compile_):
        g = build(dict(TC), set(W))
        assert "rope_pos" in g.inputs
        return Stepper(Executor(g, MLXBackend(), wget, new_state_fixed(CAP)), chunk=CHUNK, compile=compile_, aux=("l3.out",) if verify else ())
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    monkeypatch.setattr(BD.ROUNDS, "VERIFY_COMPILE_AFTER", 0)
    BD.ROUNDS.drop_programs()
    P = _prompts()[:2]
    lanes, ref = [mk(True) for _ in P], [mk(False) for _ in P]

    def turn(deltas, prompts):
        toks = []
        for ln, rf, p, d in zip(lanes, ref, prompts, deltas):
            for st in (ln, rf):
                st.ex.rope_delta = d                                  # what set_lane_vision leaves after an image prompt
                lg = st.prefill(p)
            toks.append(int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item()))
        if verify:                                                    # hidden-state taps: they move with the positions where an argmax may not
            rows = [[t, (t + 7) % 97, (t + 13) % 97] for t in toks]
            solo = [np.asarray(rf.step(row, rows="all", return_argmax=True)[1]) for rf, row in zip(ref, rows)]
            _, taps = BD.batch_verify(lanes, rows)
            for r, want in enumerate(solo):
                np.testing.assert_allclose(np.asarray(taps[r]), want, rtol=1e-5, atol=1e-4, err_msg=f"verify {deltas} {r}")
            return
        for _ in range(2):
            solo = [rf.step([t]) for rf, t in zip(ref, toks)]
            solo = [(o[0] if isinstance(o, tuple) else o).reshape(-1) for o in solo]
            _, lg = BD.batch_step(lanes, toks)
            for r, want in enumerate(solo):
                assert float(mx.max(mx.abs(want - lg[r])).item()) < 1e-4, ("step", deltas, r)
            toks = [int(mx.argmax(want).item()) for want in solo]

    turn(first, P)
    turn(then, [[5, 9, 11, 13]] * 2)
    progs, failed = (BD.ROUNDS._VPROGS, BD.ROUNDS._VNO) if verify else (BD.ROUNDS._PROGS, BD.ROUNDS._NO_COMPILE)
    assert progs and not failed                                       # the compiled round, not the eager pass


@pytest.mark.parametrize("aux", [("l3.out",), ("l2.x",), ("l1.out", "l3.out")])
def test_batch_verify_taps_equal_solo(tw, aux):
    """the drafter taps of a batched verify == each lane's Stepper.step taps (f32 GEMM rounding of the row block only), with every span FUSED
    (its fn returns span.outs only, as a real fused kernel does). "l3.out" lives inside the last span (moe block + final norm, whose only output
    is "hn"), "l2.x" is a span output: run_batch_mx dropped both (no taps -> the batched lanes' drafters starved after their first round)"""
    from kyojin_core.engine.fused_seams import _run_node
    from kyojin_core.graph.program import Span

    def fused(be, span, vals, weight, state):                                  # the span as one opaque kernel: only its outputs leave it
        loc = dict(vals)
        for n in span.nodes:
            _run_node(be, n, loc, weight, state)
        return {o: loc[o] for o in span.outs}
    from kyojin_core.backends.mlx_batch_decode import batch_verify
    W, TC = tw

    def mk():
        mx.set_default_device(mx.cpu)
        g = build(dict(TC), set(W))
        st = Stepper(Executor(g, MLXBackend(), lambda n: W.get(n), new_state_fixed(CAP)), chunk=CHUNK, compile=False, aux=aux)
        for s in st.ex._prog.steps:
            if isinstance(s, Span) and s.fn is not None:
                s.fn = fused
        return st
    P = _prompts()
    ref, lanes, rows = [mk() for _ in P], [mk() for _ in P], []
    for r, p in enumerate(P):
        lg = ref[r].prefill(p)
        lanes[r].prefill(p)
        t = int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item())
        rows.append([t, (t + 7) % 97, (t + 13) % 97])
    solo = []
    for r in range(len(P)):
        _, tp = ref[r].step(rows[r], rows="all", return_argmax=True)
        solo.append(np.asarray(tp))
    _, taps = batch_verify(lanes, rows)
    assert taps is not None and len(taps) == len(P)
    for r in range(len(P)):
        np.testing.assert_allclose(np.asarray(taps[r]), solo[r], rtol=1e-5, atol=1e-5)

def test_per_session_descriptor_is_not_row_sliced():
    """a batch hook returning one descriptor per state (qsa_indexer_batch: BlockRows list len N) feeds one descriptor to each
    lane: a list len N with R>1 is NOT row-sliced like the N*R row inputs"""
    from kyojin_core.engine.decode_plan import per_session
    a, b = object(), object()
    got = per_session(lambda r, args: args, [[a, b], [0, 1, 2, 3, 4, 5], "per-lane", mx.arange(6)], 6, [(0, 3), (3, 6)])[1]
    assert got[0] is b and got[1] == [3, 4, 5] and got[2] == "per-lane" and got[3].tolist() == [3, 4, 5]


def test_batch_verify_compiled_equal_eager(tw, monkeypatch):
    """batch_verify through the compiled program (R rows per lane, taps + recurrent captures as program outputs) == the eager batched pass"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W, TC = tw
    aux = ("l3.out",)
    wget = W.get

    def mk(compile_):
        mx.set_default_device(mx.cpu)
        g = build(dict(TC), set(W))
        return Stepper(Executor(g, MLXBackend(), wget, new_state_fixed(CAP)), chunk=CHUNK, compile=compile_, aux=aux)
    P = _prompts()[:2]
    ref, lanes, rows = [mk(False) for _ in P], [mk(True) for _ in P], []
    for r, p in enumerate(P):
        lg = ref[r].prefill(p)
        lanes[r].prefill(p)
        t = int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item())
        rows.append([t, (t + 7) % 97, (t + 13) % 97])
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
    ref_am, ref_taps = BD.batch_verify(ref, rows)
    comp_am, comp_taps = BD.batch_verify(lanes, rows)
    assert comp_am == ref_am, (comp_am, ref_am)
    assert (comp_taps is None) == (ref_taps is None)
    if ref_taps is not None:
        assert len(comp_taps) == len(ref_taps) == len(P)
        for a, b in zip(comp_taps, ref_taps):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)
    assert [ln.n for ln in lanes] == [ln.n for ln in ref]
    assert len(BD.ROUNDS._VPROGS) == 1 and not BD.ROUNDS._VNO, (BD.ROUNDS._VPROGS, BD.ROUNDS._VNO)


def test_a_verify_program_moves_to_the_next_lane_set(tw, monkeypatch):
    """the verify of other lanes with the same structure runs the program already traced, on their own states: tokens, taps and rows == the eager pass"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W, TC = tw
    wget = W.get
    mx.set_default_device(mx.cpu)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    P = [*_prompts()[:2], _prompts()[0][:-1]]
    got = {}
    for on in (False, True):
        monkeypatch.setattr(BD.ROUNDS, "COMPILE", on)
        BD.ROUNDS._VPROGS.clear(); BD.ROUNDS._VSEEN.clear(); BD.ROUNDS._VNO.clear()
        L = []
        for p in P:
            L.append(Stepper(Executor(build(dict(TC), set(W)), MLXBackend(), wget, new_state_fixed(CAP)), chunk=CHUNK, compile=on, aux=("l3.out",)))
            L[-1].prefill(p)
        out = [BD.batch_verify(S, [[5 + i, 9, 13 + i] for i in range(2)]) for S in (L[:2], L[1:], [L[2], L[0]], L[:2])]
        got[on] = [(am, [np.asarray(t) for t in taps]) for am, taps in out]
        assert len(BD.ROUNDS._VPROGS) == int(on) and not BD.ROUNDS._VNO
    for (a, ta), (b, tb) in zip(got[True], got[False]):
        assert a == b
        for x, y in zip(ta, tb):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def _run_events(eng, prompts, max_new, concurrent, stop=()):
    """Submit prompts and return [(toks, reason, stats), ...]."""
    def drain(h):
        toks = []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] == "tok":
                toks.append(ev[1])
            else:
                return toks, ev[1], ev[2]
    if concurrent:
        hs = []
        with eng.cv:
            for ids in prompts:
                hs.append(eng.submit(list(ids), max_new=max_new, stop_ids=stop))
        return [drain(h) for h in hs]
    return [drain(eng.submit(list(ids), max_new=max_new, stop_ids=stop)) for ids in prompts]


def test_4u_multiturn_cached_tokens_gt_zero(tw, monkeypatch):
    """4 concurrent users across 2 turns (prompts <= chunk so old chunk-aligned logic saved 0 snapshots):
    Turn 2 must reuse Turn 1 snapshots (cached_tokens > 0 for all 4 users) and match serial output."""
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    monkeypatch.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", 8)
    rs = np.random.RandomState(19)
    p_turn1 = [[int(t) for t in rs.randint(0, 97, 14)] for _ in range(4)]
    follow = [[int(t) for t in rs.randint(0, 97, 5)] for _ in range(4)]

    # Serial reference for both turns
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "0")
    eng_ref = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=32)
    eng_ref.start()
    assert eng_ref.ready.wait(120) and eng_ref.load_error is None
    try:
        ref1 = _run_events(eng_ref, p_turn1, 6, concurrent=False)
        p_turn2 = [p_turn1[i] + ref1[i][0] + follow[i] for i in range(4)]
        ref2 = _run_events(eng_ref, p_turn2, 6, concurrent=False)
    finally:
        eng_ref.stop()

    # Batched 4u run with chunk=32 > len(p_turn1[i])=14 (reproduces BIG_CHUNK > len(prompt) case)
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=32, slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        got1 = _run_events(eng, p_turn1, 6, concurrent=True)
        assert [g[0] for g in got1] == [r[0] for r in ref1]
        assert eng.status()["pc_snapshots"] >= 4
        p_turn2_b = [p_turn1[i] + got1[i][0] + follow[i] for i in range(4)]
        got2 = _run_events(eng, p_turn2_b, 6, concurrent=True)
        assert [g[0] for g in got2] == [r[0] for r in ref2]
        cached = [g[2]["cached_tokens"] for g in got2]
        assert all(c >= len(p_turn1[i]) for i, c in enumerate(cached)), cached
    finally:
        eng.stop()


def test_a_cancelled_reply_is_not_read_again(tw, monkeypatch):
    """two users decoding, one cancels mid reply: its next turn (same history, then more) starts from what that lane had read, and answers as a cold
    server does"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "1")
    P = _prompts()[:2]
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        with eng.cv:
            hs = [eng.submit(list(ids), max_new=40, stop_ids=()) for ids in P]
        got = [hs[0].events.get(timeout=120)[1] for _ in range(4)]
        hs[0].cancelled.set()
        while (ev := hs[0].events.get(timeout=120))[0] == "tok":
            got.append(ev[1])
        assert ev[1] == "cancelled"
        _collect(hs[1])
        turn2 = P[0] + got + [5, 9, 11]
        (again,) = _run_events(eng, [turn2], 5, concurrent=False)
    finally:
        eng.stop()
    cold, _ = _run(tw, [turn2], 5, concurrent=False)
    assert again[2]["cached_tokens"] >= len(P[0]) + len(got) - 1, (again[2], len(got))
    assert (again[0], again[1]) == cold[0]


def test_4u_shared_prefix_cooperative_cache(tw, monkeypatch):
    """4 cold concurrent users sharing a common prefix cooperatively reuse snapshots during prefill."""
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    monkeypatch.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", 8)
    rs = np.random.RandomState(23)
    shared = [int(t) for t in rs.randint(0, 97, 24)]
    prompts = [shared + [int(t) for t in rs.randint(0, 97, 5)] for _ in range(4)]

    monkeypatch.setenv("KYOJIN_MLX_BATCH", "0")
    ref, _ = _run(tw, prompts, 6, concurrent=False)

    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=32, slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        got = _run_events(eng, prompts, 6, concurrent=True)
        assert [(g[0], g[1]) for g in got] == ref
        cached = [g[2]["cached_tokens"] for g in got]
        assert sum(cached) > 0 and max(cached) >= 16, cached
    finally:
        eng.stop()


def test_batched_ablation_armed_on_lanes(tw, monkeypatch):
    """Batched lanes must arm `_arm_ablation` and `run_batch_mx` must apply `ex.patch` identically to serial decode."""
    mk = _factory(tw)
    # Find an output node id we can deterministically perturb via ex.patch (simulating --ablation projection)
    probe = mk()
    target_nid = next(n.id for n in probe.ex.g.nodes if n.block == "linear" and len(n.outs) == 1)
    arm_calls = []

    def make_patch_arm(orig_arm):
        def _arm(st):
            st = orig_arm(st)
            st.ex.patch = {**getattr(st.ex, "patch", {}), target_nid: lambda y: y * 0.75 + 0.05}
            arm_calls.append(st)
            return st
        return _arm

    prompts = _prompts()
    # Unpatched serial baseline
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "0")
    unpatched, _ = _run(tw, prompts, 8, concurrent=False)

    # Patched serial reference
    eng_s = MlxEngine(mk, ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5])
    eng_s._arm_ablation = make_patch_arm(eng_s._arm_ablation)
    eng_s.start()
    assert eng_s.ready.wait(120) and eng_s.load_error is None
    try:
        ref = [(g[0], g[1]) for g in _run_events(eng_s, prompts, 8, concurrent=False)]
    finally:
        eng_s.stop()

    # Patched batched run
    arm_calls.clear()
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng_b = MlxEngine(mk, ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], slots=4)
    eng_b._arm_ablation = make_patch_arm(eng_b._arm_ablation)
    eng_b.start()
    assert eng_b.ready.wait(120) and eng_b.load_error is None
    try:
        got = [(g[0], g[1]) for g in _run_events(eng_b, prompts, 8, concurrent=True)]
        assert eng_b.stats["batch_rounds"] > 0
        assert len(arm_calls) >= 4                             # main stepper + 3 batch lanes all armed
        assert got == ref
        assert got != unpatched                                # patch actually took effect
    finally:
        eng_b.stop()


def test_retrace_clears_lane_pool(tw, monkeypatch):
    """a flag change must reset and clear `_lane_pool` when admin flags change."""
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        _run_events(eng, _prompts()[:2], 4, concurrent=True)
        assert len(getattr(eng, "_lane_pool", [])) >= 2
        eng.on_flags_changed()
        import time
        deadline = time.time() + 10
        while eng.stats.get("retraces", 0) < 1 and time.time() < deadline:
            time.sleep(0.02)
        assert eng.stats["retraces"] == 1
        assert getattr(eng, "_lane_pool", []) == []
        # Next batch rebuilds lanes cleanly
        res = _run_events(eng, _prompts()[:2], 4, concurrent=True)
        assert all(r[1] == "length" and len(r[0]) == 4 for r in res)
    finally:
        eng.stop()


def test_batched_oom_recovers_cleanly_across_all_lanes(tw, monkeypatch):
    """OOM in batched decode terminates every active lane cleanly with reason='memory', drops snaps & pool, and leaves engine healthy."""
    from kyojin_core.backends import mlx_batch_decode as MBD
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        real_step = MBD.batch_step
        calls = [0]

        def boom(*a, **kw):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("[metal::malloc] Attempting to allocate 99 GB")
            return real_step(*a, **kw)

        monkeypatch.setattr(MBD, "batch_step", boom)
        res = _run_events(eng, _prompts(), 6, concurrent=True)
        assert all(r[1] == "memory" and "error" in r[2] for r in res), res
        assert eng.snaps == []
        assert getattr(eng, "_lane_pool", []) == []
        assert eng.status()["sessions"] == 0

        # Engine continues serving normally after OOM recovery
        res2 = _run_events(eng, _prompts()[:2], 4, concurrent=True)
        assert all(r[1] == "length" and len(r[0]) == 4 for r in res2), res2
    finally:
        eng.stop()


def test_batched_disk_restore_in_admit(tw, tmp_path, monkeypatch):
    """mlx_batch.admit() restores deeper disk checkpoints when RAM snapshots are empty."""
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_KV_BITS", "KYOJIN_CED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_KV_DISK", str(tmp_path))
    monkeypatch.setenv("KYOJIN_KV_DISK_BLOCK", "8")
    from kyojin_core.engine import kv_disk as _kvd
    monkeypatch.setattr(_kvd, "PAGE", 256)
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")

    rs = np.random.RandomState(31)
    p1 = [int(t) for t in rs.randint(0, 97, 29)]
    p2 = [int(t) for t in rs.randint(0, 97, 15)]

    # Engine A warms p1 to disk
    eng_a = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=CHUNK)
    eng_a.open_disk(None, "qwen3_5_toy")
    eng_a.start()
    assert eng_a.ready.wait(120) and eng_a.load_error is None
    try:
        ref = _run_events(eng_a, [p1, p2], 5, concurrent=False)
    finally:
        eng_a.stop()

    # Engine B starts cold (empty RAM snaps) and serves [p1, p2] concurrently in batch mode
    eng_b = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=CHUNK, slots=4)
    eng_b.open_disk(None, "qwen3_5_toy")
    eng_b.start()
    assert eng_b.ready.wait(120) and eng_b.load_error is None
    try:
        got = _run_events(eng_b, [p1, p2], 5, concurrent=True)
        assert [g[0] for g in got] == [r[0] for r in ref]
        assert got[0][2]["cached_tokens"] == len(p1) - 1       # the prompt-end checkpoint (one row before it) restored from disk
        assert eng_b.stats["kv_disk_hit"] >= 1
    finally:
        eng_b.stop()


def test_batched_pf_chunk_interleaves_with_decode(tw, monkeypatch):
    """PF_CHUNK bounds prefill piece sizes in batch mode and interleaves joiner prefill with active decode."""
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    monkeypatch.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", 8)
    pf_sizes = []
    mk = _factory(tw)
    from kyojin_core.backends import mlx_batch_decode as _BD
    _bp = _BD.batch_prefill

    def tracked_bp(lanes, parts, head="none"):           # a cross-lane batched piece: R rows per lane
        pf_sizes.append(len(parts[0]))
        return _bp(lanes, parts, head)
    monkeypatch.setattr(_BD, "batch_prefill", tracked_bp)

    def tracked_make():
        st = mk()
        orig_pf = st.prefill

        def wrapped(ids, *a, **kw):                      # pass ahead= / tail_keep= through (prefill_ahead_ok reads the signature)
            pf_sizes.append(len(ids))
            return orig_pf(ids, *a, **kw)
        st.prefill = wrapped
        st.rebuild = tracked_make
        return st

    rs = np.random.RandomState(41)
    p_short = [int(t) for t in rs.randint(0, 97, 6)]
    p_long = [int(t) for t in rs.randint(0, 97, 30)]
    eng = MlxEngine(tracked_make, ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=32, slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        # pf_full off: every piece is bounded by the batch sub-chunk (never a 30-token unchunked prefill despite chunk=32)
        eng.batch_pf_full = False
        pf_sizes.clear()
        res = _run_events(eng, [p_short, p_long], 6, concurrent=True)
        assert all(r[1] == "length" and len(r[0]) == 6 for r in res)
        assert pf_sizes and max(pf_sizes) <= 8, pf_sizes
        # pf_full on (the warm-up default when RAM allows): while nobody decodes a lane may read up to the full chunk (32), never more
        eng.batch_pf_full = True
        pf_sizes.clear()
        res = _run_events(eng, [p_short, p_long], 6, concurrent=True)
        assert all(r[1] == "length" and len(r[0]) == 6 for r in res)
        assert pf_sizes and max(pf_sizes) <= 32, pf_sizes             # (the prefix cache of the first run may restore most of both prompts)
    finally:
        eng.stop()


def test_measured_state_bytes_snap_budget_and_tap_bytes(tw, monkeypatch):
    """Bug 1 regression: lazy FixedMlaKV is 0 bytes in self.empty before warmup, but _measured_state_bytes > 0 after warmup,
    _snap_budget_bytes is non-None, the snapshot byte measure (_snap_parts) includes tap_tail arrays, and serve_batch resets engine.st."""
    from kyojin_core.engine.stepper_prefix import StateEntries
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        assert eng._snap_bytes(eng.empty) == 0                  # empty snapshot pre-warmup has 0 lazy bytes
        assert eng._measured_state_bytes > 0                   # post-warmup measurement catches real FixedMlaKV bytes
        assert eng._snap_budget_bytes is not None              # budget is active (not dead None)
        # tap_tail arrays must be counted in a snapshot entry's bytes
        tap_arr = mx.zeros((16, 32), dtype=mx.float16)
        entries = StateEntries(eng._snap_parts)
        b_no_tap = entries.nbytes(([1, 2], eng.empty, None, "exact"))
        b_with_tap = entries.nbytes(([1, 2], eng.empty, (0, [tap_arr], 16), "exact"))
        assert b_with_tap - b_no_tap == int(tap_arr.nbytes)
        # Solo request fills engine.st, then batch entry resets engine.st (no extra un-reset live lane)
        _run_events(eng, [_prompts()[0]], 3, concurrent=False)
        assert len(eng.fed) > 0 and eng.st.n > 0
        _run_events(eng, _prompts()[:2], 3, concurrent=True)
        assert eng.fed == [] and eng.st.n == 0
        assert eng.status()["pc_snapshot_bytes"] > 0
    finally:
        eng.stop()


def test_partial_tap_tail_falls_back_from_spec_and_skips_batch_disk(tw, monkeypatch):
    """Bug 3 regression: a batch snapshot with tap_tail=None followed by a short suffix yields partial taps
    (tt[0] + tt[2] == len(ids) but tt[2] < min(len(ids), tap_window)); _spec_arm must return None cleanly,
    and serve_batch must not populate disk_pending when drafter.needs_taps is True."""
    from types import SimpleNamespace
    from kyojin_core.engine.request import Handle, Session
    from kyojin_core.server.api import Sampling
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=CHUNK, slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        eng.st.tap_window = CAP
        eng.drafter = SimpleNamespace(needs_taps=True)
        eng.spec_depth = 3
        s = Session(1, list(range(14)), 4, Sampling(), frozenset(), Handle(eng))
        # Partial taps (prefix 10 had tap_tail=None, suffix 4 appended taps): must reject spec decode
        eng.tap_tail = (10, [mx.zeros((4, 8), dtype=mx.float16)], 4)
        assert eng._spec_arm(s) is None

        # Batch prefill must NOT write tap_tail=None into engine.disk_pending when drafter needs taps
        from kyojin_core.server import mlx_engine as ME
        eng.disk = SimpleNamespace(peek=lambda *a, **k: 0, save=lambda *a, **k: False, close=lambda: None, status=lambda: {})
        eng.disk_ns = ME._pc_ns()
        eng.disk_pending = None
        _run_events(eng, _prompts()[:2], 3, concurrent=True)
        assert eng.disk_pending is None
    finally:
        eng.disk = None
        eng.stop()


def test_batched_admit_resets_pos_when_disk_restore_fails(tw, monkeypatch):
    """Bug 4 regression: if RAM hit set ln.pos > 0 and _disk_restore_into() fails (wiping ln.st and returning 0),
    admit() must reset ln.pos/ln.fed/s.cached to 0 so prefill starts cleanly from 0 with zero KV corruption."""
    from types import SimpleNamespace
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    rs = np.random.RandomState(53)
    p1 = [int(t) for t in rs.randint(0, 97, 20)]
    p2 = [int(t) for t in rs.randint(0, 97, 14)]

    monkeypatch.setenv("KYOJIN_MLX_BATCH", "0")
    ref, _ = _run(tw, [p1, p2], 5, concurrent=False)

    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=CHUNK, slots=4)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        # Warm p1[:8] into RAM snapshots so admit() hits RAM at pos=8
        _run_events(eng, [p1[:10]], 2, concurrent=False)
        assert eng.status()["pc_snapshots"] >= 1

        # Inject failing disk that claims a deeper checkpoint at 16 and throws during load()
        # Clearing snaps inside boom_load isolates admit()'s reset-to-0 path from tick-0 cooperative RAM re-restore.
        def boom_load(*a, **k):
            eng._clear_snaps()
            raise OSError("simulated disk read error")
        from kyojin_core.server import mlx_engine as ME
        eng.disk = SimpleNamespace(
            peek=lambda ids, above=0, below=None: 16 if (len(ids) > 16 and above < 16 and (below is None or below > 16)) else 0,
            load=boom_load, save=lambda *a, **k: False, has=lambda *a, **k: False, stats={}, close=lambda: None, status=lambda: {},
        )
        eng.disk_ns = ME._pc_ns()

        got = _run_events(eng, [p1, p2], 5, concurrent=True)
        assert [(g[0], g[1]) for g in got] == ref              # bit-exact match with serial (no KV corruption!)
        assert got[0][2]["cached_tokens"] == 0                 # reset to 0 after disk failure wiped lane state
        assert eng.stats["kv_disk_failed"] >= 1
    finally:
        eng.disk = None
        eng.stop()


def test_batch_fill_stops_admitting_on_shutdown(tw, monkeypatch):
    """Bug 5 regression: when engine._stop is set, the wave in flight must stop admitting new queued requests."""
    from kyojin_core.server import mlx_batch as MB
    monkeypatch.setenv("KYOJIN_MLX_BATCH", "1")
    eng = MlxEngine(_factory(tw), ctx=CAP - CHUNK, log=lambda *a: None, warm_ids=[1, 2, 3, 4, 5], chunk=CHUNK, slots=2)
    eng.start()
    assert eng.ready.wait(120) and eng.load_error is None
    try:
        # Directly verify the wave admission (MlxEngine._next_request) respects engine._stop by pre-stopping before serving a batch on engine thread
        eng._stop = True
        with eng.cv:
            eng.cv.notify_all()
        eng._thread.join(timeout=5)
        # Re-run serve_batch directly with _stop=True and 2 extra queued requests: only `first` should be admitted
        s1 = eng.submit(_prompts()[0], max_new=2).session
        s2 = eng.submit(_prompts()[1], max_new=2).session
        s3 = eng.submit(_prompts()[2], max_new=2).session
        with eng.cv:
            eng.q.clear()
            eng.q.append(s2)
            eng.q.append(s3)
        MB.serve_batch(eng, s1)
        assert len(eng.q) == 2                                 # neither s2 nor s3 was admitted once _stop was True
        assert eng.stats["batch_admitted"] == 1
    finally:
        eng._stop = True


def test_batch_submit_cadence_bitexact(tw, monkeypatch):
    """An eager batched pass submits at the executor's cadence (BATCH_SUBMIT_EVERY = 4); submit points only schedule work: the logits are
    bit-identical with every block, every 4 blocks or no submit."""
    from kyojin_core.backends import mlx_batch_decode as BD
    from kyojin_core.graph import exec as gexec
    assert BD.ROUNDS.BATCH_SUBMIT_EVERY == 4
    mk = _factory(tw)
    P = _prompts()
    seen = []
    sub0, real = gexec.Executor._submitter, mx.async_eval

    def spy_sub(self, every=4):
        seen.append(every)
        return sub0(self, every)
    monkeypatch.setattr(gexec.Executor, "_submitter", spy_sub)

    def run(every):
        calls = [0]

        def spy_eval(*a):
            calls[0] += 1
            return real(*a)
        monkeypatch.setattr(BD.ROUNDS, "BATCH_SUBMIT_EVERY", every)
        lanes = [mk() for _ in range(3)]
        toks = [int(mx.argmax(ln.prefill(P[r])[-1]).item()) for r, ln in enumerate(lanes)]
        seen.clear()
        monkeypatch.setattr(mx, "async_eval", spy_eval)
        _, lg = BD.batch_step(lanes, toks)
        mx.eval(lg)
        monkeypatch.setattr(mx, "async_eval", real)
        assert seen and all(e == every for e in seen), seen
        return calls[0], np.array(lg)
    (n0, a), (n1, b), (n4, c) = run(0), run(1), run(4)
    assert n1 > n4 > n0, (n0, n1, n4)
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_failed_pooled_trace_pins_lane_count_and_packs_once(tw, monkeypatch):
    """a pooled lane set whose trace fails is pinned under its LANE count: one pack / flush, not a repack every round; tokens stay equal to eager"""
    import kyojin_core.backends.mlx_batch_decode as BD
    W, TC = tw
    wget, packs = W.get, []

    def mk():
        return Stepper(Executor(build(dict(TC), set(W)), MLXBackend(), wget, new_state_fixed(CAP)), chunk=CHUNK, compile=True)

    def run(compiled):
        monkeypatch.setattr(BD.ROUNDS, "COMPILE", compiled)
        monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
        for d in (BD.ROUNDS._PROGS, BD.ROUNDS._SEEN, BD.ROUNDS._NO_COMPILE, BD.ROUNDS._SPEED):
            d.clear()
        lanes, toks = [mk() for _ in range(4)], []
        for r, ln in enumerate(lanes):
            lg = ln.prefill([1 + r, 5, 9, 11, 3, 7])
            toks.append(int(mx.argmax((lg[0] if isinstance(lg, tuple) else lg)[-1]).item()))
        out = [list(toks)]
        for _ in range(10):
            am, _lg = BD.batch_step(lanes, toks)
            toks = [int(x) for x in am.tolist()]
            out.append(toks)
        BD.flush_pool()
        return out

    ref = run(False)
    real = BD.ROUNDS._pack_pool
    monkeypatch.setattr(BD.ROUNDS, "_pack_pool", lambda *a: (packs.append(1), real(*a))[1])
    assert run(True) == ref
    assert len(packs) <= 1, packs
