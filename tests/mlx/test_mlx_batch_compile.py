"""mlx_batch_decode.batch_step compiled (one mx.compile program per lane set) == the eager batched step, on the toy graph
of test_mlx_batch_sessions (real attn_swa_pool + its batch hook, a second state kind) run by real Stepper / Executor objects (mx.cpu, no pack).
A graph with an untraceable block falls back to the eager step (same tokens) and stays eager."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
from test_mlx_batch_sessions import PROMPTS, WT, ToyBE, graph  # noqa: E402

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402


class HostReadBE(ToyBE):
    def attn_gqa(self, x, *, state, **kw):                           # a host read inside the step: cannot be traced
        if float(x.sum().item()) > 1e30:
            x = x * 0
        return super().attn_gqa(x, state=state, **kw)


def lanes(be_cls=ToyBE, own_backend=False, w=None):
    g, be, w = graph(True), be_cls(), w or (lambda n: WT[n])               # one graph + weights shared by the lanes (as the engine's Stepper factories);
    out = []                                                           # a factory may give every lane its own backend object
    for ids in PROMPTS:
        st = Stepper(Executor(g, be_cls() if own_backend else be, w, lambda s, spec: {}), chunk=7, compile=True)
        st.prefill(list(ids))
        out.append(st)
    return out


def run(L, steps, compiled, monkeypatch):
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", compiled)
    toks, lgs = [3] * len(L), []
    for _ in range(steps):
        am, lg = BD.batch_step(L, toks)
        lgs.append(np.array(lg))
        toks = [int(v) for v in am.tolist()]
    return lgs


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)                       # trace on first sight (the hysteresis has its own test)
    BD.ROUNDS._PROGS.clear()
    BD.ROUNDS._NO_COMPILE.clear()
    BD.ROUNDS._SEEN.clear()
    yield
    BD.ROUNDS._PROGS.clear()
    BD.ROUNDS._NO_COMPILE.clear()


@pytest.mark.parametrize("own_backend", [False, True])
def test_compiled_equals_eager(own_backend, monkeypatch):
    a = run(lanes(own_backend=own_backend), 10, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1 and not BD.ROUNDS._NO_COMPILE                   # one program for this lane set, reused every step
    b = run(lanes(own_backend=own_backend), 10, False, monkeypatch)
    for x, y in zip(a, b):
        assert (x.argmax(-1) == y.argmax(-1)).all()
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_subset_of_lanes_gets_its_own_program(monkeypatch):
    L = lanes()
    run(L, 2, True, monkeypatch)
    run(L[:2], 2, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 2


def test_untraceable_block_falls_back_eager(monkeypatch):
    a = run(lanes(HostReadBE), 6, True, monkeypatch)
    assert len(BD.ROUNDS._NO_COMPILE) == 1 and not BD.ROUNDS._PROGS
    b = run(lanes(HostReadBE), 6, False, monkeypatch)
    for x, y in zip(a, b):
        np.testing.assert_allclose(x, y, rtol=1e-6, atol=1e-6)


def test_off_stays_eager_and_one_lane_compiles(monkeypatch):
    run(lanes(), 2, False, monkeypatch)
    assert not BD.ROUNDS._PROGS
    got = run(lanes()[:1], 6, True, monkeypatch)                       # the last user of a wave runs a program too
    assert len(BD.ROUNDS._PROGS) == 1
    for x, y in zip(got, run(lanes()[:1], 6, False, monkeypatch)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


GET = WT.get


def test_a_program_moves_to_the_next_lane_set_with_its_states(monkeypatch):
    """two sets of one size run one program, each on its own states: other sessions (another length), then the first set again where it had stopped"""
    w = GET                                                            # one weight getter, as the lanes of one engine
    A, B, t0, m0 = lanes(w=w), lanes(w=w), BD.STAT["traces"], BD.STAT["moves"]
    for st in B:
        st.prefill([5])
    got = run(A, 3, True, monkeypatch) + run(B, 3, True, monkeypatch) + run(A, 3, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1 and BD.STAT["traces"] == t0 + 1 and BD.STAT["moves"] == m0 + 2
    A2, B2 = lanes(w=w), lanes(w=w)
    for st in B2:
        st.prefill([5])
    ref = run(A2, 3, False, monkeypatch) + run(B2, 3, False, monkeypatch) + run(A2, 3, False, monkeypatch)
    for x, y in zip(got, ref):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_users_who_join_and_leave_cost_one_trace_per_row_count(monkeypatch):
    def churn(compiled):
        L, extra, out = lanes(w=GET), lanes(w=GET), []
        for st in extra:
            st.prefill([4, 9])
        for S in (L, L[1:], [*L[1:], extra[0]], [*L[2:], extra[0], extra[1]], L[2:], [extra[0]], [extra[1], L[2]], [*L[1:], extra[1]]):
            out += run(S, 2, compiled, monkeypatch)
        return out
    t0 = BD.STAT["traces"]
    got = churn(True)
    assert BD.STAT["traces"] - t0 == len(PROMPTS), "one program per number of lanes"
    for x, y in zip(got, churn(False)):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_a_program_never_moves_to_states_of_another_structure(monkeypatch):
    """a host value is a constant of the trace: lanes that hold another one trace their own program"""
    w = GET
    A, B = lanes(w=w), lanes(w=w)
    for st in B:
        st.ex.rope_delta = 3
    run(A, 2, True, monkeypatch)
    run(B, 2, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 2


def test_a_moved_program_traced_again_reads_the_lanes_it_moved_to(monkeypatch):
    """mx.compile traces again when an input changes shape. The pass then read (and left tracers in) the lanes of the first trace: another user's rows,
    or "Attempting to eval an array without a primitive" once that user came back. Here every call is a new trace"""
    monkeypatch.setattr(type(BD.XP), "compile", lambda self, fn, inputs, outputs: fn)
    w = GET
    A, B = lanes(w=w), lanes(w=w)
    for st in B:
        st.prefill([5])
    got = run(A, 2, True, monkeypatch) + run(B, 3, True, monkeypatch) + run(A, 2, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1
    A2, B2 = lanes(w=w), lanes(w=w)
    for st in B2:
        st.prefill([5])
    ref = run(A2, 2, False, monkeypatch) + run(B2, 3, False, monkeypatch) + run(A2, 2, False, monkeypatch)
    for x, y in zip(got, ref):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_recurrent_states_of_the_reference_rows_are_not_pooled(monkeypatch):
    """a gdn without batched kernels (here the cpu) keeps S [heads, dk, dv] and runs lane by lane: pooled, every lane restarted from a zero state and
    got one head back"""
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.graph.spec import Graph, Node
    V, D, H, dk, dv, C = 24, 12, 4, 8, 8, 4 * 8 * 3
    r = np.random.default_rng(3)
    f = lambda *s: mx.array((r.normal(size=s) * .4).astype(np.float32))
    W = {"emb": f(V, D), "qkv": f(C, D), "z": f(H * dv, D), "a": f(H, D), "b": f(H, D), "conv": f(C, 4), "A_log": f(H), "dt_bias": f(H), "norm": 1 + f(dv),
         "o": f(D, H * dv), "head": f(V, D)}
    names = ("qkv", "z", "a", "b", "conv", "A_log", "dt_bias", "norm", "o")
    N = lambda i, b, ins, outs, p, w, st="": Node(i, b, tuple(ins), tuple(outs), p, w, st, {})
    g = Graph("toy", {"vocab_size": V}, ("tokens", "pos"), ("logits",), [
        N("embed", "embed", ["tokens"], ["e"], {"norm_eps": 0.0}, {"table": "emb"}),
        N("rec", "gdn", ["e"], ["y"], {"n_k": H, "n_v": H, "dk": dk, "dv": dv, "conv_k": 4, "eps": 1e-6}, {k: k for k in names}, "rec0"),
        N("add", "add", ["e", "y"], ["h"], {}, {}), N("head", "lm_head", ["h"], ["logits"], {"vocab": V, "softcap": 0.0}, {"weight": "head"})],
        {"rec0": {"kind": "recurrent", "conv_k": 4}})
    be, get = MLXBackend(), W.get

    def make():
        out = []
        for ids in PROMPTS[:3]:
            out.append(Stepper(Executor(g, be, get, new_state_fixed(64)), chunk=64, compile=True))
            out[-1].prefill(list(ids))
        return out
    A, E, t0 = make(), make(), BD.STAT["traces"]
    assert A[0].ex.state["rec0"]["S"].shape == (H, dk, dv)
    got = run(A, 3, True, monkeypatch) + run(A[:2], 3, True, monkeypatch)
    assert BD.STAT["traces"] > t0
    BD.ROUNDS.flush_pool()
    for x, y in zip(got, run(E, 3, False, monkeypatch) + run(E[:2], 3, False, monkeypatch)):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-4)
    for a, b in zip(A, E):
        for k in ("S", "hist"):
            np.testing.assert_allclose(np.array(a.ex.state["rec0"][k]), np.array(b.ex.state["rec0"][k]), rtol=1e-4, atol=1e-4)


def test_a_lane_with_restored_buffers_has_the_signature_of_one_that_grew_them():
    """a prefix snapshot restores buffers into a new state that still names its configured cap: once sized for a round, both are one structure"""
    from kyojin_core.backends.mlx_mla import FixedMlaKV
    from kyojin_core.engine.decode_plan import state_sig
    grew, restored = FixedMlaKV(4096, {}), FixedMlaKV(4096, {})
    grew.grow_cap(256)
    grew["kv"] = mx.zeros((256, 8))
    restored["kv"] = mx.zeros((256, 8))
    for st in (grew, restored):
        st.grow_cap(200)
    assert restored.cap == 256 and state_sig(grew, BD.XP.is_dev) == state_sig(restored, BD.XP.is_dev)


class RowTable:                                                        # a host-read embedding (as a quantised GGUF token_embd): rows(ids) on the host
    def __init__(self, emb):
        self.emb, self.calls = emb, 0

    def rows(self, ids):
        self.calls += 1
        return self.emb[mx.array([int(i) for i in ids], dtype=mx.int32)]


class RowBE(ToyBE):
    def embed(self, tok, *, norm_eps, table, norm=None):
        if hasattr(table, "rows"):                                     # as MLXBackend.embed: a compiled step hands the host-read rows in
            pre = getattr(self, "_embed_rows", None)
            return pre[id(table)] if pre and id(table) in pre else table.rows([int(i) for i in tok])
        return table[tok]


def test_host_row_table_rows_are_program_inputs(monkeypatch):
    def mk():
        g, be, rt = graph(True), RowBE(), RowTable(WT["emb"])
        w = lambda n: rt if n == "emb" else WT[n]
        out = []
        for ids in PROMPTS:
            st = Stepper(Executor(g, be, w, lambda s, spec: {}), chunk=7, compile=True)
            st.prefill(list(ids))
            out.append(st)
        return out, rt
    (A, rta), (B, _) = mk(), mk()
    assert A[0]._row_tables() == [rta]
    c0 = rta.calls
    got = run(A, 6, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1 and not BD.ROUNDS._NO_COMPILE
    assert rta.calls - c0 == 6                                         # one host read per step (all lanes' rows), outside the program
    ref = run(B, 6, False, monkeypatch)
    for x, y in zip(got, ref):
        assert (x.argmax(-1) == y.argmax(-1)).all()
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_traced_hooks_are_the_reviewed_ones():
    """a batch hook is traced only when marked compile_safe after review (no host reads, no python-side state): adding one is a deliberate act"""
    from kyojin_core.backends.mlx import MLXBackend
    hooks = {k for k in dir(MLXBackend) if k.endswith(("_batch", "_sessions"))}
    safe = {k for k in hooks if getattr(getattr(MLXBackend, k), "compile_safe", False)}
    assert safe == {"attn_gqa_batch", "attn_gqa_bias_sink_batch", "attn_mla_batch", "attn_swa_pool_batch", "gated_short_conv_batch", "gdn_batch", "kda_batch", "ple_ngram_batch", "qsa_indexer_batch", "rope_head_norm_sessions", "rope_heads_sessions", "short_conv_batch", "token_indexer_batch"}
    assert "attn_mla_dsa_batch" in hooks - safe                           # keeps python-side session counters: per-session loop under a trace


def test_a_passing_lane_set_stays_eager(monkeypatch):
    """COMPILE_AFTER=k: a lane set is traced only on its (k+1)-th step; results equal the eager run throughout"""
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 3)
    L = lanes()
    t0 = BD.STAT["traces"]
    got = run(L, 3, True, monkeypatch)
    assert not BD.ROUNDS._PROGS and BD.STAT["traces"] == t0
    got += run(L, 3, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1 and BD.STAT["traces"] == t0 + 1
    R = lanes()
    ref = run(R, 3, False, monkeypatch) + run(R, 3, False, monkeypatch)    # same two runs (each restarts from token 3)
    for x, y in zip(got, ref):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_one_live_bucket_per_lane_set(monkeypatch):
    """lanes at different positions share the bucket of the longest one: one program while no bucket of the set is crossed"""
    import kyojin_core.backends.mlx_stepper as MS
    monkeypatch.setattr(MS.ops, "live_bucket", lambda n, sub=1, lmin=None: n)        # every position its own bucket: lanes at different positions differ
    seen = []
    real = BD.ROUNDS._plan
    monkeypatch.setattr(BD.ROUNDS, "_plan", lambda L, lbs, *r: seen.append(lbs) or real(L, lbs, *r))
    L = lanes()
    assert len({ln.n for ln in L}) > 1
    run(L, 2, True, monkeypatch)
    assert all(len(set(lbs)) == 1 for lbs in seen)


class WideHostReadBE(ToyBE):
    def embed(self, tok, **kw):                                        # traceable up to 2 rows, host-planned past that (as the EXL3 MoE prefill)
        if tok.shape[0] > 2 and int(tok.max().item()) < 0:
            tok = tok * 0
        return super().embed(tok, **kw)


def test_failed_trace_disables_only_that_lane_count(monkeypatch):
    L = lanes(WideHostReadBE)
    run(L[:2], 2, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1 and not BD.ROUNDS._NO_COMPILE
    got = run(L, 4, True, monkeypatch)                                 # 4 lanes: the trace fails -> eager, states restored
    assert len(BD.ROUNDS._NO_COMPILE) == 1 and len(BD.ROUNDS._PROGS) == 1           # the 2-lane program survives
    run(L[:2], 1, True, monkeypatch)
    assert len(BD.ROUNDS._PROGS) == 1
    assert BD.ROUNDS._NO_COMPILE == {(id(L[0].ex.w), len(L))}                  # 4 lanes stay eager, 2 lanes still compile
    R = lanes(WideHostReadBE)
    run(R[:2], 2, False, monkeypatch)
    ref = run(R, 4, False, monkeypatch)
    for x, y in zip(got, ref):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-5)


def test_default_is_on_and_off_stays_eager(monkeypatch):
    assert BD.ROUNDS.COMPILE
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", False)
    L = lanes()
    BD.batch_step(L, [3] * len(L))
    assert not BD.ROUNDS._PROGS and not BD.ROUNDS._SEEN


def test_speed_policy_turns_compile_off_when_slower(monkeypatch):
    L = lanes()
    key = (id(L[0].ex.w), len(L))
    BD.ROUNDS._SPEED.pop(key, None)
    for _ in range(BD.ROUNDS._SPEED_N):
        BD.ROUNDS._speed_note(L, False, 1.0, 0)
    for _ in range(BD.ROUNDS._SPEED_N + 2):
        BD.ROUNDS._speed_note(L, True, 1.5, 0)
    assert BD.ROUNDS._SPEED[key]["again"] and not BD.ROUNDS._SPEED[key]["off"]      # a loss is confirmed beside fresh eager rounds
    assert BD.ROUNDS._plan(L, (0,) * len(L)) is None                                # which run now
    for _ in range(BD.ROUNDS._SPEED_N):
        BD.ROUNDS._speed_note(L, False, 1.0, 0)
    assert BD.ROUNDS._SPEED[key]["off"]
    BD.ROUNDS._SPEED.pop(key, None)
    for _ in range(BD.ROUNDS._SPEED_N):
        BD.ROUNDS._speed_note(L, False, 1.0, 0)
    for _ in range(BD.ROUNDS._SPEED_N + 2):
        BD.ROUNDS._speed_note(L, True, 0.7, 0)
    assert not BD.ROUNDS._SPEED[key]["off"]
    BD.ROUNDS._SPEED.pop(key, None)


def test_live_bucket_of_a_compiled_set_follows_rows_not_ctx(monkeypatch):
    """a compiled multi-lane step reads BATCH_LIVE_MIN rows at short context: the bucket is the same whatever the configured LIVE_MIN of the solo stepper
    (a decode-step input sized by the configured ctx makes the step cost follow the ctx, not the live rows)"""
    import kyojin_core.backends.mlx_stepper as MS
    seen = []
    real = BD.ROUNDS._plan
    monkeypatch.setattr(BD.ROUNDS, "_plan", lambda L, lbs, *r: seen.append(lbs) or real(L, lbs, *r))
    got = []
    for big in (4096, 65536):
        monkeypatch.setattr(MS.ops, "LIVE_MIN", big)
        seen.clear()
        BD.ROUNDS._PROGS.clear()
        run(lanes(), 2, True, monkeypatch)
        got.append(set(b for lbs in seen for b in lbs))
    assert got[0] == got[1]
    assert all(b is None or b <= max(BD.ROUNDS.BATCH_LIVE_MIN, 1) for b in got[0]), got


def test_a_refused_launch_counts_as_a_warm_use(monkeypatch):
    """a served round asks for a pipelined launch first, then steps: the set is traced at its 5th round for COMPILE_AFTER = 8, not at its 9th"""
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 8)
    for d in (BD.ROUNDS._PROGS, BD.ROUNDS._SEEN, BD.ROUNDS._NO_COMPILE, BD.ROUNDS._SPEED):
        d.clear()
    L, live = lanes(), []
    for _ in range(5):
        assert BD.batch_launch(L, [3] * len(L)) is None
        BD.batch_step(L, [3] * len(L))
        live.append(len(BD.ROUNDS._PROGS))
    assert live == [0, 0, 0, 0, 1]
