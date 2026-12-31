# SPDX-License-Identifier: MIT
"""The two numbers of the context: every conversation is planned for plan_ctx; without -c one may grow to a ceiling the memory holds in fp16
(engine/ctx_plan.ceiling_ctx, server/engine.Engine._raise_ctx, graph/sessions.SessionPool, engine/tick._tick). The planning context
chooses what is reserved; it stops nobody: a longer conversation keeps drafting and stays in the slot arena."""
import threading
from types import SimpleNamespace

import pytest

from kyojin_core.engine import ctx_plan as CP
from kyojin_core.engine.tick import Tick
from kyojin_core.server.engine import Engine

GiB = 2 ** 30
# 40 layers of 8 x 128 GQA: 160 KiB per token in fp16
STATES = {f"kv{i}": {"kind": "kv", "n_kv": 8, "head_dim": 128} for i in range(40)}
PER = 40 * 2 * 8 * 128 * 2
PLAN = CP.PLAN_CTX


def ceiling(room, *, slots=4, top=1_048_576, measured=PER, states=STATES, plan=PLAN, head=0):
    return CP.ceiling_ctx(states, {}, room, measured, plan_ctx=plan, top=top, slots=slots, head_per_token=head)


def test_the_two_constants():
    assert (CP.PLAN_CTX, CP.CEILING_CTX) == (65536, 524288)


# room left for the states on three shapes: a 24 GB, a 96 GB and a 256 GB machine after the weights
@pytest.mark.parametrize("room_gib, slots, want", [(8, 1, PLAN), (8, 4, PLAN), (48, 1, 314368), (48, 4, 117760),
                                                   (200, 1, 524288), (200, 4, 524288), (200, 16, 327680)])
def test_ceiling_on_three_memory_shapes(room_gib, slots, want):
    n = ceiling(room_gib * GiB, slots=slots)
    assert n == want and n % 1024 == 0 and PLAN <= n <= CP.CEILING_CTX
    if n > PLAN:                                                       # one at the ceiling + the others at the plan fit; one step more does not
        assert n * PER + (slots - 1) * PLAN * PER <= room_gib * GiB
        assert n == CP.CEILING_CTX or (n + 1024) * PER + (slots - 1) * PLAN * PER > room_gib * GiB


def test_ceiling_stops_at_the_declared_context_and_never_goes_under_the_plan():
    assert ceiling(200 * GiB, top=131072) == 131072
    assert ceiling(200 * GiB, top=200_000) == 200_000                  # the model's own limit, served whole when it fits
    assert ceiling(200 * GiB, top=40960, plan=40960) == 40960
    assert ceiling(GiB, slots=8) == PLAN
    assert ceiling(-GiB) == PLAN


def test_ceiling_bills_the_served_kv_format_and_measured_floor(monkeypatch):
    # Without a packed KV env, fp16 modeled cost wins over a smaller measured row cost; a larger measured cost always wins.
    assert ceiling(48 * GiB, slots=1, measured=PER // 4) == ceiling(48 * GiB, slots=1)
    assert ceiling(48 * GiB, slots=1, measured=2 * PER) == ceiling(48 * GiB, slots=1) // 2 // 1024 * 1024
    fp16_n = ceiling(48 * GiB, slots=4)
    # Packed GQA (8,8 / 4,4 on torch) raises the ceiling to match the served store while keeping the other-slot reserve.
    monkeypatch.setenv("KYOJIN_KV_BITS", "8,8")
    q8_n = CP.ceiling_ctx(STATES, {}, 48 * GiB, 0, plan_ctx=PLAN, top=1_048_576, slots=4, backend="cuda")
    assert q8_n > fp16_n
    monkeypatch.setenv("KYOJIN_KV_BITS", "4,4")
    q4_n = CP.ceiling_ctx(STATES, {}, 48 * GiB, 0, plan_ctx=PLAN, top=1_048_576, slots=4, backend="cuda")
    assert q4_n == CP.CEILING_CTX and q4_n > q8_n
    monkeypatch.delenv("KYOJIN_KV_BITS")
    # MLA q8 latent store (KYOJIN_MLA_KV=q8) raises a pooled-latent model (e.g. 12.9 GiB room, 8 slots) to 524,288 with the reserve kept.
    monkeypatch.setenv("KYOJIN_MLA_KV", "q8")
    hy_room = int(12.9 * GiB)
    assert CP.ceiling_ctx(POOLED, POOLED_CFG, hy_room, 0, plan_ctx=PLAN, top=1_048_576, slots=8, pooled_static=True, backend="cuda") == CP.CEILING_CTX


def test_unknown_memory_or_cost_keeps_the_plan_and_constant_states_cost_nothing():
    assert ceiling(None) == PLAN and ceiling(200 * GiB, measured=None) == PLAN and ceiling(200 * GiB, states={}) == PLAN
    assert ceiling(200 * GiB, states={"x": {"kind": "no_such_cache"}}) == PLAN
    assert ceiling(None, measured=None, states={"r": {"kind": "recurrent"}, "c": {"kind": "conv"}}) == 524288


# 12 global latent layers, 30 windowed ones and 12 k-pool indexer layers: 26.25 KiB per token with full indexer rows, 15.01 with pooled keys
LATENT = {"kind": "kv", "kv_lora": 512, "rope_dim": 64}
POOLED = {**{f"g{i}": dict(LATENT) for i in range(12)}, **{f"w{i}": dict(LATENT, window=512) for i in range(30)},
          **{f"p{i}": {"kind": "kpool", "kpool": 4} for i in range(12)}}
POOLED_CFG = {"index_head_dim": 128}
POOLED_ROOM = int(17.55 * GiB)


def pooled_ceiling(measured, **kw):
    return CP.ceiling_ctx(POOLED, POOLED_CFG, POOLED_ROOM, measured, plan_ctx=PLAN, top=1_048_576, slots=8, **kw)


def test_a_pooled_indexer_is_billed_by_its_pooled_keys():
    full, pooled = (CP.state_cost(POOLED, POOLED_CFG, window_ctx=524288, pooled_static=p).per_token for p in (False, True))
    assert (full, pooled) == (26.25 * 1024, 15372)
    assert pooled_ceiling(pooled) == 94208                             # the default: full rows
    assert pooled_ceiling(pooled, pooled_static=True) == 508928
    assert pooled_ceiling(full, pooled_static=True) < 100_000          # measured bytes still win when larger


@pytest.mark.parametrize("torch_engine, want", [(True, 508928), (False, 94208)])
def test_only_the_torch_engine_bills_pooled_keys(torch_engine, want):
    cls = Engine
    if torch_engine:
        pytest.importorskip("torch")
        from kyojin_core.server.batch_engine import BatchGraphEngine as cls
    e = cls.__new__(cls)
    e.ctx, e.ceiling, e.ctx_plan, e.log = PLAN, (POOLED, POOLED_CFG, 1_048_576), None, lambda *a: None
    e._grow_to = lambda n: setattr(e, "ctx", n)
    e._raise_ctx(POOLED_ROOM, 15372, 8)
    assert (e.ctx, e.plan_ctx) == (want, PLAN)


def test_the_mlx_engine_keeps_full_indexer_rows():
    from kyojin_core.engine.stepper_start import StepperStartMixin
    assert Engine.pooled_static is False and not hasattr(StepperStartMixin, "pooled_static")


def test_the_ceiling_bills_the_draft_heads_own_kv():
    """the head's KV is in no state spec and not in the measured rows: the ceiling must not promise the room it takes"""
    assert ceiling(48 * GiB, slots=1, head=PER) == ceiling(48 * GiB, slots=1) // 2 // 1024 * 1024
    n, head = ceiling(48 * GiB, slots=4, head=PER // 8), PER // 8
    assert PLAN < n < ceiling(48 * GiB, slots=4) and (n + 3 * PLAN) * (PER + head) <= 48 * GiB < (n + 1024 + 3 * PLAN) * (PER + head)
    rec = {"r": {"kind": "recurrent"}}                                 # constant states cost nothing to raise, a head beside them does
    assert ceiling(8 * GiB, states=rec, slots=1, measured=1) == 524288
    assert ceiling(8 * GiB, states=rec, slots=1, measured=1, head=2 * 8 * 128 * 2 * 40) < 524288


class Planned(Tick, Engine):
    """Engine's ceiling rule over a stub engine"""

    def __init__(self, ctx, declared=1_048_576, states=STATES):
        self.ctx, self.said, self.ceiling = ctx, [], None if declared is None else (states, {}, declared)
        self.log = self.said.append
        self.ctx_plan = {"ctx": ctx}


def test_raise_ctx_grows_ctx_only():
    e = Planned(PLAN)
    assert e.plan_ctx == PLAN and e._plan_ctx == 0
    e._raise_ctx(200 * GiB, PER, 4)
    assert (e.ctx, e.plan_ctx, e._plan_ctx) == (524288, PLAN, PLAN)
    assert e.ctx_plan == {"ctx": 524288, "plan_ctx": PLAN}
    e = Planned(PLAN)
    e._raise_ctx(48 * GiB, PER, 1, head_per_token=PER)
    assert e.ctx == ceiling(48 * GiB, slots=1, head=PER)


@pytest.mark.parametrize("head", [0.0, float(PER)], ids=["no draft head", "draft head"])
def test_the_log_line_says_what_the_ceiling_was_sized_from(head):
    e = Planned(PLAN)
    e._raise_ctx(96 * GiB, PER, 4, head_per_token=head)
    per, fixed = CP.ceiling_cost(STATES, {}, PER, top=1_048_576, head_per_token=head)
    avail = CP.ceiling_room(96 * GiB, per, fixed, PLAN, 4)
    assert e.said == [f"context: up to {e.ctx} per conversation (declared 1048576), {PLAN} planned for each of 4; "
                      f"96.0 GiB room ({avail / GiB:.2f} GiB for one long slot at {per / 1024:.1f} KiB/tok); varies with free memory; -c N fixes it"]
    assert per >= PER + head                                           # the figure the ceiling divides the room by: the head's KV in it
    assert int(avail // per) // CP.ALIGN * CP.ALIGN == e.ctx           # the logged share reproduces the ceiling directly


def test_explicit_ctx_is_both_numbers():
    e = Planned(200_000, declared=None)                                # -c 200000: the server sets no ceiling
    e._raise_ctx(200 * GiB, PER, 4)
    assert (e.ctx, e.plan_ctx, e._plan_ctx) == (200_000, 200_000, 0) and e.ctx_plan == {"ctx": 200_000}


def test_no_ceiling_after_a_warm_up_that_found_memory_short_or_states_that_cannot_grow():
    e = Planned(PLAN)
    e.warm_report = {"ctx": PLAN}
    e._raise_ctx(200 * GiB, PER, 1)
    assert e.ctx == PLAN
    e = Planned(PLAN)
    e._grow_to = lambda n: "state kv0 has a fixed size"
    e._raise_ctx(200 * GiB, PER, 1)
    assert e.ctx == e.plan_ctx == PLAN and "state kv0 has a fixed size" in e.said[-1]


class Lanes(Tick):
    """a tick up to the round: every lane has its next token, the composer takes none"""
    _long_gate = None

    def __init__(self, ctx, plan, lanes):
        self.ctx, self._plan_ctx, self.lanes, self.widened, self.stats = ctx, plan, lanes, [], {}

    def _lanes(self):
        return self.lanes

    def _compose(self, dec):
        return []

    def _widen_lane(self, ln, rows):
        self.widened.append((ln.name, rows))


def lane(name, prompt, out=0):
    s = SimpleNamespace(ids=range(prompt), out=range(out), handle=SimpleNamespace(cancelled=threading.Event()))
    return SimpleNamespace(name=name, dr="drafter", nxt=1, off=0, s=s)


def test_one_long_and_three_short_lanes_all_keep_drafting():
    lanes = [lane("long", 300_000), lane("a", 100), lane("b", 9000, 500), lane("grown", 60_000, 5521)]
    eng = Lanes(524288, PLAN, lanes)
    eng._tick()
    assert [ln.dr for ln in lanes] == ["drafter"] * 4 and eng.stats == {}
    assert eng.widened == [("long", 300_016), ("grown", 65_537)]        # their states may grow, nothing else changes


def test_an_unraised_ceiling_widens_nothing():
    eng = Lanes(200_000, 0, [lane("long", 199_000)])                    # -c 200000
    eng._tick()
    assert eng.lanes[0].dr == "drafter" and eng.widened == []


def test_a_long_prompt_is_given_a_drafter_like_a_short_one():
    pytest.importorskip("torch")                                        # server.batch_engine is the torch engine
    from kyojin_core.server.batch_engine import BatchGraphEngine
    said = []
    eng = SimpleNamespace(pool=SimpleNamespace(sess={1: {}}, spec_head=None), _spec_off=said.append, _head_only=lambda: False,
                          _plan_ctx=PLAN, _feed=lambda s: s.ids, stats={})
    for prompt in (100, 300_000):
        BatchGraphEngine._init_slot_dr(eng, SimpleNamespace(sid=1, pick=None, s=SimpleNamespace(ids=range(prompt), out=[])))
    assert len(said) == 2 and said[0] == said[1] and eng.stats == {}     # both get as far as binding the head (this pool has none)


def _pool(**sess):
    from kyojin_core.graph.sessions import SessionPool
    pool = SessionPool.__new__(SessionPool)
    pool.max_ctx, pool.max_sessions, pool._ns, pool.dev = PLAN, 4, lambda slot, spec: {}, "cpu"
    pool.__dict__.update(sess={}, **sess)
    return pool


def test_session_pool_plans_for_plan_ctx_and_lets_a_long_session_grow():
    pytest.importorskip("torch")                                        # graph.sessions imports the torch executor lazily
    from kyojin_core.kv import live
    pool = _pool()
    state = lambda: pool._state(0, {})
    assert pool.plan_ctx == PLAN and state()["max_ctx"] == PLAN
    pool.raise_ctx(524288)
    assert (pool.max_ctx, pool.plan_ctx) == (524288, PLAN) and state()["max_ctx"] == PLAN   # a new session: as before the ceiling
    with pool.sized_for(300_000):
        assert state()["max_ctx"] == 524288
    with pool.sized_for(1000):
        assert state()["max_ctx"] == PLAN
    ex = SimpleNamespace(state={"a": state(), "b": None})
    heads = [SimpleNamespace(max_ctx=PLAN, ctx=PLAN) for _ in range(2)]           # the lane's drafter and the session decoder's
    pool.sess = {1: {"ex": ex, "pos": 100, "dr": SimpleNamespace(m=heads[0]),
                     "gspec": SimpleNamespace(dr=SimpleNamespace(m=heads[1]))}}
    pool.widen(1, 1000)
    assert ex.state["a"]["max_ctx"] == PLAN and [h.max_ctx for h in heads] == [PLAN, PLAN]
    pool.widen(1, 70_000)
    assert ex.state["a"]["max_ctx"] == 524288 and [h.max_ctx for h in heads] == [524288] * 2 and [h.ctx for h in heads] == [PLAN] * 2
    # short chats size their stores exactly as before the ceiling
    assert live.lane_cap(60_000, 0, PLAN) <= live.page_ceil(PLAN + live.PAST_CTX)


def test_no_session_leaves_the_slot_arena_for_its_length(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    ar = SimpleNamespace(off_why=None, max_pos=None, views={1: {}})
    pool = _pool(_arena=ar)
    pool.raise_ctx(524288)
    pool.sess = {1: {"ex": None, "pos": 300_000}, 2: {"ex": None, "pos": 100}}
    assert pool.arena_get([1, 2]) is ar and not pool.arena_outside([1, 2]) and not pool.arena_outside([1])
    assert pool.arena_outside([2])                                      # one row of a session without a slot, as before


def test_a_rewound_session_with_a_grown_index_pool_keeps_the_arena_on(monkeypatch):
    """a pooled index longer than a slot's cannot be seated: that session runs per set, the arena is not switched off"""
    torch = pytest.importorskip("torch")
    from kyojin_core.graph import arena as A
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    ar = A.SlotArena(SimpleNamespace(nodes=[]), 4, PLAN, "cpu")
    ar.fixed, ar.max_pos, ar.t = {"q": ("blk_k", "tail_k")}, 2048, {"q": {"blk_k": torch.zeros(5, 8, 4)}}
    ex = lambda blocks: SimpleNamespace(state={"q": {"blk_k": torch.zeros(blocks, 4), "tail_k": torch.zeros(16, 4), "n": 10}})
    pool = _pool(_arena=ar)
    pool.sess = {1: {"ex": ex(64), "pos": 10}, 2: {"ex": ex(8), "pos": 10}, 3: {"ex": ex(4), "pos": 10}}
    assert pool.arena_get([1, 2]) is None and ar.off_why is None
    assert pool.arena_get([2, 3]) is ar


def test_packed_page_tables_are_sized_for_the_ceiling_before_any_capture(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.graph import arena as A
    from kyojin_core.kv import qc_static as QC
    monkeypatch.setenv("KYOJIN_SLOT_ARENA", "1")
    pool = _pool(g=SimpleNamespace(nodes=[]), be=None, page_ctx=524288)
    pool.sess = {1: {"ex": SimpleNamespace(g=pool.g, state={}), "pos": 0}}
    assert pool.arena_get([1]) is None                                  # (no stateful block: the arena is made, and off)
    assert pool._arena.page_ctx == 524288 and pool._arena.max_ctx == PLAN and pool._arena._pages() * QC.PAGE >= 524288
    assert A.SlotArena(pool.g, 4, PLAN, "cpu")._pages() * QC.PAGE < 2 * PLAN                # -c: the served context


def test_one_long_and_three_short_requests_on_the_batched_engine(monkeypatch):
    """the engine wiring over a toy executor: warm at the planning context, raised afterwards; a prompt past it is served next to short ones"""
    pytest.importorskip("torch")
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_batch_engine import BPool
    widened = []

    class Pool(BPool):
        _plan_ctx = 0

        def raise_ctx(self, n):
            self._plan_ctx, self.max_ctx = self.max_ctx, n

        def sized_for(self, rows):
            import contextlib
            return contextlib.nullcontext()

        def widen(self, sid, rows):
            widened.append(rows)

    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    pool = Pool(4, 0.001)
    pool.max_ctx = 64
    eng = BatchGraphEngine(pool, ctx=64, slots=4, log=lambda *a: None)
    eng._plan_inputs = lambda startup: (10 ** 9, 1.0)
    eng.ceiling = ({"r": {"kind": "recurrent"}}, {}, 4096)             # nothing grows with the context: the declared context
    eng.start()
    eng.ready.wait(30)
    try:
        assert (eng.ctx, eng.plan_ctx, pool.max_ctx) == (4096, 64, 4096) and pool.page_ctx == 4096
        hs = [eng.submit(list(range(3, 3 + n)), max_new=8) for n in (200, 5, 6, 7)]
        for h in hs:
            while (ev := h.events.get(timeout=30))[0] != "done":
                pass
            assert ev[1] in ("length", "stop"), ev
    finally:
        eng.stop()
    assert widened and max(widened) > 200


class _Fixed(dict):
    fixed = True


class _Growable(dict):
    fixed, window, maxcap = True, 0, 69632

    @property
    def slides(self):
        return False


def stepper(states):
    st = SimpleNamespace(ex=SimpleNamespace(state=states), rebuild=None)
    st.rebuild = lambda: stepper({k: type(v)() for k, v in states.items()})
    return st


def mlx_engine(states, kinds):
    from kyojin_core.engine.stepper_start import StepperStartMixin
    e = StepperStartMixin.__new__(StepperStartMixin)
    e.st, e._lane_pool, e.ctx, e._state_cap = stepper(states), [], PLAN, PLAN + 4096
    e._graph_states = {k: {"kind": kind} for k, kind in kinds.items()}
    return e


def test_stepper_states_that_grow_are_widened_also_in_rebuilt_steppers():
    e = mlx_engine({"kv": _Growable(), "rec": _Fixed(), "tail": {}, "none": None}, {"kv": "kv", "rec": "recurrent", "tail": "kv"})
    lane_st = stepper({"kv": _Growable()})
    e._lane_pool = [SimpleNamespace(st=lane_st)]
    assert e._grow_to(524288) is None and e.ctx == 524288
    want = 524288 + 4096                                               # the reserve past the context as before
    assert e.st.ex.state["kv"].maxcap == want and lane_st.ex.state["kv"].maxcap == want
    again = e.st.rebuild()
    assert again.ex.state["kv"].maxcap == want and again.rebuild().ex.state["kv"].maxcap == want


@pytest.mark.parametrize("kind, state", [("qsa", _Fixed()), ("idx", _Fixed()), ("swa_pool", {}), ("kv", _Fixed())])
def test_a_fixed_state_keeps_the_context_and_is_named(kind, state):
    e = mlx_engine({"s0": state}, {"s0": kind})
    why = e._grow_to(524288)
    assert why is not None and "s0" in why and kind in why and e.ctx == PLAN and e.st.rebuild.__name__ == "<lambda>"


def lone_run(prompt, reply, ahead=512, ceiling=524288):
    """engine/lone.resume_session on a real SessionPool over a toy KV: a request without max_tokens (its limit is the room left) decodes
    `reply` tokens in rounds of 4 -> (the store, per round: positions, rows held, max_ctx)"""
    torch = pytest.importorskip("torch")
    from kyojin_core.engine import lone
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.kv import live
    from kyojin_core.spec.graph_spec import GraphSpec
    pool = SessionPool.__new__(SessionPool)
    pool.max_ctx, pool.max_sessions, pool._ns = PLAN, 4, lambda slot, spec: {}
    pool.raise_ctx(ceiling)
    pool._batch_spec_ok = lambda: False
    st = pool._state(0, {})
    rows = live.lane_cap(prompt + 17, 0, st["max_ctx"])
    st.update(kk=torch.zeros(1, rows, 4), vv=torch.zeros(1, rows, 4))
    seen = []

    class Decoder(GraphSpec):
        def __init__(self):
            self.ex, self.dr = SimpleNamespace(state={"kv": st}, dev="cpu"), SimpleNamespace(slot_head=True, hb=0)
            self.vdepth, self.reserve_floor, self.graph, self.vram_off = 3, PLAN, True, False      # floor = max (automatic slots)
            self.acc = self.drafted = self.vrounds = 0
            self.pstats, self.taps = {}, ()

        def resume(self, hist, n_new, emit=None, reserve_ahead=None, **kw):
            self._reserve(len(hist) + min(n_new, int(reserve_ahead)))                               # as _prep_decode
            for done in range(4, reply + 1, 4):
                pos = len(hist) + done
                live.ensure_rows(st, ("kk", "vv"), pos + self.vdepth, pos - 4)                      # the round's rows
                emit([1] * 4)
                seen.append((pos, st["kk"].shape[1], st["max_ctx"]))
            return []

    s = SimpleNamespace(ids=list(range(prompt)), out=[1], n_gen=1, max_new=ceiling - prompt - 1, vl=False, rope=None, reason=None,
                        stop_ids=(), handle=SimpleNamespace(cancelled=threading.Event()))
    sl = SimpleNamespace(s=s, sid=1, dr=None, hb=0, pick=None, nxt=None)
    pool.sess = {1: {"ex": SimpleNamespace(state={"kv": st}), "gspec": Decoder(), "pos": prompt}}

    def push(s, t):
        s.out.append(t)
        s.n_gen += 1

    nothing = lambda *a, **k: None
    eng = SimpleNamespace(act={1: sl}, stats={}, pool=pool, reserve_ahead=ahead, rate2u=SimpleNamespace(lone_reset=nothing, lone_round=nothing),
                          _plan_ctx=PLAN, _company=lambda: False, _feed=lambda s: s.ids, _push=push, _drop_batch_graphs=nothing,
                          _note_spec=nothing, _disarm=nothing)
    assert lone.resume_session(eng, [sl]) and pool.sess[1]["pos"] == prompt + reply
    return st, seen


@pytest.mark.parametrize("ahead", [512, 0])                              # --reserve-ahead 0 took all the room left for "ahead"
def test_a_short_lone_chat_without_max_tokens_is_not_widened(ahead):
    st, seen = lone_run(8000, 200, ahead=ahead)
    assert (st["max_ctx"], st["kk"].shape[1]) == (PLAN, 65792)
    assert {r[1:] for r in seen} == {(65792, PLAN)}


@pytest.mark.parametrize("ahead", [512, 0])
def test_a_lone_run_is_widened_when_it_passes_the_planning_context(ahead):
    st, seen = lone_run(64_000, 4000, ahead=ahead)
    near = [r for r in seen if r[0] + ahead + 16 <= PLAN]                # the rows about to be used still fit the plan
    assert near and {r[2] for r in near} == {PLAN}
    assert {r[2] for r in seen[len(near):]} == {524288}                 # widened before the position passes it, by push
    assert seen[-1][1] >= seen[-1][0] > PLAN


def test_a_lone_run_that_starts_past_the_planning_context_drafts():
    st, seen = lone_run(70_000, 200)                                    # lone_run asserts the drafting decoder took it
    assert {r[2] for r in seen} == {524288} and st["kk"].shape[1] < 1.15 * 70_000


@pytest.mark.parametrize("card_gib, available_gib, cached_gib, want_gib", [
    (24, 8, 0, 8),                                                     # shared memory: the host has less than the driver reports
    (24, 8, 2, 10),                                                    # the allocator's own cache is still usable
    (6, 40, 0, 6),                                                     # shared memory with plenty of RAM: the device's number
    (None, 8, 0, 24),                                                  # a card with its own memory: the host does not count
])
def test_plan_inputs_cap_shared_memory_by_the_host(monkeypatch, card_gib, available_gib, cached_gib, want_gib):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    from kyojin_core.server import fit
    shared = card_gib is not None
    free, total = (card_gib or 24) * GiB, (100 if shared else 24) * GiB
    rt = SimpleNamespace(accel=lambda: True, mem_info=lambda *a: (free, total), cache_bytes=lambda: cached_gib * GiB, shares_host_memory=lambda: shared)
    monkeypatch.setattr(BE, "_rt", lambda: rt)
    monkeypatch.setattr(BE._vram, "_rt", lambda: rt)
    monkeypatch.setattr(BE._caps, "alloc_free_bytes", lambda *a: free + cached_gib * GiB)
    monkeypatch.setattr(fit, "kv_row_bytes", lambda st: 1024.0)
    monkeypatch.setattr(fit, "kv_rows_held", lambda st: 1024)
    e = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    e.pool, e.sid = SimpleNamespace(sess={0: {"ex": SimpleNamespace(state={})}}), 0
    e._host_mem_info = lambda: (available_gib * GiB, 124 * GiB)
    room, grow = e._plan_inputs(False)
    assert (room, grow) == (want_gib * GiB + 1024 * 1024, 1024.0)       # plus the rows the session already holds


# the shape of an 8-slot pack whose measured rows (15372 bytes a token) exceed the modeled cost, with no fixed state
WIDE_ROWS, WIDE_PER = {"kv0": {"kind": "kv", "n_kv": 1, "head_dim": 128}}, 15372


def after_warm(monkeypatch, *, card_gib, host_gib, room_gib, ctx=PLAN, default=True):
    """BatchGraphEngine._after_warm on a faked card and host, 8 slots, WIDE_PER measured bytes a token. room_gib: what the start-up side of the
    context plan leaves the states (free memory less fit.reserve_bytes) -> (the engine, the room given to _raise_ctx)"""
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    from kyojin_core.server import fit
    free = int(room_gib * GiB) + int(fit.reserve_bytes())
    rt = SimpleNamespace(accel=lambda: True, mem_info=lambda *a: (free, card_gib * GiB), cache_bytes=lambda: 0, synchronize=lambda: None,
                         shares_host_memory=lambda: card_gib >= 0.7 * host_gib)
    monkeypatch.setattr(BE, "_rt", lambda: rt)
    monkeypatch.setattr(BE._vram, "_rt", lambda: rt)
    monkeypatch.setattr(BE._caps, "alloc_free_bytes", lambda *a: free)
    monkeypatch.setattr(fit, "kv_row_bytes", lambda st: float(WIDE_PER))
    monkeypatch.setattr(fit, "kv_rows_held", lambda st: 0)
    e = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    e.pool, e.sid = SimpleNamespace(sess={0: {"ex": SimpleNamespace(state={})}}, raise_ctx=lambda n: None), 0
    e._host_mem_info = lambda: (host_gib * GiB, host_gib * GiB)
    e.ctx, e.nslots, e.ctx_plan, e.log = ctx, 8, None, lambda *a: None
    e.ceiling = (WIDE_ROWS, {}, 1_048_576) if default else None
    e._warm_wave, e._head_per_token, e.rate2u = lambda: None, lambda: 0.0, SimpleNamespace(clear=lambda: None)
    e._grow_to = lambda n: setattr(e, "ctx", n)
    given = []
    raise_ctx = e._raise_ctx
    e._raise_ctx = lambda room, *a, **kw: (given.append(room), raise_ctx(room, *a, **kw))
    e._after_warm()
    return e, given


def unmargined(room_gib):
    """the ceiling of the same room with only the start-up reserve kept"""
    return ceiling(int(room_gib * GiB), slots=8, states=WIDE_ROWS, measured=WIDE_PER)


# the two memory readings of a 128 GiB APU that served this shape: admission keeps 4 GiB there, the start-up side 1
@pytest.mark.parametrize("room_gib, before, want", [(12.91, 442368, 232448), (13.07, 453632, 243712)])
def test_the_ceiling_keeps_admissions_margin_on_shared_memory(monkeypatch, room_gib, before, want):
    e, given = after_warm(monkeypatch, card_gib=124, host_gib=128, room_gib=room_gib)
    assert unmargined(room_gib) == before
    assert given == [int(room_gib * GiB) - 3 * GiB]
    assert (e.ctx, e.plan_ctx, e.nslots) == (want, PLAN, 8)


def test_shared_memory_with_room_to_spare_keeps_the_whole_ceiling(monkeypatch):
    e, given = after_warm(monkeypatch, card_gib=124, host_gib=128, room_gib=58.8)
    assert given == [int(58.8 * GiB) - 3 * GiB]
    assert (e.ctx, e.plan_ctx) == (CP.CEILING_CTX, PLAN)


@pytest.mark.parametrize("room_gib", [12.91, 13.07])
def test_a_discrete_card_keeps_its_ceiling(monkeypatch, room_gib):
    e, given = after_warm(monkeypatch, card_gib=24, host_gib=128, room_gib=room_gib)
    assert given == [int(room_gib * GiB)]
    assert (e.ctx, e.plan_ctx) == (unmargined(room_gib), PLAN)


@pytest.mark.parametrize("ctx", [32768, 450_560])
def test_an_explicit_context_is_not_touched_by_the_margin(monkeypatch, ctx):
    e, given = after_warm(monkeypatch, card_gib=124, host_gib=128, room_gib=12.91, ctx=ctx, default=False)
    assert not given and (e.ctx, e.plan_ctx) == (ctx, ctx)
