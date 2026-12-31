"""MLX 4u batching (kyojin_core/server/mlx_batch.py) over a fake stepper on the real MlxEngine: shared-prefix snapshot reuse under a byte
budget where every snapshot costs one lane (fixed-capacity KV), solo -> batch promotion, CLOCK eviction, snapshot-point rules. No model, no GPU."""
from kyojin_core.engine.stepper import StepperDefaults
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")                                  # serve_batch imports mlx.core (clear_cache only, no compute here)

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.engine import sched as SC  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402

V = 97
C, G = 64, 16                                                   # engine chunk, batch pf_chunk


def model(hist):
    h = 0
    for t in hist:
        h = (h * 131 + t + 7) % 1000003
    return 3 + h % (V - 3)


def ref(ids, n):
    h, out = list(ids), []
    for _ in range(n):
        t = model(h)
        out.append(t)
        h.append(t)
    return out


class Lane(StepperDefaults):
    """Stepper-like: its whole state lives in ex.state (so mlx_batch._fresh_state empties it), pieces never cross a chunk boundary."""

    def __init__(self, gate=None):
        self.chunk, self.gate = C, gate
        self.ex = SimpleNamespace(g=SimpleNamespace(states={"h": {}}), new_state=lambda k, spec: [], state={"h": []}, capture=set(), captured={})
        self.n = 0
        self.pieces = []

    hist = property(lambda s: s.ex.state["h"])

    def rebuild(self):
        return Lane()

    def snapshot(self):
        return (list(self.hist), self.n)

    def restore(self, snap):
        self.ex.state["h"] = list(snap[0])
        self.n = snap[1]

    def prefill(self, ids):
        if self.gate is not None:
            self.gate.wait()
            self.gate = None
        assert 0 < len(ids) <= self.chunk and (self.n % self.chunk) + len(ids) <= self.chunk, "piece crosses a chunk boundary"
        self.pieces.append((self.n, len(ids)))
        self.hist.extend(ids)
        self.n += len(ids)
        return model(self.hist)

    def step(self, ids):
        self.hist.extend(ids)
        self.n += len(ids)
        return model(self.hist)


class Arr(list):
    def tolist(self):
        return list(self)


def fake_batch_step(lanes, toks, prof=None):
    out = []
    for ln, t in zip(lanes, toks):
        ln.hist.append(t)
        ln.n += 1
        out.append(model(ln.hist))
    return Arr(out), out


def fake_batch_prefill(lanes, parts, head="none"):
    """BD.batch_prefill over the fake lanes: each lane reads its piece through its own Lane.prefill (a piece never crosses a chunk boundary there);
    the token of the lane that ends is model(hist), taps = the lane's aux_rows"""
    toks, taps = [], []
    for ln, p in zip(lanes, parts):
        toks.append(ln.prefill(list(p)))
        rows = getattr(ln, "aux_rows", None)
        taps.append(rows[0] if rows else None)
    if isinstance(head, (list, tuple)):
        am = [toks[int(i)] for i in head] if head else None
    else:
        am = None if head == "none" else [toks[-1]] if head == "last" else [[t] for t in toks]
    return am, (taps if all(t is not None for t in taps) else None)


def drain(h):
    toks = []
    while True:
        ev = h.events.get(timeout=20)
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            return toks, ev[1], ev[2]


@pytest.fixture
def eng4(monkeypatch):
    made = []
    monkeypatch.setattr(BD, "batch_step", fake_batch_step)
    monkeypatch.setattr(BD, "batch_prefill", fake_batch_prefill, raising=False)
    monkeypatch.setattr("kyojin_core.server.mlx_batch.BATCH_PREFILL", "1")      # the fake lanes have no graph: force the cross-lane batched prefill on
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})      # one lane of RAM per snapshot (fixed-capacity KV buffers)
    monkeypatch.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", G)

    def build(budget=2, pf_full=True):
        st = Lane()
        eng = ME.MlxEngine(lambda: st, ctx=4096, log=lambda *a: None, pick=lambda lg: lg, chunk=C, slots=4)
        eng.start()
        assert eng.ready.wait(5) and eng.load_error is None
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes, eng.batch_pf_full = 4, 8, budget, pf_full
        made.append(eng)
        return eng, st
    yield build
    for e in made:
        e.stop()


BASE = [5 + (i * 37) % 80 for i in range(100)]                  # 100 tokens: tail point 96 at G = 16
USERS = [BASE[:-1] + [90] + [91, 92, 93 + k] for k in range(4)]  # the last base token re-merged (BPE) + a per-user suffix


def four_users(eng, st, users=USERS, n_new=6):
    """user 0 is served solo; users 1..3 arrive while it reads its prompt (a gate holds its first prefill piece until they are queued)"""
    gate = Gate()
    st.gate = gate
    hs = [eng.submit(users[0], max_new=n_new)]
    gate.reached()
    hs += [eng.submit(u, max_new=n_new) for u in users[1:]]
    gate.set()
    return [drain(h) for h in hs]


def test_points():
    assert SC.tail_point(100, 16) == 96 and SC.tail_point(96, 16) == 80 and SC.tail_point(16, 16) == 0 and SC.tail_point(17, 16) == 16
    assert SC.lcp(list(range(3000)), list(range(2999)) + [7]) == 2999 and SC.lcp([], [1]) == 0
    a, b = list(range(100)), list(range(70)) + [0] * 40
    assert SC.want_points(a, 0, 16, 64) == [64, 96]                       # tail + C multiple below the end
    assert SC.want_points(a, 0, 16, 64, [(b, 0)]) == [64, 96]             # LCP 70 -> 64 (already a C point)
    assert SC.want_points(a, 0, 16, 1024, [(b, 0)]) == [64, 96]           # LCP grid point without C points
    assert SC.want_points(a, 0, 16, 1024, [(b, 64)]) == [96]              # the other already holds 64: no point for it
    assert SC.want_points(a, 96, 16, 1024, [(b, 0)]) == []


@pytest.mark.parametrize("budget", [2, 4])
def test_4u_shared_prefix_survives_lane_budget_and_promotes(eng4, budget):
    eng, st = eng4(budget=budget)
    drain(eng.submit(BASE, max_new=2))                                    # the earlier solo cells on the base prompt (pre / decode)
    res = four_users(eng, st)
    for k, (toks, reason, stats) in enumerate(res):
        assert toks == ref(USERS[k], 6) and reason == "length", k
    assert eng.stats["batch_promoted"] == 1                               # user 0 became lane 0 at its first token, nobody queued behind it
    cached = [r[2]["cached_tokens"] for r in res]
    # solo left BASE[:64]; ONE batch lane reads 64..96 and snapshots it,
    assert cached[0] == 64 and sorted(cached[1:]) == [64, 96, 96], cached   # the two others follow (mlx_batch.leaders)


def test_4u_turn2_restores_each_lane_continuation(eng4):
    eng, st = eng4(budget=6)                                              # BASE[:64] + BASE[:96] + 4 continuations; per-lane prompt ends must not evict them
    res = four_users(eng, st)
    turn2 = [u + r[0] + [94, 95] for u, r in zip(USERS, res)]            # prompt + reply + the next user message
    res2 = four_users(eng, st, users=turn2)
    assert [r[0] for r in res2] == [ref(u, 6) for u in turn2]
    assert [r[2]["cached_tokens"] for r in res2] == [len(u) + 5 for u in USERS]   # the leave snapshot: prompt + the 5 fed reply tokens


def test_coop_full_chunk_pieces(eng4):
    eng, st = eng4(budget=None, pf_full=True)
    res = four_users(eng, st, n_new=3)
    assert [r[0] for r in res] == [ref(u, 3) for u in USERS]
    for ln in eng._lane_pool:
        assert all(n <= C for _, n in ln.st.pieces)


def test_clock_eviction_keeps_a_restored_snapshot(monkeypatch):
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
    eng = ME.MlxEngine(lambda: None, ctx=256, log=lambda *a: None, slots=4)
    eng._snap_budget_bytes, eng.n_snaps = 2, 8
    ns = ME._pc_ns()
    shared = list(range(10))
    eng._save_snap(shared, object(), None, ns)
    assert eng._find_snap(shared + [1], ns) is not None                    # restored once: marked
    eng._save_snap(shared + [1, 2], object(), None, ns)                  # [shared*, a]
    eng._save_snap(shared + [3, 4], object(), None, ns)                  # victim = a (shared gets its second chance)
    assert [len(e[0]) for e in eng.snaps] == [10, 12] and eng.snaps[0][0] == shared
    eng._save_snap(shared + [5, 6], object(), None, ns)                  # mark spent: the oldest goes now
    assert eng.snaps[0][0] == shared + [3, 4]


def test_turn_cut_points():
    a = list(range(100))
    assert SC.turn_cut((), 0, 100) == 0 and SC.want_points(a, 0, 16, 64) == [64, 96]
    assert SC.turn_cut((40, 70), 0, 100) == 70                            # the deepest cut strictly inside (pos, n)
    assert SC.turn_cut((40, 70), 70, 100) == 0 and SC.turn_cut((100,), 0, 100) == 0
    assert SC.want_points(a, 0, 16, 64, cuts=(40, 70)) == [64, 70, 96]
    assert SC.want_points(a, 0, 16, 64, cuts=(98,)) == [64, 98]           # a cut past the tail point supersedes it
    assert SC.want_points(a, 80, 16, 1024, cuts=(70,)) == [96]


RT = [5 + (i * 29) % 80 for i in range(40)]                     # one chat turn: 34 tokens of conversation + a 6-token generation prompt


@pytest.mark.parametrize("cuts", [(34,), ()])
def test_solo_turn_cut_restores_a_retemplated_turn(eng4, cuts):
    """the next turn re-renders the previous assistant turn (its generation-prompt tail is gone): only the turn cut is a common prefix
    (no cut from the chat layer, e.g. a raw completions prompt: nothing to restore below the chunk grid)"""
    eng, st = eng4(budget=None)
    eng.batch_slots = 1
    t1 = drain(eng.submit(RT, max_new=3, cuts=cuts))
    assert t1[0] == ref(RT, 3)
    nxt = RT[:34] + [91, 92, 93, 94, 95]
    toks, reason, stats = drain(eng.submit(nxt, max_new=4, cuts=cuts))
    assert toks == ref(nxt, 4) and reason == "length"
    assert stats["cached_tokens"] == (34 if cuts else 0)


def test_batch_lanes_snapshot_their_turn_cut(eng4):
    eng, st = eng4(budget=None, pf_full=False)
    assert eng.n_snaps == 8                                              # the production lane budget at 4 slots: max(8, 2 x slots)
    users = [[7 + k] + RT[1:] for k in range(4)]                         # 4 different conversations, cut 34 each
    gate = Gate()
    st.gate = gate
    hs = [eng.submit(users[0], max_new=3, cuts=(34,))]
    gate.reached()
    hs += [eng.submit(u, max_new=3, cuts=(34,)) for u in users[1:]]
    gate.set()
    assert [drain(h)[0] for h in hs] == [ref(u, 3) for u in users]
    assert sorted(len(i) for i, *_ in eng.snaps) == [34] * 4 + [42] * 4   # 1 cut + 1 leave per lane fit the production budget (no tail / prompt-end)
    eng.n_snaps = 16                                                     # turn 2 adds 2 per lane: 4 sequential next turns need room for both turns
    turn2 = [u[:34] + [90, 91, 92 + k] for k, u in enumerate(users)]
    res = [drain(eng.submit(u, max_new=3, cuts=(34,))) for u in turn2]
    assert [r[0] for r in res] == [ref(u, 3) for u in turn2]
    assert [r[2]["cached_tokens"] for r in res] == [34] * 4


def test_prefill_share_keeps_decoders_moving(eng4, monkeypatch):
    """a lane decodes while another reads a long prompt: a prompt piece (1.0 s on the fake clock) is followed by decode-only ticks (0.1 s each)
    until the decoders had their 1 - PF_SHARE of the wall, instead of one decode round per piece (decoders at ~10 % of the wall). Same text."""
    clock, log = [0.0], []
    monkeypatch.setattr(MB, "_clock", lambda: clock[0], raising=False)
    pf0 = Lane.prefill

    def prefill(self, ids):
        clock[0] += 1.0
        log.append("pf")
        return pf0(self, ids)

    def step(lanes, toks, prof=None):
        clock[0] += 0.1
        log.append("dec")
        return fake_batch_step(lanes, toks, prof)
    monkeypatch.setattr(Lane, "prefill", prefill)
    eng, st = eng4(budget=None, pf_full=False)
    monkeypatch.setattr(BD, "batch_step", step)
    a, b = [7, 8, 9, 10, 11], [20 + (i * 13) % 70 for i in range(20 * G)]
    with eng.cv:                                                 # both queued before the loop pops the first: one batch wave
        ha, hb = eng.submit(a, max_new=60), eng.submit(b, max_new=4)
    ra, rb = drain(ha), drain(hb)
    assert ra[0] == ref(a, 60) and rb[0] == ref(b, 4)
    first_dec = log.index("dec")
    pfs = [i for i, e in enumerate(log) if e == "pf" and i > first_dec]
    gaps = [j - i - 1 for i, j in zip(pfs, pfs[1:]) if j < len(log) - 1 and log[i + 1:j].count("dec") > 0]
    assert len(gaps) >= 3, log
    assert min(gaps[:3]) >= 3, gaps                              # PF_SHARE 0.8: 1 + (1.0 + 0.1) x 0.2 / (0.1 x 0.8) = 3.75 decode ticks (base: 1)


@pytest.mark.parametrize("ids, hit", [(RT, 40), (BASE, 100)])
def test_solo_raw_prompt_resend_restores_the_prompt_end(eng4, monkeypatch, ids, hit):
    """1 slot, raw prompt (no turn cut): the same prompt again restored nothing below C before (cached 0 at <= C, the last C multiple above);
    the prompt-end state is now kept with its last logits (solo_resend_point), the re-send reads nothing (cached = the whole prompt),
    same tokens; the first read keeps the former pieces (no split)"""
    monkeypatch.setattr(ME.MlxEngine, "solo_resend_point", True)
    eng, st = eng4(budget=None)
    eng.batch_slots = 1
    a = drain(eng.submit(ids, max_new=3))
    assert a[0] == ref(ids, 3) and a[2]["cached_tokens"] == 0
    b = drain(eng.submit(ids, max_new=3))
    assert b[0] == a[0] and b[2]["cached_tokens"] == hit
    monkeypatch.setattr(ME.MlxEngine, "solo_resend_point", False)                # off: the former rule
    eng._clear_snaps()
    drain(eng.submit(ids, max_new=3))
    assert drain(eng.submit(ids, max_new=3))[2]["cached_tokens"] == (64 if len(ids) > 64 else 0)


def test_solo_tail_point_is_one_slot_only(eng4, monkeypatch):
    """4 slots: a lone request keeps its former pieces and snapshots (the knob changes nothing there)"""
    got = []
    for v in (True, False):
        monkeypatch.setattr(ME.MlxEngine, "solo_resend_point", v)
        eng, st = eng4(budget=None)
        drain(eng.submit(RT, max_new=3))
        got.append((drain(eng.submit(RT, max_new=3))[2]["cached_tokens"], sorted(len(e[0]) for e in eng.snaps)))
    assert got[0] == got[1]


def test_solo_end_snapshot_never_evicts_the_restored_prefix(eng4, monkeypatch):
    """1 slot, a budget that holds ONE snapshot: two raw prompts that extend a first one. The prompt-end snapshot of the first of them must
    not evict the shared prefix it restored (the second would re-read it all); with no room it is the one dropped."""
    monkeypatch.setattr(ME.MlxEngine, "solo_resend_point", True)
    eng, st = eng4(budget=1)
    eng.batch_slots = 1
    x = BASE[:50]                                                        # keeps its prompt-end state (50)
    a = BASE[:50] + [86 + i % 5 for i in range(10)]                     # restores 50, its own end (60) does not fit
    b = BASE[:50] + [91 + i % 5 for i in range(10)]
    got = []
    for ids in (x, a, b):
        out = drain(eng.submit(ids, max_new=3))
        assert out[0] == ref(ids, 3)
        got.append(out[2]["cached_tokens"])
    assert got == [0, 50, 50] and [len(e[0]) for e in eng.snaps] == [50]

def _two_user_replay(eng4, monkeypatch, cuts_last, mode):
    """2 chat users served together (turn cut 34 each) at a budget of 2 snapshots, then each user's next turn: 'retemplated' (the reply is
    re-rendered: only the turn cut is a common prefix) or 'exact' (prompt + reply + new tokens). Returns the next turns' cached tokens."""
    monkeypatch.setattr(ME.MlxEngine, "cuts_evict_last", cuts_last)
    eng, st = eng4(budget=2, pf_full=False)
    users = [[7 + k] + RT[1:] for k in range(2)]
    gate = Gate()
    st.gate = gate
    hs = [eng.submit(users[0], max_new=3, cuts=(34,))]
    gate.reached()
    hs += [eng.submit(users[1], max_new=3, cuts=(34,))]
    gate.set()
    replies = [drain(h)[0] for h in hs]
    assert replies == [ref(u, 3) for u in users]
    nxt = [(u[:34] + [90, 91, 92 + k]) if mode == "retemplated" else (u + r + [90, 91 + k]) for k, (u, r) in enumerate(zip(users, replies))]
    cuts = [(34,) if mode == "retemplated" else (len(u) + len(r),) for u, r in zip(users, replies)]
    res = [drain(eng.submit(n, max_new=3, cuts=c)) for n, c in zip(nxt, cuts)]
    assert [r[0] for r in res] == [ref(n, 3) for n in nxt]
    return [r[2]["cached_tokens"] for r in res]


@pytest.mark.parametrize("mode, want, former", [("retemplated", [34, 34], [0, 0]), ("exact", [34, 34], [0, 42])])
def test_two_chat_users_keep_their_turn_cuts_at_a_tight_budget(eng4, monkeypatch, mode, want, former):
    """2 batch users, budget 2: plain clock order let each new save evict the oldest entry, the other user's turn cut first (the second user's
    cut evicted the first's while the first's prompt + reply state stayed; each next turn's cut evicted the other's): next turns cached
    [0, 0] retemplated, [0, 42] exact. Turn cuts evicted last: [34, 34] both ways"""
    assert _two_user_replay(eng4, monkeypatch, False, mode) == former
    assert _two_user_replay(eng4, monkeypatch, True, mode) == want


def test_cut_saves_still_evict_older_cuts(eng4, monkeypatch):
    """1 slot, budget 2, three chat users in turn: the state saves never evict a cut (dropped when only cuts are left), and a new user's cut
    still evicts the oldest cut (the cache follows the users): the last two users' next turns restore their cut, the first one's is gone"""
    monkeypatch.setattr(ME.MlxEngine, "cuts_evict_last", True)
    eng, st = eng4(budget=2)
    eng.batch_slots = 1
    users = [[7 + k] + RT[1:] for k in range(3)]
    for u in users:
        assert drain(eng.submit(u, max_new=3, cuts=(34,)))[0] == ref(u, 3)
    assert sorted((e[0][0], len(e[0])) for e in eng.snaps) == [(8, 34), (9, 34)]
    got = [drain(eng.submit(u[:34] + [90, 91, 92], max_new=3, cuts=(34,)))[2]["cached_tokens"] for u in users[::-1]]
    assert got == [34, 34, 0]


def test_stale_turn_cuts_do_not_lock_out_a_much_longer_prompt(eng4, monkeypatch):
    """two finished chats fill the budget with their turn cuts; a document several times longer must still be kept for its next question"""
    monkeypatch.setattr(ME.MlxEngine, "cuts_evict_last", True)
    eng, st = eng4(budget=2)
    eng.batch_slots = 1
    for k in range(2):
        drain(eng.submit([7 + k] + RT[1:], max_new=3, cuts=(34,)))
    doc = [9] + [86 + i % 5 for i in range(199)]
    drain(eng.submit(doc, max_new=3))
    nxt = doc[:-2] + [90, 91]
    out = drain(eng.submit(nxt, max_new=3))
    assert out[0] == ref(nxt, 3) and out[2]["cached_tokens"] > 2 * 34


def test_bp_plan_ragged_waterfill():
    from kyojin_core.engine.sched import bp_plan_ragged
    # All lanes fit within budget: everyone finishes in one pass
    rows, ending = bp_plan_ragged([5, 100, 12, 40], [5, 100, 12, 40], budget=256)
    assert rows == [5, 100, 12, 40]
    assert ending == [0, 1, 2, 3]
    # Water-filling under budget: short lanes finish and remaining budget goes to long lanes
    rows, ending = bp_plan_ragged([5, 200, 5, 200], [5, 200, 5, 200], budget=110)
    assert rows == [5, 50, 5, 50]
    assert ending == [0, 2]
    assert sum(rows) <= 110
    # a lane a few rows short of its room reads them in this pass: a 2-row tail beside it no longer costs it a pass of 2 rows
    assert bp_plan_ragged([2, 9000], [2, 4096], budget=4096) == ([2, 4096], [0])
    assert bp_plan_ragged([300, 9000], [300, 4096], budget=4096)[0] == [300, 3796]
    # room < left (snapshot cut): lane stops at room and is not marked ending
    rows, ending = bp_plan_ragged([20, 100], [20, 50], budget=512)
    assert rows == [20, 50]
    assert ending == [0]
    # a half read lane gets more rows than the tail its state left out, whatever its share
    assert bp_plan_ragged([300] * 4, [300] * 4, budget=40, least=[0, 16, 0, 0])[0] == [10, 17, 6, 7]


def test_packed_prompt_pass_is_cut_by_snapshots_and_budget_only(monkeypatch):
    """A packed prompt pass reads every lane up to its next snapshot point: no per-lane cap for a layout that cuts its own rows (CED tail 128
    made 8 x 186 rows three weight reads: 128, 56, 2)."""
    passes = []
    lanes = [SimpleNamespace(s=SimpleNamespace(vl=False, ids=list(range(186))), pos=0, off=0) for _ in range(8)]
    w = MB.Wave.__new__(MB.Wave)
    monkeypatch.setattr(MB, "BATCH_PREFILL", "1")
    w.engine = SimpleNamespace(stats={})
    w._gate_prefills = lambda pres, dec: pres
    w._watch_queue = w._prefill_begin = lambda *a: None
    w._prefill_end = lambda ln, budget: 184 if ln.pos < 184 else 186         # the chat turn cut at 184
    w._C = lambda: 2048

    def run(dec, packed):
        for ln, part, _ in packed:
            ln.pos = ln.off = ln.pos + len(part)
        passes.append([len(part) for _, part, _ in packed])
        return True
    w._run_packed = run
    while lanes[0].pos < 186:
        assert w._batch_prefill(lanes, [])
    assert passes == [[184] * 8, [2] * 8]


@pytest.mark.parametrize("nodes,packs", [
    ([("attn_gqa", "kv0"), ("dense_mlp", None)], True),             # dense, KV only
    ([("attn_gqa", "kv0"), ("gdn", "s1"), ("dense_mlp", None)], False),   # a recurrent state: one pass per lane
    ([("attn_gqa", "kv0"), ("short_conv", "c1")], False),
    ([("gdn", "s0"), ("moe_experts", None)], True),                 # MoE: the shared weight read, as before
    ([("dense_mlp", None)], False),
])
def test_auto_packed_prompts_follow_the_graph_states(nodes, packs):
    g = SimpleNamespace(nodes=[SimpleNamespace(block=b, state=s) for b, s in nodes])
    ln = SimpleNamespace(st=SimpleNamespace(ex=SimpleNamespace(g=g)))
    assert MB.Wave._bp_auto(SimpleNamespace(_bp_a=None), ln) is packs


@pytest.mark.parametrize("nodes,mixes", [
    ([("attn_gqa", "kv0"), ("dense_mlp", None)], True),
    ([("attn_gqa", "kv0"), ("gdn", "s1")], False),                   # recurrent
    ([("attn_gqa", "kv0"), ("short_conv", "c1")], False),
    ([("attn_gqa", "kv0"), ("moe_experts", None)], True),
    ([("engram_qk", "ngram0"), ("attn_mla_dsa", "kv0"), ("moe_experts", None)], True),   # n-gram tokens: a history, no recurrence
    ([("kpool_indexer", "kp0"), ("attn_mla", "kv0"), ("engram", "ngram0")], True),
    ([("attn_gqa", "kv0"), ("gdn", "s1"), ("moe_experts", None)], False),
    ([("dense_mlp", None)], False),
])
def test_auto_mixed_rows_follow_the_graph_states(monkeypatch, nodes, mixes):
    g = SimpleNamespace(nodes=[SimpleNamespace(block=b, state=s) for b, s in nodes])
    ln = SimpleNamespace(st=SimpleNamespace(ex=SimpleNamespace(g=g)))
    ln.s, ln.nxt, ln.off = SimpleNamespace(ids=[0] * MB.BP_MAX), None, 0
    w = SimpleNamespace(lone=False, _mix_a=None, lanes={0: ln})
    w._mix_auto = lambda: MB.Wave._mix_auto(w)
    monkeypatch.delenv("KYOJIN_MLX_MIX_ROWS", raising=False)
    assert MB.Wave._mix_flag(w) == (MB.MIX_AUTO_ROWS if mixes else 0)
    ln.s.ids.append(0)                                              # a long prompt reads apart from the decoders
    assert MB.Wave._mix_flag(w) == 0
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", "0")
    assert MB.Wave._mix_flag(w) == 0
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", "64")
    assert MB.Wave._mix_flag(w) == 64


@pytest.mark.parametrize("pipelined", [True, False])
def test_pipelined_decode_continues_while_a_lane_prefills(eng4, monkeypatch, pipelined):
    """3 greedy decoders + a 4th lane reading a long prompt: the next decode step stays launched ahead (batch_launch) across the prefill ticks, the
    in-flight step is evaluated before every prefill forward, and every lane's tokens equal the unpipelined run (= the reference)."""
    import mlx.core as mx
    log = []

    def launch(lanes, toks):
        toks = [int(t) for t in (toks.tolist() if hasattr(toks, "tolist") else toks)]
        out = []
        for ln, t in zip(lanes, toks):
            ln.hist.append(t)
            ln.n += 1
            out.append(model(ln.hist))
        log.append("launch")
        return mx.array(out)

    pf0 = Lane.prefill

    def prefill(self, ids):
        if len(ids) > 3:
            log.append("pf")
        return pf0(self, ids)
    monkeypatch.setattr(Lane, "prefill", prefill)
    if pipelined:
        monkeypatch.setattr(BD, "batch_launch", launch, raising=False)
    eng, st = eng4(budget=None, pf_full=False)
    ds = [[7 + k, 8, 9, 10 + k] for k in range(3)]
    long = [20 + (i * 13) % 70 for i in range(12 * G)]
    with eng.cv:
        hs = [eng.submit(d, max_new=80) for d in ds] + [eng.submit(long, max_new=4)]
    res = [drain(h) for h in hs]
    for d, r in zip(ds + [long], res):
        assert r[0] == ref(d, len(r[0])) and len(r[0]) == (80 if d is not long else 4)
    if pipelined:
        assert eng.stats["batch_pipe_ahead"] > 0
        pf = [i for i, e in enumerate(log) if e == "pf"]
        assert len(pf) >= 3 and "launch" in log[pf[0]:pf[-1]], log      # a step is launched ahead between prompt pieces
    else:
        assert eng.stats["batch_pipe_ahead"] == 0


def test_want_points_include_a_learned_fork_beside_a_deeper_turn_cut():
    a = list(range(150))
    base = SC.want_points(a, 0, 16, 64, cuts=(140,))
    assert 100 not in base and 100 in SC.want_points(a, 0, 16, 64, cuts=(140,), forks=(100,))
    assert 100 not in SC.want_points(a, 100, 16, 64, cuts=(140,), forks=(100,))        # already held


@pytest.mark.parametrize("slots", [1, 4])
def test_agent_family_hits_its_divergence_point(eng4, slots, monkeypatch):
    """N agents share a system prompt S (|S| = 100, off the chunk grid of 64) then diverge, each prompt with its own deeper chat turn cut: the second
    agent reads S once and snapshots at 100, the third restores 100 (was: 64, the last grid multiple)"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "32")
    eng, st = eng4(budget=None)
    eng.batch_slots = slots
    S = BASE
    res = []
    for k in range(3):
        p = S + [60 + k * 3 + j for j in range(30)]
        res.append((p, drain(eng.submit(p, max_new=3, cuts=(len(p) - 6,)))))
    assert [r[1][0] for r in res] == [ref(p, 3) for p, _ in res]               # tokens equal the no-cache run
    cached = [r[1][2]["cached_tokens"] for r in res]
    assert cached[0] == 0 and cached[2] >= 100, cached


@pytest.mark.parametrize("long_rows", [0, 3000])
def test_cached_continuations_share_a_pass_beside_a_long_prompt(monkeypatch, long_rows):
    """Agentic load: continuations are a few rows of a long prompt once their prefix is restored, and a compaction waits among them. The rows
    are counted after the restore, the short ones share the pass, the long one reads one piece in it and is charged to the decoders' share."""
    charged = []
    ids = 4000
    lanes = [SimpleNamespace(s=SimpleNamespace(vl=False, ids=list(range(ids))), pos=0, off=0, hit=ids - 17) for _ in range(3)]
    if long_rows:
        lanes.insert(1, SimpleNamespace(s=SimpleNamespace(vl=False, ids=list(range(long_rows))), pos=0, off=0, hit=0))
    w = MB.Wave.__new__(MB.Wave)
    monkeypatch.setattr(MB, "BATCH_PREFILL", "1")
    w.engine = SimpleNamespace(stats={})
    w._pf_gate = SimpleNamespace(ran=lambda: charged.append(1))
    w._gate_prefills = lambda pres, dec: pres
    w._watch_queue = lambda *a: None
    w._prefill_begin = lambda ln: (setattr(ln, "pos", ln.hit), setattr(ln, "off", ln.hit))
    w._prefill_end = lambda ln, budget: min(len(ln.s.ids), ln.pos + 1024)
    w._C = lambda: 8192
    passes = []
    w._run_packed = lambda dec, packed: passes.append([len(part) for _, part, _ in packed]) or True
    assert w._batch_prefill(lanes, [])
    assert passes == ([[17, 17, 17, 1024]] if long_rows else [[17, 17, 17]]) and len(charged) == bool(long_rows)
    cold = [SimpleNamespace(s=SimpleNamespace(vl=False, ids=list(range(3000))), pos=0, off=0, hit=0) for _ in range(2)]
    assert not w._batch_prefill(cold, []) and len(passes) == 1          # long prompts only: each reads alone


@pytest.mark.parametrize("first_has_image", [False, True])
def test_an_image_chat_shares_the_wave(eng4, first_has_image):
    """a request with images joins the lanes (and the lone one is promoted): its lane reads the model's ids (rids), its keys stay the virtual ids"""
    eng, st = eng4(budget=6)
    eng.vision_ok = True
    virtual = BASE[:40] + [96] * 8 + BASE[40:70]
    real = BASE[:40] + [4] * 8 + BASE[40:70]
    image = dict(vl=[SimpleNamespace(start=40, end=48, vision=None)], real_ids=real)
    gate = Gate()
    st.gate = gate
    reqs = [(virtual, image), (USERS[0], {})] if first_has_image else [(USERS[0], {}), (virtual, image)]
    hs = [eng.submit(reqs[0][0], max_new=6, **reqs[0][1])]
    gate.reached()
    hs.append(eng.submit(reqs[1][0], max_new=6, **reqs[1][1]))
    gate.set()
    got = [drain(h)[0] for h in hs]
    assert got == [ref(real if extra else ids, 6) for ids, extra in reqs]
    assert eng.stats["batch_promoted"] == 1 and eng.stats["batch_admitted"] >= 1
