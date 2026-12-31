# SPDX-License-Identifier: MIT
"""Prefix reuse on non-rewindable states (the Strix Inkling 2 E2E: 2 agents taking turns reused 0.000, an edited / compacted history 0 cached):
a toy executor with the real state kinds of that model, an SWA ring KV (static_kv with _ring: row = position % cap, window 8, slack 64) and a
short-conv ring (conv_ring: no in-place rewind), whose next token reads the ring's window: a stale restore changes the text.
- the chat cuts (system lead, conversation end) are both marked: the lead (its ring rows copied) serves an edited message, a compacted history and
  another agent with the same system prompt; the prompt-end mark serves the next turn
- the conversation the single session holds is parked BEFORE a rewind below its prompt-end mark (the other agent's turn), with its marks
- an SWA ring "n" snapshot / in-place rewind is refused once the ring moved past its slack (it used to restore stale rows)"""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.server import batch_engine  # noqa: E402
from kyojin_core.engine import sched  # noqa: E402
from kyojin_core.engine.sched import mark_plan  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.server.test_batch_engine import BPool  # noqa: E402
from tests.server.test_graph_engine import V, ToyPool, _Be  # noqa: E402

W, SLACK = 8, 64
CAP = W + SLACK


class RingEx:
    """row at position p: token t -> next = 65 + (sum of the window's tokens read from the SWA ring + conv ring row p - 1) % 7"""

    def __init__(self, conv=True):
        self.be = _Be()
        self.state = {"swa": {"kk": torch.zeros(1, CAP, 1), "vv": torch.zeros(1, CAP, 1), "n": 0, "_ring": CAP, "_ring_win": W}}
        if conv:
            self.state["conv"] = {"ring": torch.zeros(16, 1), "p": {}}
        else:                                                         # a full-attention layer (static_kv, no ring): rows are read from its counter
            self.state["full"] = {"kk": torch.zeros(1, 512, 1), "vv": torch.zeros(1, 512, 1), "n": 0}

    def run(self, tokens, pos, head_rows="last"):
        sw, cv, fu = self.state["swa"], self.state.get("conv"), self.state.get("full")
        if fu is not None:
            assert int(pos[0]) == fu["n"], (int(pos[0]), fu["n"])     # a restored mark must leave the counter at the mark
            fu["kk"][0, pos, 0] = tokens.float()
            fu["n"] = int(pos[-1]) + 1
        out = []
        for t, p in zip(tokens.tolist(), pos.tolist()):
            sw["kk"][0, p % CAP, 0] = float(t)
            sw["vv"][0, p % CAP, 0] = float(t)
            win = sum(int(sw["kk"][0, q % CAP, 0]) for q in range(max(0, p - W + 1), p + 1))
            if cv is not None:
                cv["ring"][p % 16, 0] = float(t)
                win += int(cv["ring"][(p - 1) % 16, 0]) if p > 0 else 0
            out.append(65 + win % 7)
            sw["n"] = p + 1
        if cv is not None:
            cv["p"] = {"off": int(pos[-1]) + 1}
        return {"logits": torch.nn.functional.one_hot(torch.tensor(out), V).float() * 60}


def ref(ids, n):
    """greedy continuation of ids on a fresh state (the cold answer)"""
    ex, out = RingEx(), []
    lg = ex.run(torch.tensor(ids), torch.arange(len(ids)))["logits"][-1]
    while len(out) < n:
        out.append(int(lg.argmax()))
        lg = ex.run(torch.tensor(out[-1:]), torch.tensor([len(ids) + len(out) - 1]))["logits"][-1]
    return out


class RingPool(BPool):
    def open(self):
        sid = super().open()
        self.sess[sid]["ex"] = RingEx()
        return sid


class RingSoloPool(ToyPool):
    def __init__(self, conv=True):
        super().__init__()
        self.conv = conv

    def open(self):
        sid = super().open()
        self.sess[sid]["ex"] = RingEx(self.conv)
        return sid


SYS = [(i * 7) % 50 + 2 for i in range(120)]                          # the system prompt both agents share
OPEN = [3, 4]                                                         # the generation prompt after the conversation end cut


def user(k, t, n=30):
    return [(k * 13 + t * 5 + i * 3) % 50 + 2 for i in range(n)]


def ask(eng, ids, sys_len=len(SYS), n=6):
    h = eng.submit(list(ids), max_new=n, cuts=(sys_len, len(ids) - len(OPEN)), stop_ids=())
    toks = []
    while True:
        e = h.events.get(timeout=20)
        if e[0] == "tok":
            toks.append(e[1])
        elif e[0] == "done":
            return toks, e[2]["cached_tokens"]


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    made = []

    def build(kind="batch", conv=True):
        if kind == "batch":
            eng = BatchGraphEngine(RingPool(4), ctx=512, slots=4, log=lambda *a: None)
        else:
            eng = BatchGraphEngine(RingSoloPool(conv), slots=1, ctx=512, log=lambda *a: None)
        eng.start()
        made.append(eng)
        return eng
    yield build
    for e in made:
        e.stop()


def test_mark_plan():
    assert mark_plan((120, 200), 0) == (120, 200) and mark_plan((200, 120, 120), 0) == (120, 200)
    assert mark_plan((120, 200), 120) == (200,) and mark_plan((120, 200), 200) == () and mark_plan((120, 200), 0, keep=False) == ()


@pytest.mark.parametrize("spec", [True, False])
def test_two_agents_sharing_a_system_prompt_keep_their_conversations(engine, spec):
    """the Strix shape: the shared system prompt is less than half the prompt (1000 of ~3000 tokens there), below the solo floor of a kept hit.
    The system lead is reused all the same: the single session's draft head continues from the hit (spec: ContextDrafter.can_reuse_prefix), or it
    has none and decodes plain either way"""
    eng = engine()
    eng.pool.can_spec_prefix = lambda sid, ids, n: spec
    convs, got = [SYS + user(0, 0, 150) + OPEN, SYS + user(1, 0, 150) + OPEN], [[], []]
    for t in range(3):
        for k in range(2):
            ids = convs[k]
            toks, c = ask(eng, ids)
            assert toks == ref(ids, 6), (t, k)                        # exact: the restored rings hold the right rows
            got[k].append((c, len(ids)))
            convs[k] = ids + [9, 9, 9] + user(k, t + 1) + OPEN        # the reply as the template renders it (not the sampled tokens)
            if (t, k) == (0, 1):                                      # A was parked with its marks (its next turn / an edit rewinds to them)
                held = [e for e in eng.kept if e[0] != eng.sid]
                assert len(held) == 1 and held[0][1][:len(convs[0]) - 7 - 30] == convs[0][:len(convs[0]) - 7 - 30]
                d = eng.pool.sess[held[0][0]]
                assert len(d["psnap"][0]) == len(SYS) + 150 and [len(e[0]) for e in d["lead_snaps"]] == [len(SYS), len(SYS) + 150]   # + the prompt end kept as a lead
    (a0, _), (b0, _) = got[0][0], got[1][0]
    assert a0 == 0 and b0 == len(SYS), got                           # B's first turn reuses A's system lead
    for k in range(2):
        for (c, _), (_, prev) in zip(got[k][1:], got[k][:-1]):
            assert c == prev - len(OPEN), got                         # every later turn reuses its own conversation up to its prompt-end mark
    assert eng.stats["pc_park"] >= 1


@pytest.mark.parametrize("ab", ["64", "0"])
def test_two_agents_edit_and_compact_below_the_solo_fraction(engine, monkeypatch, ab):
    """the 8K agent E2E (2 agents): an edit or a compaction of A's conversation while the single session holds B's reuses the system lead,
    0.35-0.4 of the prompt: below pc_solo_frac, read again from 0 (edit 8K 0.000 / compact 0 cached). pc_solo_abs (here 64 for the toy's
    scale; 1024 by default) takes such a hit. Refused (ab=0, the fraction alone): A's kept conversation is left whole, not rewound"""
    monkeypatch.setattr(sched, "pc_solo_abs", lambda: int(ab))
    eng = engine()
    eng.pool.can_spec_prefix = lambda sid, ids, n: True
    convs, last = [SYS + user(0, 0, 150) + OPEN, SYS + user(1, 0, 150) + OPEN], [None, None]
    for t in range(2):
        for k in range(2):
            ask(eng, convs[k])
            last[k] = convs[k]
            convs[k] = convs[k] + [9, 9, 9] + user(k, t + 1) + OPEN
    a = last[0]
    held = next(e for e in eng.kept if e[0] != eng.sid and e[1][:len(a) - len(OPEN)] == a[:len(a) - len(OPEN)])
    edit = a[:len(SYS) + 60] + [77] + a[len(SYS) + 60:]                # a token inserted in A's first user message
    assert len(SYS) < solo_frac_need(len(edit))
    rewound, orig = [], eng.pool.reuse_prefix
    eng.pool.reuse_prefix = lambda sid, ids, fed: (rewound.append(sid), orig(sid, ids, fed))[1]
    toks, c = ask(eng, edit)
    eng.pool.reuse_prefix = orig
    assert toks == ref(edit, 6)
    if ab == "0":
        assert c == 0 and held[0] not in rewound, rewound             # refused before any rewind of A's kept conversation
        return
    assert c == len(SYS), c
    compact = SYS + [40] * 20 + user(0, 8, 150) + OPEN                # the history replaced by a summary
    toks, c = ask(eng, compact)
    assert c == len(SYS) and toks == ref(compact, 6)


def solo_frac_need(n):
    from kyojin_core.engine.sched import pc_solo_frac
    return int(pc_solo_frac() * n)


def test_a_kept_conversation_whose_lead_fits_wins_over_a_shorter_exact_mark(engine):
    eng = engine()
    a = SYS + user(0, 0) + OPEN
    ask(eng, a)
    r2 = SYS[:50] + OPEN                                              # a short prompt marked exactly at 50
    assert ask(eng, r2, sys_len=50)[1] == 0
    c = SYS + user(2, 0) + OPEN
    toks, got = ask(eng, c)
    assert got == len(SYS) and toks == ref(c, 6)                     # the parked conversation's system lead (120), not the exact mark (50)


def test_edit_and_compact_reuse_the_system_lead(engine):
    eng = engine()
    p1 = SYS + user(0, 0) + OPEN
    ask(eng, p1)
    p2 = p1 + [9, 9] + user(0, 1) + OPEN
    assert ask(eng, p2)[1] == len(p1) - len(OPEN)
    edit = SYS + user(0, 7) + OPEN                                    # the first user message edited
    toks, c = ask(eng, edit)
    assert c == len(SYS) and toks == ref(edit, 6)
    compact = SYS + [40] * 20 + user(0, 8) + OPEN                     # the history replaced by a summary
    toks, c = ask(eng, compact)
    assert c == len(SYS) and toks == ref(compact, 6)


def test_lead_marks_kill_flag(engine, monkeypatch):
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 0)
    eng = engine()
    ask(eng, SYS + user(0, 0) + OPEN)
    edit = SYS + user(0, 7) + OPEN
    toks, c = ask(eng, edit)
    assert c == 0 and toks == ref(edit, 6)


def test_graph_engine_edit_reuses_the_system_lead(engine):
    eng = engine("solo")
    p1 = SYS + user(0, 0) + OPEN
    assert ask(eng, p1)[1] == 0
    p2 = p1 + [9, 9] + user(0, 1) + OPEN
    assert ask(eng, p2)[1] == len(p1) - len(OPEN)
    edit = SYS + user(0, 7) + OPEN
    toks, c = ask(eng, edit)
    assert c == len(SYS) and toks == ref(edit, 6)
    other = SYS + user(1, 0) + OPEN                                   # another agent, same system prompt
    toks, c = ask(eng, other)
    assert c == len(SYS) and toks == ref(other, 6)


def test_graph_engine_plain_hit_below_the_lead_still_marks_it(engine):
    """a hit shorter than the system lead (an in-place ring rewind, plain decode: no draft head) marks the lead AND the prompt end"""
    eng = engine("solo", conv=False)
    ask(eng, SYS[:30] + OPEN, sys_len=30)
    p1 = SYS + user(0, 0, 60) + OPEN                                  # past the ring's slack: the edit needs the lead, not an in-place rewind
    toks, c = ask(eng, p1)
    assert c == 30 and toks == ref_swa(p1, 6)
    edit = SYS + user(0, 7, 60) + OPEN
    toks, c = ask(eng, edit)
    assert c == len(SYS) and toks == ref_swa(edit, 6)


def ref_swa(ids, n):
    ex, out = RingEx(conv=False), []
    lg = ex.run(torch.tensor(ids), torch.arange(len(ids)))["logits"][-1]
    while len(out) < n:
        out.append(int(lg.argmax()))
        lg = ex.run(torch.tensor(out[-1:]), torch.tensor([len(ids) + len(out) - 1]))["logits"][-1]
    return out


# ---- the state layer


def _ex_at(ids):
    ex = RingEx()
    ex.run(torch.tensor(ids), torch.arange(len(ids)))
    return ex


def test_ring_n_snapshot_refused_past_the_slack_and_state_untouched():
    ids = list(range(2, 42))
    ex = _ex_at(ids)
    sn = SI.snapshot_prefix(ex.state)
    assert sn["swa"][0] == "n"
    ex.run(torch.tensor([5] * 30), torch.arange(40, 70))              # 30 rows on: 30 + margin 16 <= slack 64, the window is still there
    kk, ring = ex.state["swa"]["kk"].clone(), ex.state["conv"]["ring"].clone()
    assert SI.restore_prefix(ex.state, sn, pos=70) and ex.state["swa"]["n"] == 40
    ex.run(torch.tensor([5] * 60), torch.arange(40, 100))             # 60 rows on: past the slack
    kk, ring = ex.state["swa"]["kk"].clone(), ex.state["conv"]["ring"].clone()
    assert not SI.restore_prefix(ex.state, sn, pos=100)
    assert torch.equal(ex.state["swa"]["kk"], kk) and torch.equal(ex.state["conv"]["ring"], ring) and ex.state["swa"]["n"] == 100
    ex.state["swa"]["n"] = 40                                         # a captured graph replay does not move n: the session position decides
    assert not SI.restore_prefix(ex.state, sn, pos=100) and SI.restore_prefix(ex.state, sn, pos=41)


def test_ring_copy_snapshot_survives_any_distance_and_is_exact():
    ids = list(range(2, 42))
    ex = _ex_at(ids)
    sn = SI.snapshot_prefix(ex.state, ring_at=len(ids))
    assert sn["swa"][0] == "ring" and sn["swa"][1] == 40 and sn["swa"][2] == 40 - W
    ex.run(torch.tensor([5] * 200), torch.arange(40, 240))
    assert SI.restore_prefix(ex.state, sn, pos=240) and ex.state["swa"]["n"] == 40
    cont = [11, 12, 13]
    a = ex.run(torch.tensor(cont), torch.arange(40, 43))["logits"].argmax(-1)
    b = _ex_at(ids).run(torch.tensor(cont), torch.arange(40, 43))["logits"].argmax(-1)
    assert torch.equal(a, b)
    assert SI.prefix_bytes(sn) == SI.prefix_bytes({"conv": sn["conv"]}) + 2 * W * 4      # the copied window rows (k + v, fp32)
    bad = dict(ex.state)
    bad["swa"] = dict(ex.state["swa"], _ring=CAP + 1)                 # another ring geometry: refused, nothing written
    assert not SI.restore_prefix(bad, sn)


def test_static_ring_rewind_guard_and_rewinds_anywhere():
    ex = _ex_at(list(range(2, 42)))
    sw = ex.state["swa"]
    assert SI._kind_of(sw).name == "static_kv"
    assert SI._kind_of(sw).rewind(sw, {"n": 0}, 40 - SLACK) and sw["n"] == 40 - SLACK
    sw["n"] = 40
    assert not SI._kind_of(sw).rewind(sw, {"n": 0}, 40 - SLACK - 1) and sw["n"] == 40
    assert SI.prefix_rewinds_anywhere({"swa": sw}) is False
    plain = {"kk": torch.zeros(1, 64, 1), "vv": torch.zeros(1, 64, 1), "n": 30}
    assert SI.prefix_rewinds_anywhere({"a": plain}) is True and SI._kind_of(plain).rewind(plain, {"n": 0}, 0)
    assert SI.rings_hold(ex.state, 40, 40 + 16 - SLACK) and not SI.rings_hold(ex.state, 40, 40 + 16 - SLACK - 1)


def test_the_backend_static_kv_kind_keeps_the_ring_guard():
    """the CUDA / ROCm backends register their own static_kv kind (it wins over state_iface's): same ring guard"""
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda  # noqa: F401  (registers the backend kinds)
    sw = _ex_at(list(range(2, 42))).state["swa"]
    k = SI._kind_of(sw)
    assert type(k).__module__.endswith("gdn_state_kinds") and isinstance(k, SI.StaticKV)
    assert not k.rewind(sw, {"n": 0}, 40 - SLACK - 1) and sw["n"] == 40 and k.rewind(sw, {"n": 0}, 40 - SLACK) and sw["n"] == 40 - SLACK
    assert k.reset(sw) and sw["n"] == 0


def test_mark_prefix_leads_bounded_shortest_and_newest(monkeypatch):
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 2)
    ex = _ex_at(list(range(2, 200)))
    sess = {"ex": ex}
    ids = list(range(2, 200))
    for n in (40, 80, 120):
        assert SI.mark_prefix(sess, ids[:n], lead=True) > 0
    assert [len(e[0]) for e in sess["lead_snaps"]] == [40, 120] and "psnap" not in sess
    SI.mark_prefix(sess, ids[:150])
    assert sess["psnap"][0] == ids[:150] and [len(e[0]) for e in sess["lead_snaps"]] == [40, 150]   # the prompt end, kept as the newest lead
    SI.mark_prefix(sess, ids[:60] + [7] * 50)                         # another conversation: only the leads it starts with stay (+ its own end)
    assert [len(e[0]) for e in sess["lead_snaps"]] == [40, 110]
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 1)
    SI.mark_prefix(sess, ids[:30], lead=True)
    assert [len(e[0]) for e in sess["lead_snaps"]] == [30]
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 0)
    assert SI.mark_prefix(sess, ids[:20], lead=True) == 0 and sess["lead_snaps"] == []


def test_restore_mark_drops_the_prompt_end_mark_above_a_restored_lead():
    from kyojin_core.graph.sessions import SessionPool
    ids = list(range(2, 152))
    ex = _ex_at(ids[:120])
    s = {"ex": ex, "pos": 120}
    SI.mark_prefix(s, ids[:120], lead=True)
    ex.run(torch.tensor(ids[120:]), torch.arange(120, 150))
    s["pos"] = 150
    SI.mark_prefix(s, ids)
    fed = ids[:130] + [7] * 20
    assert SessionPool._restore_mark(s, fed, 130) == 120 and "psnap" not in s   # the state no longer holds ids[120:150]: that mark is gone
    s2 = {"ex": _ex_at(ids), "pos": 150, "psnap": (ids, SI.snapshot_prefix(_ex_at(ids).state)), "lead_snaps": s["lead_snaps"]}
    assert SessionPool._restore_mark(s2, ids, 150) == 150 and "psnap" in s2     # the deepest mark first


def test_reuse_prefix_trusts_the_session_position_over_a_stale_ring_counter():
    """a captured graph replay does not move the ring's n: an in-place rewind is refused from the session position (the window rows are gone)"""
    pool = RingSoloPool()
    sid = pool.open()
    s = pool.sess[sid]
    s["ex"] = RingEx(conv=False)
    ids = list(range(2, 102))
    s["ex"].run(torch.tensor(ids), torch.arange(100))
    s["pos"] = 100
    s["ex"].state["swa"]["n"] = 60                                    # stale counter
    assert pool.reuse_prefix(sid, ids[:40] + [5] * 10, ids) == 0
    s2 = pool.sess[pool.open()]
    s2["ex"] = RingEx(conv=False)
    s2["ex"].run(torch.tensor(ids[:60]), torch.arange(60))
    s2["pos"] = 60
    assert pool.reuse_prefix(pool._n, ids[:40] + [5] * 10, ids[:60]) == 40     # within the slack: rewound in place


def test_prefill_splits_at_every_mark():
    """every mark gets its snapshot at exactly ids[:mark]: a pool that needs it (SWA ring) stops its prefill there; a pool that rewinds anywhere
    (append KV) reads past a mark once its state tells (graph_spec.marks_split) and mark_prefix sets the row counters back"""
    from kyojin_core.spec.graph_spec import PlainDecode, mark_points
    from tests.spec import test_spec_controller as SC
    assert mark_points(None) == () and mark_points(7) == (7,) and mark_points([9, 3, 9]) == (3, 9)
    ids = list(range(2, 40))
    for gen in ("plain", "spec"):
        if gen == "plain":
            ex = RingEx()
            dec = PlainDecode(ex, graph=False)
            at = lambda: ex.state["swa"]["n"]
        else:
            clock = SC.Clock()
            ex = SC.Ex(clock, SC.Cost())
            dec = SC.gsm.GraphSpec(ex, SC.Head(clock, SC.Cost(), lambda j, n: 0.9), [], depth=3, graph=False)
            at = lambda: ex.state["s"]["n"]
        seen, snap, sess, pend = [], [], {"ex": ex}, [12, 30]

        def on_mark():
            seen.append(at())
            SI.mark_prefix(sess, ids[:pend.pop(0)])
            snap.append(max(v[1] for v in sess["psnap"][1].values() if v and v[0] == "n"))
        dec.generate(ids, 3, mark_at=(30, 12), on_mark=on_mark)
        assert snap == [12, 30], (gen, snap)
        assert seen == ([12, 30] if gen == "plain" else [12, 38]), (gen, seen)   # the first chunk stops at 12: an empty state tells nothing


def _wave(eng, prompts):
    """submit every prompt before the engine admits any (the batch path, as two agents hitting the server together) -> [(tokens, cached)]"""
    hs = [eng.submit(list(p), max_new=6, cuts=(len(SYS), len(p) - len(OPEN)), stop_ids=()) for p in prompts]
    out = []
    for h in hs:
        toks = []
        while True:
            e = h.events.get(timeout=20)
            if e[0] == "tok":
                toks.append(e[1])
            elif e[0] == "done":
                out.append((toks, e[2]["cached_tokens"]))
                break
    return out


@pytest.mark.parametrize("lone_prefill,coalesce", [(False, False), (True, False), (False, True)])
def test_two_agents_in_the_batch_mark_the_system_lead(monkeypatch, lone_prefill, coalesce):
    """the Strix 2-agent edit / compact cells (0.000): two requests admitted together are prefilled by the batch path, which marked only the
    prompt end; an edited / compacted history then shares nothing but the system lead with any kept session. The batch prefill now splits
    and marks at every lead cut as the solo path does. lone_prefill: no mixed budget (one prefiller per tick, the legacy path); coalesce:
    the follower waits for the leader's snapshot at the shared point (the system lead here) and clones it"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    if not coalesce:
        monkeypatch.setattr(BatchGraphEngine, "_coalesce_hold", lambda self, s: False)
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)                   # two requests alive = the batch (the Strix 2-agent run: batch slots)
    if lone_prefill:
        monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 0)
    eng = BatchGraphEngine(RingPool(4), ctx=512, slots=4, log=lambda *a: None)
    try:
        a, b = SYS + user(0, 0) + OPEN, SYS + user(1, 0) + OPEN
        hs = [eng.submit(list(p), max_new=6, cuts=(len(SYS), len(p) - len(OPEN)), stop_ids=()) for p in (a, b)]
        eng.start()
        for h, p in zip(hs, (a, b)):
            toks = []
            while True:
                e = h.events.get(timeout=20)
                if e[0] == "tok":
                    toks.append(e[1])
                elif e[0] == "done":
                    break
            assert toks == ref(p, 6)
        held = [eng.pool.sess[e[0]] for e in eng.kept]
        assert len(held) == 2 and all([len(x[0]) for x in d.get("lead_snaps") or []] == [len(SYS), len(d["psnap"][0])] for d in held), \
            [[len(x[0]) for x in d.get("lead_snaps") or []] for d in held]
        edit_a, compact_b = SYS + user(0, 7) + OPEN, SYS + [40] * 20 + user(1, 8) + OPEN
        got = _wave(eng, (edit_a, compact_b))
        for (toks, c), p in zip(got, (edit_a, compact_b)):
            assert c == len(SYS) and toks == ref(p, 6), (c, toks)
    finally:
        eng.stop()


def test_a_batch_hit_off_the_cuts_adds_no_lead(monkeypatch):
    """a row-counter KV rewinds to any length: a batch hit at a point that is no cut of the request (a shared user-message prefix) must not
    become a lead mark (a wasted snapshot that can push a real system lead out of the bounded list)"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr(BatchGraphEngine, "_coalesce_hold", lambda self, s: False)
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    eng = BatchGraphEngine(BPool(4), ctx=512, slots=4, log=lambda *a: None)
    try:
        u = user(0, 0)
        a, b = SYS + u + OPEN, SYS + user(1, 0) + OPEN
        hs = [eng.submit(list(p), max_new=4, cuts=(len(SYS), len(p) - len(OPEN)), stop_ids=()) for p in (a, b)]
        eng.start()
        for h in hs:
            while h.events.get(timeout=20)[0] != "done":
                pass
        c = SYS + u[:20] + [7] * 15 + OPEN                             # shares SYS + 20 user tokens with a: a hit at 140, no cut there
        d = SYS + user(1, 0)[:10] + [8] * 15 + OPEN
        got = _wave(eng, (c, d))
        assert [g[1] for g in got] == [len(SYS) + 20, len(SYS) + 10], got
        for e in eng.kept:
            ss = eng.pool.sess[e[0]]
            lens = [len(x[0]) for x in ss.get("lead_snaps") or []]
            assert set(lens) <= {len(SYS), len(ss["psnap"][0])} and len(SYS) + 20 not in lens and len(SYS) + 10 not in lens, lens   # cuts only
    finally:
        eng.stop()


@pytest.mark.parametrize("kept_drafts", [False, True])
def test_a_lone_request_keeps_drafting_over_a_short_hit_a_plain_slot_holds(engine, monkeypatch, kept_drafts):
    """the Hy4 Strix 32K cell after a 4u@8K wave (0.50 of V1): the lone 32K request took an 8138-token kept-slot hit (0.26 of the prompt, above
    pc_solo_abs) and the batch slot decoded all of it plain (no batched draft head: 13.5 tok/s), where the speculative single session does 22.
    The single session drafts here; the hit sits in another kept session and is below pc_solo_frac. kept_drafts=False (batch slots decode
    plain): the pc_solo_abs floor does not apply, the hit is refused (the request stays speculative). kept_drafts=True (the slot would keep
    drafting): the floor holds and the hit is taken, as for the 2-agent E2E above."""
    from types import SimpleNamespace as NS
    from kyojin_core.engine import lane_ops
    monkeypatch.setattr(sched, "pc_solo_abs", lambda: 64)
    eng = engine()
    eng.pool.can_spec_prefix = lambda sid, ids, n: True
    a, b = SYS + user(0, 0, 150) + OPEN, SYS + user(1, 0, 150) + OPEN
    ask(eng, a)
    ask(eng, b)                                                         # A is parked in a kept session, the single session holds B
    assert any(e[0] != eng.sid for e in eng.kept)
    edit = a[:len(SYS) + 60] + [77] + a[len(SYS) + 60:]
    assert 64 <= len(SYS) < solo_frac_need(len(edit))
    eng.pool.sess[eng.sid]["gspec"] = NS(dr=object(), drafts=True)                   # the single session decodes speculatively (a draft head)
    monkeypatch.setattr(eng.pool, "spec_head", (lambda: None, "mtp") if kept_drafts else None, raising=False)
    monkeypatch.setattr(eng.pool, "_batch_spec_ok", lambda: kept_drafts, raising=False)
    hit = lane_ops.ram_start(eng, None, edit, lone=True)
    if kept_drafts:
        assert hit is not None and hit[0] != eng.sid and hit[1] == len(SYS), hit
    else:
        assert hit is None, hit


@pytest.mark.parametrize("head, single, left", [(True, True, 4), (True, False, 4), (False, True, 3)])
def test_the_single_spec_session_takes_no_users_place(engine, monkeypatch, head, single, left):
    """4 slots, 4 users finish a turn while the single session holds a conversation. With a draft head that entry is never evicted, so it must not cost
    a user its session (one of 8 was closed and cloned again at every turn, and the batch graphs captured again: 41.0 against 42.4 tok/s a user);
    without one it is the oldest entry like any other; and the cap still holds for the users"""
    from types import SimpleNamespace as NS
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4" if head else "3")
    eng = engine()
    monkeypatch.setattr(eng.pool, "spec_head", (lambda: None, "mtp") if head else None, raising=False)
    monkeypatch.setattr(eng.pool, "max_sessions", 9, raising=False)
    eng.kept = [[eng.sid, SYS + [9]]] if single else []
    users = [eng.pool.open() for _ in range(5 if not single else 4)]
    for sid in users:
        eng.pool.sess[sid]["pos"] = len(SYS)
        eng._note_kept(sid, NS(ids=SYS + [sid], out=[]))
    kept = [e[0] for e in eng.kept]
    assert [k for k in kept if k != eng.sid] == users[-left:] and (eng.sid in kept) == (head and single)
    assert all((sid in eng.pool.sess) == (sid in kept) for sid in users)


def test_wave_clone_never_falls_back_to_a_shorter_coalesced_snapshot(engine, monkeypatch):
    """a wave lane whose kept clone fails at its prompt-end mark (a state kind that cannot be cut at that row, as the cuda conv state of a
    hybrid pack did) continues from a prompt-end mark: the next candidate's clone or the kept session's own reuse, the point the lone path
    reaches. It never degrades to the shorter coalesced shared-prefix snapshot parked as base_psnap, and never to cached 0."""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4")
    eng = engine("batch")
    base = SYS + OPEN
    prompts = [base + user(k, 1, 24) for k in range(4)]
    want = [ref(p, 6) for p in prompts]
    assert ask(eng, base, n=4)[1] == 0
    solo = [ask(eng, p, n=6) for p in prompts]
    for (toks, _), w in zip(solo, want):
        assert toks == w
    # a coalesced shared-prefix snapshot parked as base_psnap: shorter than the shared length the kept sessions can still be cloned at
    sid = eng.pool.open()
    eng.pool.prefill(sid, SYS)
    SI.mark_prefix(eng.pool.sess[sid], SYS)
    bp = eng.pool.sess[sid]["psnap"]
    assert bp is not None and len(bp[0]) == len(SYS)
    eng.pool.close(sid)
    assert eng.kept
    for ksid, _ in eng.kept:
        eng.pool.sess[ksid]["base_psnap"] = bp
    # the first clone of the wave fails at the common length (the state kind cannot be cut there)
    orig = eng.pool._clone_prefix
    left = {"n": 1}

    def flaky(*a, **k):
        if left["n"] > 0:
            left["n"] -= 1
            return 0
        return orig(*a, **k)
    monkeypatch.setattr(eng.pool, "_clone_prefix", flaky)
    # each lane edits its last message, so no kept conversation holds its whole prompt: it has to clone at the prompt-end mark
    # (the same prompts sent again are inside their own kept conversations, replies included, and are continued in place)
    edits = [p[:-len(OPEN)] + user(k, 2, 8) + OPEN for k, p in enumerate(prompts)]
    want = [ref(p, 6) for p in edits]
    got = _wave(eng, edits)
    assert left["n"] == 0, "the wave never tried a kept clone"
    for k, ((toks, cached), w) in enumerate(zip(got, want)):
        assert toks == w, k
        assert cached > len(SYS), (k, cached, len(SYS))                # a prompt-end mark, never the shorter coalesced snapshot


def test_wave_lane_never_falls_to_a_shorter_lead_than_its_prompt_end_mark(engine, monkeypatch):
    """the RTX strict smoke shape (lfm/q27 exl3, slots 4, KEEP 4 -> pool slots + 1 is full with 4 kept sessions + the single one):
    four solos leave 4 kept sessions; the concurrent wave of the same 4 prompts must resume each lane from its own prompt-end mark
    (the point its solo run left, len - len(OPEN)), never from the shorter shared system lead: cloning a kept session into a new
    session evicted ANOTHER lane's kept session (it fell to cached == len(SYS) instead of 190)"""
    eng = engine()
    base = SYS + OPEN
    prompts = [SYS + user(k, 0, 30) + OPEN for k in range(4)]
    assert ask(eng, base, n=4)[1] == 0
    solo = [ask(eng, p, n=6) for p in prompts]                      # each solo run leaves its own prompt-end mark (len - len(OPEN))
    got = _wave(eng, prompts)
    for k, ((toks, cached), (stoks, _)) in enumerate(zip(got, solo)):
        assert toks == stoks, k
        assert cached == len(prompts[k]) - len(OPEN), (k, cached, len(SYS))


def test_clone_at_a_shared_point_below_the_moved_mark_uses_the_coalescing_snapshot():
    """8 users share 8254 prompt tokens; the marks sit past them (8256/8257) and the source ring has moved on: a clone at the shared point
    needs the coalescing snapshot base_psnap (exactly the shared point). Without the fallback it was a cold re-prefill."""
    from kyojin_core.graph.sessions import SessionPool
    ids = list(range(2, 42))                                        # shared point 40
    src = _ex_at(ids)
    base = SI.snapshot_prefix(src.state, ring_at=len(ids))
    src.run(torch.tensor([5] * 60), torch.arange(40, 100))          # the source went on past its slack
    prompt = ids + [9] * 20                                         # another user: same 40 rows, then its own text
    fed = ids + [5] * 60
    dst = RingEx()
    pool = SessionPool.__new__(SessionPool)
    pool.sess = {1: {"ex": src, "pos": 100, "logits": None, "base_psnap": (ids, base)},
                 2: {"ex": dst, "pos": 0, "logits": None}}
    n = pool._clone_prefix(1, 2, prompt, fed, shared_point=True)
    assert n == 40 and pool.sess[2]["pos"] == 40
    cont = [11, 12, 13]
    a = dst.run(torch.tensor(cont), torch.arange(40, 43))["logits"].argmax(-1)
    b = _ex_at(ids).run(torch.tensor(cont), torch.arange(40, 43))["logits"].argmax(-1)
    assert torch.equal(a, b)
