# SPDX-License-Identifier: MIT
"""Mid-conversation edit reuse (agent_ttft_bench "edit": the user / tool message nearest the middle of a warm conversation is edited).
Strix Inkling 2 cells: 1 agent 8K 0.158 (the system lead) for 0.259 expected, 2 agents 0.000. On states that only restore at marks (SWA
ring + short-conv ring, tests/server/test_prefix_lead_marks.RingEx):
- every prompt end is also kept as a lead mark (its ring rows copied): the edit restores the end of the turn before the edited message, the
  re-read is only the assistant reply in between (the prompt-end psnap moved on with the conversation, the bounded leads kept only the system)
- a clone (the batch path: another agent active) restores the deepest mark of its source below the edit point instead of resetting, and
  inherits the source's lead marks (a conversation served through clones lost its system lead at the first one)"""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.server.test_prefix_lead_marks import OPEN, SLACK, SYS, RingPool, RingSoloPool, _ex_at, ref  # noqa: E402

REPLY = [9, 9, 9]                                                     # the reply as the template renders it (not the sampled tokens)
TURNS, UN = 4, 70                                                     # 70-token tool results: a turn moves the ring past its slack (64)


def sys_of(k):
    return [90 + k] + SYS[1:]                                         # the harness's per-agent tag in front of the system prompt


def tool(k, t):
    return [(k * 13 + t * 5 + i * 3) % 50 + 2 for i in range(UN)]


def conv(k, edit=None):
    """[(message tokens)]: system, then (tool result t, OPEN + reply) per turn; edit = the turn whose tool result gets an [edited] token"""
    out = [sys_of(k)]
    for t in range(TURNS):
        out.append(([77] if t == edit else []) + tool(k, t))
        if t < TURNS - 1:
            out.append(OPEN + REPLY)
    return out


def flat(msgs):
    return [x for m in msgs for x in m]


def turn_prompt(k, t, edit=None):
    return flat(conv(k, edit)[:2 + 2 * t]) + OPEN


def submit(eng, k, ids):
    return eng.submit(list(ids), max_new=6, cuts=(len(SYS), len(ids) - len(OPEN)), stop_ids=())


def result(h):
    toks = []
    while True:
        e = h.events.get(timeout=20)
        if e[0] == "tok":
            toks.append(e[1])
        elif e[0] == "done":
            return toks, e[2]["cached_tokens"]


def edit_case(k):
    """(edited prompt, the mark it should restore: the end of the turn before the edited tool result, the edit point)"""
    ids = turn_prompt(k, TURNS - 1, edit=TURNS // 2)
    point = len(flat(conv(k)[:1 + 2 * (TURNS // 2)]))
    return ids, point - len(OPEN + REPLY), point


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    made = []
    yield made
    for e in made:
        e.stop()


def _warm(eng, agents):
    for t in range(TURNS):
        hs = [(k, submit(eng, k, turn_prompt(k, t))) for k in agents]
        for k, h in hs:
            toks, _ = result(h)
            assert toks == ref(turn_prompt(k, t), 6), (k, t)


def test_one_agent_edit_restores_the_turn_before_the_edit(env):
    eng = BatchGraphEngine(RingPool(4), ctx=1024, slots=4, log=lambda *a: None)
    eng.pool.can_spec_prefix = lambda sid, ids, n: True               # the single session's draft head continues from a hit (Inkling 2 DSpark)
    eng.start()
    env.append(eng)
    _warm(eng, [0])
    ids, mark, point = edit_case(0)
    toks, c = result(submit(eng, 0, ids))
    assert toks == ref(ids, 6)
    assert c == mark and mark > len(SYS) and point - c == len(OPEN + REPLY), (c, mark, point)


@pytest.mark.parametrize("free", [None, 2e9, 60e9])
def test_lead_byte_cap_follows_the_free_device_memory(env, monkeypatch, free):
    """Strix Inkling 2 marks own ~188 MB each: the fixed 512 MB cap keeps two leads, the shortest (system) and the previous prompt's tail
    cut (190; the newest, whose durable copy repeats psnap, is the one let go): the 8K edit re-reads from that turn cut, not the system
    lead. The cap is 2 % of the device's free bytes when that is more (60 GB free: 1.2 GB, the turn mark stays)"""
    from kyojin_core.server import slots
    monkeypatch.setattr(SI, "prefix_bytes", lambda sn: 188_000_000 if sn else 0)
    monkeypatch.setattr(slots, "free_bytes", lambda device=None: free)
    eng = BatchGraphEngine(RingPool(4), ctx=1024, slots=4, log=lambda *a: None)
    eng.pool.can_spec_prefix = lambda sid, ids, n: True
    eng.start()
    env.append(eng)
    _warm(eng, [0])
    ids, mark, _ = edit_case(0)
    toks, c = result(submit(eng, 0, ids))
    assert toks == ref(ids, 6)
    assert c == (mark if free == 60e9 else 190), (c, mark)


def test_lead_snaps_mb(monkeypatch):
    assert SI.lead_snaps_mb() == SI.lead_snaps_mb(10e9) == 512.0 and SI.lead_snaps_mb(60e9) == 1200.0


def test_graph_engine_edit_restores_the_turn_before_the_edit(env):
    eng = BatchGraphEngine(RingSoloPool(), slots=1, ctx=1024, log=lambda *a: None)
    eng.start()
    env.append(eng)
    _warm(eng, [0])
    ids, mark, _ = edit_case(0)
    toks, c = result(submit(eng, 0, ids))
    assert toks == ref(ids, 6) and c == mark, (c, mark)


def test_two_agents_edit_together_restore_their_turn_marks(env, monkeypatch):
    """both agents active (the batch path, batch_min 2): each edit is a clone of its kept conversation"""
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    eng = BatchGraphEngine(RingPool(6), ctx=1024, slots=4, log=lambda *a: None)
    eng.start()
    env.append(eng)
    _warm(eng, [0, 1])
    cases = [edit_case(k) for k in (0, 1)]
    hs = [submit(eng, k, cases[k][0]) for k in (0, 1)]
    for k, h in enumerate(hs):
        toks, c = result(h)
        assert toks == ref(cases[k][0], 6), k
        assert c == cases[k][1], (k, c, cases[k][1])
    for sid, _ in eng.kept:                                           # every kept conversation still holds its system lead
        assert any(len(e[0]) == len(SYS) for e in eng.pool.sess[sid].get("lead_snaps") or []), sid


def test_turn_end_marks_are_kept_as_spread_leads(monkeypatch):
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 4)              # the spread rule at a small cap (default 8)
    ids = list(range(2, 400))
    ex = _ex_at(ids[:40])
    sess = {"ex": ex}
    SI.mark_prefix(sess, ids[:40], lead=True)
    for n in (100, 130, 200, 300, 390):                               # the prompt ends of a growing conversation
        ex.run(torch.tensor(ids[int(ex.state["swa"]["n"]):n]), torch.arange(int(ex.state["swa"]["n"]), n))
        assert SI.mark_prefix(sess, ids[:n]) > 0
        assert sess["psnap"][0] == ids[:n] and sess["lead_snaps"][-1][0] == ids[:n] and sess["lead_snaps"][0][0] == ids[:40]
    assert [len(e[0]) for e in sess["lead_snaps"]] == [40, 200, 300, 390]   # 130 then 100 dropped: the smallest gap products
    assert sess["lead_snaps"][-1][1]["swa"][0] == "ring" and sess["psnap"][1]["swa"][0] == "n"   # psnap unchanged (kv_disk dumps it)
    assert sess["lead_snaps"][-1][1]["conv"] is sess["psnap"][1]["conv"]   # only the ring rows are copied
    ex.run(torch.tensor([5] * 150), torch.arange(390, 540))           # far past the slack: the 200 lead still restores, exactly
    s = {"ex": ex, "pos": 540, "lead_snaps": sess["lead_snaps"]}
    assert SessionPool._restore_mark(s, ids[:250] + [7] * 10, 250) == 200
    cont = [11, 12, 13]
    out = ex.run(torch.tensor(cont), torch.arange(200, 203))["logits"].argmax(-1).tolist()
    ref_ex = _ex_at(ids[:200])
    assert out == ref_ex.run(torch.tensor(cont), torch.arange(200, 203))["logits"].argmax(-1).tolist()
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 0)
    sess["ex"] = _ex_at(ids[:395])
    SI.mark_prefix(sess, ids[:395])
    assert [len(e[0]) for e in sess["lead_snaps"]] == [40, 200, 300, 390] and sess["psnap"][0] == ids[:395]   # off: no new lead


def test_keep_spread():
    e = lambda n: (list(range(n)), None)
    L = [e(n) for n in (10, 60, 110, 310, 311, 510)]
    assert [len(x[0]) for x in SI._keep_spread(L, 5)] == [10, 60, 110, 311, 510]    # 311 (second newest) stays; 310 drops (gaps 200 * 1)
    assert [len(x[0]) for x in SI._keep_spread(L, 4)] == [10, 110, 311, 510]        # then 60 (50 * 50)
    assert [len(x[0]) for x in SI._keep_spread(L, 2)] == [10, 510]                  # the shortest and the newest (the old rule at k = 2)
    assert [len(x[0]) for x in SI._keep_spread(L, 1)] == [10] and SI._keep_spread(L, 0) == []
    assert SI._keep_spread(L, 9) == L


def test_keep_spread_keeps_the_previous_prompt_tail():
    e = lambda n: (list(range(n)), None)
    L = [e(n) for n in (4096, 32768, 57344, 81920, 106496, 131072, 134196, 134226)]   # 6 grid marks + two earlier prompt tails
    out = [len(x[0]) for x in SI._keep_spread(L + [e(134231)], 8)]                     # this prompt's end at 134231: the previous tail 134226 must survive
    assert out == [4096, 32768, 57344, 81920, 106496, 131072, 134226, 134231]


def test_keep_spread_bytes_cap_drops_the_new_end_not_the_tail_cut():
    e = lambda n: (list(range(n)), {"b": 100})
    old = SI.prefix_bytes
    SI.prefix_bytes = lambda sn: sn.get("b", 0) if isinstance(sn, dict) else 0
    try:
        three = [e(8192), e(134226), e(134231)]                        # 300 bytes, cap 250: the new end (same ids as psnap) goes, the tail cut stays
        assert [len(x[0]) for x in SI._keep_spread(three, 8, max_bytes=250)] == [8192, 134226]
        four = [e(10), e(60), e(110), e(510)]                          # 400 bytes, cap 350: the inner mark with the smallest gap product goes
        assert [len(x[0]) for x in SI._keep_spread(four, 8, max_bytes=350)] == [10, 110, 510]
        two = [e(134226), e(134231)]                                   # two left: both stay even over the cap
        assert [len(x[0]) for x in SI._keep_spread(two, 8, max_bytes=50)] == [134226, 134231]
        # lead=True (drop_newest=False): 3 large leads drop the stale middle mark so [shortest, newest tail] stays
        glm_like = [e(4096), e(20480), e(31999)]
        assert [len(x[0]) for x in SI._keep_spread(glm_like, 8, max_bytes=250, drop_newest=False)] == [4096, 31999]
    finally:
        SI.prefix_bytes = old


def test_mark_prefix_promotes_replaced_psnap_under_bytes_cap(monkeypatch):
    """GLM-like 32K turns under a bytes cap: turn 1's psnap was dropped from lead_snaps as a duplicate of psnap, then turn 2 replaces psnap —
    turn 1's end must be promoted into lead_snaps (dropping the stale middle grid mark) so editing turn 2 restarts at turn 1's end"""
    import types
    monkeypatch.setattr(SI, "lead_snaps_max", lambda: 8)
    monkeypatch.setattr(SI, "lead_snaps_mb", lambda free=None: 250e-6)      # 250 bytes: holds 2 marks, not 3
    monkeypatch.setattr(SI, "prefix_bytes", lambda sn: 100 if isinstance(sn, dict) else 0)
    monkeypatch.setattr(SI, "snapshot_prefix", lambda st, ring_at=None, at=None: {"rec0": ("inplace", {"S": torch.zeros(1)})})
    monkeypatch.setattr(SI, "prefix_taps_at", lambda st: False)
    ids = list(range(40_000))
    sess = {"ex": types.SimpleNamespace(state={"rec0": {"S": torch.zeros(1)}})}
    SI.mark_prefix(sess, ids[:4096], lead=True)
    SI.mark_prefix(sess, ids[:28672], lead=True)
    SI.mark_prefix(sess, ids[:31999], lead=False)                           # 3rd mark over cap -> dropped from lead_snaps, kept in psnap
    assert [len(e[0]) for e in sess["lead_snaps"]] == [4096, 28672] and len(sess["psnap"][0]) == 31999
    SI.mark_prefix(sess, ids[:32050], lead=False)                           # turn 2 replaces psnap: 31999 promoted, stale 28672 dropped
    assert [len(e[0]) for e in sess["lead_snaps"]] == [4096, 31999] and len(sess["psnap"][0]) == 32050
    SI.mark_prefix(sess, ids[:34000], lead=False)                           # turn 3 replaces psnap: 32050 promoted
    assert [len(e[0]) for e in sess["lead_snaps"]] == [4096, 32050] and len(sess["psnap"][0]) == 34000

    # SWA ring mark whose psnap only kept ("n", pos) must NOT be promoted when replaced (live ring may have overwritten its rows)
    ring_st = {"swa": {"_ring": True, "n": 0}}
    monkeypatch.setattr(SI, "snapshot_prefix", lambda st, ring_at=None, at=None: {"swa": ("n", 100)})
    sess_r = {"ex": types.SimpleNamespace(state=ring_st), "lead_snaps": [(ids[:4096], {"swa": ("ring", 4096)}), (ids[:28672], {"swa": ("ring", 28672)})],
              "psnap": (ids[:31999], {"swa": ("n", 31999)})}
    assert [len(e[0]) for e in SI._promote_old_psnap(ring_st, sess_r["lead_snaps"], sess_r["psnap"], ids[:32050], 8, 250)] == [4096, 28672]


def test_clone_falls_back_to_the_deepest_mark_and_inherits_the_leads():
    class P(SessionPool):
        def __init__(self):
            self.sess = {}

    ids = list(range(2, 300))
    ex = _ex_at(ids[:120])
    src = {"ex": ex, "pos": 120}
    SI.mark_prefix(src, ids[:120], lead=True)
    ex.run(torch.tensor(ids[120:200]), torch.arange(120, 200))
    src["pos"] = 200
    SI.mark_prefix(src, ids[:200])                                    # prompt end 200, lead 120 and its turn-end copy 200
    ex.run(torch.tensor(ids[200:290]), torch.arange(200, 290))        # the next turn: the ring is past the slack of both marks
    src["pos"] = 290
    SI.mark_prefix(src, ids[:290])
    pool = P()
    pool.sess = {1: src, 2: {"ex": _ex_at([2]), "pos": 0}}
    SI.reset_states(pool.sess[2]["ex"].state)
    edited = ids[:250] + [7] * 20                                     # an edit at 250: the deepest mark below is the turn end 200
    n = pool._clone_prefix(1, 2, edited, ids[:290])
    dst = pool.sess[2]
    assert n == 200 and dst["pos"] == 200 and [len(e[0]) for e in dst["lead_snaps"]] == [120, 200] and "psnap" not in dst
    assert src["pos"] == 290 and int(src["ex"].state["swa"]["n"]) == 290            # the source is untouched
    cont = [11, 12, 13]
    out = dst["ex"].run(torch.tensor(cont), torch.arange(200, 203))["logits"].argmax(-1).tolist()
    assert out == _ex_at(ids[:200]).run(torch.tensor(cont), torch.arange(200, 203))["logits"].argmax(-1).tolist()
    pool.sess[4] = {"ex": _ex_at([2]), "pos": 0}
    SI.reset_states(pool.sess[4]["ex"].state)
    assert pool._clone_prefix(1, 4, ids[:295], ids[:290]) == 290                    # the next turn: a clone at the source's end
    assert [len(e[0]) for e in pool.sess[4]["lead_snaps"]] == [120, 200, 290]       # with its marks
    pool.sess[3] = {"ex": _ex_at([2]), "pos": 0}
    SI.reset_states(pool.sess[3]["ex"].state)
    assert pool._clone_prefix(1, 3, [5] + ids[1:100], ids[:290]) == 0 and pool.sess[3]["pos"] == 0   # no common mark: reset
    assert SLACK < 90


def _turn_cuts(ids):
    """the server's cuts with the earlier turn boundaries (chat.base.jinja_cut_texts): the system lead, the start of every tool result, the
    prompt end"""
    n = len(ids) - len(OPEN)
    m = conv(0)
    return tuple(sorted({len(flat(m[:i])) for i in range(1, len(m), 2) if len(flat(m[:i])) < n} | {n}))


@pytest.fixture(autouse=True)
def _keep_two(monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")                         # the historical two kept sessions this test relies on
    yield
    from kyojin_core.engine import sched
    sched._KEEP_DEFAULT[0] = 2


def test_edit_after_the_conversation_was_evicted_restores_a_turn_boundary(env):
    """the kept conversation is evicted (other requests took the kept sessions: the harness's edit / compact cases), the next turn re-reads it
    from the system lead: the turn boundaries inside that re-read are marked too, so a later edit in the middle restores the turn before it
    (with only the system / prompt-end cuts it fell back to the system lead: Strix 8K edit 0.157 for 0.258)"""
    eng = BatchGraphEngine(RingPool(4), ctx=1024, slots=4, log=lambda *a: None)
    eng.pool.can_spec_prefix = lambda sid, ids, n: True
    eng.start()
    env.append(eng)
    ask = lambda ids, cuts: result(eng.submit(list(ids), max_new=6, cuts=cuts, stop_ids=()))   # noqa: E731
    ask(turn_prompt(0, 0), _turn_cuts(turn_prompt(0, 0)))
    for k in (5, 6, 7):                                               # other conversations push the kept one out (KYOJIN_PC_KEEP 2)
        ask(turn_prompt(k, 0), _turn_cuts(turn_prompt(k, 0)))
    assert not any(_lcp_n(e[1], turn_prompt(0, 0)) > len(SYS) for e in eng.kept)
    last = turn_prompt(0, TURNS - 1)
    toks, c = ask(last, _turn_cuts(last))
    assert c == 0 and toks == ref(last, 6)                            # re-read whole (another agent's system tag: no hit)
    ids, mark, point = edit_case(0)
    toks, c = ask(ids, _turn_cuts(ids))
    assert toks == ref(ids, 6)
    assert c == point > mark, (c, mark, point)                       # the boundary right before the edited message: nothing re-read before it


def _lcp_n(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n
