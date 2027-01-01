"""MLX batch spec (mlx_batch.batch_spec_on: on whenever a drafter is bound, spec_depth > 0 and spec is on): per-lane drafters, ONE batch_verify per round, per-lane rewind, prompt
taps carried by lane snapshots. Fake stepper / drafter / verify on the real MlxEngine + serve_batch; no model, no GPU. The fake drafter asserts
the real MTP drafter's contract (every tap row h_j is fed once, in order, before the token after it is verified; mv + 1 == len(ids) at propose)."""
from kyojin_core.engine.state_iface import DraftDiskState
import numpy as np
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_batch_decode as BD  # noqa: E402
from kyojin_core.server import mlx_batch as MB  # noqa: E402
from kyojin_core.server import mlx_engine as ME  # noqa: E402
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta
from kyojin_core.server.app import timings_of  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402
from tests.server.fakes import Gate  # noqa: E402
from tests.server.test_mlx_batch_4u import BASE, C, G, USERS, Lane, drain, fake_batch_prefill, fake_batch_step, four_users, model, ref  # noqa: E402

WRONG_EVERY = 3                                                  # the oracle drafter's draft k is wrong when (len(ids) + k) % 3 == 0


def pick(lg):
    return lg


class Drafter(DraftDiskState):
    needs_taps = True

    def __init__(self):
        self.ids, self.taps = [], []
        self.stats = {"calls": 0}

    def reset(self, ids):
        self.ids, self.taps = list(ids), []

    def feed(self, taps, pos0=None):
        if taps is None:
            return
        rows = [int(v) for v in np.asarray(taps).reshape(-1)]
        if pos0 is not None:
            assert pos0 == len(self.taps), ("prompt taps out of order", pos0, len(self.taps))
        self.taps.extend(rows)

    def push(self, toks):
        self.ids.extend(int(t) for t in toks)

    def propose(self, depth):
        assert self.taps == self.ids[:len(self.taps)], "a tap row is not the token of its position"
        assert len(self.taps) + 1 == len(self.ids), ("taps / ids out of step", len(self.taps), len(self.ids))
        self.stats["calls"] += 1
        good = ref(self.ids, depth)
        return [t if (len(self.ids) + k) % WRONG_EVERY else (t + 1) % 97 for k, t in enumerate(good)]


class SpecLane(Lane):
    """Lane + the taps of every fed row (the row's own token: lets the drafter check alignment) and a drafter per stepper (st.rebuild)"""

    def __init__(self, gate=None):
        super().__init__(gate)
        self.aux, self.aux_rows, self.tap_window = ("h",), [], 1 << 20
        self.drafter, self.spec_depth = Drafter(), 3

    def rebuild(self):
        return SpecLane()

    def drop_caps(self):
        pass

    def prefill(self, ids):
        lg = super().prefill(ids)
        self.aux_rows = [np.array(list(ids), dtype=np.int64)]
        return lg


VERIFY_CALLS = []


def fake_batch_verify(lanes, rows, prof=None):
    VERIFY_CALLS.append(len(lanes))
    R = max(len(r) for r in rows)                                    # the states take the longest lane's rows, a lane reads back its own
    ams, taps = [], []
    for ln, tr in zip(lanes, rows):
        am = []
        for t in list(tr) + [tr[-1]] * (R - len(tr)):
            ln.hist.append(t)
            ln.n += 1
            am.append(model(ln.hist))
        ams.append(am[:len(tr)])
        taps.append(np.array(tr, dtype=np.int64))
    return ams, taps


@pytest.fixture
def specs(monkeypatch):
    made = []
    VERIFY_CALLS.clear()
    monkeypatch.setattr(BD, "batch_step", fake_batch_step)
    monkeypatch.setattr(BD, "batch_prefill", fake_batch_prefill, raising=False)
    monkeypatch.setattr("kyojin_core.server.mlx_batch.BATCH_PREFILL", "1")      # the fake lanes have no graph: force the cross-lane batched prefill on
    monkeypatch.setattr(BD, "batch_verify", fake_batch_verify)
    monkeypatch.setattr(ME, "mx_argmax", pick)
    monkeypatch.setattr(ME, "_snap_parts", lambda snap, tail=None: {id(snap): 1})
    replay = {"on": False}
    monkeypatch.setattr(SI, "snapshot_states", lambda st, light=False: len(st["h"]))
    monkeypatch.setattr(SI, "restore_states", lambda st, snap: st.__setitem__("h", st["h"][:snap]))

    def rewind(st, snap, keep, rows=None):
        if replay["on"]:
            return False
        st["h"] = st["h"][:snap + keep]
        return True
    monkeypatch.setattr(SI, "rewind_states", rewind)
    monkeypatch.setattr("kyojin_core.server.mlx_batch.PF_CHUNK", G)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    monkeypatch.setattr(mlx_memory, "CACHE_LIMIT", None)                     # set by any earlier real stepper load in this process: the cache governor would then run (mx calls) every round of the fake lanes

    def build(budget=None, replay_on=False):
        replay["on"] = replay_on
        st = SpecLane()
        eng = ME.MlxEngine(lambda: st, ctx=4096, log=lambda *a: None, pick=pick, chunk=C, slots=4)
        eng.start()
        assert eng.ready.wait(5) and eng.load_error is None
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes, eng.batch_pf_full = 4, 8, budget, True
        assert eng.drafter is not None and eng.spec_depth == 3 and MB.batch_spec_on(eng)
        made.append(eng)
        return eng, st
    yield build
    for e in made:
        e.stop()


@pytest.mark.parametrize("replay_on", [False, True])
def test_batch_spec_matches_plain_and_verifies_once_per_round(specs, replay_on):
    eng, st = specs(replay_on=replay_on)
    res = four_users(eng, st, n_new=12)
    for k, (toks, reason, stats) in enumerate(res):
        assert reason == "length" and toks == ref(USERS[k], 12), (k, reason, stats)
        assert stats.get("spec") == "batch" and stats["spec_accepted"] > 0, stats
        t = timings_of(stats, len(toks))                                   # the server's timings block (KeyError 'draft_n' on the served batch-spec reply)
        assert t["draft_n"] == stats["spec_drafted"] and t["draft_n_accepted"] == stats["spec_accepted"] and t["tau"] > 1, t
    S = eng.stats
    assert S["batch_spec_rounds"] > 0 and 0 < S["batch_spec_accepted"] < S["batch_spec_drafted"]       # partial acceptance: rewinds ran
    assert S["batch_spec_rewinds"] > 0 and (S["batch_spec_replays"] > 0) == replay_on
    assert S["batch_spec_dropped"] == 0 and S["batch_spec_no_taps"] == 0
    assert max(VERIFY_CALLS) >= 3 and sum(VERIFY_CALLS) >= S["batch_rows"]       # several lanes per verify pass (one call for all of them)
    assert S["batch_spec_accepted"] + S["batch_rows"] == 4 * 11         # every token after the first came from a verified row or an accepted draft
    assert S["batch_rounds"] < 4 * 11 / 2                                 # fewer rounds than plain decode (11 steps per user)


def test_stop_token_inside_accepted_drafts(specs):
    eng, st = specs()
    stop = ref(USERS[1], 12)[4]
    hs = []
    gate = Gate()
    st.gate = gate
    hs.append(eng.submit(USERS[0], max_new=12))
    gate.reached()
    for u in USERS[1:]:
        hs.append(eng.submit(u, max_new=12, stop_ids=[stop]) if u is USERS[1] else eng.submit(u, max_new=12))
    gate.set()
    res = [drain(h) for h in hs]
    toks, reason, _ = res[1]
    exp = ref(USERS[1], 12)
    assert reason == "stop" and toks == exp[:exp.index(stop)]
    for k in (0, 2, 3):
        assert res[k][0] == ref(USERS[k], 12)


def test_turn2_restores_prompt_taps_from_lane_snapshots(specs):
    eng, st = specs()
    res = four_users(eng, st, n_new=6)
    turn2 = [u + r[0] + [94, 95] for u, r in zip(USERS, res)]
    res2 = four_users(eng, st, users=turn2, n_new=6)
    assert [r[0] for r in res2] == [ref(u, 6) for u in turn2]
    assert min(r[2]["cached_tokens"] for r in res2[1:]) > len(USERS[0])     # restored the leave snapshots
    assert all(r[2].get("spec") == "batch" for r in res2[1:])             # and armed their drafters from the snapshot taps
    assert eng.stats["batch_spec_no_taps"] == 0


def test_spec_off_serves_plain_batch(specs, monkeypatch):
    """the one switch left: spec off (KYOJIN_SPEC=0) -> the lanes decode plain, same text"""
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    st = SpecLane()
    eng = ME.MlxEngine(lambda: st, ctx=4096, log=lambda *a: None, pick=pick, chunk=C, slots=4)
    eng.start()
    try:
        assert eng.ready.wait(5)
        assert not MB.batch_spec_on(eng)
        eng.batch_slots, eng.n_snaps, eng._snap_budget_bytes = 4, 8, None
        res = four_users(eng, st, n_new=6)
        assert [r[0] for r in res] == [ref(u, 6) for u in USERS]
        assert eng.stats["batch_spec_rounds"] == 0 and not VERIFY_CALLS
    finally:
        eng.stop()


def test_tap_tail_add():
    from kyojin_core.engine.prompt_read import tap_tail_add
    a = np.arange(5)
    t = tap_tail_add(None, a, 10, 8)
    assert t[0] == 10 and t[2] == 5
    t = tap_tail_add(t, np.arange(5, 9), 15, 8)
    assert (t[0], t[2]) == (11, 8) and list(np.concatenate(t[1])) == list(range(1, 9))
    t = tap_tail_add(t, np.arange(3), 40, 8)                          # a gap restarts the tail
    assert (t[0], t[2]) == (40, 3)
    assert tap_tail_add(t, None, 43, 8) is t


def test_sampled_batch_spec_and_mixed_wave(specs, monkeypatch):
    """Sampled K>=2 waves (and mixed greedy+sampled waves) run batch_verify(..., greedy=False) + batched prefill instead of falling back to plain."""
    from kyojin_core.server.app import Sampling
    V = 128

    def _row_logits(tok):
        lg = np.full(V, -6.0, dtype=np.float32)
        lg[tok % V] = 4.0
        lg[(tok + 1) % V] = 3.2
        return lg

    def fake_verify_sampled(lanes, rows, prof=None, greedy=True):
        VERIFY_CALLS.append((len(lanes), greedy))
        ams, taps = [], []
        for ln, tr in zip(lanes, rows):
            out = []
            for t in tr:
                ln.hist.append(t)
                ln.n += 1
                m = model(ln.hist)
                out.append(m if greedy else _row_logits(m))
            ams.append(out if greedy else np.stack(out, axis=0))
            taps.append(np.array(tr, dtype=np.int64))
        return ams, taps

    def fake_prefill_sampled(lanes, parts, head="none", return_logits=False):
        toks, taps = [], []
        for ln, part in zip(lanes, parts):
            ln.hist.extend(part)
            ln.n += len(part)
            toks.append(model(ln.hist))
            taps.append(np.array(part, dtype=np.int64))
        if head == "none":
            return None, taps
        idxs = list(head) if isinstance(head, (list, tuple)) else list(range(len(lanes)))
        if return_logits:
            return np.stack([_row_logits(toks[i]) for i in idxs], axis=0), taps
        return [toks[i] for i in idxs], taps

    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")                       # the rounds draft whatever the wall clock of this host says
    monkeypatch.setattr(BD, "batch_verify", fake_verify_sampled)
    monkeypatch.setattr(BD, "batch_prefill", fake_prefill_sampled)
    monkeypatch.setattr(MB, "BATCH_PREFILL", "1")
    orig_prefill = SpecLane.prefill
    monkeypatch.setattr(SpecLane, "prefill", lambda self, ids: _row_logits(int(orig_prefill(self, ids)))[None])
    monkeypatch.setattr(SpecLane, "step", lambda self, ids: _row_logits(int(orig_prefill(self, ids)))[None])
    eng, st = specs()
    vec_pick = lambda lg: int(np.argmax(lg)) if np.ndim(lg) > 0 else int(lg)
    monkeypatch.setattr(ME, "mx_argmax", vec_pick)
    eng.pick = vec_pick
    gate = Gate()
    st.gate = gate
    samplings = [
        Sampling(temperature=0.6, top_p=0.95, seed=101),
        Sampling(temperature=0.6, top_p=0.95, seed=102),
        None,                                                         # mixed wave: greedy lane alongside sampled lanes
        Sampling(temperature=0.6, top_p=0.95, seed=104),
    ]
    hs = [eng.submit(USERS[0], max_new=10, sampling=samplings[0])]
    gate.reached()
    for u, sp in zip(USERS[1:], samplings[1:]):
        hs.append(eng.submit(u, max_new=10, sampling=sp))
    gate.set()
    res = [drain(h) for h in hs]
    assert all(r[1] == "length" and len(r[0]) == 10 for r in res), [(r[1], len(r[0])) for r in res]
    assert res[2][0] == ref(USERS[2], 10)                             # greedy lane stays exact inside a mixed wave
    assert eng.stats["batch_spec_rounds"] > 0
    assert any(not g for _, g in VERIFY_CALLS)
    assert eng.stats.get("bp_passes", 0) > 0


def test_plain_rounds_above_lane_cap_keep_drafter_and_resync(specs, monkeypatch):
    """K above the spec lane cap -> plain rounds (no taps); the drafter is kept with a snapshot at the position its taps stop. When the wave shrinks
    under the cap the lanes rewind to it, replay the gap through the tap forward, feed the drafter and speculate again; text == plain greedy."""
    def fake_prefill_taps(lanes, parts, head="none", return_logits=False):
        toks, taps = [], []
        for ln, part in zip(lanes, parts):
            ln.prefill(list(part))
            toks.append(model(ln.hist))
            taps.append(np.array(part, dtype=np.int64))
        if head == "none":
            return None, taps
        return [toks[i] for i in (head if isinstance(head, (list, tuple)) else range(len(lanes)))], taps

    replays = []

    def counting_prefill(lanes, parts, head="none", return_logits=False):
        if head == "none" and all(ln.n > 0 for ln in lanes) and len(parts[0]) < 40:
            replays.append([len(p) for p in parts])
        return fake_prefill_taps(lanes, parts, head, return_logits)

    monkeypatch.setattr(BD, "batch_prefill", counting_prefill)
    import kyojin_core.engine.lanes as EL
    monkeypatch.setattr(EL, "spec_lane_cap_ok", lambda K, **kw: K <= 2)
    monkeypatch.setattr(SpecLane, "prefill", lambda self, ids, _o=SpecLane.prefill: (setattr(self, "aux_rows", [np.array(list(ids), dtype=np.int64)]), Lane.prefill(self, ids))[1])
    from kyojin_core.spec.policy import BreakEvenGate                # the re-sync is the subject: the fake steps' timings do not decide it
    monkeypatch.setattr(BreakEvenGate, "plain_left", lambda self, N, greedy=True: 0)
    monkeypatch.setattr(BreakEvenGate, "replay_pays", lambda self, *a, **kw: True)
    eng, st = specs()
    gate = Gate()
    st.gate = gate
    n_new = [40, 6, 6, 40]                                           # two lanes end early: 4 lanes (plain) -> 2 lanes (spec)
    hs = [eng.submit(USERS[0], max_new=n_new[0])]
    gate.reached()
    hs += [eng.submit(u, max_new=n) for u, n in zip(USERS[1:], n_new[1:])]
    gate.set()
    res = [drain(h) for h in hs]
    for k, (toks, reason, stats) in enumerate(res):
        assert reason == "length" and toks == ref(USERS[k], n_new[k]), (k, reason)
    S = eng.stats
    assert S["batch_spec_resynced"] >= 1 and S["batch_spec_rounds"] > 0 and S["batch_spec_dropped"] == 0, dict(S)
    assert S["batch_spec_accepted"] > 0 and replays, replays
    assert all(ln.dr_snap is None and ln.dr_gap0 is None for ln in eng._lane_pool)


def test_resync_ced_tail_resets_stale_n_ctx(monkeypatch):
    """CED tail replay (len(t) < piece) advances t_pos past drafter.n_ctx: resync(ids, pos) resets ContextDrafter with the lane ids (not 0 args)
    so feed(t, t_pos) succeeds with n_ctx == 0 and pos0 == t_pos instead of raising TypeError or ValueError."""
    from types import SimpleNamespace
    from kyojin_core.backends import lane_store_mlx as LSM
    from kyojin_core.engine.state_iface import DraftHeadIface
    from kyojin_core.spec.heads.context_drafter import ContextDrafter

    class FakeHead(DraftHeadIface):
        OPS, depth = "mlx", 3
        new_state = staticmethod(lambda: SimpleNamespace(n_ctx=0))
        clear = staticmethod(lambda st: setattr(st, "n_ctx", 0))

        def observe(self, st, taps, pos0=None):
            n_ctx = st.n_ctx
            p0 = n_ctx if pos0 is None else int(pos0)
            if p0 != n_ctx and not (n_ctx == 0 and p0 > 0):
                raise ValueError(f"context gap: have {n_ctx}, got pos0={p0}")
            st.n_ctx = p0 + len(taps)

    dr = ContextDrafter(FakeHead())
    fed, nxt = list(range(12)), 12
    dr.reset(fed[:8])
    dr.feed(np.arange(8, dtype=np.int64), 0)
    assert dr.state.n_ctx == 8
    cleared = []
    st = SimpleNamespace(n=len(fed), restore=lambda snap: None)
    ln = SimpleNamespace(s=SimpleNamespace(vl=None), dr=dr, dr_gap0=8, dr_snap={"k": 1}, fed=fed, nxt=nxt, st=st, tt=None, gap_clear=lambda: cleared.append(True))

    def fake_tail_prefill(lanes, parts, head="none"):
        assert head == "none" and parts == [fed[8:]]
        lanes[0].n = len(fed)
        return None, [np.array(parts[0][-2:], dtype=np.int64)]

    monkeypatch.setattr(BD, "batch_prefill", fake_tail_prefill)
    monkeypatch.setattr("kyojin_core.spec.lane_rounds._lane_spec", lambda s: None)
    stats = {"batch_spec_resynced": 0}
    host = SimpleNamespace(
        BD=BD,
        ME=SimpleNamespace(CACHE_GOV=False, prefill_cache_scope=mlx_memory.prefill_cache_scope),
        _C=lambda: 16,
        win=8,
        engine=SimpleNamespace(stats=stats),
        _fail=lambda lanes, exc, phase: (_ for _ in ()).throw(exc),
    )
    ok = LSM.MlxLaneStore(host).resync([ln])
    assert ok is True
    assert dr.state.n_ctx == len(fed)
    assert dr.ids == [*fed, nxt]
    assert dr.pending() == len(fed)                      # in step: the next round drafts from nxt
    assert cleared == [True]
    assert stats["batch_spec_resynced"] == 1


def test_a_gap_no_token_went_through_keeps_the_drafter(monkeypatch):
    """lanes prepared for a plain round that only read the step in flight of other lanes: their gap is empty, nothing is replayed or dropped"""
    from types import SimpleNamespace
    from kyojin_core.backends import lane_store_mlx as LSM

    spec, cleared, dr = [], [], object()
    ln = SimpleNamespace(dr=dr, dr_gap0=12, dr_snap={"k": 1}, fed=list(range(12)), st=object(), gap_clear=lambda: cleared.append(True))
    monkeypatch.setattr("kyojin_core.spec.lane_rounds._lane_spec", spec.append)
    host = SimpleNamespace(engine=SimpleNamespace(stats={}))
    assert LSM.MlxLaneStore(host).resync([ln]) is True
    assert ln.dr is dr and spec == [ln.st] and cleared == [True]


def test_a_lone_lane_without_taps_drafts_again_when_it_joins_a_batch(monkeypatch):
    """A lone lane ran plain (no taps), then others arrived: its tap tail ends at the prompt. A head that joins at any row (cold_start) is armed with
    an empty context at the next row, the verify rows fill it, and a plain round before the first one keeps it; any other head stays plain."""
    from types import SimpleNamespace as NS
    from kyojin_core.backends import lane_store_mlx as LSM
    from kyojin_core.engine.state_iface import DraftHeadIface
    from kyojin_core.spec.heads.context_drafter import ContextDrafter

    class FakeHead(DraftHeadIface):
        OPS, depth, drafter_name = "mlx", 3, "block"
        new_state = staticmethod(lambda: NS(n_ctx=0))
        clear = staticmethod(lambda st: setattr(st, "n_ctx", 0))

        def observe(self, st, taps, pos0=None):
            p0 = st.n_ctx if pos0 is None else int(pos0)
            assert p0 == st.n_ctx or st.n_ctx == 0, ("context gap", st.n_ctx, pos0)
            st.n_ctx = p0 + len(taps)

    def lane(dr, fed_n):
        s = NS(ids=list(range(50)), vl=None)
        return NS(st=NS(drafter=dr, snapshot=lambda: {"k": 1}), spec=True, pk=None, s=s, fed=list(range(fed_n)), nxt=fed_n, pc_key=None,
                  tt=(0, [np.zeros(50, dtype=np.int64)], 50), dr=None, dr_gap0=None, dr_next=None, dr_snap=None, dr_snap_b=0, gap_clear=lambda: None)

    stats = {"batch_spec_no_taps": 0, "batch_spec_dropped": 0}
    wave = NS(spec=True, engine=NS(stats=stats, _snap_budget_bytes=None), ME=NS(_snap_parts=lambda snap: {0: 1}), _pipe=None, win=8,
              _lanes=lambda: [])

    dr = ContextDrafter(FakeHead())
    ln = lane(dr, 60)
    MB.Wave.arm(wave, ln)
    assert ln.dr is dr and ln.tt is None and dr.state.n_ctx == 60 and dr.ids == ln.fed and stats["batch_spec_no_taps"] == 0
    dr.push([ln.nxt])
    assert dr.pending() == 60                                    # in step: the next verify round drafts
    LSM.MlxLaneStore(wave).gap_open(ln)                          # ... unless a plain round comes first: the gap starts at the join
    assert ln.dr is dr and ln.dr_gap0 == 60 and stats["batch_spec_dropped"] == 0
    dr.feed(np.zeros(1, dtype=np.int64))
    assert dr.state.n_ctx == 61

    ln = lane(Drafter(), 60)                                     # a head that cannot join at a row
    MB.Wave.arm(wave, ln)
    assert ln.dr is None and stats["batch_spec_no_taps"] == 1
