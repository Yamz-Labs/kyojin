# SPDX-License-Identifier: MIT
"""Long batch decodes keep their drafters, and the next turn after a tool call keeps the post-decode prefix. No model, no GPU."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from kyojin_core.chat.call_echo import CallEcho
from kyojin_core.chat.ds41 import Ds41Family
from kyojin_core.engine import lane_ops as LO
from kyojin_core.engine.lanes import tokens_left
from kyojin_core.server.engine import Engine
from kyojin_core.spec.policy import BreakEvenGate


# ---- max_tokens unset
def test_unset_max_tokens_is_the_context_room():
    class Seen(Exception):
        pass

    def stop(s):
        raise Seen(s)

    eng = SimpleNamespace(ctx=1000, load_error=None, _thread=None, _ids=iter(range(9)), _prepare=stop,
                          _cuts=lambda ids, cuts: (), _fork_cut=lambda ids, base: (), _align_cuts=lambda c: c)
    with pytest.raises(Seen) as seen:
        Engine.submit(eng, list(range(100)), max_new=None)
    assert tokens_left(seen.value.args[0]) == 899


def _gate(spec_ms_per_tok: float, state: str = "on"):
    gate = BreakEvenGate()
    b = gate.be(4)
    b.pms, b.state, b.n_spec = 20.0, state, 1
    b.g.add(1.0, spec_ms_per_tok)
    return gate


def test_a_long_reply_pays_its_replay():
    assert _gate(10.0).replay_pays(4, 4 * 200_000, 5, 500)


def test_an_unjudged_slow_rate_does_not_refuse_the_replay_for_ever():
    """state "on", spec under the plain rate on too few rounds to be judged: a refusal would leave no round that ever judges it"""
    assert _gate(25.0).replay_pays(4, 4 * 200_000, 5, 500)
    assert not _gate(25.0).replay_pays(4, 8, 5, 500)          # near its end a lane still pays no replay


# ---- drafter across plain stretches
def test_a_long_gap_marks_then_promotes_instead_of_dropping():
    far = 100 + LO.RESYNC_MAX
    assert LO.gap_decision(True, 100, far, False, True, True, None, 128) == "mark"
    assert LO.gap_decision(True, 100, far, True, True, True, None, 128) == "keep"       # a step in flight: wait for a settled state
    assert LO.gap_decision(True, 100, far + 1, False, True, True, far, 128) == "keep"   # under a window behind it: the old point stays
    assert LO.gap_decision(True, 100, far + 128, False, True, True, far, 128) == "promote"
    assert LO.gap_decision(False, None, far, False, True, True) == "drop"               # a drafter without taps: as before


def test_drafter_survives_a_plain_stretch_far_over_the_replay_bound(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("mlx.core")
    from kyojin_core.backends import lane_store_mlx as LSM
    from kyojin_core.engine.lanes import StepperLane

    ingested, replayed = [], []

    class St:
        n = 0

        def snapshot(self):
            return self.n

        def restore(self, snap):
            self.n = snap

    class Dr:
        needs_taps = True

        def resync(self, ids, pos):
            raise AssertionError("a re-primed drafter is not fed across the hole")

        feed = resync

    def prefill(sts, parts, head):
        for st, part in zip(sts, parts):
            st.n += len(part)
            replayed.append(len(part))
        return None, [np.array(p) for p in parts]

    win, dr = 128, Dr()
    stats = {"batch_spec_dropped": 0, "batch_spec_resynced": 0}
    engine = SimpleNamespace(stats=stats, _snap_budget_bytes=None,
                             _draft_ingest=lambda d, ids, tail=None: ingested.append((len(ids), tail[0], tail[2])))
    ln = StepperLane(St(), True)
    ln.s = SimpleNamespace(vl=None)                            # a text request
    ln.dr, ln.fed, ln.nxt, ln.tt, ln.st.n = dr, list(range(300)), 7, (0, [], 300), 300
    host = SimpleNamespace(engine=engine, _pipe=None, win=win, _lanes=lambda: [ln], _C=lambda: 4096, BD=SimpleNamespace(batch_prefill=prefill),
                           ME=SimpleNamespace(_snap_parts=lambda s: {1: 1}), _fail=lambda *a: pytest.fail(str(a[1])))
    store = LSM.MlxLaneStore(host)
    monkeypatch.setattr("kyojin_core.spec.lane_rounds._lane_spec", lambda st: None)
    for _ in range(37_000):                                    # one plain round, one token
        store.gap_open(ln)
        ln.fed.append(1)
        ln.st.n += 1
    assert ln.dr is dr and stats["batch_spec_dropped"] == 0
    assert store.resync([ln]) is True
    assert ln.dr is dr and ln.dr_gap0 is None and ln.dr_next is None and not ln.dr_cold
    assert win <= sum(replayed) <= LO.RESYNC_MAX + win
    assert ingested == [(len(ln.fed) + 1, len(ln.fed) - win, win)]     # the whole window of taps, ending at the lane's position


# ---- the next turn after a tool call
EMITTED = '{"path": "src/main.js", "content": "import * as THREE from \'three\';\\n"}'
TOOLS = [{"type": "function", "function": {"name": "write_file", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}}]


def _body(args):
    return {"tools": TOOLS, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "reasoning_content": "plan", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "write_file", "arguments": args}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"}]}


def test_a_client_that_sorts_the_argument_keys_gets_the_same_prompt():
    """the root cause of the re-read: the template writes the parameters in the order of the history's JSON"""
    family = Ds41Family()
    sent_back = json.dumps(json.loads(EMITTED), separators=(",", ":"), sort_keys=True)
    want = str(family.render(_body(EMITTED)).prompt)
    assert str(family.render(_body(sent_back)).prompt) != want
    echo = CallEcho()
    echo.note([{"id": "call_1", "function": {"arguments": EMITTED}}])
    body = _body(sent_back)
    assert str(family.render(echo.restore(body)).prompt) == want
    assert body["messages"][1]["tool_calls"][0]["function"]["arguments"] == sent_back      # the request is not edited in place


def test_an_edited_or_unknown_call_is_left_alone():
    echo = CallEcho()
    echo.note([{"id": "call_1", "function": {"arguments": '{"a": 1, "b": 2}'}}])
    for args in ('{"a": true, "b": 2}', '{"a": 1}', "not json"):
        body = _body(args)
        assert echo.restore(body) is body
    assert CallEcho().restore(body) is body


def test_the_call_memory_is_bounded():
    echo = CallEcho(max_chars=25)
    for i in range(5):
        echo.note([{"id": f"c{i}", "function": {"arguments": "x" * 10}}])
    assert list(echo.calls) == ["c3", "c4"] and echo.chars == 20


def test_served_lanes_re_prime_after_a_long_plain_stretch(monkeypatch):
    """real MlxEngine + serve_batch over fake lanes: 4 lanes over the spec cap decode plain far past the replay bound, then 2 go on and speculate"""
    mx = pytest.importorskip("mlx.core")
    from tests.server import test_mlx_batch_spec as H
    device = mx.default_device()
    mx.set_default_device(mx.cpu)                            # fake lanes: nothing here needs the GPU

    resets = []

    class Windowed(H.Drafter):
        """a tap drafter with a context window: it may be re-primed at any position"""
        base = 0

        def reset(self, ids):
            resets.append(len(ids))
            super().reset(ids)
            self.base = None

        def feed(self, taps, pos0=None):
            if taps is None:
                return
            if self.base is None:
                self.base = int(pos0 or 0)
            assert pos0 is None or pos0 == self.base + len(self.taps), ("taps out of order", pos0, self.base, len(self.taps))
            self.taps.extend(int(v) for v in taps.reshape(-1))

        def propose(self, depth):
            end = self.base + len(self.taps)
            assert self.taps == self.ids[self.base:end] and end + 1 == len(self.ids), (self.base, end, len(self.ids))
            self.stats["calls"] += 1
            return H.ref(self.ids, depth)

    def prefill_taps(lanes, parts, head="none", return_logits=False):
        toks, taps = [], []
        for ln, part in zip(lanes, parts):
            ln.prefill(list(part))
            toks.append(H.model(ln.hist))
            taps.append(H.np.array(part, dtype=H.np.int64))
        return (None if head == "none" else [toks[i] for i in (head if isinstance(head, (list, tuple)) else range(len(lanes)))]), taps

    def lane_prefill(self, ids):
        lg = H.Lane.prefill(self, ids)
        self.aux_rows = [H.np.array(list(ids), dtype=H.np.int64)]
        return lg

    fixture = H.specs.__wrapped__(monkeypatch)
    build = next(fixture)
    monkeypatch.setattr(H, "Drafter", Windowed)
    monkeypatch.setattr(H.BD, "batch_prefill", prefill_taps)
    monkeypatch.setattr(H.SpecLane, "prefill", lane_prefill)
    monkeypatch.setattr("kyojin_core.engine.lanes.spec_lane_cap_ok", lambda K, **kw: K <= 2)
    monkeypatch.setattr(LO, "RESYNC_MAX", 8)
    monkeypatch.setenv("KYOJIN_SPEC_GATE", "0")            # plain rounds come from the lane cap alone, not from measured wall times
    eng, st = build()
    st.tap_window = 4
    gate = H.Gate()
    st.gate = gate
    n_new = [60, 40, 40, 60]
    hs = [eng.submit(H.USERS[0], max_new=n_new[0])]
    gate.reached()
    hs += [eng.submit(u, max_new=n) for u, n in zip(H.USERS[1:], n_new[1:])]
    gate.set()
    for k, h in enumerate(hs):
        toks, reason, stats = H.drain(h)
        assert reason == "length" and toks == H.ref(H.USERS[k], n_new[k]), (k, reason, stats)
    S = eng.stats
    assert S["batch_spec_dropped"] == 0 and S["batch_spec_resynced"] >= 1 and S["batch_spec_accepted"] > 0, dict(S)
    assert max(resets) > len(H.USERS[0])                    # re-primed past the prompt: the rewind point had moved
    fixture.close()
    mx.set_default_device(device)


def test_a_reply_that_ends_beside_a_step_in_flight_is_kept_for_the_next_turn(monkeypatch):
    """pipelined plain lanes end on a stop token read while the next step is launched: their state is still snapshotted, stop token included"""
    mx = pytest.importorskip("mlx.core")
    from tests.server import test_mlx_batch_4u as H
    device = mx.default_device()
    mx.set_default_device(mx.cpu)

    def launch(lanes, toks):
        toks = [int(t) for t in (toks.tolist() if hasattr(toks, "tolist") else toks)]
        for ln, t in zip(lanes, toks):
            ln.hist.append(t)
            ln.n += 1
        return mx.array([H.model(ln.hist) for ln in lanes])

    monkeypatch.setattr(H.BD, "batch_launch", launch, raising=False)
    fixture = H.eng4.__wrapped__(monkeypatch)
    eng, st = next(fixture)(budget=None)
    replies = [H.ref(u, 12) for u in H.USERS]
    stops = [next(i for i in range(4, 12) if r[i] not in r[:i]) for r in replies]
    gate, prefill = H.Gate(), st.prefill

    def last_piece(ids):                             # the others arrive during the first prompt's last piece: the lanes then step together
        if st.n + len(ids) == len(H.USERS[0]):
            gate.wait()
        return prefill(ids)
    st.prefill = last_piece
    hs = [eng.submit(H.USERS[0], max_new=40, stop_ids={replies[0][stops[0]]})]
    gate.reached()
    hs += [eng.submit(u, max_new=40, stop_ids={r[s]}) for u, r, s in zip(H.USERS[1:], replies[1:], stops[1:])]
    gate.set()
    got = [H.drain(h) for h in hs]
    st.prefill = prefill
    assert [r[1] for r in got] == ["stop"] * 4 and eng.stats["batch_pipe_ahead"] > 0
    turn2 = [u + r[:s + 1] + [94, 95] for u, r, s in zip(H.USERS, replies, stops)]
    res = H.four_users(eng, st, users=turn2)
    assert [r[0] for r in res] == [H.ref(u, 6) for u in turn2]
    assert [r[2]["cached_tokens"] for r in res] == [len(u) - 2 for u in turn2]            # prompt + reply + its stop token
    fixture.close()
    mx.set_default_device(device)
