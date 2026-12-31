# SPDX-License-Identifier: MIT
"""the last row of a prompt found again is a decode row: SessionPool.prefill replays the captured one-row step when it is there, and never captures one for it"""
import types

import pytest

pytest.importorskip("torch")

from kyojin_core.engine.graph_decode_ops import Round  # noqa: E402
from kyojin_core.graph import sessions as S  # noqa: E402


class _Program:
    """a captured round"""

    def __init__(self, ex=None, live=True):
        self.execs, self.live = [ex], live

    def holds(self):
        return self.live


def _pool(monkeypatch, *, pos=7, multi=True):
    pool, ex = S.SessionPool.__new__(S.SessionPool), types.SimpleNamespace(state={})
    pool.sess, pool.max_ctx, pool._chunk, pool.be = {0: {"ex": ex, "pos": pos, "logits": None}}, 4096, 512, None
    pool._last_taps, pool._last_run_taps, pool._bg, pool._gd1 = {}, None, None, None
    ran = []

    def eager(_ex, part, p0):
        ran.append(("eager", list(part), p0))
        return "eager row"

    def replay(nxt, toks=None):
        ran.append(("replay", nxt, pool.sess[0]["pos"]))
        pool.sess[0]["pos"] += 1
        return {0: "replayed row"}
    pool.run, pool.decode_batch = eager, replay
    pool._graph_ok = lambda rows=0: multi or rows == 1
    pool._vision_ctx = lambda sid: None
    monkeypatch.setattr(S, "trim_alloc_cache", lambda: None)
    monkeypatch.setattr(S, "_release_pf_scratch", lambda be: None)
    return pool, ex, ran


def test_the_row_is_replayed_on_every_kind_of_captured_step(monkeypatch):
    for kind in ("group", "single"):
        pool, ex, ran = _pool(monkeypatch, multi=kind != "single")
        if kind == "group":
            pool._bg = {(0,): _Program(ex)}
        else:
            pool._gd1 = (0, _Program(ex))
        assert pool.prefill(0, [42]) == "replayed row", kind
        assert ran == [("replay", {0: 42}, 7)] and pool.sess[0]["pos"] == 8


def test_what_is_not_a_replay_reads_the_row_eagerly(monkeypatch):
    def first_row(p, ex): p.sess[0]["pos"] = 0
    def not_captured(p, ex): p._bg[(0,)].live = False
    def moved_state(p, ex): p._bg[(0,)].execs = [object()]
    def no_program(p, ex): p._bg = None
    def image(p, ex): p._vision_ctx = lambda sid: object()
    def no_graphs(p, ex): p._graph_ok = lambda rows=0: False
    for change in (first_row, not_captured, moved_state, no_program, image, no_graphs):
        pool, ex, ran = _pool(monkeypatch)
        pool._bg = {(0,): _Program(ex)}
        change(pool, ex)
        at = pool.sess[0]["pos"]
        assert pool.prefill(0, [42]) == "eager row", change.__name__
        assert ran == [("eager", [42], at)] and pool.sess[0]["pos"] == at + 1, change.__name__


def test_more_rows_and_a_drafter_that_follows_stay_eager(monkeypatch):
    pool, ex, ran = _pool(monkeypatch)
    pool._bg = {(0,): _Program(ex)}
    pool.prefill(0, [1, 2])
    pool.prefill(0, [3], on_chunk=lambda *a: None)
    assert [r[0] for r in ran] == ["eager", "eager"]


def test_a_round_holds_the_key_it_has_a_program_for():
    r = Round("call", "GraphFn", warmups=1)
    r.key_fn = lambda: ("k", r.at)
    r.g, r.key = object(), ("k", 2)
    assert not r.holds(2)                                             # still warming: the next step runs eagerly
    r.seen = 1
    assert r.holds(2) and not r.holds(1) and r.at is None
    r._parked = {("k", 1): object()}
    assert r.holds(1)
    r.g = None
    assert not r.holds(2)
    r.g, r.graphs = object(), False
    assert not r.holds(2)


class _Step(_Program):
    """a captured round that hands out the tap rows of its sessions"""

    def __init__(self, *execs, live=True, outs=None):
        self.execs, self.live, self.outs = list(execs), live, outs

    def outputs(self):
        return self.outs


def test_a_drafter_gets_the_row_taps_off_the_replayed_step(monkeypatch):
    import torch
    pool, ex, ran = _pool(monkeypatch)
    ex.taps = ("t",)
    replay = pool.decode_batch

    def with_taps(nxt):
        pool._last_taps[0] = "tap row"
        return replay(nxt)
    pool.decode_batch = with_taps
    pool._bg = {(0,): _Step(ex, outs={"t": torch.zeros(1, 2)})}
    got = []
    assert pool.prefill(0, [42], on_chunk=lambda *a: got.append(a)) == "replayed row"
    assert got == [("tap row", 7, True)]
    pool._bg = {(0,): _Step(ex, outs={})}                             # captured without the taps: the eager pass makes them
    assert pool.prefill(0, [43], on_chunk=lambda *a: got.append(a)) == "eager row"


def test_one_row_each_beside_decode_rows_is_the_captured_group_step(monkeypatch):
    from kyojin_core.graph import arena
    monkeypatch.setattr(arena, "enabled", lambda: False)
    pool, ex, _ = _pool(monkeypatch)
    other = types.SimpleNamespace(state={})
    pool.sess[1] = {"ex": other, "pos": 3, "logits": None}
    ran = []
    pool.decode_batch = lambda nxt: (ran.append(("replay", nxt)), {s: f"row {s}" for s in nxt})[1]
    pool._rows_round = lambda sids, parts, *a, **k: (ran.append(("eager", parts)), {})[1]
    pool._row_groups = lambda sids: [tuple(sids)]
    pool._bg = {(0, 1): _Step(ex, other)}
    assert pool.step_mixed([(0, [5], True), (1, [6], True)]) == {0: "row 0", 1: "row 1"}
    assert ran == [("replay", {0: 5, 1: 6})]
    ran.clear()
    pool.step_mixed([(0, [5], True), (1, [6, 7], True)])              # a longer slice
    pool._bg[(0, 1)].live = False                                     # nothing captured for the set: never a capture for it
    pool.step_mixed([(0, [5], True), (1, [6], True)])
    assert [r[0] for r in ran] == ["eager", "eager"]
