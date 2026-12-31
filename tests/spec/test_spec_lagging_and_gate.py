# SPDX-License-Identifier: MIT
"""Batched speculation: a lagging lane sits out alone (and is counted), a probe that cannot run expires,
one-time capture work is no cost of the probe, and a lost width is probed again in bounded time."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.spec.policy import AdaptGate


def _priced(s=0.05, width=4, rows=16):
    g = AdaptGate(clock=lambda: 0.0)
    for _ in range(3):
        g.ran(width, s)
    g.ad[width]["rows"] = rows
    return g


def _batch_round(pending):
    """TorchLaneStore.spec_plan over one drafter per entry of `pending` -> (host, the plan)"""
    pytest.importorskip("torch")
    from kyojin_core.backends.lane_store_torch import TorchLaneStore

    g = _priced(width=len(pending))
    drs = [NS(depth=3, slot_head=True, pending=lambda p=p: p) for p in pending]
    dec = [NS(sid=i, dr=d, pick=None, nxt=1, s=None) for i, d in enumerate(drs)]
    ex = NS(state={}, be=NS(dev="cpu"))
    sids = tuple(range(len(dec)))
    pool = NS(sess={i: {"ex": ex, "pos": 1} for i in sids}, spec_head=(None, ("h",)), be=NS(dev="cpu"), _batch_spec_ok=lambda: True)
    bs = {"sids": sids, "execs": [ex] * len(dec), "drs": drs, "bp": None, "bd": NS(gf=None, SUBSET=True), "last": None, "hl": None,
          "vg": NS(graphs={}, has=lambda *a: True)}
    host = NS(pool=pool, stats={}, _bs=bs, _bs_no_fit=None, _bs_built=sids, _bs_wait=(None, 0), _bs_len={}, _bs_gates={"adapt": g},
              _plain_rt={}, _round_from=lambda _d: 0.0, _past_spec_bound=lambda _d, _m: False, _draft_rows_reclaimed=lambda _c, _w: None,
              _arena_bs=lambda *a: bs)
    return host, TorchLaneStore(host).spec_plan(dec)


def test_a_slot_arena_round_shares_its_draft_rows_by_probability():
    """the graphs of this round come from the slot arena: the rows still go to the drafts likeliest to be accepted, not k to every lane"""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.lane_store_torch import TorchLaneStore
    from kyojin_core.spec.batch_spec import LoopBatchDraft

    class Drafter:
        depth, slot_head, dev = 15, True, "cpu"

        def __init__(self, p):
            self.p = p

        def pending(self):
            return 5

        @staticmethod
        def batch_propose(drafters, depth):
            return [[1] * depth for _ in drafters], [[d.p] * depth for d in drafters]

    drs = [Drafter(0.99), Drafter(0.1)]
    dec = [NS(sid=i, dr=d, pick=None, nxt=1, s=None) for i, d in enumerate(drs)]
    ex = NS(state={}, be=NS(dev="cpu"))
    pool = NS(sess={i: {"ex": ex, "pos": 1} for i in (0, 1)}, spec_head=(None, ("h",)), be=NS(dev="cpu"), _batch_spec_ok=lambda: True)
    bs = {"sids": (0, 1), "execs": [ex, ex], "drs": drs, "bp": None, "bd": LoopBatchDraft(drs), "last": None, "hl": None,
          "vg": NS(graphs={}, has=lambda *a: True), "arena": True}
    host = NS(pool=pool, stats={}, _bs=None, _bs_no_fit=None, _bs_built=None, _bs_wait=(None, 0), _bs_len={},
              _bs_gates={"adapt": _priced(width=2)}, _plain_rt={}, _round_from=lambda _d: 0.0, _past_spec_bound=lambda _d, _m: False,
              _draft_rows_reclaimed=lambda _c, _w: None, _arena_bs=lambda *a: bs)
    plan = TorchLaneStore(host).spec_plan(dec)
    bc, ver = plan["bc"], plan["ver"]
    ver.last = torch.zeros((2, 1), dtype=torch.int64)
    ver._drafts(bc, 2)
    likely, unlikely = bc.plan(bc.ps)
    assert bc.ps is not None and likely > unlikely


def test_a_lagging_lane_sits_out_alone_and_is_counted():
    host, plan = _batch_round([5, None, 7])
    assert plan is not None and host.stats["batch_spec_lane_lagging"] == 1
    bc = plan["bc"]
    assert bc.pend == [5, None, 7]
    first = bc.plan(None)
    assert first[1] == 0 and first[0] > 0 and first[2] > 0
    assert bc.plan([])[1] == 0


def test_a_batch_of_lagging_lanes_is_a_counted_plain_round():
    host, plan = _batch_round([None, None])
    assert plan is None
    assert host.stats["batch_spec_lane_lagging"] == 2 and host.stats["batch_spec_lagging_plain"] == 1


def test_a_probe_whose_rounds_never_run_expires():
    g = _priced()
    assert not g.skip(4) and g.trial == 4
    g.held = float("-inf")                                       # the HOLD clock out of the way: the round count alone ends it
    for _ in range(g.TRIAL_IDLE):
        g.ran(4, 0.05)
    assert g.trial is None and g.ad[4]["probed"] and g.ad[4]["expired"] == 1 and g.skip(4)


def test_a_probe_that_only_captures_is_not_charged_its_capture_time():
    g = _priced()
    assert not g.skip(4)
    for _ in range(g.CAP_TRIES):
        g.observe(4, True, 8, 12, 3.1, False)
    assert g.trial is None and g.ad[4]["probed"] and g.ad[4].get("win") is None
    assert g.ad[4]["spent"] == pytest.approx(2 * g.STEADY * 16 * 0.05)       # the estimate, not the 16 x 3.1 s measured
    g.ad[4]["bank"] = 2 * g.ad[4]["spent"] / g.SHARE - 1.0                   # one probe's budget: it was paid once, so it is not due back to back
    g.ad[4]["probe_bank"] = g.ad[4]["bank"]
    assert g.skip(4)


def test_a_slow_capture_round_does_not_disable_batched_spec():
    now = [0.0]
    g = AdaptGate(clock=lambda: now[0])
    for _ in range(3):
        g.ran(4, 0.05)
    assert not g.skip(4)
    for dt, steady in ((3.1, False), (0.515, True), (0.06, True), (0.06, True)):    # capture, the first round after it, two replays
        now[0] += dt
        g.observe(4, True, 14, 12, dt, steady)
        g.t0 = now[0]
    ad = g.ad[4]
    assert ad["win"] and ad["t_spec"] == pytest.approx(0.06) and ad["spent"] == pytest.approx(0.12)


def test_a_lost_width_is_probed_again_after_bounded_plain_time():
    g = _priced()
    assert not g.skip(4)
    for _ in range(g.STEADY):
        g.observe(4, True, 4, 12, 0.5, True)
    assert g.ad[4]["win"] is False
    plain = 0.0
    while g.skip(4):
        g.ran(4, 0.05)
        plain += 0.05
        assert plain <= g.RETRY_S + 1.0
    assert g.trial == 4 and g.ad[4]["probes"] == 1               # probe 2 started; probes increments when it ends
    for _ in range(g.STEADY):
        g.observe(4, True, 4, 12, 0.5, True)
    assert g.ad[4]["probes"] == 2                                # and the wait doubles after this one
    again = 0.0
    while g.skip(4):
        g.ran(4, 0.05)
        again += 0.05
    assert again > 1.5 * plain


def test_captures_of_a_shared_draft_head_make_the_round_unsteady():
    from kyojin_core.spec.batch_spec import GraphsBuilt

    head = NS(_g={"a": NS(n_capture=1, n_eager=1, _eager_keys=None)})
    drafter = NS(head=head)
    built = GraphsBuilt(heads=[drafter, drafter, None])
    assert built.count() == 0
    head._g["b"] = NS(n_capture=1, n_eager=0, _eager_keys=None)    # captured inside this round's draft pass
    assert built.count() == 1


@pytest.mark.parametrize("held,off,due", [({}, None, True), ({2: {(4, 8): "g"}}, None, False), ({2: {}}, None, True),
                                          ({4: {(4, 16): "g"}}, None, True),            # another bucket's graph: this one still captures
                                          ({2: {(1, None): "g"}}, None, True),          # a plain graph
                                          ({2: {(4, 8): "g"}}, "no memory", True)])      # the arena is off: the per-set path captures
def test_on_the_slot_arena_a_capture_is_due_only_while_its_bucket_holds_no_verify_graph(held, off, due):
    """its graphs serve any sessions: a round that captures nothing asks for no capture room (short of it, the engine collects and empties its cache)"""
    pytest.importorskip("torch")
    from kyojin_core.backends.lane_store_torch import TorchLaneStore

    asked = []
    drs = [NS(depth=3, slot_head=True, pending=lambda: 5) for _ in range(2)]
    dec = [NS(sid=i, dr=d, pick=None, nxt=1, s=None) for i, d in enumerate(drs)]
    pool = NS(sess={}, be=NS(dev="cpu"))
    host = NS(pool=pool, stats={}, _bs=None, _bs_no_fit=None, _abk={b: {"vg": vg} for b, vg in held.items()}, _abad=off, _round_from=lambda _d: 0.0,
              _past_spec_bound=lambda _d, _m: False, _bs_gates={"adapt": None},
              _draft_rows_reclaimed=lambda capture, want: asked.append((capture, want)) or 0, _free_spec_graphs=lambda: None,
              _reclaim_dead=lambda: None, _draft_rows_free=lambda capture: 0, _drop_drafter=lambda *a, **k: None)
    store = TorchLaneStore(host)
    store._drop_drafters = lambda *a, **k: None
    assert store.spec_plan(dec) is None and asked == [(due, 8 if due else 4)]
