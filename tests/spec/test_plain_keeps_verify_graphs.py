"""A plain decode round keeps the batched verify graphs while the next drafted round can replay them, and a length whose draft gave no
probabilities verifies exactly that many drafts."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from kyojin_core.engine import kv_budget, scheduler as sched  # noqa: E402
from kyojin_core.server import batch_vram  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface  # noqa: E402
from kyojin_core.spec.batch_runner import DeviceVerify  # noqa: E402
from kyojin_core.spec.policy import BatchLength  # noqa: E402


class _Dr:
    slot_head, depth = True, 3


def _engine():
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    lanes = [SimpleNamespace(sid=i, dr=_Dr(), pick=None) for i in range(3)]
    execs = [SimpleNamespace(state={}) for _ in lanes]
    eng.pool = SimpleNamespace(sess={sl.sid: {"ex": ex} for sl, ex in zip(lanes, execs)}, arena_plain_off=True)
    eng.stats = {}
    eng.disarmed = []
    eng._bs = bs = {"sids": (0, 1, 2), "execs": execs, "drs": [sl.dr for sl in lanes], "arena_gen": 0}
    eng._bs_no_fit, eng._dead_gen = None, 0
    eng._disarm = eng.disarmed.append
    eng._empty_cache = lambda: None
    return eng, bs, lanes


def test_plain_rounds_keep_the_graphs_of_unchanged_slots(monkeypatch):
    eng, bs, lanes = _engine()
    monkeypatch.setattr(batch_vram, "device_free", lambda: pytest.fail("a plain tick queried the device memory"))
    for _ in range(16):
        eng._spec_plain(lanes)
    assert eng._bs is bs and eng.disarmed == [] and eng.pool.arena_plain_off is False      # the plain rounds keep their arena
    assert eng.stats["batch_spec_kept"] == 16


def _fewer(eng, lanes):
    return lanes[:2]


def _new_executor(eng, lanes):
    eng.pool.sess[1]["ex"] = SimpleNamespace(state={})
    return lanes


def _new_drafter(eng, lanes):
    lanes[2].dr = _Dr()
    return lanes


def _lost_drafter(eng, lanes):
    lanes[0].dr = None
    return lanes


def _arena_moved(eng, lanes):
    eng.pool._arena_gen = 1
    return lanes


def _state_outside_the_key(eng, lanes):
    eng._bs["execs"][1].state["dsa"] = object()                       # no dict: its buffers are in no capture key
    return lanes


@pytest.mark.parametrize("change", [_fewer, _new_executor, _new_drafter, _lost_drafter, _arena_moved, _state_outside_the_key])
def test_plain_round_drops_graphs_it_cannot_replay(change):
    eng, _, lanes = _engine()
    eng._spec_plain(change(eng, lanes))
    assert eng._bs is None and eng.disarmed == [0, 1, 2] and eng.pool.arena_plain_off is False


@pytest.mark.parametrize("drop", ["_spec_drop", "_free_for_retry"])
def test_explicit_drop_and_out_of_memory_still_drop(drop):
    eng, _, _ = _engine()
    eng.act = {}                                                       # no lane in flight
    eng._clear_batch_graphs, eng._drop_arena_graphs = lambda: None, lambda keep=None, plain=True: None
    eng._free_retained, eng._drop_idle_solo, eng._bump, eng.log = lambda: None, lambda: None, lambda key: None, lambda msg: None
    getattr(eng, drop)()
    assert eng._bs is None and eng.disarmed == [0, 1, 2]


def test_admission_drop_gives_the_plain_steps_the_arena_back():
    eng, _, _ = _engine()
    eng.act, eng._mark_dead, eng._reclaim_dead = {0: 0, 1: 1, 2: 2}, lambda: None, lambda: None
    eng._drop_spec_for_admit(object())
    assert eng._bs is None and eng.disarmed == [] and eng.pool.arena_plain_off is False


@pytest.mark.parametrize("k", [1, 2, 3])
def test_a_length_without_probabilities_is_not_raised(k):
    ln, drafting = BatchLength(3), [True, True, False, True]
    bc = SimpleNamespace(ps=None, plan=lambda ps: ln.plan(ps, k, drafting))
    made = [n for n in bc.plan(None)]                                 # the head may draft more, for share() to choose from
    assert made == [ln.cap(k, 4), ln.cap(k, 4), 0, ln.cap(k, 4)]
    assert DeviceVerify._counts(bc, made) == [k, k, 0, k]


def test_a_length_with_probabilities_is_shared_out():
    ln = BatchLength(3)
    bc = SimpleNamespace(ps=[[0.9, 0.9, 0.9], [0.1, 0.1, 0.1]], plan=lambda ps: ln.plan(ps, 1, [True, True]))
    assert DeviceVerify._counts(bc, [3, 3]) == [2, 0]



def _ladder(free_after_drop):
    """one kept session whose eviction cannot make the request fit while another runs: the ladder's evict_useless exit"""
    mem, notes = {"free": 10}, []
    ops = SimpleNamespace(cached=lambda: 0, flush=lambda: None, kept=lambda: 1, running=lambda: 1, note=notes.append,
                          trace=lambda *a: None, spare=lambda: [], in_place=lambda: False, reclaimable=lambda: 5,
                          drop_spec=lambda: mem.update(free=free_after_drop))
    ops.free = ops.dev_free = lambda: mem["free"]
    return kv_budget.admit_ladder(100, 100, 100, 0, 0, 0, ops), notes


def test_a_refusal_with_kept_sessions_drops_the_verify_graphs_first():
    assert _ladder(200) == (True, ["admit_vram_drop_spec"])
    assert _ladder(20) == (False, ["admit_vram_drop_spec", "admit_vram_evict_useless"])


def _idle_engine():
    eng, bs, lanes = _engine()
    eng.act, eng._flying = {sl.sid: sl for sl in lanes}, None
    eng._reclaim_dead = lambda: None
    eng._spec_plain(lanes)
    return eng, lanes


def test_idle_graphs_can_be_dropped_again_for_the_same_queued_request():
    eng, _ = _idle_engine()
    s = object()
    eng._spec_drop_key = (id(s), (0, 1, 2))
    assert eng._droppable_spec_graphs(s)
    eng._drop_spec_for_admit(s)
    assert eng._bs is None and eng.disarmed == [0, 1, 2]               # plain lanes: their records go too
    eng._bs = {"sids": (0, 1, 2)}                                      # captured again by a drafted round: once per request and lanes
    assert not eng._droppable_spec_graphs(s)


@pytest.mark.parametrize("idle", [True, False])
def test_a_request_admitted_beside_plain_lanes_frees_the_idle_graphs(monkeypatch, idle):
    eng, _ = _idle_engine()
    eng._spec_idle = idle
    monkeypatch.setattr(BatchGraphEngine.__mro__[1], "_admit_allow", lambda self, s: True, raising=False)
    monkeypatch.setattr(sched.EngineLifecycleMixin, "_admit_allow", lambda self, s: True)
    eng._coalesce_hold, eng._burst_hold, eng._vram_admits = lambda s: False, lambda: False, lambda s: True
    assert eng._admit_allow(object())
    assert (eng._bs is None) == idle


@pytest.mark.parametrize("decode", [False, True])
def test_oom_on_a_state_that_cannot_run_twice_still_gives_memory_back(monkeypatch, decode):
    monkeypatch.setattr(state_iface, "pass_rewinds", lambda st, held, rows: False)
    monkeypatch.setattr(state_iface, "ring_rewinds", lambda st, held, rows: False)
    calls, ex = [], SimpleNamespace(state={})

    def run():
        calls.append("run")
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError) as e:
        batch_vram.retry_on_oom(run, [(ex, 8, 4)], lambda: calls.append("free"), rewind=(lambda: calls.append("rewind")) if decode else None)
    assert calls == ["run"] + ["rewind"] * decode + ["free"] and e.value.lost == [ex]