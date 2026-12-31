# SPDX-License-Identifier: MIT
"""A request refused for device memory is not asked again at every step: no ladder walk and no allocator flush until something it depends on moved."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import kv_budget

MIB = kv_budget.MIB


def test_hold_stands_until_key_memory_or_time_moves():
    h = kv_budget.RefusalHold()
    assert not h.holds("a", 0, 0.0)
    h.refused("a", 1000 * MIB, 0.0)
    assert h.holds("a", 1000 * MIB, 0.4)
    assert not h.holds("a", 1000 * MIB + 1, 0.4)
    assert not h.holds("b", 1000 * MIB, 0.4)
    assert not h.holds("a", 1000 * MIB, h.FIRST)


def test_backoff_doubles_to_the_cap_and_keeps_the_most_memory_seen():
    h = kv_budget.RefusalHold()
    now = 0.0
    for want in (0.5, 1.0, 2.0, 2.0):
        h.refused("a", 500 * MIB, now)
        assert h.holds("a", 500 * MIB, now + want - 0.01) and not h.holds("a", 500 * MIB, now + want)
        now += want
    h.refused("a", 100 * MIB, now)                                     # a dip does not make the way back up look like freed memory
    assert h.holds("a", 500 * MIB, now + 0.1)


def test_hold_is_bounded():
    h = kv_budget.RefusalHold()
    for i in range(3 * h.KEEP):
        h.refused(i, 0, 0.0)
    assert len(h.seen) == h.KEEP


def test_engine_walks_the_ladder_once_per_change(monkeypatch):
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE

    clock, free, walks, flushes = [0.0], [1000 * MIB], [], []
    monkeypatch.setattr(BE, "time", NS(monotonic=lambda: clock[0]))
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True, mem_info=lambda: (free[0], 24 << 30)))
    monkeypatch.setattr(BE._vram, "dev_free_bytes", lambda unified, fn=None: free[0])
    monkeypatch.setattr(BE._vram, "cached_bytes", lambda: 0)
    monkeypatch.setattr(kv_budget, "admit_unmeasured", lambda *a, **kw: None)

    def refuse(*a, ops=None, **kw):
        walks.append(1)
        ops.flush()
        return False

    monkeypatch.setattr(kv_budget, "admit_bytes", refuse)

    eng = object.__new__(BE.BatchGraphEngine)
    eng.pool = NS(dev="cpu", max_sessions=4, spec_head=None, be=None, sess={1: {"pos": 4}, 2: {"pos": 4}})
    eng.prefix = NS(resident=[], ranked=lambda *a: [])
    eng.nslots, eng.ctx, eng.sid, eng.cur, eng.q, eng.stats = 4, 4096, None, None, [], {}
    eng._oom_hold = eng._oom_extra = 0
    eng._no_evict = False
    eng._kv_per, eng._kv_fixed, eng._dr_kv_per, eng._kv_win, eng._mark_cost = 1.0, 0, 0.0, (0.0, 0), (0, {})
    eng._row_bytes = eng._step_base = 0.0
    eng.act = {sid: NS(sid=sid, dr=None, s=NS(ids=[0] * 4, max_new=8)) for sid in (1, 2)}
    eng._admit_horizon = lambda: 512
    eng._host_mem_info = lambda: None
    walked = []
    eng._held = lambda sid: walked.append(sid) or ((1, 8, 0), (0.0, 0), (0.0, 0, 0), 0, (0, 0, {}))
    eng._droppable_spec_graphs = lambda s: False
    eng._admit_flush = lambda: flushes.append(1)
    s = NS(ids=[1, 2, 3], max_new=8)

    for _ in range(300):                                               # decode steps inside the first backoff
        assert not eng._vram_admits(s)
        clock[0] += 0.001
    assert len(walks) == len(flushes) == 1 and walked == [1, 2]        # the held steps size no session either
    assert eng.stats["admit_vram_hold"] == 1 and eng.stats["admit_vram_wait"] == 299

    def asked_again():
        n = len(walks)
        assert not eng._vram_admits(s)
        return len(walks) == n + 1

    free[0] += 1
    assert asked_again()
    del eng.act[2]                                                     # a lane finished
    assert asked_again()
    eng.kept = [(2, [])]                                               # its session is kept now
    assert asked_again()
    eng.pool.sess[1]["pos"] = 1                                        # a lane's read state changed
    assert asked_again()
    assert not asked_again()
    clock[0] += kv_budget.RefusalHold.MAX
    assert asked_again()
    eng.act.clear()                                                    # alone: never held back
    assert asked_again() and asked_again()
