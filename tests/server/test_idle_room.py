# SPDX-License-Identifier: MIT
"""idle sessions leave a filling card: oldest first, only what the next prompt needs, copied before they go"""
import contextlib
import threading
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")                                        # an MLX venv has none: a module-level import error stops the whole run

from kyojin_core.engine import kv_budget  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import graph_spec  # noqa: E402

MIB = 1 << 20


def _ladder(free, kept, need, spare=()):
    """each session holds 100 bytes; -> (admitted, sessions left)"""
    ops, kept, left = kv_budget.NoRoom(0, 0), list(kept), [free]
    ops.free = ops.dev_free = lambda: left[0]
    ops.kept, ops.spare, ops.in_place = lambda: len(kept), lambda: list(spare), lambda: True

    def go(k):
        kept.remove(k)
        left[0] += 100

    def evict_one(spared):
        k = next((k for k in kept if k not in spared), None)
        return k is not None and (go(k) or True)
    ops.evict_one, ops.drop_kept = evict_one, lambda: [go(k) for k in list(kept)]
    return kv_budget.admit_ladder(need, need, need, 0, 0, 0, ops), kept


def test_a_new_conversation_takes_the_oldest_sessions_and_only_the_ones_it_needs():
    assert _ladder(50, "abcdef", 200) == (True, list("cdef"))                # it used to drop all six
    assert _ladder(250, "abcdef", 200) == (True, list("abcdef"))             # it fits: nobody waits for a copy that only makes its passes larger
    assert _ladder(0, "ab", 300) == (True, [])                               # alone it runs anyway


def _engine(sizes, free, room, fails=()):
    """the idle hook over fake sessions {sid: bytes}, oldest first"""
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    from kyojin_core.engine.prefix_cache import PrefixCache
    eng.prefix = PrefixCache(None, 0, 0)
    eng.sid, eng.stats, eng.disk = 0, {}, None
    eng.pool = NS(sess={0: {}, **{k: {} for k in sizes}})
    eng.pool.close = eng.pool.sess.pop
    eng.kept = [[k, list(range(2000))] for k in sizes]
    left = [free]
    eng.parked, eng._next_read = [], (room - 50, 50, 9000, 9000, 0) if room else None       # state + margin: `room` bytes in all
    eng._full_pass = lambda rows, most, room: 0
    eng._admit_room = lambda: left[0]
    eng._admit_flush = lambda: None
    eng._held_bytes = sizes.get

    def park(ent):
        if ent[0] in fails:
            return False
        eng.parked.append(ent[0])
        left[0] += sizes[ent[0]]
        return True
    eng._park_evicted = park
    return eng


@pytest.fixture(autouse=True)
def _accel(monkeypatch):
    import kyojin_core.server.batch_engine as BE
    monkeypatch.setattr(BE, "_rt", lambda: NS(beside=contextlib.nullcontext, accel=lambda: True, mem_info=lambda: (0, 24 << 30), empty_cache=lambda: None))


def _idle(eng):
    n = 0
    while eng._idle_room():
        n += 1
        assert n < 50
    return eng.parked, [e[0] for e in eng.kept]


def test_idle_parks_the_least_recently_used_until_the_next_prompt_fits():
    eng = _engine({1: 100, 2: 100, 3: 300, 4: 300}, free=50, room=240)
    assert _idle(eng) == ([1, 2], [3, 4]) and sorted(eng.pool.sess) == [0, 3, 4]
    assert _idle(eng) == ([1, 2], [3, 4])                                    # nothing more once it fits


def test_idle_never_takes_the_session_used_last_nor_one_in_use():
    assert _idle(_engine({1: 100, 2: 100}, free=0, room=101)) == ([], [1, 2])  # 1 alone would not make the room: it does not go for nothing
    eng = _engine({1: 100, 2: 100}, free=0, room=100)
    eng.pool.sess[7] = {}                                                    # a lane's session: not a kept one
    assert _idle(eng) == ([1], [2]) and 7 in eng.pool.sess


def test_a_failed_copy_keeps_the_session_and_ends_the_idle_pass():
    eng = _engine({1: 100, 2: 100, 3: 100}, free=0, room=200, fails=(1,))
    assert _idle(eng) == ([], [1, 2, 3]) and 1 in eng.pool.sess and eng._next_read is None


def test_idle_takes_nothing_when_the_last_request_continued_a_conversation():
    assert _idle(_engine({1: 100, 2: 100}, free=0, room=0)) == ([], [1, 2])


def _reading(eng, pos, n=1000, nxt=None):
    eng.pool.sess[9] = {"pos": pos}
    eng._tick_room = eng._admit_room()
    lane = NS(sid=9, nxt=nxt, s=NS(ids=[0] * n))
    eng._lanes, eng.log = lambda: (lane,), lambda *_: None
    return lane


def test_room_is_made_while_a_lone_prompt_is_read_and_never_beside_a_decoder():
    eng = _engine({1: 100, 2: 100, 3: 100, 4: 100}, free=0, room=150)
    eng._next_read = (*eng._next_read[:4], 100)                              # the marks of the prompt being read are still to come
    _reading(eng, pos=100)
    eng._room_beside()
    assert eng.parked == [1]                                                 # one session per pass
    for _ in range(9):
        eng._tick_room = eng._admit_room()
        eng._room_beside()
    assert eng.parked == [1, 2, 3] and [e[0] for e in eng.kept] == [4]
    eng = _engine({1: 100, 2: 100}, free=0, room=100)
    lane, dec = _reading(eng, pos=100), NS(sid=8, nxt=5, s=NS(ids=[0]))
    for lanes in ((dec,), (lane, dec), (lane, lane), ()):
        eng._lanes = lambda: lanes
        eng._room_beside()
    assert not eng.parked
    eng._lanes = lambda: (lane,)
    eng._park_evicted = lambda ent: 1 / 0
    eng._room_beside()                                                       # an error there is not the request's
    assert [e[0] for e in eng.kept] == [1, 2] and eng._next_read is None


def test_the_session_used_before_the_one_being_read_stays_until_half_of_it_is_read():
    eng = _engine({1: 100}, free=0, room=100)
    _reading(eng, pos=400)
    eng._room_beside()
    assert not eng.parked
    _reading(eng, pos=500)
    eng._room_beside()
    assert eng.parked == [1]


def test_the_pass_size_asked_for_is_the_one_the_kept_sessions_can_make_room_for():
    eng = _engine({1: 100, 2: 100, 3: 100}, free=100, room=100)
    eng._full_pass = lambda rows, most, room: 200 if room >= 200 else 80     # large passes with 200 free beside the state (50), else smaller ones
    assert _idle(eng) == ([1, 2], [3])
    eng = _engine({1: 100, 2: 100}, free=30, room=100)
    eng._full_pass = lambda rows, most, room: 200 if room >= 200 else 80
    assert _idle(eng) == ([1], [2])                                          # 30 + 100 < 250: the smaller pass is what one session makes room for


def test_a_copy_that_raises_or_is_refused_is_told_from_one_that_is_held():
    eng = _engine({1: 100}, free=0, room=0)
    del eng._park_evicted
    eng.log, eng.headroom, ids = (lambda *_: None), None, list(range(2000))

    def boom(*a, **k):
        raise RuntimeError("host out of memory")
    eng.park = NS(save=boom, peek=lambda ids: 0, covers=lambda ids: False)        # the host holds none of these rows
    assert eng._park_evicted([1, ids]) is False
    eng.park = NS(save=lambda *a, **k: False, peek=lambda ids: 0, covers=lambda ids: False)      # over the host budget
    assert eng._park_evicted([1, ids]) is False
    eng.park = NS(save=lambda *a, **k: False, peek=lambda ids: 0, covers=lambda ids: True)       # a longer copy already serves it
    assert eng._park_evicted([1, ids]) is True
    assert eng._park_evicted([1, ids[:300]]) is True                         # read again faster than copied


def test_the_serving_loop_makes_room_with_its_lock_free_and_stops_for_a_request(monkeypatch):
    import kyojin_core.server.engine as SE
    from kyojin_core.server.engine import Engine
    monkeypatch.setattr(SE, "IDLE_BEAT_S", 0.01)
    monkeypatch.setattr(SE, "QUIET_S", 0.05)
    eng = Engine.__new__(Engine)
    eng.cv, eng.q, eng.ctl, eng._stop, eng.idle_warm, eng.disk, eng.log = threading.Condition(), [], [], False, None, None, print
    calls = []

    def room():
        assert eng.cv.acquire(blocking=False)                                # a request can be queued meanwhile
        eng.cv.release()
        calls.append(1)
        if len(calls) == 2:
            eng.q.append(NS(t_submit=0.0))
        return True
    eng._idle_room = room
    with eng.cv:
        eng._wait_work()
    assert len(calls) == 2
    calls.clear(), eng.q.clear()
    monkeypatch.setattr(SE, "QUIET_S", 30.0)
    beats = iter(range(3))
    monkeypatch.setattr(SE.gemm_idle, "idle_wait", lambda *a: next(beats) == 2 and eng.q.append(NS(t_submit=0.0)))
    with eng.cv:
        eng._wait_work()                                                     # the next client is there before the quiet time is over
    assert not calls


@pytest.mark.parametrize("rows", [8216, 31811, 60000])
def test_full_pass_free_is_where_the_plan_stops_growing(monkeypatch, rows):
    monkeypatch.setattr(graph_spec, "_caps_of", lambda be: (NS(prefill_rows=0), True))
    monkeypatch.setattr(graph_spec, "_rt", lambda: NS(mem_info=lambda: (0, 24 << 30)))
    monkeypatch.setattr(graph_spec, "alloc_free_bytes", lambda: 0)
    need = graph_spec.full_pass_free(None, rows, rows, 24 << 30)
    monkeypatch.setattr(graph_spec, "alloc_free_bytes", lambda: need)
    full = graph_spec.solo_prefill_chunk(None, rows, rows)
    assert full >= 8192 and 0 < need < 24 << 30
    monkeypatch.setattr(graph_spec, "alloc_free_bytes", lambda: need - 32 * MIB)
    assert graph_spec.solo_prefill_chunk(None, rows, rows) < full
    if rows > 8192:                                                          # passes that stop at a mark every 4096 rows need less
        assert graph_spec.full_pass_free(None, rows, 4096, 24 << 30) < need


@pytest.mark.parametrize("copies_fail", [0, 1, 99])
def test_a_pass_out_of_memory_beside_a_copy_frees_each_session_once(copies_fail):
    """the copy of the oldest session was made (or ran out of memory) beside a read, then a mixed pass runs out of memory and everything kept goes:
    no session is closed twice, the one being copied is copied once or dropped cleanly, and nothing is left to make room with"""
    eng = _engine({1: 100, 2: 100}, free=0, room=100)
    del eng._park_evicted                                                    # the real one, over a park that may refuse memory
    copied, closed, fails = [], [], [copies_fail]
    close = eng.pool.close
    eng.pool.close = lambda sid: (closed.append(sid), close(sid))
    by_sess = {id(v): k for k, v in eng.pool.sess.items()}

    def save(sess, ids, coming, keep, least, most=None):
        if fails[0]:
            fails[0] -= 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 34.00 MiB")
        copied.append(by_sess[id(sess)])
        return True
    eng.park = NS(save=save, peek=lambda ids: 0, covers=lambda ids: False)
    eng.headroom, eng.cur, eng.act, eng.log = None, None, {}, lambda *_: None
    eng._clear_batch_graphs = eng._free_spec_graphs = eng._drop_idle_solo = eng._drop_work = eng._empty_cache = lambda: None

    assert eng._make_room() is not bool(copies_fail)
    assert [e[0] for e in eng.kept] == ([1, 2] if copies_fail else [2])      # a failed copy keeps its session
    eng._free_for_retry()                                                    # the mixed pass ran out of memory
    assert closed == [1, 2] and not eng.kept and sorted(eng.pool.sess) == [0]
    assert copied == ([] if copies_fail == 99 else [1, 2])
    assert not eng._make_room() and closed == [1, 2]


def _cut_engine(monkeypatch, sizes, free, fails=()):
    """the row cap over fake sessions: a pass of n rows needs the margin and n * 100 bytes"""
    import kyojin_core.server.batch_engine as BE
    eng = _engine(sizes, free=free, room=0, fails=fails)
    eng._row_bytes, eng._step_base, eng._mark_dead = 100, 0, lambda: None
    eng.cur, eng.act = None, {}
    monkeypatch.setattr(BE._vram, "VRAM_ROW_MARGIN_BYTES", 1000)
    monkeypatch.setattr(BE._vram, "vram_row_cap", lambda rows, n_dec, per, **k: (rows, False) if eng._admit_room() >= 1000 + (rows + n_dec) * per
                        else (16, True))
    monkeypatch.setattr(BE, "_rt", lambda: NS(accel=lambda: True, mem_info=lambda: (eng._admit_room(), 24 << 30)))
    return eng


def test_a_pass_the_card_would_cut_takes_the_oldest_kept_sessions_it_needs(monkeypatch):
    eng = _cut_engine(monkeypatch, {1: 300, 2: 300, 3: 300}, free=1600)
    assert eng._vram_rows(10) == 10                                          # short by 400: the two oldest
    assert eng.parked == [1, 2] and [e[0] for e in eng.kept] == [3] and eng.stats["pass_room_park"] == 2
    assert eng._vram_rows(10) == 10 and eng.parked == [1, 2]                 # it fits now


def test_a_cut_pass_takes_nothing_when_the_kept_sessions_cannot_make_its_room(monkeypatch):
    eng = _cut_engine(monkeypatch, {1: 100, 2: 100}, free=1000)
    assert eng._vram_rows(10) == 16 and eng.parked == []


def test_a_cut_pass_keeps_a_session_whose_copy_fails(monkeypatch):
    eng = _cut_engine(monkeypatch, {1: 500, 2: 500}, free=1600, fails=(1,))
    assert eng._vram_rows(10) == 16 and eng.parked == [] and [e[0] for e in eng.kept] == [1, 2]


def test_a_cut_pass_releases_the_idle_single_session_before_any_kept_one(monkeypatch):
    eng = _cut_engine(monkeypatch, {1: 300, 2: 300}, free=1600)
    eng.pool.sess[0] = {"pos": 160}                                          # the warm-up's: no conversation, no copy to make
    eng._held_bytes = {0: 500, 1: 300, 2: 300}.get
    room = eng._admit_room

    def reset():
        eng.pool.sess[0] = {"pos": 0}
        monkeypatch.setattr(eng, "_admit_room", lambda: room() + 500)
    eng._reset_session = reset
    assert eng._vram_rows(10) == 10 and eng.parked == [] and eng.stats["pass_room_solo"] == 1


def test_a_cut_pass_leaves_the_single_session_a_request_runs_on(monkeypatch):
    eng = _cut_engine(monkeypatch, {}, free=1600)
    eng.pool.sess[0], eng._lanes_set = {"pos": 160}, {0: None}
    eng._held_bytes = {0: 500}.get
    eng._reset_session = lambda: pytest.fail("in use")
    assert eng._vram_rows(10) == 16
