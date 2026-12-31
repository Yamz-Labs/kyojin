# SPDX-License-Identifier: MIT
"""a full card gives back what is only kept (kept sessions to host RAM, captured speculative graphs) before it cuts a prompt pass, refuses a
drafter or fails an admission: fake device, fake sessions, the real row cap and draft-room arithmetic"""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("torch")                                        # an MLX venv has none: a module-level import error stops the whole run

from kyojin_core.engine.prefix_cache import PrefixCache  # noqa: E402
from kyojin_core.server import batch_engine as BE  # noqa: E402
from kyojin_core.server import batch_vram as V  # noqa: E402

MiB, GiB = 1 << 20, 1 << 30
MARGIN = V.VRAM_ROW_MARGIN_BYTES


class Card:
    """free bytes of the device; `shared`: the device's memory is the host's RAM, `host` = what the system still has available"""

    def __init__(self, monkeypatch, free, shared=False, host=None, cached=0):
        self.free, self.shared, self.host, self.cached = int(free), shared, host, int(cached)
        rt = NS(accel=lambda: True, mem_info=lambda *a: (self.free, 24 * GiB), cache_bytes=lambda *a: self.cached, shares_host_memory=lambda *a: shared,
                empty_cache=lambda: None)
        monkeypatch.setattr(BE, "_rt", lambda: rt)
        monkeypatch.setattr(V, "_rt", lambda: rt)


def _engine(card, sizes, park_fails=()):
    """sessions {sid: bytes}, oldest first; a park moves its bytes off the card (on shared memory: into the RAM the host loses)"""
    eng = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    eng.prefix = PrefixCache(None, 0, 0)
    eng.sid, eng.cur, eng._lanes_set, eng.stats, eng.disk = 0, None, {}, {}, None
    eng.pool = NS(sess={0: {}, **{k: {} for k in sizes}})
    eng.pool.close = eng.pool.sess.pop
    eng.kept = [[k, list(range(2000))] for k in sizes]
    eng.parked, eng.logged, eng.dropped = [], [], []
    eng._row_bytes, eng._step_base = MiB, 0
    eng._held_bytes = sizes.get
    eng._admit_flush = lambda short=0: None                             # the gated flush: what grew too little stays in the cache

    def empty():
        card.free, card.cached = card.free + card.cached, 0
    eng._empty_cache = empty
    eng._mark_dead = eng._reclaim_dead = lambda: None
    eng._droppable_spec_graphs = lambda s: False
    eng.log = eng.logged.append
    eng._host_mem_info = lambda: (card.free if card.host is None else card.host, 24 * GiB if card.shared else 128 * GiB)

    def park(ent):
        if ent[0] in park_fails:
            return False
        eng.parked.append(ent[0])
        card.free += sizes[ent[0]]
        if card.host is not None:
            card.host -= sizes[ent[0]]
        return True
    eng._park_evicted = park
    return eng


def _graphs(eng, card, size):
    """captured speculative graphs of `size` bytes, droppable once"""
    held = [size]

    def drop(s):
        eng.dropped.append("graphs")
        card.free += held.pop()
    eng._droppable_spec_graphs = lambda s: bool(held)
    eng._drop_spec_for_admit = drop


# ---------------------------------------------------------------- prompt passes
def test_a_hard_cut_pass_takes_kept_sessions_that_hold_less_than_it_lacks(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB)
    eng = _engine(card, {k: 200 * MiB for k in (1, 2, 3, 4)})
    assert eng._vram_rows(2048) == 810                                  # short by 2 GiB, they hold 800 MiB: 128 rows a pass became 810
    assert eng.parked == [1, 2, 3, 4] and eng.stats["pass_room_park"] == 4
    assert not eng.dropped and not eng.logged


def test_a_mild_cut_takes_nothing_it_cannot_complete(monkeypatch):
    card = Card(monkeypatch, MARGIN + 600 * MiB)
    eng = _engine(card, {1: 400 * MiB, 2: 400 * MiB})
    _graphs(eng, card, GiB)
    assert eng._vram_rows(2048) == 600                                  # 600 rows a pass is no crawl: nothing goes for nothing
    assert not eng.parked and not eng.dropped and eng.stats["prefill_vram_capped"] == 1 and not eng.logged


def test_a_hard_cut_pass_drops_the_captured_graphs_and_then_parks(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB)
    eng = _engine(card, {1: 100 * MiB})                                 # 100 MiB do not make a 128-row pass twice as wide
    _graphs(eng, card, 1000 * MiB)
    assert eng._vram_rows(1024) == 1024
    assert eng.dropped == ["graphs"] and eng.parked == [1] and eng.stats["pass_room_drop_spec"] == 1


def test_the_graphs_stay_when_kept_sessions_make_the_room(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB)
    eng = _engine(card, {1: 600 * MiB, 2: 600 * MiB})
    _graphs(eng, card, GiB)
    assert eng._vram_rows(1024) == 1024 and eng.parked == [1, 2] and not eng.dropped


def test_a_pass_still_hard_cut_is_logged_once(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB)
    eng = _engine(card, {})
    assert eng._vram_rows(2048) == 128 and eng._vram_rows(2048) == 128
    assert len(eng.logged) == 1 and "cut to 128 of 2048 rows" in eng.logged[0] and eng.stats["pass_cut_hard"] == 2


@pytest.mark.parametrize("need, parked", [(500 * MiB, [1, 2]), (10 * GiB, [])])
def test_a_lone_prompt_takes_the_room_of_kept_sessions_that_keeps_it_one_pass(monkeypatch, need, parked):
    """the plan reads it in one pass from `need` free bytes: kept sessions go when that reaches it, none when it cannot"""
    card = Card(monkeypatch, 10 * MiB)
    eng = _engine(card, {1: 400 * MiB, 2: 400 * MiB})
    eng._full_pass = lambda rows, most, room: need
    eng._read_room(4258, 0)
    assert eng.parked == parked


@pytest.mark.parametrize("host, parked", [(10 * MiB, []), (20 * GiB, [1, 2])])
def test_shared_memory_lone_prompt_parks_only_when_a_host_copy_gains(monkeypatch, host, parked):
    """the host's free RAM bounds the device: a copy takes of the same RAM what leaves the device, so nothing goes for the read"""
    card = Card(monkeypatch, 10 * MiB, shared=True, host=host)
    eng = _engine(card, {1: 400 * MiB, 2: 400 * MiB})
    eng._full_pass = lambda rows, most, room: 500 * MiB
    eng._read_room(4258, 0)
    assert eng.parked == parked


def test_shared_memory_parks_nothing_when_a_host_copy_gains_nothing(monkeypatch):
    """the host's free RAM bounds the device (ROCm on an APU): a copy takes of the same RAM what leaves the device"""
    card = Card(monkeypatch, MARGIN + 10 * MiB, shared=True, host=MARGIN + 10 * MiB)
    eng = _engine(card, {k: 200 * MiB for k in (1, 2, 3, 4)})
    assert eng._vram_rows(4096) < 512 and not eng.parked


def test_shared_memory_parks_when_the_device_side_is_what_binds(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB, shared=True, host=20 * GiB)
    eng = _engine(card, {k: 400 * MiB for k in (1, 2, 3, 4)})
    assert eng._vram_rows(4096) == 805 and eng.parked == [1, 2, 3, 4]   # half of 1610 MiB above the margin


def test_a_hard_cut_pass_empties_the_cache_the_gated_flush_kept(monkeypatch):
    card = Card(monkeypatch, MARGIN + 10 * MiB)
    card.cached = GiB
    eng = _engine(card, {1: 200 * MiB})
    _graphs(eng, card, GiB)
    assert eng._vram_rows(1024) == 1024 and card.cached == 0 and not eng.parked and not eng.dropped


# ---------------------------------------------------------------- drafters
def _drafting(monkeypatch, free, sizes, **kw):
    """one live lane; a verify row needs the margin and DraftRoom's prior"""
    card = Card(monkeypatch, free)
    eng = _engine(card, sizes, **kw)
    eng._lanes_set = {9: NS(sid=9)}                                     # `act`
    eng._lanes = lambda: ()
    eng._free_spec_graphs = lambda: eng.dropped.append("graphs")
    return card, eng


ROW = V.DraftRoom.ROW_PRIOR


def test_a_drafter_takes_the_oldest_kept_sessions_it_needs(monkeypatch):
    _, eng = _drafting(monkeypatch, MARGIN - 100 * MiB, {k: 80 * MiB for k in (1, 2, 3)})
    assert eng._drafter_room()
    assert eng.parked == [1, 2] and [e[0] for e in eng.kept] == [3] and eng.stats["drafter_room_park"] == 2 and eng.dropped == ["graphs"]


def test_a_drafter_is_refused_without_a_park_when_the_kept_sessions_are_too_small(monkeypatch):
    _, eng = _drafting(monkeypatch, MARGIN - 500 * MiB, {1: 80 * MiB, 2: 80 * MiB})
    assert not eng._drafter_room() and not eng.parked


def test_a_drafter_never_takes_the_session_it_is_read_from(monkeypatch):
    _, eng = _drafting(monkeypatch, MARGIN - 100 * MiB, {k: 80 * MiB for k in (1, 2, 3)})
    assert eng._drafter_room(spare={1, None}) and eng.parked == [2, 3]
    _, eng = _drafting(monkeypatch, MARGIN - 100 * MiB, {1: 80 * MiB, 2: 80 * MiB})
    assert not eng._drafter_room(spare={1}) and not eng.parked


def test_a_drafter_is_refused_when_no_copy_can_be_made(monkeypatch):
    _, eng = _drafting(monkeypatch, MARGIN - 100 * MiB, {1: 80 * MiB, 2: 80 * MiB}, park_fails=(1, 2))
    assert not eng._drafter_room() and [e[0] for e in eng.kept] == [1, 2]


# ---------------------------------------------------------------- admission: the copy of the conversation the single session holds
def _copying(monkeypatch, free, sizes, **kw):
    """the single session holds 2000 rows of 1 MiB (capacity 4000); a copy of its first 1000 rows needs 1000 MiB and the margin"""
    card = Card(monkeypatch, free)
    eng = _engine(card, sizes, **kw)
    eng._held = lambda sid: ((MiB, 4000, 0), (0.0, 0), (0.0, 0, 0), 0, (0, 0, {}))
    return eng


def test_a_copy_that_fits_takes_nothing(monkeypatch):
    eng = _copying(monkeypatch, MARGIN + 1000 * MiB, {1: 200 * MiB})
    assert eng._copy_room(0, 1000) and not eng.parked


def test_a_copy_takes_the_oldest_kept_sessions_it_needs(monkeypatch):
    eng = _copying(monkeypatch, MARGIN + 700 * MiB, {k: 200 * MiB for k in (1, 2, 3)})
    assert eng._copy_room(0, 1000) and eng.parked == [1, 2] and eng.stats["copy_room_park"] == 2


def test_a_copy_spares_its_source_and_the_session_it_goes_into(monkeypatch):
    eng = _copying(monkeypatch, MARGIN + 800 * MiB, {k: 200 * MiB for k in (1, 2, 3)})
    assert eng._copy_room(1, 1000, spare=2) and eng.parked == [3]       # 1 is the source, 2 the destination


def test_a_copy_the_kept_sessions_cannot_make_room_for_parks_none(monkeypatch):
    eng = _copying(monkeypatch, MARGIN, {1: 200 * MiB, 2: 200 * MiB})
    assert not eng._copy_room(0, 1000) and not eng.parked


def test_a_held_conversation_with_no_room_for_its_copy_goes_to_host_ram(monkeypatch):
    """no device copy (it ran out of memory inside the admission): the park gets the single session's state as it is"""
    from kyojin_core.server import batch_slots as BS
    eng = _copying(monkeypatch, MARGIN, {1: 200 * MiB})
    eng.kept.append([0, list(range(2000))])
    eng.pool.max_sessions, saved = 8, []
    eng.park = NS(save=lambda sess, ids, coming, keep, least: saved.append((sess is eng.pool.sess[0], len(ids))) or True)
    eng._reserved = lambda fn: fn()
    eng._open_session = lambda: pytest.fail("copied on a full card")
    monkeypatch.setattr(BS.sched, "pc_keep", lambda: 8)
    assert eng._park_held([7] * 300) is None and saved == [(True, 2000)] and not eng.parked


# ---------------------------------------------------------------- captured graphs: one drop per caller and lane set
def test_a_queued_request_and_a_cut_pass_do_not_erase_each_others_graph_drop():
    """12 clients on 10 slots, passes still cut: admission asks for the queued request at the head, the pass for itself, tick after tick, and a
    drafted round captures the graphs again in between"""
    eng = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    eng._flying, eng._spec_idle, eng._bs = None, False, None
    eng._lanes_set = {k: NS(sid=k) for k in range(1, 11)}
    eng._mark_dead = eng._reclaim_dead = lambda: None
    eng._abk = {16: {"vg": {}, "bd": None}}
    head, drops = object(), []

    def ticks(n):
        for _ in range(n):
            for who in (head, None):
                eng._abk[16]["vg"][(1, 2)] = "graph"                     # captured again by a drafted round
                if eng._droppable_spec_graphs(who):
                    eng._drop_spec_for_admit(who)
                    drops.append("queued" if who is head else "pass")

    ticks(5)
    assert drops == ["queued", "pass"]
    del eng._lanes_set[10]                                              # another lane set: each may drop once more
    ticks(5)
    assert drops == ["queued", "pass", "queued", "pass"]


# ---------------------------------------------------------------- the idle single session: its conversation to host RAM, then it closes
def _solo(eng, card, sizes, size=800 * MiB):
    """the single session (sid 0) idle and holding a conversation of `size` bytes, kept as such; its park frees nothing until it closes"""
    sizes[0] = size
    eng.pool.sess[0] = {"pos": 2000}
    eng.kept.append([0, list(range(2000))])
    park = eng._park_evicted

    def parked(ent):
        if ent[0] != 0:
            return park(ent)
        eng.parked.append(0)
        return True

    def reset():
        eng.kept = [e for e in eng.kept if e[0] != 0]
        eng.pool.sess[0] = {}
        eng.closed = True
        card.free += sizes[0]
    eng._park_evicted, eng._reset_session, eng.closed = parked, reset, False


def test_a_mildly_cut_pass_takes_the_idle_single_session_and_keeps_its_conversation(monkeypatch):
    card, sizes = Card(monkeypatch, MARGIN + 600 * MiB), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    _graphs(eng, card, GiB)
    assert eng._vram_rows(2048) == 1400                                # still cut, but no crawl: the graphs stay
    assert eng.parked == [0] and eng.closed and not eng.kept and not eng.dropped
    assert eng.stats["pass_room_solo"] == 1 and eng.stats["room_freed_solo_mib"] == 800


def test_the_single_session_goes_before_the_kept_ones(monkeypatch):
    card, sizes = Card(monkeypatch, MARGIN + 600 * MiB), {1: 900 * MiB, 2: 900 * MiB}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    assert eng._vram_rows(2048) == 2048 and eng.parked == [0, 1]
    assert eng.stats["room_freed_kept_mib"] == 900


def test_the_single_session_stays_without_a_host_copy(monkeypatch):
    card, sizes = Card(monkeypatch, MARGIN + 600 * MiB), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    eng._park_evicted = lambda ent: False
    assert eng._vram_rows(2048) == 600 and not eng.closed and eng.kept[0][0] == 0


def test_shared_memory_keeps_the_single_session_when_its_copy_gains_nothing(monkeypatch):
    card, sizes = Card(monkeypatch, MARGIN + 10 * MiB, shared=True, host=MARGIN + 10 * MiB), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    eng._vram_rows(4096)
    assert not eng.parked and not eng.closed


@pytest.mark.parametrize("who", ["a lane reads it", "the caller reads it"])
def test_a_single_session_in_use_stays(monkeypatch, who):
    card, sizes = Card(monkeypatch, MARGIN), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    spare = ()
    if who == "a lane reads it":
        eng._lanes_set = {0: NS(sid=0)}
    else:
        spare = {0}
    assert not eng.ensure_device_room(lambda: False, "copy", spare=spare) and not eng.parked and not eng.closed


def test_a_drafter_is_given_the_room_of_the_idle_single_session(monkeypatch):
    card, eng = _drafting(monkeypatch, MARGIN - 100 * MiB, {1: 80 * MiB})
    sizes = {1: 80 * MiB}
    eng._held_bytes = sizes.get
    _solo(eng, card, sizes, size=300 * MiB)
    assert eng._drafter_room() and eng.parked == [0] and [e[0] for e in eng.kept] == [1]


def test_a_round_under_the_admission_margin_takes_the_idle_single_session(monkeypatch):
    card, sizes = Card(monkeypatch, 100 * MiB), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes, size=3 * GiB)
    eng._lanes_set = {9: NS(sid=9, nxt=None)}
    eng.pool.be = NS()
    monkeypatch.setattr(BE, "prefill_budget", lambda be: 512)
    eng._vram_room()
    assert eng.parked == [0] and eng.closed and eng.stats["round_room_solo"] == 1


@pytest.mark.parametrize("why", ["the host has no budget", "the copy gains nothing"])
def test_a_refused_copy_of_the_single_session_is_not_tried_again_every_round(monkeypatch, why):
    """rounds and mildly cut passes under the margin, a host that takes no copy: one try, then the allocator cache is left alone until a request
    ends or the session moves"""
    card, sizes = Card(monkeypatch, MARGIN + 1600 * MiB, shared=True, host=20 * GiB), {}
    eng = _engine(card, sizes)
    _solo(eng, card, sizes)
    tries, emptied = [], []
    eng._park_evicted = lambda ent: tries.append(ent[0])                # None: refused
    if why == "the copy gains nothing":
        eng._copy_gain = lambda got: tries.append(0) or 0
    eng._empty_cache = lambda: emptied.append(1)                       # rounds fill the cache again: it never reads empty
    card.cached = 64 * MiB
    eng._lanes_set = {9: NS(sid=9, nxt=None)}
    eng.pool.be = NS()
    monkeypatch.setattr(BE, "prefill_budget", lambda be: 512)
    monkeypatch.setattr(BE.kv_budget, "admit_margin", lambda *a: 4 * GiB)

    def rounds():
        for _ in range(5):
            eng._vram_room()
            assert 512 < eng._vram_rows(2048) < 2048                   # cut, but not hard: a hard cut empties the cache by itself
        return len(tries), len(emptied)
    assert rounds() == (1, 1) and not eng.closed and eng.kept[0][0] == 0
    eng.pool.sess[0]["pos"] += 1                                       # its next turn ran
    assert rounds() == (2, 2)
    base = next(c for c in BE.BatchGraphEngine.__mro__[1:] if "_finish" in vars(c))
    monkeypatch.setattr(base, "_finish", lambda self, s, reason, extra=None: None)
    eng.q, eng._oom_extra = [], 0
    eng._finish(NS(admit_sid=None), "stop")                            # a request ended: its memory may make the copy possible
    assert rounds() == (3, 3)
