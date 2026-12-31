# SPDX-License-Identifier: MIT
"""engine.PrefixCache resident tier: sessions an engine keeps live after their request (BatchGraphEngine.kept), ranked by common prefix."""
from kyojin_core.engine.prefix_cache import PrefixCache, common_prefix


def test_common_prefix_any_length_and_kind():
    a = list(range(5000))
    assert common_prefix(a, a[:4097] + [-1]) == 4097 and common_prefix(a, a) == 5000 and common_prefix([], a) == 0
    assert common_prefix(tuple(a[:2000]), a) == 2000                   # a tuple against a list: the slice test fails, the scan still counts


def test_keep_caps_oldest_first_and_spares():
    pc = PrefixCache(None, 0, 0)
    assert pc.keep("a", [1, 2], 2) == [] and pc.keep("b", [1, 3], 2) == []
    assert pc.keep("c", [4], 2) == [["a", [1, 2]]] and [e[0] for e in pc.resident] == ["b", "c"]
    assert pc.keep("d", [5], 2, spare=("b",)) == [["c", [4]]]           # b spared: the next oldest goes
    assert pc.victim(("b", "d")) is None and pc.victim(("b",)) == ["d", [5]]
    pc.forget("b")
    assert pc.resident == [["d", [5]]] and pc.entries == {}               # the snapshot tier is untouched


def test_ranked_longest_first_prefer_on_ties_and_floors():
    pc = PrefixCache(None, 0, 0)
    ids = list(range(20))
    pc.resident = [[1, ids[:10] + [99]], [2, ids[:10] + [98]], [3, ids[:12] + [97]], [4, ids[:3]]]
    assert [(n, e[0]) for n, e in pc.ranked(ids, 4)] == [(12, 3), (10, 1), (10, 2)]
    assert [(n, e[0]) for n, e in pc.ranked(ids, 4, prefer=2)] == [(12, 3), (10, 2), (10, 1)]
    assert [e[0] for _, e in pc.ranked(ids, 11, prefer=2, prefer_need=4)] == [3, 2]   # the preferred session has its own floor


def test_resident_head_reserve_spares_the_most_cloned_short_session():
    pc = PrefixCache(None, 0, 0)
    pc.keep("head", list(range(10)), 8)
    for i in range(7):
        pc.keep(i, list(range(100)), 8)
    assert pc.victim()[0] == "head"                                     # never cloned: plain oldest first
    pc.donors["head"] += 2
    assert pc.victim()[0] == 0 and pc.keep("new", list(range(100)), 8) == [[0, list(range(100))]]
    assert pc.victim(spare=tuple(e[0] for e in pc.resident if e[0] != "head"))[0] == "head"   # nothing else left
    pc.forget("head")
    assert "head" not in pc.donors
    small = PrefixCache(None, 0, 0)                                     # under 8 kept sessions there is no reserve
    small.keep("head", [1], 7), small.keep("b", list(range(100)), 7)
    small.donors["head"] += 9
    assert small.victim()[0] == "head"


def test_the_lone_session_takes_no_seat_of_the_batch(monkeypatch):
    """4 slots, the lone user's session kept: a burst of 4 keeps its 4 sessions, so the next one runs on the same set and its graphs"""
    from types import SimpleNamespace as NS

    from kyojin_core.server import batch_slots as B
    monkeypatch.setattr(B.sched, "pc_keep", lambda: 4)

    class Host(B.BatchSlotsMixin):
        def __init__(self):
            self.sid, self.prefix, self.closed = 1, PrefixCache(None, 0, 0), []
            self.pool = NS(spec_head=("head", ()), sess={k: {"pos": 2} for k in range(1, 7)})

        def _disk_save(self, sid):
            pass

        def _evict(self, ent):
            self.closed.append(ent[0])
    h = Host()
    for sid in (1, 2, 3, 4, 5):
        h._note_kept(sid, NS(ids=[sid], out=[0]))
    assert h.closed == [] and [e[0] for e in h.kept] == [1, 2, 3, 4, 5]
    h._note_kept(6, NS(ids=[6], out=[0]))
    assert h.closed == [2]                                             # a fifth session of the batch still pushes its oldest out
