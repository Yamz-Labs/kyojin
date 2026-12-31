# SPDX-License-Identifier: MIT
"""The one prefix policy (engine/prefix_cache): the decisions both engine families take on the same scripted events."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import kv_budget, sched
from kyojin_core.engine.prefix_cache import PrefixPolicy

A = list(range(600))
B = A[:500] + [-1] * 100                                             # shares 500 rows with A


def test_holding_same_events_grain_and_floor_are_the_only_difference():
    # a session that forks at any length (grain 1, floor KYOJIN_PC_MIN) / one that snapshots at chunk edges (grain = chunk)
    assert PrefixPolicy.wait_point(B, 0, A, 0, G=1, least=256) == 500
    assert PrefixPolicy.wait_point(B, 0, A, 0, G=128) == 384
    assert PrefixPolicy.wait_point(B, 0, A, 450, G=1, least=256) == 500 and PrefixPolicy.wait_point(B, 0, A, 450, G=128) == 0   # the leader is past its grid point
    assert PrefixPolicy.wait_point(B, 0, A, 500, G=1) == 0                        # the leader reached the point: nothing to wait for
    assert PrefixPolicy.wait_point(B, 500, A, 0, G=1) == 0                        # the follower already holds it
    assert PrefixPolicy.wait_point(B, 0, A, 0, G=1, least=501) == 0               # too short to be worth a wait


def test_leaders_and_want_points_agree_on_the_wait_point():
    lead, follow = NS(s=NS(ids=A), pos=0), NS(s=NS(ids=B), pos=0)
    assert sched.leaders([lead, follow], 128) == [lead]
    assert 384 in sched.want_points(A, 0, 128, 4096, [(B, 0)])


def test_admission_is_one_ladder_with_or_without_something_to_evict():
    ask = lambda need, free, running: kv_budget.admit_ladder(need, need, need, 0, 0, 0, kv_budget.NoRoom(free, running))
    assert ask(100, 100, 2) and not ask(101, 100, 2)                 # fits beside the running requests, or waits
    assert ask(101, 100, 0) and ask(1, -5, 0) and not ask(1, -5, 1)  # an idle engine admits its queue head


def test_reuse_order_of_one_event_alone_and_in_a_wave():
    from kyojin_core.engine.prefix_cache import Candidate as C, PrefixPolicy as P
    kept = [C("kept", 500, ["a"]), C("kept", 300, ["b"])]
    run = lambda share, n=1000, active=C("active", 700), rew=kept[0]: [
        (how, c.kind, c.tokens, least) for how, c, least in
        P.tries(n, kept, active, share=share, least=256, usable=lambda c: c.tokens, rewindable=lambda: rew)]
    assert run(False) == [("rewind", "kept", 500, 0)]                # a lone request: cut the best kept session back
    assert run(True) == [("fork", "active", 700, 501), ("fork", "kept", 500, 256), ("fork", "kept", 300, 256), ("rewind", "kept", 500, 0)]
    assert run(True, n=500, active=None)[0] == ("take", "kept", 500, 256)   # inside its own conversation: continued in place
    assert run(True, active=None, rew=None)[-2:] == [("fork", "active", 0, 500), ("rewind", "kept", 500, 0)]


def test_a_wave_starts_from_the_session_a_copy_reaches_furthest_with():
    """the last turn shares one token more with the prompt but its mark there was dropped (byte cap): a copy of it starts at the 4096 grid mark. The
    session that shares less and still holds its mark goes first, and a live one is compared with what a copy gives, not with the rows shared"""
    from kyojin_core.engine.prefix_cache import Candidate as C, PrefixPolicy as P
    turn, own = C("kept", 8198, ["turn"]), C("kept", 8197, ["own"])
    reach = {"turn": 4096, "own": 8197}
    usable = lambda c: reach[c.ref[0]]
    kept = P.by_reach([turn, own], usable)
    assert kept == [own, turn] and P.by_reach([turn, own], lambda c: None) == [turn, own]      # unknown: the rows shared
    first = lambda kept, active: next((how, c.tokens, least) for how, c, least in P.tries(
        8202, kept, active, share=True, least=256, usable=usable, rewindable=lambda: kept[0]))
    assert first(kept, None) == ("fork", 8197, 256)
    assert first([turn], C("active", 8197)) == ("fork", 8197, 4097)


def test_longest_prefers_the_first_listed_and_a_copy_is_saved_only_when_lost():
    from kyojin_core.engine.prefix_cache import Candidate as C, PrefixPolicy as P
    live, snap, deeper = C("live", 40), C("snap", 40), C("disk", 41)
    assert P.longest(None, live, snap) is live and P.longest(snap, deeper) is deeper and P.longest(None) is None
    held = list(range(100))
    assert P.save_first(held, held + [1], free=True) and not P.save_first(held, held + [1], free=False, mark=80, least=10)
    assert P.save_first(held, held[:50] + [-1], free=False, mark=80, least=10)
    assert P.held_mark(held, held[:80]) == 80 and P.held_mark(held, [-1] * 80) == 100


def test_reread_pays_only_on_measured_rates_and_a_long_enough_answer():
    pays = PrefixPolicy.reread_pays
    assert pays(1000, 500, 1000.0, 50.0, 25.0)                 # 1 s of reading against 10 s of decode saved
    assert not pays(100_000, 500, 1000.0, 50.0, 25.0)          # 100 s of reading
    assert not pays(1000, 500, None, 50.0, 25.0) and not pays(1000, 500, 1000.0, 25.0, 25.0)


def test_lone_floor_and_what_becomes_of_a_kept_session():
    floor = lambda **kw: PrefixPolicy.reuse_floor(lambda floor: 200 if floor else 500, **{"lone": True, "slots": 4, "drafts": True,
                                                                                          "kept_drafts": False, "least": 16, **kw})
    assert floor(lone=False) == 16 and floor(slots=1, drafts=False) == 16   # company / a slot that decodes plain anyway: any reuse
    assert floor() == 500 and floor(kept_drafts=True) == 200                # the single session drafts, a kept one would not: fraction only
    assert floor(drafts=False) == 200 and floor(drafts=None, slots=1) == 200

    def unasked():
        raise AssertionError("estimate not needed")
    may = PrefixPolicy.may_rewind
    assert may(unasked, 100, lone=False, single=False) and may(unasked, 100, lone=True, single=True)
    assert may(lambda: None, 100, lone=True, single=False) and may(lambda: 100, 100, lone=True, single=False)
    assert not may(lambda: 99, 100, lone=True, single=False)
    out = PrefixPolicy.outcome
    assert (out(100, 100), out(99, 100), out(0, 100), out(0, 0), out(0, 100, accept=True)) == ("take", "keep", "drop", "drop", "take")


def test_admission_before_the_measures_takes_one_unread_request_at_a_time():
    ask = kv_budget.admit_unmeasured
    assert ask(0, 0, 5, fresh=False) is True and ask(0, 0, 5, fresh=True) is False and ask(1, 0, 0, fresh=True) is False
    assert ask(1, 0, 0, fresh=False) is None and ask(1, 0, 5, fresh=True) is None


def test_marks_carried_due_and_evicted_last():
    from kyojin_core.engine.prefix_cache import PrefixPolicy as P, prefix_digests
    marks = [None, (A[:100], 1), (B[:550], 2), (A[:300], 3)]
    assert [m[1] for m in P.carried_marks(marks, A, 200)] == [1]
    assert [m[1] for m in P.carried_marks(marks, A, 600)] == [1, 3]      # B's mark left A's tokens at 500
    due = lambda cached, psnap=None, leads=None: P.standing_mark(A, (100, 400), cached, 400, psnap, leads)
    assert due(400) == (400, False, True) and due(400, psnap=(A[:400],)) == (0, False, True)
    assert due(100) == (100, True, False) and due(100, leads=[(A[:100],)]) == (0, False, False)
    assert due(99) == (0, False, False) and P.standing_mark(A, (), 0, 0, None, None) == (0, False, False)
    old, other = prefix_digests(A, [200])[0], prefix_digests(B[::-1], [200])[0]
    key = prefix_digests(A, [400])[0]
    assert P.evict_last(A[:400], key, [old, other], cut=False) == [old, other]
    assert P.evict_last(A[:400], key, [old, other], cut=True) == [other, key]


def test_a_next_turn_goes_on_in_its_own_session_and_a_shared_head_is_copied():
    from kyojin_core.engine.prefix_cache import Candidate as C, PrefixPolicy as P
    kept = [C("kept", 500, ["a"]), C("kept", 300, ["b"])]
    first = lambda asked, best=kept[0], usable=500, full=True: next(
        (how, c.tokens, least) for how, c, least in P.tries(1000, [best, kept[1]], None, share=True, least=256, usable=lambda c: usable,
                                                            rewindable=lambda: best, asked=lambda c: asked, full=full))
    assert first(504, full=False) == ("fork", 500, 256)                      # a free session: the copy takes nobody's rows, and the source stays for others
    assert first(504) == ("rewind", 500, 0)                                  # only the reply after its last prompt goes: no copy
    assert first(900) == first(0) == ("fork", 500, 256)                      # another conversation behind the same head: it keeps its rows
    assert first(504, C("kept", 500, ["a"], True))[0] == "fork" and first(504, usable=100)[0] == "fork"   # in use / it would be read again


@pytest.mark.parametrize("in_place, admitted", [(False, False), (True, True)])
def test_admission_bills_the_fixed_state_of_a_cloned_kept_session(in_place, admitted):
    """kv 4.5 + fixed 3.4 GiB against free 10.9 - margin 4: a clone of the kept session does not fit, continuing it in place does"""
    G = 1 << 30
    ops = kv_budget.NoRoom(10.9 * G, 4)                                  # 4 lanes running
    kept = [1]
    ops.kept, ops.spare, ops.in_place = lambda: len(kept), lambda: {1}, lambda: in_place
    ops.evict_one, ops.drop_kept = lambda spare: False, kept.clear
    assert kv_budget.admit_ladder(11.3 * G, 4.5 * G, 7.9 * G, 3.4 * G, 0, 4 * G, ops) is admitted
    assert kept == ([1] if in_place else [])                             # not admitted beside it: the source goes, then the request waits
