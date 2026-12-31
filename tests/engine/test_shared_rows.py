# SPDX-License-Identifier: MIT
"""Which lanes of a wave hold the same first rows (kv/shared_rows), followed through a stepper's snapshot, restore, rewind and reset, and into the key of the
batch program. No array library."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.engine import graph_decode_ops as R, stepper_ops as ops
from kyojin_core.kv import shared_rows as SR

DOC = 8192


def _lane(snap=None, n=0, w=None):
    st = ops.Stepper.__new__(ops.Stepper)
    st.o, st.ex = NS(flush_lane=lambda s: None, is_dev=lambda a: False), NS(state={}, w=w)
    st.n = n
    if snap is not None:
        st.restore(snap)
    return st


def _plan(*lanes):
    return SR.plan(tuple(ln._origins for ln in lanes), [ln.n for ln in lanes])


@pytest.fixture
def doc():
    """a lane that read a document, and the snapshot it left there"""
    first = _lane(n=DOC)
    return first, first.snapshot()


def test_the_lanes_of_one_snapshot_share_its_rows_whatever_they_read_after(doc):
    first, snap = doc
    a, b = _lane(snap), _lane(snap)
    first.n, a.n, b.n = DOC + 9, DOC + 700, DOC + 1
    assert _plan(first, a, b) == (((0, 1, 2), DOC),)
    late = _lane(a.snapshot())                                     # a fork of a fork: the document of the first, and the longer text of its own parent
    assert _plan(b, late) == (((0, 1), DOC),)
    a.n += 5
    assert _plan(a, late) == (((0, 1), SR.whole(DOC + 700)),)


def test_lanes_that_read_their_prompts_themselves_share_nothing(doc):
    other = _lane(n=DOC)
    other.snapshot()
    assert _plan(doc[0], other) == () and _plan(_lane(n=DOC), _lane(n=DOC)) == ()
    assert _plan(_lane(doc[1][:2]), _lane(doc[1])) == ()            # a snapshot from the disk tier says nothing of its origin


def test_a_rewind_ends_the_part_it_writes_again(doc):
    a, b = _lane(doc[1]), _lane(doc[1])
    a.n = DOC + 8
    a.n = DOC + 3                                                   # rejected drafts: the document is not touched
    assert _plan(a, b) == (((0, 1), DOC),)
    a.n = 5000                                                      # back into the document (another conversation)
    a.n = 7000                                                      # and other rows there: they are not the document's
    assert _plan(a, b) == (((0, 1), 4096),)
    a.n = 100
    a.n = DOC
    assert a._origins == () and _plan(a, b) == ()


def test_a_reset_and_a_restore_that_fails_leave_no_origin(doc):
    a, b = _lane(doc[1]), _lane(doc[1])
    a.n = 0
    assert a._origins == ()
    b.ex.state = {"kv": {}}
    with pytest.raises(AttributeError):
        b.restore(({"kv": ("dict", None)}, *doc[1][1:]))
    assert b._origins == ()


def test_a_lane_that_leaves_or_joins_changes_the_plan_only_for_itself(doc):
    first, snap = doc
    a, b, alone = _lane(snap), _lane(snap), _lane(n=DOC)
    assert _plan(first, a, alone, b) == (((0, 1, 3), DOC),)
    assert _plan(a, alone, b) == (((0, 2), DOC),)                   # the lane that read the document leaves: nobody read from it alone
    assert _plan(alone, b) == ()


def test_groups_two_documents_a_deeper_pair_and_a_long_private_tail(doc):
    snap, other = doc[1], _lane(n=20480)
    snap2 = other.snapshot()
    assert _plan(_lane(snap), _lane(snap2), _lane(snap), _lane(snap2)) == (((0, 2), DOC), ((1, 3), 20480))
    long = _lane(snap)
    long.n = 3 * DOC                                                # two thirds of its rows are its own: private kernel
    assert _plan(long, _lane(snap), _lane(snap)) == (((1, 2), DOC),)


def test_common_rows_are_cut_to_few_values_and_origins_stay_few():
    assert [SR.whole(n) for n in (4096, 5000, 8192, 131072, 132000, 521315)] == [4096, 4096, 8192, 131072, 131072, 520192]
    st = _lane(n=DOC)
    head = st.snapshot()[3]
    for st.n in range(DOC + 1, DOC + 60):
        st.snapshot()
    assert len(st._origins) == 2 * SR.KEEP and st._origins[0] == head[0] and st._origins[-1][1] == DOC + 59
    assert SR.mark((), SR.MIN_ROWS - 1) == ()


def test_the_program_key_names_the_groups_only_where_lanes_share(doc, monkeypatch):
    monkeypatch.setattr(R, "lane_ok", lambda ln: True)
    monkeypatch.setattr(R, "_program_inputs", lambda lanes: ((), ()))
    monkeypatch.setattr(R, "cap_sig", lambda lanes: ())
    on, w = [True], object()
    rounds = R.CompiledRounds(NS(shared_rows_ok=lambda: on[0]))
    rounds.COMPILE = True
    a, b, c, d = _lane(doc[1], w=w), _lane(doc[1], w=w), _lane(n=DOC, w=w), _lane(n=DOC, w=w)
    key = lambda *lanes: rounds._plan(list(lanes), (DOC,) * len(lanes))[0]  # noqa: E731
    shared, private = key(a, b), key(c, d)
    assert shared[-1] == (((0, 1), DOC),) and isinstance(shared[-1], SR.Groups)
    assert len(shared) == len(private) + 1 and shared[1:-1] == private[1:]
    on[0] = False                                                   # the switch, between two steps
    assert key(a, b) == shared[:-1]
    on[0] = True
    rounds._UNSHARED.add(id(w))                                     # a model with no such layer keeps one program
    assert key(a, b) == shared[:-1]
