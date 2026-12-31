"""Fork point learning (server.engine.Engine._fork_cut): a prompt that diverges from an earlier one at token D gets D as a snapshot cut."""
import collections

import pytest

from kyojin_core.server import engine as A


def _eng(on=True):
    e = A.Engine.__new__(A.Engine)
    e._recent = collections.deque(maxlen=A.FORK_RECENT)
    e.fork_cuts = on
    return e


def test_fork_learns_divergence_point():
    e = _eng()
    pre = list(range(1000, 3000))
    assert e._fork_cut(pre + [1, 2, 3], ()) == ()            # first prompt: nothing to compare with
    assert e._fork_cut(pre + [7, 8], ()) == (2000,)           # diverges at 2000
    assert e._fork_cut(pre + [9, 9, 9], ()) == (2000,)        # a further fork gets the same point


def test_fork_keeps_turn_cuts_and_skips_continuation():
    e = _eng()
    pre = list(range(500, 2500))
    e._fork_cut(pre, ())
    assert e._fork_cut(pre + [5, 6], ()) == ()                # the earlier prompt is a prefix: its end snapshot serves
    e2 = _eng()
    e2._fork_cut(pre + [1], ())
    assert e2._fork_cut(pre + [2, 3], (700,)) == (700, 2000)


def test_fork_off_and_short():
    e = _eng(on=False)
    e._fork_cut(list(range(3000)) + [1], ())
    assert e._fork_cut(list(range(3000)) + [2], ()) == ()
    e = _eng()
    e._fork_cut([1, 2, 3, 4], ())
    assert e._fork_cut([1, 2, 9, 9], ()) == ()                # D = 2 < pc_min


def test_torch_aligns_the_learned_cut_to_the_tap_grain():
    pytest.importorskip("torch")
    from kyojin_core.server import batch_engine as BE
    e = BE.BatchGraphEngine.__new__(BE.BatchGraphEngine)
    e._tap_grain = lambda: 64
    assert BE.BatchGraphEngine._align_cuts(e, (2000, 40)) == (1984,)     # 40 -> 0 dropped, 2000 -> 1984
    assert A.Engine._align_cuts(_eng(), (2000,)) == (2000,)
