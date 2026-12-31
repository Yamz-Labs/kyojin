"""A lane keeps its drafter across plain rounds when the prefix-snapshot pool has no byte at all (weights that fill the memory)."""
from types import SimpleNamespace as NS

from kyojin_core.backends.lane_store_mlx import MlxLaneStore
from kyojin_core.engine.lane_ops import REWIND_FLOOR_BYTES, rewind_budget

MiB = 2 ** 20


def test_budget_is_the_pool_never_under_the_floor():
    assert rewind_budget(None) is None
    assert rewind_budget(0) == REWIND_FLOOR_BYTES
    assert rewind_budget(4 * REWIND_FLOOR_BYTES) == 4 * REWIND_FLOOR_BYTES


def _lane():
    ln = NS(dr=NS(needs_taps=True), dr_gap0=None, dr_next=None, dr_snap=None, dr_snap_b=0, dr_cold=False, fed=list(range(4000)), nxt=7, tt=object(),
            st=NS(snapshot=lambda: "snap"))
    ln.gap_clear = lambda: None
    return ln


def _store(nbytes, lanes):
    engine = NS(_snap_budget_bytes=0, stats={"batch_spec_dropped": 0})
    host = NS(engine=engine, _pipe=None, win=128, ME=NS(_snap_parts=lambda snap: {0: nbytes}), _lanes=lambda: lanes)
    return MlxLaneStore(host)


def test_a_plain_round_keeps_the_drafter_with_an_empty_snapshot_pool():
    ln = _lane()
    _store(48 * MiB, [ln]).gap_open(ln)
    assert ln.dr is not None and ln.dr_gap0 == 4000 and ln.dr_snap == "snap"


def test_rewind_points_over_the_bound_end_the_drafter():
    held, ln = _lane(), _lane()
    held.dr_snap_b = REWIND_FLOOR_BYTES
    store = _store(48 * MiB, [held, ln])
    store.gap_drop = lambda x: setattr(x, "dr", None)
    store.gap_open(ln)
    assert ln.dr is None
