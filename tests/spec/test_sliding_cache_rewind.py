"""A sliding {k, v, pos} cache drops its oldest rows while a verify pass appends: the rewind keeps exactly the accepted rows, whatever the pass before it."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import gqa_block as G
from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import state_iface as SI

W = 8


def push(st, p, T):
    k = torch.arange(p, p + T).float()[:, None, None]
    G.push_rows(get_ops("torch"), st, k, k, torch.arange(p, p + T), W)


def filled(prev, n=32):
    st = {}
    push(st, 0, n)
    push(st, n, prev)
    return st, n + prev


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("prev", [1, 4, 16])
@pytest.mark.parametrize("T,keep", [(2, 1), (4, 1), (4, 3), (8, 3), (16, 1)])
def test_only_the_accepted_rows_stay(prev, T, keep, known):
    st, p = filled(prev)
    sn = SI.snapshot_states({"a": st})
    push(st, p, T)
    assert SI.rewind_states({"a": st}, sn, keep, rows=T if known else None)
    pos = st["pos"].tolist()
    assert pos == list(range(pos[0], p + keep)) and pos[0] <= p + keep - W       # no rejected row, the whole window of the next row
    assert st["k"][:, 0, 0].tolist() == pos and st["v"][:, 0, 0].tolist() == pos


def test_a_prefix_older_than_the_window_is_refused():
    st, p = filled(1)
    assert not SI.rewind_states({"a": st}, {"a": {"n": 0}}, 6)                   # its rows were dropped: the caller reads them again
    assert SI.rewind_states({"a": st}, {"a": {"n": 0}}, p) and int(st["pos"][-1]) == p - 1
