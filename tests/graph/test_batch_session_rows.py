# SPDX-License-Identifier: MIT
"""run_batch's per-session loop hands each session ITS rows of a row-factored input (batch_len / batch_rows, e.g. the ROCm LowRankBias of
> 8 decode rows), not the whole N-row object (each session then read session 0's rows)."""
import pytest
pytest.importorskip("torch")

import torch

pytest.importorskip("torch")
from kyojin_core.graph import batch


def _session_rows(x, lo, hi, N, r, n_sess):
    from kyojin_core.engine.decode_plan import row_kind, take_rows
    return take_rows(x, row_kind(x, N, n_sess), r, lo, hi)


class _Fact:
    def __init__(self, R):
        self.R = R

    def batch_len(self):
        return self.R.shape[0]

    def batch_rows(self, lo, hi):
        return _Fact(self.R[lo:hi])


def test_session_rows_slices_tensors_lists_and_row_factored():
    N, x = 12, torch.arange(12.0).reshape(12, 1)
    assert torch.equal(_session_rows(x, 3, 4, N, 3, N), x[3:4])
    w = torch.ones(5)                                                     # not N rows: whole
    assert _session_rows(w, 3, 4, N, 3, N) is w
    assert _session_rows(list(range(N)), 3, 4, N, 3, N) == 3
    f = _session_rows(_Fact(x), 3, 4, N, 3, N)
    assert isinstance(f, _Fact) and torch.equal(f.R, x[3:4])
    g = _Fact(x[:5])                                                      # not N rows: whole
    assert _session_rows(g, 3, 4, N, 3, N) is g
    assert _session_rows(None, 3, 4, N, 3, N) is None


def test_lowrankbias_batch_rows():
    from kyojin_core.engine.kv_ring import LowRankBias
    R, tbl = torch.randn(12, 4, 16), torch.randn(16, 32)
    lr = LowRankBias(R, tbl)
    assert lr.batch_len() == 12
    part = lr.batch_rows(5, 6)
    assert torch.equal(part.materialize(), (R[5:6] @ tbl))


def test_a_closed_session_leaves_no_batch_graph_behind():
    """a group graph holds the state of every session of its group: closing one frees it at once, not at the next plain round (rounds with prompt slices
    never look at the group graphs, so finished requests kept their KV on the device)"""
    import weakref
    from kyojin_core.graph.sessions import SessionPool

    class Ex:
        pass

    class Graph:
        def __init__(self, *execs):
            self.execs = execs
    pool = SessionPool.__new__(SessionPool)
    exs = {i: Ex() for i in range(4)}
    pool.sess, pool._last_taps, pool._gd1 = {i: {"ex": e} for i, e in exs.items()}, {}, None
    pool._bg = {(0, 1): Graph(exs[0], exs[1]), (2, 3): Graph(exs[2], exs[3])}
    dead = weakref.ref(exs.pop(0))
    pool.close(0)
    assert dead() is None and list(pool._bg) == [(2, 3)]
    pool.close(3)
    assert pool._bg is None
