"""A tap backlog on a backend that builds its kernels per row count is read in power-of-two pieces: a plain stretch of any length meets built kernels."""
import numpy as np
import pytest

from kyojin_core.spec.heads import paired_mtp as PM


class Ops:
    TRACES = True

    @staticmethod
    def concat(xs, axis=0):
        return np.concatenate(xs, axis)


class Head(PM.PairedMtp):
    """records the pairs its layer reads"""

    def __init__(self, n_ids):
        self._reset_pairs(range(n_ids))
        self.fills = []

    def _mtp_fill(self, toks, h, pos0):
        self.fills.append((list(toks), h[:, 0].tolist(), pos0))


def backlog(monkeypatch, n, bound, traces=True):
    monkeypatch.setattr(PM, "get_ops", lambda kind: type("O", (Ops,), {"TRACES": traces}))
    d = Head(n)
    d.feed(np.arange(n, dtype=np.float32)[:, None])
    return d, d._take(bound)


@pytest.mark.parametrize("bound", [2, 4, 8])
@pytest.mark.parametrize("n", [1, 7, 8, 9, 16, 17, 31, 33, 64, 65, 71, 127, 200])
def test_every_pair_is_read_once_in_order_by_sizes_the_warm_up_knows(monkeypatch, n, bound):
    d, (toks, rows, p0) = backlog(monkeypatch, n, bound)
    assert 1 <= len(toks) <= bound and len(toks) == len(rows)
    seen = [t for f in d.fills for t in f[0]] + list(toks)
    assert seen == list(range(n)) == [int(x) for f in d.fills for x in f[1]] + [int(x) for x in rows[:, 0]]
    assert [f[2] for f in d.fills] + [p0] == [sum(len(g[0]) for g in d.fills[:i]) for i in range(len(d.fills) + 1)]
    assert all(len(f[0]) & (len(f[0]) - 1) == 0 for f in d.fills)
    assert d.mv == n and not d.pend


def test_the_stretches_of_the_gate_leave_one_warmed_piece(monkeypatch):
    for r in PM.CATCH_UP[1:]:                                                 # the first one fits the draft's own fill
        d, (toks, _, _) = backlog(monkeypatch, r + 1, 8)
        assert [len(f[0]) for f in d.fills] == [r] and len(toks) == 1


def test_a_backend_without_row_kernels_reads_the_backlog_in_one_pass(monkeypatch):
    d, (toks, _, _) = backlog(monkeypatch, 33, 8, traces=False)
    assert [len(f[0]) for f in d.fills] == [32] and len(toks) == 1
