# SPDX-License-Identifier: MIT
"""Prefix-hit reuse of the torch block drafter state (spec/heads/markov_rnn_head): only entries of positions < cached survive."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402


def _stub_head(window=4, block=8):
    h = object.__new__(DsparkRnnHead)
    h.layers = [{"local": True}, {"local": False}]
    h.window, h.block, h.NKV, h.HD, h.H = window, block, 1, 2, 2
    h.dev, h.depth = torch.device("cpu"), 3
    return h


def _drafter(n_seen, ids):
    d = ContextDrafter(_stub_head())
    d.ids = list(ids)
    s = d.state
    for p in range(n_seen):                                   # what observe() leaves: global buffer by position, ring slot p % window
        s.kpos[1][p] = p
        s.kpos[0][p % d.head.window] = p
    s.n_ctx = n_seen
    return d


def test_reuse_prefix_keeps_only_positions_below_cached():
    ids = list(range(100, 112))
    d = _drafter(10, ids)
    new = ids[:6] + [7, 8, 9]
    assert d.can_reuse_prefix(new, 6)
    assert d.reuse_prefix(new, 6)
    s = d.state
    assert s.n_ctx == 6 and d.ids == new
    assert s.kpos[1][:6].tolist() == [0, 1, 2, 3, 4, 5]
    assert bool((s.kpos[1][6:] >= 1e9).all())
    assert all(p < 6 or p >= 1e9 for p in s.kpos[0].tolist())  # ring rows rewritten by positions >= 6 are dropped, never kept stale


def test_reuse_prefix_refuses_mismatch_or_unseen():
    ids = list(range(100, 112))
    d = _drafter(10, ids)
    assert not d.can_reuse_prefix([1] + ids[1:6], 6)          # different token inside the prefix
    assert not d.can_reuse_prefix(ids, 11)                    # more than the observed context
    assert not d.can_reuse_prefix(ids, 0)
    assert not d.reuse_prefix([1] + ids[1:6], 6)
    assert d.state.n_ctx == 10                                # a refused reuse leaves the state untouched
