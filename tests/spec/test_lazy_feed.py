# SPDX-License-Identifier: MIT
"""Lazy drafter feed (spec/heads/context_drafter): context rows fed at the end are queued and go through the head in ONE call when
something reads the state; drafts are the eager ones, a plain round costs no head work, the row bound holds."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.spec import block_pack as BP  # noqa: E402
from tests.spec import test_dspark_rnn_conf as IK  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx, _head  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402


def _rows(n, width, seed):
    return torch.as_tensor(np.random.default_rng(seed).standard_normal((n, width)).astype(np.float32))


def _block_pair(tmp_path, name):
    h = _head(tmp_path, name)
    ds = []
    for _ in range(2):
        d = ContextDrafter(h)
        d.reset(list(range(100, 109)))
        d.feed(_ctx(np.random.default_rng(0).standard_normal((9, 2 * BP.D)).astype(np.float32)), 0)
        d.push([4])
        ds.append(d)
    return h, ds, 2 * BP.D


def _ink_pair():
    h = IK._head(3)
    ds = [IK._drafter(h, seed=4) for _ in range(2)]                      # context fed, [7] pushed: in step
    for d in ds:
        d.flush()
    return h, ds, 2 * IK.H


def _calls(monkeypatch, obj, name):
    n = []
    orig = getattr(obj, name)
    monkeypatch.setattr(obj, name, lambda *a, **k: (n.append(int(a[1].shape[0])), orig(*a, **k))[1])
    return n


@pytest.mark.parametrize("kind", ["dflash", "speculators", "ink2"])
def test_lazy_drafts_equal_eager_and_one_head_call(tmp_path, monkeypatch, kind):
    if kind == "ink2":
        h, (eager, lazy), W = _ink_pair()
    else:
        h, (eager, lazy), W = _block_pair(tmp_path, kind)
    calls = _calls(monkeypatch, h, "observe")
    for i, t in enumerate([5, 9, 2, 11]):                              # four plain rounds: a row + its token each
        eager.feed(_rows(1, W, 10 + i), eager.state.n_ctx); eager.push([t])
    assert calls == [1, 1, 1, 1]
    calls.clear()
    for i, t in enumerate([5, 9, 2, 11]):
        lazy.feed(_rows(1, W, 10 + i)); lazy.push([t])
    assert calls == []                                                 # the plain rounds did no head work
    assert lazy.pending() == len(lazy.ids) - 1 and calls == [4]        # the first read of the state: ONE call over the 4 rows
    a, b = eager.propose(3), lazy.propose(3)
    assert a == b and len(a) == 3 and calls == [4]


def test_bound_kill_reset_and_clone(tmp_path, monkeypatch):
    h, (a, b), W = _block_pair(tmp_path, "dflash")
    calls = _calls(monkeypatch, h, "observe")
    monkeypatch.setattr("kyojin_core.spec.heads.context_drafter.LAZY_ROWS", 3)
    for i in range(7):
        a.feed(_rows(1, W, i)); a.push([i])
    assert calls == [3, 3]                                             # the bound flushes; one row still queued
    n0 = a.__dict__["_st"].n_ctx
    assert a.state.n_ctx == n0 + 1 and calls == [3, 3, 1]
    calls.clear()
    a.feed(_rows(2, W, 20))
    a.reset(list(range(5)))                                            # a reset forgets the queue: no head call for dead rows
    assert calls == [] and a.state.n_ctx == 0
    b.feed(_rows(2, W, 21)); b.push([1, 2])
    c = ContextDrafter(h)
    c.reset([0])
    c.feed(_rows(2, W, 23))                                             # rows queued on the destination: they belong to the replaced state
    assert c.clone_from(b, b.ids, len(b.ids) - 1)                       # the source's queued rows land before its state is copied
    assert calls == [2] and c.state.n_ctx == b.state.n_ctx == len(b.ids) - 1
    calls.clear()
    b.feed(_rows(1, W, 22), pos0=b.state.n_ctx)                         # an explicit position: fed at once
    assert calls == [1]


def test_ink2_explicit_position_feed():
    """a prompt's last chunk fed at its own position (pos0 = len(ids) - T) == setting n_ctx then feeding: same drafts"""
    h = IK._head(5)
    ids = list(range(3, 15))
    rows = _rows(6, 2 * IK.H, 30)
    a, b = ContextDrafter(h), ContextDrafter(h)
    for d in (a, b):
        d.reset(ids)
    a.state.n_ctx = len(ids) - 6
    a.feed(rows)
    b.feed(rows, pos0=len(ids) - 6)
    for d in (a, b):
        d.push([7])
    assert b.state.n_ctx == a.state.n_ctx == len(ids)
    assert b.propose(3) == a.propose(3) and len(a.propose(3)) == 3


@pytest.mark.parametrize("kind", ["dflash", "speculators"])
def test_rounds_queued_after_one_fed_ahead_all_reach_the_context(tmp_path, kind):
    """a round's rows are fed behind its verify pass (DraftBehind), then the next rounds do not draft with the head (copies, plain steps): the work done
    ahead stands for its own round only, the rows queued after it still go through the head"""
    from kyojin_core.engine.verify_ahead import DraftBehind
    h, (eager, lazy), W = _block_pair(tmp_path, kind)
    rounds = [(_rows(3, W, 40), [5, 9, 2]), (_rows(4, W, 41), [11, 3, 8, 1]), (_rows(2, W, 42), [6, 7])]
    for rows, toks in rounds:
        eager.feed(rows, eager.state.n_ctx); eager.push(toks)
    want = eager.propose(3)
    st, p0 = lazy.state, int(lazy.state.n_ctx)
    h.observe(st, rounds[0][0])                                         # what the captured feed behind the pass wrote
    st.n_ctx = p0
    h._behind = DraftBehind(st, p0, 0, lambda: None, None)
    for rows, toks in rounds:
        lazy.feed(rows); lazy.push(toks)
    assert lazy.pending() == len(lazy.ids) - 1
    for a, b in zip(eager.state.k + eager.state.v + eager.state.p, st.k + st.v + st.p):
        assert torch.allclose(a, b, atol=1e-4, equal_nan=True)                # one call over more rows rounds differently
    assert lazy.propose(3) == want and len(want) == 3
