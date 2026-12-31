# SPDX-License-Identifier: MIT
"""The batched drafter contract (spec/heads/context_drafter, spec/batch_spec.LoopBatchDraft) on the position-indexed heads (DFlash / DFlash2 /
DSpark packs, the rnn head), and one served batched round (BatchGraphEngine._step_batch_spec) driving real block
drafters: the drafts verified are each slot's solo drafts, the kept rows' taps go back to the right slot, the slots stay in step."""
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.spec import block_pack as BP  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx, _head  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter, clone_state  # noqa: E402
from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402

TAPD = 2 * BP.D


def _taps(n, seed):
    return _ctx(np.random.default_rng(seed).standard_normal((n, TAPD)).astype(np.float32))


def _slot(h, ids, seed):
    """a drafter as the engine leaves it after a prefill: every prompt row observed, the first token pushed"""
    d = ContextDrafter(h)
    d.reset(ids)
    d.feed(_taps(len(ids), seed), 0)
    d.push([5])
    return d


def test_block_drafters_have_the_batched_interface():
    from kyojin_core.server.batch_engine import batch_draft_for
    assert ContextDrafter.batch_draft is LoopBatchDraft and ContextDrafter.ext == 0
    h = types.SimpleNamespace()
    d = object.__new__(ContextDrafter)
    d.head = h
    assert d.m is h                                                   # the engine's "has a batched interface" test reads m
    assert batch_draft_for([d, d]) is LoopBatchDraft


def test_pending_is_the_sync_check(tmp_path):
    h = _head(tmp_path, "dflash")
    d = ContextDrafter(h)
    d.reset([3, 4, 5])
    assert d.pending() is None                                        # nothing observed
    d.feed(_taps(3, 1), 0)
    assert d.pending() is None                                        # row 2 observed, its token (the anchor) not pushed yet
    d.push([9])
    assert d.pending() == 3 and d.pending() == 3                      # a check, not a consumer
    d.push([10])
    assert d.pending() is None                                        # a pushed token whose row is not fed: the head is behind
    d.feed(_taps(1, 2))
    assert d.pending() == 4


def test_loop_batch_draft_equals_solo_proposes(tmp_path):
    h = _head(tmp_path, "dflash")
    a = _slot(h, list(range(20, 31)), 3)
    b = _slot(h, list(range(40, 47)), 4)
    solo = [a.propose(3), b.propose(3)]
    a.depth = b.depth = 3
    bd = LoopBatchDraft([a, b])
    assert bd.gf is None
    dd = bd.run([a.pending(), b.pending()])
    assert dd.dtype == torch.long and tuple(dd.shape) == (2, 3)
    assert dd.tolist() == solo
    a.depth = b.depth = h.max_draft + 2                               # deeper than the head drafts: padded with 0 (a valid id, accepted only when right)
    dd = LoopBatchDraft([a, b]).run([1, 1])
    assert tuple(dd.shape) == (2, h.max_draft + 2) and dd[:, h.max_draft:].eq(0).all() and dd[:, :h.max_draft].tolist() == [a.propose(h.max_draft), b.propose(h.max_draft)]


def test_clone_from_equals_fresh_feed_and_leaves_the_source(tmp_path):
    h = _head(tmp_path, "dflash")
    ids = list(range(20, 30))                                         # < the sliding ring: reuse_prefix loses no in-window row (see test_torch_block_drafter)
    src = ContextDrafter(h)
    src.reset(ids)
    ctx = _taps(10, 5)
    src.feed(ctx, 0)
    src.push([7])
    before = [t.clone() for t in src.state.k]
    new_ids = ids[:8] + [91, 92]
    d = ContextDrafter(h)
    assert d.clone_from(src, new_ids, 8)
    assert d.state.n_ctx == 8 and d.ids == new_ids and d.pending() is None
    assert all(x.data_ptr() != y.data_ptr() for x, y in zip(d.state.k, src.state.k))     # its own store
    d.feed(_taps(1, 6))                                               # the engine feeds this slot's own rows from `cached`
    ref = ContextDrafter(h)
    ref.reset(new_ids)
    ref.feed(ctx[:8], 0)
    ref.feed(_taps(1, 6))
    assert d.state.n_ctx == ref.state.n_ctx == 9
    assert h.draft(d.state, 91, 9, 5) == h.draft(ref.state, 91, 9, 5)
    assert all(torch.equal(x, y) for x, y in zip(before, src.state.k)) and src.state.n_ctx == 10 and src.pending() == 10
    assert not d.clone_from(src, [1] + ids[1:8], 8)                   # another prefix
    (tmp_path / "o").mkdir()
    other = ContextDrafter(_head(tmp_path / "o", "dflash"))
    other.ids, other.state = src.ids, src.state                       # the same context, another head object
    assert other.can_reuse_prefix(new_ids, 8) and not d.clone_from(other, new_ids, 8)
    assert not d.clone_from(types.SimpleNamespace(head=h, can_reuse_prefix=lambda *a: True), new_ids, 8)   # another drafter kind


def _rnn_stub(window=4, block=8):
    h = object.__new__(DsparkRnnHead)
    h.layers = [{"local": True}, {"local": False}]
    h.window, h.block, h.NKV, h.HD, h.H = window, block, 1, 2, 2
    h.dev, h.depth = torch.device("cpu"), 3
    h.grow = lambda s, need: None
    return h


def test_ink2_pending_and_clone(monkeypatch):
    h = _rnn_stub()

    def observe(s, taps, pos0):                                       # the position bookkeeping of the real observe (KV rows by position)
        pos0 = s.n_ctx if pos0 is None else pos0
        for p in range(pos0, pos0 + int(taps.shape[0])):
            s.kpos[1][p] = p
            s.kpos[0][p % h.window] = p
            s.k[1][p] = float(p)
        s.rnn = taps[-1].float()
        s.n_ctx = pos0 + int(taps.shape[0])
    h.observe = observe
    h.draft = lambda s, anchor, pos, depth: [] if pos != s.n_ctx else [anchor + 1 + i for i in range(min(depth, h.block - 1))]
    src = ContextDrafter(h)
    src.reset(list(range(100, 110)))
    assert src.pending() is None
    src.prefill_chunk(torch.ones(6, 2), 0)
    src.feed(torch.ones(4, 2))
    src.push([7])
    assert src.pending() == 10
    d = ContextDrafter(h)
    new = list(range(100, 106)) + [1, 2]
    assert d.clone_from(src, new, 6)
    assert d.state.n_ctx == 6 and d.pending() is None
    assert d.state.kpos[1][:6].tolist() == list(range(6)) and bool((d.state.kpos[1][6:] >= 1e9).all())
    assert src.state.kpos[1][:10].tolist() == list(range(10))          # the source keeps its rows
    d.state.k[1][0] = -1.0
    assert float(src.state.k[1][0].sum()) == 0.0
    rnn = src.state.rnn.clone()
    d.reset(new)                                                      # reset zeroes the clone's recurrent summary in place: never the source's
    assert torch.equal(src.state.rnn, rnn) and float(rnn.abs().sum()) > 0
    assert d.clone_from(src, new, 6)
    d.feed(torch.ones(1, 2))
    d.depth = src.depth = 3
    assert d.pending() == 7 and LoopBatchDraft([src, d]).run([10, 7]).tolist() == [[8, 9, 10], [3, 4, 5]]


def test_clone_state_slots_and_namespace():
    s = types.SimpleNamespace(n_ctx=3, k=[torch.zeros(2)], cap=4)
    c = clone_state(get_ops("torch"), s)
    c.k[0] += 1
    assert c.n_ctx == 3 and c.cap == 4 and float(s.k[0].sum()) == 0.0


def test_engine_batched_round_with_block_drafters(tmp_path, monkeypatch):
    """BatchGraphEngine._step_batch_spec over two ContextDrafter slots (the verify graph is a stub that accepts 2 drafts on slot 0, 0 on
    slot 1): the verified rows are [next, solo drafts], each slot is fed exactly its kept rows' taps, and the slots can draft again"""
    from kyojin_core.engine.request import Handle, Session
    from kyojin_core.server.api import Sampling
    from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot
    import kyojin_core.backends.cuda.graph_decode as gd_mod
    import kyojin_core.spec.batch_spec as bs_mod
    import kyojin_core.spec.state_iface as si_mod

    h = _head(tmp_path, "dflash")
    depth = 3
    p_a, p_b = list(range(20, 31)), list(range(40, 47))
    da, db = _slot(h, p_a, 3), _slot(h, p_b, 4)
    da.depth = db.depth = depth
    solo = [da.propose(depth), db.propose(depth)]
    seen = {}
    hn_rows = _taps(2 * (depth + 1), 9)

    class FakeEx:
        def __init__(self):
            self.be = types.SimpleNamespace(dev="cpu")
            self.state = {}

    class FakePool:
        def __init__(self):
            self.g = types.SimpleNamespace(config={})
            self.max_ctx, self.max_sessions = 64, 4
            self.spec_head = (lambda: None, ["hn"])
            self._last_taps = {}
            self.be = None
            self.sess = {1: {"ex": FakeEx(), "pos": len(p_a)}, 2: {"ex": FakeEx(), "pos": len(p_b)}}

        def open(self):
            return 1

        def close(self, sid):
            pass

        def _graph_ok(self):
            return True

        def _batch_spec_ok(self):
            return True

        @staticmethod
        def _batch_spec_maxn():
            return 8

    class FakeBV:
        def __init__(self, execs, rows=1, wrap=None, warmups=2, total=None):
            self.execs, self.rows = execs, rows
            self.n_capture = self.n_eager = 0

        def run(self, vt, p0s):
            seen["vt"], seen["p0s"] = vt.tolist(), list(p0s)
            M = self.rows
            tgt = [solo[0][:2] + [77, 78], [66, 1, 2, 3]]               # slot 0: accepts 2 drafts, bonus 77; slot 1: rejects the first
            lg = torch.full((2 * M, BP.V), -10.0)
            for i in range(2):
                for j in range(M):
                    lg[i * M + j, tgt[i][j]] = 10.0
            return lg

        def outputs(self):
            return {"hn": hn_rows}

    monkeypatch.setattr(gd_mod, "BatchGraphDecode", FakeBV)
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **kw: True)
    monkeypatch.setattr(si_mod, "arm_states", lambda *a, **kw: None)
    monkeypatch.setattr(si_mod, "snapshot_states", lambda st, light=False: {})
    monkeypatch.setattr(si_mod, "rewind_states", lambda st, s0, kept, rows=1: True)

    pool = FakePool()
    eng = BatchGraphEngine(pool, ctx=64, slots=4)
    sa = Session(1, p_a, 16, Sampling(temperature=0.0), frozenset(), Handle(eng))
    sb = Session(2, p_b, 16, Sampling(temperature=0.0), frozenset(), Handle(eng))
    sa.out, sb.out = [5], [5]
    sa.n_gen = sb.n_gen = 1
    sla, slb = _Slot(1, sa, None, keep=True, dr=da), _Slot(2, sb, None, keep=True, dr=db)
    sla.nxt = slb.nxt = 5
    eng.act = {1: sla, 2: slb}
    eng._plain_rt[2] = [3, 0.05]

    assert eng._can_batch_spec([sla, slb])
    eng._bs_gates["adapt"].trial = 2                                # a probe of this width is running: the round drafts
    assert eng._spec_round([sla, slb], False) is not None
    assert seen["vt"] == [[5] + solo[0], [5] + solo[1]] and seen["p0s"] == [len(p_a), len(p_b)]
    assert sa.out == [5] + solo[0][:2] + [77] and sb.out == [5, 66]
    assert pool.sess[1]["pos"] == len(p_a) + 3 and pool.sess[2]["pos"] == len(p_b) + 1
    assert da.state.n_ctx == len(p_a) + 3 and da.pending() == len(p_a) + 3          # in step: the next round drafts
    assert db.state.n_ctx == len(p_b) + 1 and db.pending() == len(p_b) + 1
    ref = _slot(h, p_a, 3)                                             # slot 0's head equals a solo head fed the same kept rows
    ref.feed(hn_rows[:3])
    ref.push(solo[0][:2] + [77])
    assert da.propose(depth) == ref.propose(depth)
    assert eng.stats["batch_spec_accepted"] == 2 and eng.stats["batch_spec_rounds"] == 1


@pytest.mark.parametrize("kind", ["dflash", "speculators"])
def test_parked_context_comes_back_into_a_drafter_that_served_another_conversation(tmp_path, kind):
    """one slot: the drafter is shared, so the context leaves with its conversation (host park) and returns in the live store"""
    from kyojin_core.engine.kv_disk_adapters import drafter_dump, drafter_restore
    h = _head(tmp_path, kind)
    ids, other = list(range(20, 30)), list(range(40, 52))
    d = _slot(h, ids, 3)
    want = d.propose(3)
    ids = list(d.ids)
    assert drafter_dump({"dr": d}, ids) is None                        # no disk tier for it: checkpoints stay as they were
    assert drafter_dump({"dr": d}, ids[:4] + [0], park=True) is None   # not this conversation's context
    n = len(ids) - 1                                                   # the prompt mark: every row fed, the first token not one of them
    got = drafter_dump({"dr": d}, ids[:n], park=True)
    got = {"n": got["n"], "ctx": {k: [a.clone() for a in v] for k, v in got["ctx"].items()}}
    d.reset(other)
    d.head.truncate(d.state, 0)
    d.feed(_taps(len(other), 4), 0)
    d.flush()
    stores = [a.data_ptr() for a in d.state.k]
    assert drafter_restore({}, types.SimpleNamespace(spec_head=None), got, ids, n) is False      # no decoder and no head bound: nothing to build one from
    pool = types.SimpleNamespace(spec_head=(lambda: d, None))
    sess = {}
    assert drafter_restore(sess, pool, got, ids, n) and sess["dr"] is d
    assert [a.data_ptr() for a in d.state.k] == stores                 # in place: captured graphs stay
    assert d.ids == ids[:n] and int(d.state.n_ctx) == n and d.can_reuse_prefix(ids, n)
    d.push(ids[n:])
    assert d.propose(3) == want


def test_parked_context_serves_an_earlier_cut(tmp_path):
    h = _head(tmp_path, "dflash")
    d = _slot(h, list(range(20, 30)), 3)
    got = d.park_dump(d.ids[:10])
    d.reset([7])
    assert d.park_load(got, list(range(20, 30)), 6) and int(d.state.n_ctx) == 6 and d.ids == list(range(20, 26))
    assert not d.park_load(got, list(range(20, 40)), 11)               # longer than what was kept
