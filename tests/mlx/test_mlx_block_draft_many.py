# SPDX-License-Identifier: MIT
"""One block pass for N slots on MLX (backends/mlx_block_drafter: BlockDraftHead._logits_many_fn / draft_conf_many, ContextDrafter.batch_propose,
server/mlx_batch.lane_drafts): the same logits and drafts as N solo passes (both pack formats: dflash selector + grouped convs, speculators
markov), slots at different positions incl. one past the sliding ring, compiled and eager; a slot out of step drafts nothing; lanes whose
drafters share no head (or whose hook declines) propose one by one with the same drafts. Tiny random packs on mx.cpu."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from tests.mlx.test_mlx_block_drafter import D, _dflash_pack, _speculators_pack, _target  # noqa: E402

SLOTS = [(23, 4), (7, 9), (40, 2)]                                    # (context rows, anchor)


def _head(tmp_path, fmt, compile_on):
    if fmt == "dflash":
        table, head = _dflash_pack(tmp_path, window=12)
        g, be, W = _target(table, head)
    else:
        _speculators_pack(tmp_path, window=12)
        g, be, W = _target(mx.zeros((300, D)), mx.zeros((300, D)))
    h = BlockDraftHead("mlx", str(tmp_path), g, be, W, cap=256, log=lambda *a: None)
    h.compile_on = compile_on
    return h


def _drafters(h, seed=0):
    out = []
    for n, (T, a) in enumerate(SLOTS):
        d = ContextDrafter(h)
        d.reset(list(range(100, 100 + T)))
        d.feed(mx.array(np.random.default_rng(seed + n).standard_normal((T, 2 * D)).astype(np.float32)), 0)
        d.push([a])
        out.append(d)
    return out


@pytest.mark.parametrize("fmt", ["dflash", "speculators"])
def test_many_logits_equal_solo(tmp_path, monkeypatch, fmt):
    h = _head(tmp_path, fmt, False)
    ds = _drafters(h)
    N = len(ds)
    anc = mx.array([d.ids[-1] for d in ds], dtype=mx.int32)
    pos = mx.array([len(d.ids) - 1 for d in ds], dtype=mx.int32)
    lg, rows = h.block_logits_many([d.state for d in ds], anc.tolist(), pos.tolist())
    for n, d in enumerate(ds):
        l1, r1 = h.block_logits(d.state, d.ids[-1], len(d.ids) - 1)
        np.testing.assert_allclose(np.array(lg[n]), np.array(l1), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(np.array(rows[n]), np.array(r1), atol=1e-4, rtol=1e-4)     # fp32: N x B rows change the reduction order


@pytest.mark.parametrize("compile_on", [False, True])
@pytest.mark.parametrize("fmt", ["dflash", "speculators"])
def test_many_drafts_equal_solo(tmp_path, monkeypatch, fmt, compile_on):
    h = _head(tmp_path, fmt, compile_on)
    assert h.kind == ("selector" if fmt == "dflash" else "markov")
    ds = _drafters(h, seed=3)
    sts, anc, pos = [d.state for d in ds], [d.ids[-1] for d in ds], [len(d.ids) - 1 for d in ds]
    solo = [h.draft_conf(d.state, anc[n], pos[n], h.max_draft) for n, d in enumerate(ds)]
    toks, ps = h.draft_conf_many(sts, anc, pos, h.max_draft)
    assert toks == [t for t, _ in solo] and all(len(t) == h.max_draft for t in toks)
    np.testing.assert_allclose(np.array(ps), np.array([p for _, p in solo]), atol=1e-4)
    assert len({tuple(t) for t in toks}) > 1                           # the slots really draft different chains
    t2, p2 = h.draft_conf_many(sts, anc, pos, 2)
    assert t2 == [t[:2] for t in toks] and len(p2[0]) == 2
    assert h.draft_conf_many(sts[1:], anc[1:], pos[1:], h.max_draft)[0] == toks[1:]   # another slot count: its own compiled pass
    assert h.compile_on == compile_on and (not compile_on or {("prop", 3), ("prop", 2)} <= set(h._traced))   # traced, no eager fallback
    assert h.draft_conf_many([], [], [], 3) == ([], []) and h.draft_conf_many(sts, anc, pos, 0) == ([[]] * 3, [[]] * 3)


def test_batch_propose_out_of_step_and_mixed_heads(tmp_path, monkeypatch):
    h = _head(tmp_path, "dflash", False)
    ds = _drafters(h, seed=5)
    want = [d.propose(4) for d in ds]
    ds[1].push([11])                                                   # its last token's row not fed yet: out of step
    res = ContextDrafter.batch_propose(ds, 4)
    assert res is not None
    toks, ps = res
    assert toks[0] == want[0] and toks[2] == want[2] and toks[1] == [] and ps[1] == [] and len(ps[0]) == 4
    (tmp_path / "x").mkdir()
    other = ContextDrafter(_head(tmp_path / "x", "dflash", False))
    assert ContextDrafter.batch_propose([ds[0], other], 4) is None       # no shared head: the caller loops


class _Lane:
    def __init__(self, dr, left):
        self.dr, self.s = dr, types.SimpleNamespace(max_new=100, n_gen=100 - left)


class _NoHook:
    def __init__(self, toks):
        self.toks = toks

    def propose(self, k):
        return self.toks[:k]


def test_lane_drafts_fused_and_loop(tmp_path, monkeypatch):
    from kyojin_core.server.mlx_batch import lane_drafts
    h = _head(tmp_path, "dflash", False)
    ds = _drafters(h, seed=7)
    want = [d.propose(4) for d in ds]
    lanes = [_Lane(ds[0], 50), _Lane(None, 50), _Lane(ds[1], 2), _Lane(ds[2], 50)]
    got, fused = lane_drafts(lanes, 4)
    assert fused and got == [want[0], [], want[1][:2], want[2]]       # a lane near max_new drafts only what it can emit
    with monkeypatch.context() as m:                                  # the hook declines (no shared head): one propose per lane, same drafts
        m.setattr(type(ds[0]), "batch_propose", staticmethod(lambda drs, depth: None))
        assert lane_drafts(lanes, 4) == (got, False)
    assert lane_drafts([_Lane(_NoHook([1, 2, 3]), 50), _Lane(_NoHook([4, 5]), 50)], 3) == ([[1, 2, 3], [4, 5]], False)
    assert lane_drafts(lanes, 0) == ([[], [], [], []], False)
    assert lane_drafts([lanes[0]], 4) == ([want[0]], False)           # one lane: the plain propose


def test_many_is_one_host_read(tmp_path, monkeypatch):
    h = _head(tmp_path, "dflash", False)
    ds = _drafters(h, seed=9)
    args = ([d.state for d in ds], [d.ids[-1] for d in ds], [len(d.ids) - 1 for d in ds], h.max_draft)
    ref = h.draft_conf_many(*args)
    reads = []
    for name in ("tolist", "item"):
        orig = getattr(mx.array, name)
        monkeypatch.setattr(mx.array, name, (lambda o, nm: lambda self, *a: (reads.append(nm), o(self, *a))[1])(orig, name))
    assert h.draft_conf_many(*args) == ref
    assert reads == ["tolist"], reads
