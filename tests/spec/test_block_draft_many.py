# SPDX-License-Identifier: MIT
"""One block pass for N slots (BlockDraftHead.block_logits_many / draft_conf_many, ContextDrafter.batch_propose, LoopBatchDraft
fused path): the same logits and drafts as N solo passes, the head's weights and the output head read once, one host read per round."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.spec import block_pack as BP  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from tests.spec.test_draft_host_reads import count_reads  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx, _head  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

PROMPTS = [(23, 4), (7, 9), (40, 2)]                                  # (context rows, anchor): different positions, one past the sliding ring


def _slots(h, seed=0):
    out = []
    for n, (T, a) in enumerate(PROMPTS):
        d = ContextDrafter(h)
        d.reset(list(range(100, 100 + T)))
        d.feed(_ctx(np.random.default_rng(seed + n).standard_normal((T, 2 * BP.D)).astype(np.float32)), 0)
        d.push([a])
        out.append(d)
    return out


@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_many_equals_solo(tmp_path, name):
    h = _head(tmp_path, name)
    ds = _slots(h)
    sts, anc, pos = [d.state for d in ds], [d.ids[-1] for d in ds], [len(d.ids) - 1 for d in ds]
    lg, rows = h.block_logits_many(sts, anc, pos)
    for n, d in enumerate(ds):
        l1, r1 = h.block_logits(d.state, anc[n], pos[n])
        np.testing.assert_allclose(lg[n].numpy(), l1.numpy(), atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(rows[n].numpy(), r1.numpy(), atol=1e-5, rtol=1e-5)
    toks, ps = h.draft_conf_many(sts, anc, pos, h.max_draft)
    solo = [h.draft_conf(d.state, anc[n], pos[n], h.max_draft) for n, d in enumerate(ds)]
    assert toks == [t for t, _ in solo]
    np.testing.assert_allclose(np.array(ps), np.array([p for _, p in solo]), atol=1e-5)
    with pytest.MonkeyPatch.context() as m:
        m.setenv("KYOJIN_SPEC_BLOCK_CUT", "0")                # the trained block: a shorter depth is a prefix of the longer one
        t2, _ = h.draft_conf_many(sts, anc, pos, 2)
    assert t2 == [t[:2] for t in toks]


@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_loop_batch_draft_fused_one_read(tmp_path, monkeypatch, name):
    h = _head(tmp_path, name)
    ds = _slots(h, seed=3)
    for d in ds:
        d.depth = 3
    solo = [d.propose(3) for d in ds]
    bd = LoopBatchDraft(ds)
    bd.want_ps = True
    reads = count_reads(monkeypatch)
    dd = bd.run([d.pending() for d in ds])
    assert reads == (["numpy"] if h.kind == "selector" else ["tolist"]), reads     # the draft's one read (the [N, depth] tensor is built from host lists)
    monkeypatch.undo()
    assert dd.tolist() == solo and bd.stats["fused"] == 1 and len(bd.last_ps) == 3
    monkeypatch.setattr(type(ds[0]), "batch_propose", staticmethod(lambda drs, depth: None))   # a hook that declines: one propose per slot
    bd2 = LoopBatchDraft(ds)
    assert bd2.run([1, 1, 1]).tolist() == solo and "fused" not in bd2.stats


def test_batch_propose_pads_a_slot_out_of_step_and_mixed_heads(tmp_path):
    h = _head(tmp_path, "dflash")
    ds = _slots(h, seed=5)
    for d in ds:
        d.depth = 3
    ds[1].push([77])                                                   # a pushed token whose row is not fed: no draft for that slot
    dd = LoopBatchDraft(ds).run([None] * 3).tolist()
    assert dd[1] == [0, 0, 0] and dd[0] == ds[0].propose(3) and dd[2] == ds[2].propose(3)
    (tmp_path / "o").mkdir()
    other = _slots(_head(tmp_path / "o", "dflash"), seed=5)[0]
    other.depth = 3
    assert ContextDrafter.batch_propose([ds[0], other], 3) is None   # two heads: the per-slot loop
    bd = LoopBatchDraft([ds[0], other])
    assert bd.run([1, 1]).tolist() == [ds[0].propose(3), other.propose(3)] and "fused" not in bd.stats


@pytest.mark.parametrize("causal", [False, True])
def test_short_depth_runs_half_the_block(tmp_path, monkeypatch, causal):
    """several lanes reading few drafts run half the trained block: same drafts where the block is causal; a lone lane keeps the trained block"""
    h = _head(tmp_path, next(iter(BP.SCENARIOS)))
    for ly in h.layers:
        ly.causal = causal
    half, fits = h.block // 2, h.block // 2 - (0 if h.sfa else 1)
    assert h._pass_rows(2, fits) == half and h._pass_rows(2, fits + 1) == h.block
    assert h._pass_rows(1, fits) == h.block and h._pass_rows(2, None) == h.block
    ds = _slots(h)
    sts, anc, pos = [d.state for d in ds], [d.ids[-1] for d in ds], [len(d.ids) - 1 for d in ds]
    ran = []
    real = HO.block_forward
    monkeypatch.setattr(HO, "block_forward", lambda *a: ran.append(a[-1]) or real(*a))
    cut, cut_ps = h.draft_conf_many(sts, anc, pos, fits)
    monkeypatch.setenv("KYOJIN_SPEC_BLOCK_CUT", "0")
    full, full_ps = h.draft_conf_many(sts, anc, pos, fits)
    assert ran == [half, h.block] and [len(t) for t in cut] == [fits] * len(ds)
    if causal:
        assert cut == full
        np.testing.assert_allclose(np.array(cut_ps), np.array(full_ps), atol=1e-5)
