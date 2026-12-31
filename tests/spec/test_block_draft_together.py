# SPDX-License-Identifier: MIT
"""The block drafter's passes over N sessions at once: the chain read on the host off the selector's edges (HO.chains) == the chain walked step by step
on the device; a batch drafts no more head rows than the round can verify; and, on a card, the one-launch attention and ring writes
(backends/draft_triton) give what the per-session loops give, and one feed of every session's rows what each session's own feed gives."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.spec import block_pack as BP  # noqa: E402
from tests.spec.test_block_draft_many import _slots  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx, _head  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec import head_ops as HO  # noqa: E402
from kyojin_core.spec.batch_spec import LoopBatchDraft  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

CUDA = pytest.mark.skipif(not torch.cuda.is_available() or bool(torch.version.hip), reason="backends/draft_triton is served on CUDA")


class _Steps:
    """the torch table as one that traces: block_pick walks the chain step by step"""

    def __init__(self, o):
        self.o, self.TRACES = o, True

    def __getattr__(self, name):
        return getattr(self.o, name)


def _args(ds):
    return [d.state for d in ds], [d.ids[-1] for d in ds], [len(d.ids) - 1 for d in ds]


def test_chain_off_the_edges_is_the_stepped_chain(tmp_path):
    h = _head(tmp_path, "dflash")
    assert h.kind == "selector"
    sts, anc, pos = _args(_slots(h, seed=11))
    o = get_ops("torch")
    lg, rows = h.block_logits_many(sts, anc, pos)
    a = o.as_long(anc, h.dev)
    stepped = HO.block_pick(_Steps(o), h, lg, rows, a).numpy()
    toks, ps = HO.chains(HO.block_pick(o, h, lg, rows, a).numpy())
    assert toks == stepped[0].astype(int).tolist()
    np.testing.assert_allclose(np.array(ps), stepped[1], atol=1e-6)


@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_a_batch_drafts_no_more_than_the_round_verifies(tmp_path, name, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC_BLOCK_CUT", "0")          # the trained block: a shorter depth is a prefix of the longer one
    ds = _slots(_head(tmp_path, name), seed=3)
    for d in ds:
        d.depth = 5
    bd = LoopBatchDraft(ds)
    bd.want_ps = True
    pend = [d.pending() for d in ds]
    full, ps = bd.run(pend), bd.last_ps
    short = bd.run(pend, depth=2)
    assert short.shape == full.shape and short[:, :2].tolist() == full[:, :2].tolist() and short[:, 2:].abs().sum() == 0
    np.testing.assert_allclose(np.array(bd.last_ps), np.array([p[:2] for p in ps]), atol=1e-6)


def _rings(h, sts, i):
    return [(st.k[i], st.v[i], st.p[i]) for st in sts]


def _cuda_slots(tmp_path, name, rows):
    """one head on the card, a session per entry of `rows` with that many context rows (one past the sliding ring wraps)"""
    h = _head(tmp_path, name, "cuda", window=48)          # sliding rings a joint feed fits in
    ds = []
    for n, T in enumerate(rows):
        d = ContextDrafter(h)
        d.reset(list(range(100, 100 + T)))
        d.feed(_ctx(np.random.default_rng(n).standard_normal((T, 2 * BP.D)).astype(np.float32), "cuda"), 0)
        d.push([n + 3])
        ds.append(d)
    return h, ds


@CUDA
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("window", [0, 7])
@pytest.mark.parametrize("R", [200, 1100])                                       # a short ring, and one cut into parts for several programs
def test_one_launch_attention_is_the_loop(causal, window, R):
    o = get_ops("torch")
    N, B, NH, NKV, D = 3, 16, 8, 2, 64
    g = torch.Generator("cuda").manual_seed(5)
    rand = lambda *s: torch.randn(*s, device="cuda", generator=g)
    q, k, v = rand(N, B, NH, D), rand(N, B, NKV, D), rand(N, B, NKV, D)
    fed, anchors = [3, R, 90], [3, R + 60, 90]                                    # few rows, a wrapped ring, rows past the anchor unseen
    rings = []
    for n in range(N):
        p = torch.full((R,), -1e9, device="cuda")
        for x in range(max(0, anchors[n] - fed[n]), anchors[n] + (10 if n == 2 else 0)):
            p[x % R] = x
        rings.append((rand(NKV, R, D).bfloat16(), rand(NKV, R, D).bfloat16(), p))
    w = window if causal else 0
    got = o.draft_attend_sessions(q, k, v, rings, torch.tensor(anchors, device="cuda"), w, 0, causal)
    if got is None:
        pytest.skip("this card does not serve the one-launch draft attention")
    j = torch.arange(B, device="cuda")
    for n, (ck, cv, cp) in enumerate(rings):
        ok = ((cp[None] >= 0) & (cp[None] < anchors[n])).expand(B, R)
        if w:
            ok = ok & (cp[None] > anchors[n] + j[:, None] - w)
        okb = (j[None] <= (j[:, None] if causal else B)).expand(B, B)
        ref = o.draft_attend(q[n].permute(1, 0, 2), k[n].permute(1, 0, 2), v[n].permute(1, 0, 2), ck, cv, torch.cat([ok, okb], 1))
        torch.testing.assert_close(got[n * B:(n + 1) * B], ref, atol=2e-2, rtol=2e-2)


@CUDA
@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_together_is_each_alone(tmp_path, monkeypatch, name):
    """the block's logits, the drafts, and a joint feed of new rows: every session as on its own"""
    h, ds = _cuda_slots(tmp_path, name, (23, 7, 40))
    if not get_ops("torch").draft_launches():
        pytest.skip("this card does not serve the joint passes")
    sts, anc, pos = _args(ds)
    lg, rows = h.block_logits_many(sts, anc, pos)
    with monkeypatch.context() as m:
        m.setattr(type(get_ops("torch")), "draft_launches", lambda self: False)
        ref = [h.block_logits(st, a, p) for st, a, p in zip(sts, anc, pos)]
    for n, (l1, r1) in enumerate(ref):
        torch.testing.assert_close(lg[n], l1, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(rows[n], r1, atol=2e-2, rtol=2e-2)

    twins = [h.new_state() for _ in ds]
    for t, st in zip(twins, sts):
        for i in range(len(h.layers)):
            t.k[i].copy_(st.k[i]); t.v[i].copy_(st.v[i]); t.p[i].copy_(st.p[i])
        t.n_ctx = st.n_ctx
    new = [_ctx(np.random.default_rng(20 + n).standard_normal((T, 2 * BP.D)).astype(np.float32), "cuda") for n, T in enumerate((3, 1, 9))]
    for d, x in zip(ds, new):
        d.feed(x[:1])
        if len(x) > 1:
            d.feed(x[1:])
    HO.flush_together(ds)
    assert not any(d._pend for d in ds), "every session's rows went through the joint pass"
    for t, st, x in zip(twins, sts, new):
        h.observe(t, x)
        assert int(st.n_ctx) == int(t.n_ctx)
        for i in range(len(h.layers)):
            torch.testing.assert_close(st.p[i], t.p[i], atol=0, rtol=0)
            torch.testing.assert_close(st.k[i].float(), t.k[i].float(), atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(st.v[i].float(), t.v[i].float(), atol=2e-2, rtol=2e-2)


def test_only_a_head_that_asks_for_it_is_given_the_length(tmp_path):
    """a head whose sessions each capture their own pass per length would evict and capture again at every change of length"""
    ds = _slots(_head(tmp_path, "dflash"), seed=3)
    assert LoopBatchDraft(ds).DEPTH
    ds[0].head.CUT_ROWS = False
    assert not LoopBatchDraft(ds).DEPTH
