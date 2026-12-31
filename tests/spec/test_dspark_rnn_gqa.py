# SPDX-License-Identifier: MIT
"""DSpark head block pass with grouped-query attention (NH query heads over NKV < NH KV heads): the query heads of a KV head attend to its
context once (no per-query-head copy of the KV). Exactness check that does not depend on how the op is written: the GQA head equals the
same head made multi-head (every KV head's weights duplicated for its query heads), on the block's hidden rows and on the drafts."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

V, H, HD, FF, R, BLOCK, WIN = 64, 16, 8, 24, 6, 6, 4


def _head(nh, nkv, seed=0, dup_from=None):
    """a toy head; dup_from=(gqa head): the same weights with each KV head repeated for its query heads (an MHA head, nkv == nh)"""
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, sc=0.3: (torch.randn(*s, generator=g) * sc)
    bf = torch.bfloat16
    h = object.__new__(DsparkRnnHead)
    h.H, h.L, h.NH, h.NKV, h.HD, h.ff, h.eps, h.theta = H, 2, nh, nkv, HD, FF, 1e-6, 1e4
    h.window, h.block, h.rank, h.n_taps, h.vocab, h.scale = WIN, BLOCK, R, 2, V, HD ** -0.5
    h.dev, h.depth = torch.device("cpu"), 3
    h.wts = torch.softmax(rn(3, 2), -1)
    h.mask_embed, h.norm_w = rn(H), 1 + rn(H, sc=0.05)
    qd, kvd = nh * HD, nkv * HD
    h.layers = [dict(dn=1 + rn(H, sc=0.05), inn=1 + rn(H, sc=0.05), post=1 + rn(H, sc=0.05), qn=1 + rn(HD, sc=0.05), kn=1 + rn(HD, sc=0.05),
                     knc=1 + rn(HD, sc=0.05), wqkv=rn(qd + 2 * kvd, H).to(bf), wkvc=rn(2 * kvd, H).to(bf), wo=rn(H, qd).to(bf),
                     wgu=rn(2 * FF, H).to(bf), wd=rn(H, FF).to(bf), local=(l == 0)) for l in range(2)]
    h.mnorm = 1 + rn(H, sc=0.05)
    h.w1, h.wj, h.bj = rn(V, R).to(bf), rn(3 * R, 2 * R + 2 * H).to(bf), rn(3 * R)
    emb, head = rn(V, H, sc=1.0), rn(V, H, sc=1.0)
    h._embed = lambda ids: emb[ids].reshape(-1, H)
    h._head_raw = lambda x: (x.float() @ head.T)[..., :V]
    h.M, h.c0 = rn(V, R, sc=2.0).to(bf), rn(V)
    if dup_from is not None:
        src = dup_from
        rep = src.NH // src.NKV
        sq, skv = src.NH * HD, src.NKV * HD

        def dup(w):                                                       # [NKV * HD, H] -> [NKV * rep * HD, H]: KV head j serves query heads j*rep ..
            return w.reshape(src.NKV, HD, H).repeat_interleave(rep, 0).reshape(-1, H)
        for ly, sl in zip(h.layers, src.layers):
            ly.update(sl)
            w = sl["wqkv"]
            ly["wqkv"] = torch.cat([w[:sq], dup(w[sq:sq + skv]), dup(w[sq + skv:])]).contiguous()
            w = sl["wkvc"]
            ly["wkvc"] = torch.cat([dup(w[:skv]), dup(w[skv:])]).contiguous()
        for k in ("wts", "mask_embed", "norm_w", "mnorm", "w1", "wj", "bj", "_embed", "_head_raw", "M", "c0"):
            setattr(h, k, getattr(src, k))
    return h


def _drafter(h, n_ctx, seed=1):
    d = ContextDrafter(h)
    d.state = h.new_state(64) if hasattr(h, "new_state") else d.state
    d.reset(list(range(3, 3 + n_ctx)))
    d.feed(torch.randn(n_ctx, 2 * H, generator=torch.Generator().manual_seed(seed)))
    d.push([7])
    return d


@pytest.mark.parametrize("n_ctx", [3, 9, 20])                             # inside / past the local window (WIN 4)
def test_gqa_block_equals_the_duplicated_kv_mha_head(n_ctx):
    gqa = _head(4, 2)
    mha = _head(4, 4, dup_from=gqa)
    dg, dm = _drafter(gqa, n_ctx), _drafter(mha, n_ctx)
    pos = len(dg.ids) - 1
    cg, cm = gqa._block(dg.state, dg.ids[-1], pos, BLOCK - 1), mha._block(dm.state, dm.ids[-1], pos, BLOCK - 1)
    assert torch.allclose(cg["hid"], cm["hid"], atol=1e-5, rtol=1e-4), (cg["hid"] - cm["hid"]).abs().max()
    assert dg.propose(BLOCK - 1) == dm.propose(BLOCK - 1)


def test_mqa_single_kv_head():
    gqa = _head(4, 1, seed=3)
    mha = _head(4, 4, seed=3, dup_from=gqa)
    dg, dm = _drafter(gqa, 9), _drafter(mha, 9)
    assert dg.propose(BLOCK - 1) == dm.propose(BLOCK - 1)


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("n_ctx,full", [(3, False), (20, False), (20, True)])
def test_fixed_depth_draft_equals_the_confidence_draft(dev, n_ctx, full):
    """draft() (one pass over the caches' live rows) == draft_conf() at every depth, the context store untouched; full: no free row left for the block"""
    h = _head(4, 2, seed=5)
    emb, head = h._embed(torch.arange(V)).to(dev), h._head_raw(torch.eye(H)).T.contiguous().to(dev)
    h._embed, h._head_raw = lambda ids: emb[ids].reshape(-1, H), lambda x: x.float() @ head.T
    for k in ("wts", "mask_embed", "norm_w", "mnorm", "w1", "wj", "bj", "M", "c0"):
        setattr(h, k, getattr(h, k).to(dev))
    h.layers = [{k: v if k == "local" else v.to(dev) for k, v in ly.items()} for ly in h.layers]
    h.dev = torch.device(dev)
    st = h.new_state(64)
    h.observe(st, torch.randn(n_ctx, 2 * H, generator=torch.Generator().manual_seed(2)).to(dev), 0)
    if full:                                                              # layer 1 is the global one: its cache ends at the context
        st.k[1], st.v[1], st.kpos[1], st.cap = st.k[1][:n_ctx].clone(), st.v[1][:n_ctx].clone(), st.kpos[1][:n_ctx].clone(), n_ctx
    keep = [x[:n_ctx].clone() for x in (st.k[1], st.v[1], st.kpos[1])]
    got = [h.draft(st, 7, n_ctx, n) for n in range(1, BLOCK)]
    want = h.draft_conf(st, 7, n_ctx, BLOCK - 1)[0]
    assert got == [want[:n] for n in range(1, BLOCK)] and len(want) == BLOCK - 1
    assert all(torch.equal(a, b[:n_ctx]) for a, b in zip(keep, (st.k[1], st.v[1], st.kpos[1]))) and st.k[1].shape[0] >= n_ctx + BLOCK


def test_the_captured_draft_equals_the_eager_one(monkeypatch):
    """the recorded pass reads its position from the device and a power-of-two window of the store: same drafts and chain as the eager pass at
    every position, after a rewind and after a clear, one graph per window"""
    from types import SimpleNamespace as NS

    from kyojin_core.graph.ops import get_ops
    runs = []
    monkeypatch.setattr(type(get_ops("torch")), "graph_fn", lambda self, fn, key, states: NS(run=lambda: runs.append(key()) or fn()))
    # attention summed in fp32: a bf16 sum over the longer window rounds otherwise on x86 (probabilities move by up to 5e-4)
    T = type(get_ops("torch"))
    attend = T.block_attend
    monkeypatch.setattr(T, "block_attend", lambda self, q, kk, vv, mask, scale: attend(self, q.float(), kk.float(), vv.float(), mask.float(), scale))
    eager, graph = _head(4, 2, seed=5), _head(4, 2, seed=5)
    eager._capt, graph._capt = False, True
    a, b = eager.new_state(2048), graph.new_state(2048)
    taps = torch.randn(1100, 2 * H, generator=torch.Generator().manual_seed(2))

    def same(pos, n):
        (t, p, c), (u, q, d) = eager.draft_conf(a, 7, pos, n), graph.draft_conf(b, 7, pos, n)
        assert u[:n] == t and torch.allclose(torch.tensor(q[:n]), torch.tensor(p), atol=1e-5) and len(u) >= n
        if len(u) == n:
            assert graph.draft_more(b, d, 2)[0] == eager.draft_more(a, c, 2)[0]

    def feed(lo, hi):
        for h, s in ((eager, a), (graph, b)):
            h.observe(s, taps[lo:hi], lo)
    feed(0, 9); same(9, 3)
    feed(9, 12); same(12, 3); same(12, 1)
    for h, s in ((eager, a), (graph, b)):
        h.truncate(s, 5)
    same(5, 3)
    assert len(set(runs)) == 1
    feed(5, 1100); same(1100, 3)
    assert len(set(runs)) == 2
    for h, s in ((eager, a), (graph, b)):
        h.clear(s)
    feed(0, 6); same(6, 3)
    assert len(set(runs)) == 2
