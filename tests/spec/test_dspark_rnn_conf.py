# SPDX-License-Identifier: MIT
"""Inkling2 DSpark head confidence path (spec/heads/markov_rnn_head: draft_conf / draft_more, ContextDrafter.propose_conf / extend_conf):
the measured-depth controller (spec/policy.SpecController) reads a probability per draft and extends the chain one step at a time, so a
low-confidence tail is never verified. Same tokens as the fixed-depth draft, one host read per call."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402

V, H, NH, NKV, HD, FF, R, BLOCK, WIN = 64, 16, 2, 1, 8, 24, 6, 6, 4


def _head(seed=0):
    g = torch.Generator().manual_seed(seed)
    rn = lambda *s, sc=0.3: (torch.randn(*s, generator=g) * sc)
    bf = torch.bfloat16
    h = object.__new__(DsparkRnnHead)
    h.H, h.L, h.NH, h.NKV, h.HD, h.ff, h.eps, h.theta = H, 2, NH, NKV, HD, FF, 1e-6, 1e4
    h.window, h.block, h.rank, h.n_taps, h.vocab, h.scale = WIN, BLOCK, R, 2, V, HD ** -0.5
    h.dev, h.depth = torch.device("cpu"), 3
    h.wts = torch.softmax(rn(3, 2), -1)
    h.mask_embed, h.norm_w = rn(H), 1 + rn(H, sc=0.05)
    qd, kvd = NH * HD, NKV * HD
    h.layers = [dict(dn=1 + rn(H, sc=0.05), inn=1 + rn(H, sc=0.05), post=1 + rn(H, sc=0.05), qn=1 + rn(HD, sc=0.05), kn=1 + rn(HD, sc=0.05),
                     knc=1 + rn(HD, sc=0.05), wqkv=rn(qd + 2 * kvd, H).to(bf), wkvc=rn(2 * kvd, H).to(bf), wo=rn(H, qd).to(bf),
                     wgu=rn(2 * FF, H).to(bf), wd=rn(H, FF).to(bf), local=(l == 0)) for l in range(2)]
    h.mnorm = 1 + rn(H, sc=0.05)
    h.w1, h.wj, h.bj = rn(V, R).to(bf), rn(3 * R, 2 * R + 2 * H).to(bf), rn(3 * R)
    emb, head = rn(V, H, sc=1.0), rn(V, H, sc=1.0)
    h._embed = lambda ids: emb[ids].reshape(-1, H)
    h._head_raw = lambda x: (x.float() @ head.T)[..., :V]
    h.M, h.c0 = rn(V, R, sc=2.0).to(bf), rn(V)
    return h


def _drafter(h, n_ctx=9, seed=1):
    d = ContextDrafter(h)
    d.reset(list(range(3, 3 + n_ctx)))
    d.feed(torch.randn(n_ctx, 2 * H, generator=torch.Generator().manual_seed(seed)))
    d.push([7])
    return d


def test_conf_chain_equals_fixed_depth_draft():
    h = _head()
    d = _drafter(h)
    full = d.propose(BLOCK - 1)
    assert len(full) == BLOCK - 1
    t1, p1 = d.propose_conf(2)
    t2, p2 = d.extend_conf(1)
    t3, p3 = d.extend_conf(9)                                                 # capped at the block
    assert t1 + t2 + t3 == full and d.extend_conf(1) == ([], [])
    assert len(p1 + p2 + p3) == BLOCK - 1 and all(0.0 < p <= 1.0 for p in p1 + p2 + p3)
    for k in range(1, BLOCK):
        assert d.propose(k) == full[:k]                                       # the fixed-depth path is unchanged by the refactor
        assert d.propose_conf(k)[0] == full[:k]


def test_conf_is_the_probability_of_the_drafted_token():
    h = _head(2)
    d = _drafter(h, seed=3)
    toks, ps, c = h.draft_conf(d.state, d.ids[-1], len(d.ids) - 1, BLOCK - 1)
    c2 = h._block(d.state, d.ids[-1], len(d.ids) - 1, BLOCK - 1)            # replay the chain by hand: p = softmax(logits)[token]
    st, prev = torch.zeros(R), torch.tensor(d.ids[-1])
    for i, (t, p) in enumerate(zip(toks, ps)):
        j = h._mm(torch.cat([st, h.w1[prev].float(), c2["hid"][i + 1], d.state.rnn])[None], h.wj)[0] + h.bj
        gt, cd = torch.sigmoid(j[:R]), torch.tanh(j[R:2 * R])
        st = cd + gt * (st - cd)
        lg = c2["base"][i] + torch.nn.functional.linear(torch.tanh(j[2 * R:]).to(h.M.dtype)[None], h.M)[0].float()
        assert int(lg.argmax()) == t and abs(float(torch.softmax(lg, -1).max()) - p) < 1e-6
        prev = lg.argmax()
    assert len(set(round(p, 4) for p in ps)) > 1                             # a real per-draft confidence, not a constant


def test_one_host_read_per_call(monkeypatch):
    h = _head(4)
    d = _drafter(h, seed=5)
    reads = []
    for name in ("tolist", "item", "__int__", "__float__", "__bool__", "__index__"):
        orig = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, (lambda o, nm: lambda self, *a: (reads.append(nm), o(self, *a))[1])(orig, name))
    d.propose_conf(2)
    assert reads == ["tolist"], reads
    reads.clear()
    d.extend_conf(2)
    assert reads == ["tolist"], reads


def test_conf_interface_and_the_context_guard():
    assert callable(getattr(ContextDrafter, "propose_conf", None)) and callable(getattr(ContextDrafter, "extend_conf", None))
    h = _head(6)
    d = _drafter(h, seed=7)
    assert len(d.propose_conf(2)[0]) == 2
    assert d.propose_conf(0) == ([], []) and d.extend_conf(2) == ([], [])     # no stale chain from an earlier round
    d.propose_conf(2)
    d.push([8])                                                               # a token whose row is not fed: the head is behind, drafts nothing
    assert d.propose_conf(3) == ([], []) and d.extend_conf(2) == ([], [])


def test_graph_spec_with_the_ink2_conf_head_is_exact(monkeypatch):
    """GraphSpec (eager) + the measured controller on the toy head: the conf path is taken (deep tier armed), text == the target's greedy"""
    from tests.spec import test_spec_controller as SC
    from kyojin_core.spec import graph_spec as gsm
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "1")
    monkeypatch.setitem(__import__("kyojin_core.spec.policy", fromlist=["DEFAULTS"]).DEFAULTS, "ng_match", 0)

    class TapEx(SC.Ex):
        def run(self, tokens, pos, head_rows="last"):
            o = super().run(tokens, pos, head_rows)
            g = torch.Generator().manual_seed(int(pos[0]))
            o["t"] = torch.randn(int(tokens.numel()), 2 * H, generator=g)
            return o

    clock = SC.Clock()
    h = _head(8)
    dr = ContextDrafter(h)
    calls = {"conf": 0, "ext": 0}
    pc, ec = dr.propose_conf, dr.extend_conf
    dr.propose_conf = lambda k: (calls.__setitem__("conf", calls["conf"] + 1), pc(k))[1]
    dr.extend_conf = lambda n: (calls.__setitem__("ext", calls["ext"] + 1), ec(n))[1]
    gs = gsm.GraphSpec(TapEx(clock, SC.Cost()), dr, ["t"], graph=False)
    assert gs.conf and gs.pcap >= h.depth and dr.ext == gs.pcap - h.depth
    ids = [5, 9, 11, 2, 7, 3]
    out = gs.generate(ids, 40)
    assert out == SC.plain(ids, 40)
    assert calls["conf"] > 0 and gs.pol_last.n["head_rounds"] == calls["conf"]
