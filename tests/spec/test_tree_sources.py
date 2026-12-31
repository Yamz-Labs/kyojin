# SPDX-License-Identifier: MIT
"""the candidates a draft head reports for a tree (spec/tree.widen): the drafted chain is unchanged, its token leads its own position, a draft made
for another text gives none, and with the tree off nothing more is computed"""
import numpy as np
import pytest

from kyojin_core.spec import tree as T


def _check(dr, toks, ps):
    lv, chains = dr.tree_sources(len(toks))
    lat, a = T.Lattice.of(lv), 0
    assert chains == [] and len(lat) == len(toks)
    for d, (t, p) in enumerate(zip(toks, ps)):                       # along the drafted chain: its token first, the others after the same parent
        kids = lat.kids(d, a)
        assert len(kids) >= T.TOP and len({c for _, c, _ in kids}) == len(kids)
        assert kids[0][1] == t and np.exp(kids[0][0]) == pytest.approx(p, abs=1e-5) and sum(np.exp(x) for x, _, _ in kids) <= 1 + 1e-5
        a = kids[0][2]
    row = T.widen((dr,), 1, toks, 16)
    assert isinstance(row, T.DraftTree) and len(row) == 16 and list(row)[1:1 + len(toks)] == list(toks)
    dr.ids.append(5)                                                 # another text: these candidates are not its own
    assert dr.tree_sources(len(toks)) == ([], [])


@pytest.mark.parametrize("graph", [False, True])
def test_mtp_chain(graph, monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.cuda import graph_decode
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    from tests.spec.test_mtp_gqa_drafter import CFG, hid, weights
    from tests.spec.test_pack_mtp_graph_conf import _StubGraphFn
    monkeypatch.setattr(graph_decode, "GraphFn", _StubGraphFn)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    W, seq, got = weights(7), [1, 2, 3, 4, 5, 6], {}
    for rows in (0, 16):
        monkeypatch.setenv("KYOJIN_SPEC_TREE", str(rows))
        dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=3, graph=graph)
        T.tell(dr, True)
        dr.ext = 2
        dr.reset(seq)
        dr.feed(torch.cat([hid(t, j) for j, t in enumerate(seq)]))
        dr.push([7])
        a, b = dr.propose_conf(3), dr.extend_conf(2)
        got[rows] = a[0] + b[0], a[1] + b[1]
        if rows:
            _check(dr, *got[rows])
        else:
            assert dr.tree_sources(5) == ([], [])
    assert got[0][0] == got[16][0] and got[0][1] == pytest.approx(got[16][1], abs=1e-6)


@pytest.mark.parametrize("compile_on", [False, True])
@pytest.mark.parametrize("fmt", ["dflash", "speculators"])
def test_block_head(tmp_path, monkeypatch, fmt, compile_on):
    pytest.importorskip("mlx.core")
    from tests.mlx.test_mlx_block_draft_many import _drafters, _head
    head, got = _head(tmp_path, fmt, compile_on), {}
    for rows in (0, 16):
        monkeypatch.setenv("KYOJIN_SPEC_TREE", str(rows))
        dr = _drafters(head, seed=3)[0]
        T.tell(dr, True)
        got[rows] = dr.propose_conf(head.max_draft)
        if rows:
            _check(dr, *got[rows])
        else:
            assert dr.tree_sources(3) == ([], [])
    assert got[0][0] == got[16][0] and np.allclose(got[0][1], got[16][1], atol=1e-3)      # a selector's edges: one product instead of a sum per step


def test_a_recurrent_trunk_keeps_the_chain(monkeypatch):
    """its state after a row is one text's: the round verifies the chain, reads no runner-up, and serves the plain text"""
    pytest.importorskip("mlx.core")
    from kyojin_core.spec import head_ops as HO, round as R
    from tests.backends import test_mlx_graph_mtp as M
    monkeypatch.setenv("KYOJIN_SPEC_TREE", "16")
    seen, asked, real, pairs = [], [], T.DraftTree.walk, HO.top_pairs
    monkeypatch.setattr(HO, "top_pairs", lambda o, lg, top: asked.append(top) or pairs(o, lg, top))
    monkeypatch.setattr(R.DraftTree, "walk", lambda self, target: seen.append(real(self, target)) or seen[-1])
    w, _, _ = M._weights()
    text = M._plain_text(w, 40)
    toks, ev = M._run(M._engine(w, True), M.PROMPT, 40)
    assert M.PROMPT + toks == text and not seen and not any(asked)
    assert ev[2]["spec_rounds"] > 0
