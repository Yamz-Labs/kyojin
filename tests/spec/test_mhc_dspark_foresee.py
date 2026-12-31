# SPDX-License-Identifier: MIT
"""The mHC DSpark head ranks a sampled request's draft with the noise its target rows are drawn with (spec/draft_rank): a ranked table of candidates
and Markov bigram edges, the same text whatever is drafted, and nothing changes for a greedy request. Torch CPU."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402
from kyojin_core.spec.batch_spec import learn_ranked, ranked  # noqa: E402
from kyojin_core.spec.graph_spec import GraphSpec  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from kyojin_core.spec.heads.mhc_dspark import CANDIDATES, MhcDsparkHead  # noqa: E402
from tests.spec import toy_trunk as TW  # noqa: E402
from tests.spec.test_dspark_draft_many import BLOCK, CFG, V, _drafters, _source  # noqa: E402


def _head(**kw):
    return MhcDsparkHead("torch", CFG, TorchRef("cpu"), _source(), conf_threshold=0.0, **kw)


def _pick(seed, vocab=V):
    pk = S.make_pick(Sampling(temperature=1.0, seed=seed))
    pk.noise([0], vocab, torch.device("cpu"))                 # the width of a noise row is known from the first draw
    return pk


def _draft(head, d, pick):
    head.rank_with(pick)
    try:
        return head.draft_conf(d.state, d.ids[-1], len(d.ids) - 1), head.shown()
    finally:
        head.rank_with()


def test_the_table_holds_the_greedy_chain_and_the_drafters_own_law():
    """the drafter's probabilities alone (no weight on the noise) walk the head's own greedy draft: the candidates and the edges are those of its chain"""
    head = _head()
    assert head.candidates == min(CANDIDATES, V)
    for d in _drafters(head, 6):
        (greedy, conf), none = _draft(head, d, None)
        assert none is None
        head.rank_with(_pick(1))
        head.trust.ab = np.array([1.0, 0.0])
        head.rank_with()
        (toks, ps), shown = _draft(head, d, _pick(1))
        assert toks == greedy and ps != conf and all(0 < p <= 1 for p in ps)
        ids, aux = shown
        assert ids.shape == (BLOCK, CANDIDATES) and aux.shape == (BLOCK, CANDIDATES * CANDIDATES + CANDIDATES)
        q = aux[:, :CANDIDATES * CANDIDATES].reshape(BLOCK, CANDIDATES, CANDIDATES)
        np.testing.assert_allclose(q.sum(-1), 1.0, rtol=1e-5)
        np.testing.assert_array_equal(q[0], np.broadcast_to(q[0][:1], q[0].shape))        # position 0 follows the anchor alone


def test_noise_moves_the_draft_and_a_grammar_or_greedy_lane_keeps_the_heads():
    head = _head()
    ds = _drafters(head, 8)
    plain = [_draft(head, d, None)[0] for d in ds]
    seen = [_draft(head, d, _pick(10 + i))[0] for i, d in enumerate(ds)]
    assert [t for t, _ in seen] != [t for t, _ in plain]
    assert [_draft(head, d, None)[0] for d in ds] == plain
    unknown = S.make_pick(Sampling(temperature=1.0, seed=3))          # no draw yet: its noise is not known
    got, shown = _draft(head, ds[0], unknown)
    assert got == plain[0] and shown is None


def test_a_lane_drafted_alone_in_a_batch_is_ranked_and_teaches_the_head():
    """a head without a batched pass (torch) drafts its lanes one by one: each still meets its own request's noise, the greedy one none"""
    head = _head()
    a, g, b = _drafters(head, 3)
    plain = [d.propose(BLOCK) for d in (a, g, b)]
    with ranked([a, g, b], [_pick(5), None, _pick(6)]):
        got = [d.propose_conf(BLOCK)[0] for d in (a, g, b)]
    assert head.picks == () and got[1] == plain[1] and g.shown is None and a.shown is not None and b.shown is not None
    assert got[0] == _draft(head, a, _pick(5))[0][0] and got[2] == _draft(head, b, _pick(6))[0][0]
    n = head.trust.n
    learn_ranked(a, [int(a.shown[0][0, 0])])
    assert head.trust.n == n + 1 and a.shown is None
    assert [d.propose(BLOCK) for d in (a, g, b)] == plain                    # outside the round nobody is ranked


@pytest.mark.parametrize("sp", [dict(temperature=1.0), dict(temperature=0.7, top_p=0.9, top_k=8)])
def test_a_seed_has_one_text_ranked_or_not(sp):
    """the law: plain sampling's text, with the head's greedy drafts and with drafts ranked by the noise (they differ, the draws do not)"""
    cfg = dict(CFG, hidden_size=TW.D, vocab_size=TW.V, dspark_target_layer_ids=[1])
    src = _source(TW.D, TW.V, taps=1)                                     # the head at the toy trunk's width and vocabulary
    learned = 0
    for seed in range(8):
        texts, drafts, heads = [], [], []
        for candidates in (0, CANDIDATES, None):
            pick = S.make_pick(Sampling(seed=seed, **sp))
            if candidates is None:                                        # no drafting at all
                gs = GraphSpec(TW._ex(taps=True), ContextDrafter(MhcDsparkHead("torch", cfg, TorchRef("cpu"), src)), ["l1.out"], depth=0, graph=False)
            else:
                head = MhcDsparkHead("torch", cfg, TorchRef("cpu"), src, conf_threshold=0.0)
                head.candidates = candidates
                seen, inner = [], head._draft_conf_many

                def spy(*a, _inner=inner, _seen=seen):
                    out = _inner(*a)
                    _seen.append(out[0][0])
                    return out
                head._draft_conf_many = spy
                gs = GraphSpec(TW._ex(taps=True), ContextDrafter(head), ["l1.out"], depth=3, graph=False)
                drafts.append(seen)
                heads.append(head)
            texts.append(gs.generate(TW.IDS, 40, pick=pick))
        assert texts[0] == texts[1] == texts[2]
        assert drafts[0] and drafts[1] and drafts[0] != drafts[1]
        assert heads[0].trust is None or heads[0].trust.n == 0
        learned += heads[1].trust.n
        assert heads[1].picks in ((), (None,))                                # the request's noise is forgotten
    assert learned > 0                                                        # and the draws taught the head
