"""Sampled serving on torch (CPU here): the nucleus reads nothing on the host, a caller that reads its draw anyway gets the exact law in that one read,
and a vocabulary's shortlist comes from topk. No GPU, no mlx."""
import sys
import types

import numpy as np
import pytest

from kyojin_core.engine import pick as P
from kyojin_core.server.api import Sampling
from kyojin_core.spec import sampler as S
from kyojin_core.spec.tree import DraftTree

torch = pytest.importorskip("torch")
from kyojin_core.backends import torch_sampler, torch_topk  # noqa: E402

V = 5000                                                               # flat rows of this width: 4750 tokens in a 0.95 nucleus, TOP = 1024
SP = dict(temperature=0.9, top_p=0.95)


def rows(kind: str, n: int = 1):
    x = torch.randn(n, V, generator=torch.Generator().manual_seed(1))
    return x * {"flat": 0.01, "peaked": 8.0}[kind]


def forbid_reads(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("host read")
    for name in ("__bool__", "__int__", "__float__", "item", "tolist"):
        monkeypatch.setattr(torch.Tensor, name, refuse)


@pytest.mark.parametrize("kind", ["flat", "peaked"])
@pytest.mark.parametrize("kw", [{}, {"exact": False}, {"late": []}])
def test_target_probs_reads_nothing_on_the_host(kind, kw, monkeypatch):
    x = rows(kind, 3)
    forbid_reads(monkeypatch)
    S.target_probs(x, Sampling(**SP), **kw)


def test_an_explicit_exact_false_reaches_the_nucleus(monkeypatch):
    seen, real = [], S.nucleus
    monkeypatch.setattr(S, "nucleus", lambda pr, p, k, exact: (seen.append(exact), real(pr, p, k, exact))[1])
    S.target_probs(rows("peaked"), Sampling(**SP), exact=False)
    S.target_probs(rows("peaked"), Sampling(**SP))
    assert seen == [False, True]


def exact_draws(logits, sp, seed, n):
    """the reference stream: the full sort, one multinomial a token"""
    g = torch.Generator().manual_seed(seed)
    p = S.target_probs(logits, sp)
    return [int(torch.multinomial(p, 1, generator=g)) for _ in range(n)]


@pytest.mark.parametrize("kind", ["flat", "peaked"])
def test_a_read_draw_is_the_exact_draw_and_keeps_its_stream(kind):
    x, sp = rows(kind)[0], Sampling(seed=7, **SP)
    want = exact_draws(x, sp, 7, 40)
    pk = S.make_pick(sp)
    assert [pk(x) for _ in range(40)] == want
    pk = S.make_pick(sp)
    assert [P.pick_rows([pk], [x], S.target_probs, torch_sampler)[0] for _ in range(40)] == want
    if kind == "flat":
        ids = torch.sort(S.target_probs(x, sp), descending=True, stable=True).indices
        assert set(want) - set(ids[:1024].tolist()), "the case must draw outside the shortlist"


def test_grouped_lanes_redraw_from_their_own_streams():
    x = [rows("flat")[0], rows("flat")[0].flip(0)]
    sps = [Sampling(seed=s, **SP) for s in (3, 4)]
    picks = [S.make_pick(s) for s in sps]
    got = [P.pick_rows(picks, x, S.target_probs, torch_sampler) for _ in range(20)]
    assert got == [list(t) for t in zip(*(exact_draws(x[i], sps[i], sps[i].seed, 20) for i in range(2)))]


def test_a_step_launched_ahead_reads_nothing(monkeypatch):
    picks, x = [S.make_pick(Sampling(seed=1, **SP)), None], [rows("flat")[0], rows("flat")[0]]
    forbid_reads(monkeypatch)
    t, host = P.launch_rows(picks, x, S.target_probs, torch_sampler)
    assert host is None and t.shape == (2,)


def test_a_round_reads_sampled_and_greedy_rows_once(monkeypatch):
    sps = [Sampling(seed=11, **SP), None, Sampling(seed=12, **SP), None]
    logits = [rows("flat", 1), rows("peaked", 1), rows("peaked", 1), rows("flat", 1)]
    lists = [[0], [0], [0], [0]]
    want = [[exact_draws(lg[0], sp, sp.seed, 1)[0] if sp else int(lg[0].argmax())] for sp, lg in zip(sps, logits)]
    reads, real = [], torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: (reads.append(1), real(self))[1])
    r = S.SampledRows([None if s is None else S.make_pick(s) for s in sps])
    v = types.SimpleNamespace(logits=logits)
    assert [r.tokens(v, lists, i) for i in range(4)] == want
    assert len(reads) == 2                      # the round, and the one redraw of the flat sampled row


def test_a_tree_round_redraws_exactly():
    sp = Sampling(seed=5, **SP)
    x = rows("flat", 3)
    pk = S.make_pick(sp)
    want = [int((S.target_probs(x[r], sp) / pk.noise([d], V, "cpu")[0]).argmax()) for r, d in enumerate((0, 1, 1))]      # one noise a depth
    tree = DraftTree(0)
    tree.add(0, 1, 0.0), tree.add(0, 2, 0.0)
    assert S.SampledRows([S.make_pick(sp)]).round([x], [tree])[0] == want


def test_one_row_of_a_vocabulary_takes_topk(monkeypatch):
    seen = {"topk": 0, "widths": []}

    class OnCard(torch.Tensor):
        is_cuda = property(lambda self: True)

        def topk(self, *a, **k):
            seen["topk"] += 1
            return torch.Tensor.topk(self.as_subclass(torch.Tensor), *a, **k)

    def cut_ties(x, value, need, out):                                  # the reference of the Triton kernel, ids above the value already in place
        x = x.as_subclass(torch.Tensor)
        for r in range(x.shape[0]):
            n = int(need[r])
            if n:
                out[r, out.shape[1] - n:] = (x[r] == value[r]).nonzero()[:n, 0]
        return out

    monkeypatch.setitem(sys.modules, "kyojin_core.backends.triton_kpool_ids", types.SimpleNamespace(cut_ties=cut_ties))
    real = torch.sort
    monkeypatch.setattr(torch, "sort", lambda x, *a, **k: (seen["widths"].append(x.shape[-1]), real(x, *a, **k))[1])
    x = torch.from_numpy(np.random.default_rng(0).permutation(152064).astype(np.float32))[None]
    ids = torch_topk.top_ids(x.as_subclass(OnCard), 64)
    assert seen["topk"] == 1 and max(seen["widths"], default=0) <= 64              # no sort of the row
    assert torch.equal(ids.as_subclass(torch.Tensor).sort(1).values, x.topk(64, 1).indices.sort(1).values)


def test_what_follows_is_queued_with_the_drawn_row_before_it_is_read():
    """a lone sampled round hands its target row to the next draft first; host rows have none to hand"""
    x = torch.randn(3, V, generator=torch.Generator().manual_seed(1))
    a, b = (S.SampledRows([S.make_pick(Sampling(temperature=1.0, seed=4))]) for _ in range(2))
    seen = []
    got = a.round([x], [[0, 1, 2]], behind=lambda row: seen.append(row.tolist()))
    assert got == b.round([x], [[0, 1, 2]]) and seen == [got[0]]
    assert a.round([x.numpy()], [[0, 1, 2]], behind=lambda row: seen.append(row)) and len(seen) == 1
