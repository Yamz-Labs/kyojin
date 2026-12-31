"""The torch round and the numpy round share ONE sampler (spec/sampler.py): the same law on both array kinds."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402

SPS = [Sampling(temperature=0.8), Sampling(temperature=0.7, top_k=40, top_p=0.9, min_p=0.02), Sampling(temperature=1.2, top_p=0.5)]


def test_one_function_serves_both_array_kinds():
    x = np.random.default_rng(0).standard_normal((5, 300)).astype(np.float32)
    for sp in SPS:
        assert np.allclose(S.target_probs(x, sp), S.target_probs(torch.from_numpy(x), sp).numpy(), atol=1e-5)


@pytest.mark.parametrize("scale,k", [(3.0, 0), (0.0, 0), (3.0, 40), (0.1, 40)])   # peaked / flat rows; top_k bounds the candidates (no host read)
def test_nucleus_candidates_equal_full_sort(scale, k, monkeypatch):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(3)
    x = torch.randn(6, 4000, generator=g) * scale
    if k:
        x = x.masked_fill(x < x.topk(k, -1).values[:, -1:], float("-inf"))
    pr = torch.softmax(x, -1)
    v, i = pr.sort(dim=-1, descending=True, stable=True)                # equal probabilities at the cut: the lower token id stays
    want = pr.scatter(-1, i, v.masked_fill((v.cumsum(-1) - v) > 0.9, 0.0))
    reads = []
    orig = torch.Tensor.__bool__
    monkeypatch.setattr(torch.Tensor, "__bool__", lambda self: (reads.append(1), orig(self))[1])
    assert torch.equal(S.nucleus(pr, 0.9, k)[0], want)                  # exact: the default
    short, miss = S.nucleus(pr, 0.9, k, exact=False)                   # the candidates: the same set unless told they fall short
    assert torch.equal(short, want) if miss is None or not orig(miss) else not torch.equal(short, want)
    assert not reads


def test_equal_probabilities_at_the_cut_keep_the_lower_ids_on_both_array_kinds():
    x = np.zeros((2, 4000), dtype=np.float32)
    x[1, ::3] = 1.0
    sp = Sampling(temperature=1.0, top_p=0.5)
    a, b = S.target_probs(x, sp) > 0, S.target_probs(torch.from_numpy(x), sp).numpy() > 0
    for keep in (a, b):
        assert keep[0, :1990].all() and not keep[0, 2010:].any()
        n = keep[1, ::3].sum()
        assert keep[1, ::3][:n].all() and 0 < n < 1334 and not keep[1, 1::3].any()
