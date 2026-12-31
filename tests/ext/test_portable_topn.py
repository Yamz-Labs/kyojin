"""portable_topn_rank (one launch, n > 64) == torch.topk(sorted) order on distinct scores; ties to the lower id; ok == isfinite."""
import pytest
pytest.importorskip("torch")
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU + the built ext")


@pytest.mark.parametrize("P,n,R", [(2056, 512, 1), (300, 100, 2), (8192, 512, 1), (64, 64, 3)])
def test_rank_topn_equals_torch_topk(P, n, R):
    from kyojin_core.ext import portable_glue
    g = torch.Generator().manual_seed(P)
    sc = torch.randn(R, P, generator=g).cuda()
    sc[:, P // 3:P // 3 + 5] = -float("inf")
    hit = portable_glue.try_portable_topn(sc, n)
    if hit is None:
        pytest.skip("ext without portable_topn_rank")
    v, i, ok = hit
    tv, ti = sc.topk(n, dim=1)
    assert torch.equal(v, tv) and torch.equal(i[torch.isfinite(tv)], ti[torch.isfinite(tv)])
    assert torch.equal(ok, torch.isfinite(tv))


def test_ties_go_to_lower_id():
    from kyojin_core.ext import portable_glue
    sc = torch.zeros(1, 200).cuda()
    hit = portable_glue.try_portable_topn(sc, 70)
    if hit is None:
        pytest.skip("ext without portable_topn_rank")
    assert hit[1][0].tolist() == list(range(70))


def _sel(sc, n):
    from kyojin_core.ext import portable_glue
    if portable_glue._ext_fn("portable_topn_sel") is None:
        pytest.skip("ext without portable_topn_sel")
    return portable_glue.try_portable_topn(sc, n)


@pytest.mark.parametrize("P,n,R", [(1024, 512, 1), (2056, 512, 1), (4099, 70, 2), (8192, 512, 1), (8192, 1024, 1), (5000, 2500, 3), (7777, 1, 2)])
def test_radix_select_equals_torch_topk(P, n, R):
    g = torch.Generator().manual_seed(P + n)
    sc = torch.randn(R, P, generator=g).cuda()
    sc[:, P // 3:P // 3 + 5] = -float("inf")
    sc[:, P // 5] = float("inf")
    v, i, ok = _sel(sc, n)
    tv, ti = sc.topk(n, dim=1)
    assert torch.equal(v, tv) and torch.equal(i, ti)
    assert torch.equal(ok, torch.isfinite(tv))


@pytest.mark.parametrize("P,n", [(1024, 70), (5000, 512), (8192, 1024), (8000, 700)])
def test_radix_select_ties_signed_zero_and_masked(P, n):
    g = torch.Generator().manual_seed(P)
    sc = torch.randint(-3, 4, (2, P), generator=g).float().cuda()          # heavy ties
    sc[0, ::7] = -0.0
    sc[1, 3::11] = float("-inf")                                          # an invalid-block mask
    v, i, ok = _sel(sc, n)
    scc = sc.cpu().tolist()
    for r in range(2):
        order = sorted(range(P), key=lambda j: (-scc[r][j], j))[:n]   # value desc, lower id first; -0 == +0
        assert i[r].tolist() == order and v[r].tolist() == [scc[r][j] for j in order]
    assert torch.equal(ok, torch.isfinite(v))


def test_radix_select_all_equal_and_all_masked():
    sc = torch.full((1, 3000), float("-inf")).cuda()
    v, i, ok = _sel(sc, 512)
    assert i[0].tolist() == list(range(512)) and not ok.any()
    sc = torch.zeros(1, 3000).cuda()
    v, i, ok = _sel(sc, 512)
    assert i[0].tolist() == list(range(512)) and ok.all()
