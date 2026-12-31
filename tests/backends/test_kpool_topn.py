"""kpool_topn: one-launch decode selection == sc.topk(n, dim=1) + isfinite (distinct scores: same ids, same order; -inf padding: finite part equal, ok flags equal)."""
import pytest

torch = pytest.importorskip("torch")

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernel")


def test_cpu_path_is_torch_topk():
    from kyojin_core.backends.kpool_pf import topn as _kt_topn
    sc = torch.randn(3, 40)
    v, i, ok = _kt_topn(sc, 7)
    tv, ti = sc.topk(7, dim=1)
    assert torch.equal(v, tv) and torch.equal(i, ti) and bool(ok.all())


@gpu
@pytest.mark.parametrize("R,P,n,masked", [(1, 136, 8, 0), (1, 136, 7, 100), (1, 1024, 16, 600), (4, 2056, 8, 2000), (8, 300, 32, 0), (1, 8192, 8, 7000), (2, 40, 40, 20), (1, 392, 392, 0), (1, 392, 392, 300)])
def test_matches_torch_topk(R, P, n, masked):
    from kyojin_core.backends import kpool_triton as KT
    g = torch.Generator(device="cuda").manual_seed(P + n)
    sc = torch.randn(R, P, device="cuda", generator=g)
    if masked:
        sc[:, P - masked:] = float("-inf")                     # positions the row cannot see yet
    assert n == P or KT.kpool_topn_ok(sc, n)
    v, i, ok = KT.kpool_topn(sc, n)
    tv, ti = sc.topk(n, dim=1)
    if n == P:                                                             # whole row: a set (ids ascending, ok = isfinite), same members as topk
        assert torch.equal(ok.sum(1), torch.isfinite(tv).sum(1))
        for r in range(R):
            assert set(i[r][ok[r]].tolist()) == set(ti[r][torch.isfinite(tv[r])].tolist())
        return
    assert torch.equal(ok, torch.isfinite(tv)) and torch.equal(v, tv)
    fin = ok
    assert torch.equal(i[fin], ti[fin])                                    # finite scores are distinct: same ids in the same order
    assert all(len(set(r.tolist())) == n for r in i)                       # invalid slots never repeat an id


@gpu
def test_capture_safe():
    from kyojin_core.backends import kpool_triton as KT
    sc = torch.randn(1, 136, device="cuda")
    KT.kpool_topn(sc, 8)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        v, i, ok = KT.kpool_topn(sc, 8)
    sc.copy_(torch.randn(1, 136, device="cuda"))
    g.replay()
    assert torch.equal(v, sc.topk(8, dim=1).values)
