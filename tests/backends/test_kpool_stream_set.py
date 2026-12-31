"""the block selection of a prompt slice through the token indexer's streamed top-K (kpool_pf.stream_set) == the fp64 best visible blocks, tail or not"""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import kpool_pf as KP  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_a_cpu_call_keeps_the_scores():
    assert KP.stream_set(torch.zeros(2048, 32, 16), torch.zeros(32768, 16), torch.zeros(2048, 32), torch.arange(2048), 4, False, 512) is None


@gpu
@pytest.mark.parametrize("tail", [False, True])
@pytest.mark.parametrize("scale", [None, 0.25])
def test_streamed_blocks_are_the_exact_ones(tail, scale):
    T, H, d, P, k, n = 256, 32, 16, 8192, 4, 256
    g = torch.Generator("cuda").manual_seed(3)
    iq, pk, wt = (torch.randn(*s, device="cuda", generator=g) for s in ((T, H, d), (P, d), (T, H)))
    pk[5000:5100] = pk[100:200]                                                                 # equal scores: the lower id
    pos = torch.cat([torch.arange(8, 8 + T // 2), torch.arange(P * k - T // 2, P * k)]).cuda()  # rows with fewer visible blocks than n too
    got = KP.stream_set(iq, pk, wt.abs(), pos, k, tail, n, scale)
    assert got is not None
    sc = (torch.einsum("thd,pd->thp", iq.double(), pk.double()).clamp(min=0) * wt.abs().double()[:, :, None]).sum(1)
    vis = (torch.arange(P, device="cuda") * k + k - 1)[None] <= (pos - int(tail))[:, None]
    best = torch.sort(sc.masked_fill(~vis, -float("inf")), dim=1, descending=True, stable=True).indices[:, :n]
    want = torch.zeros(T, P, dtype=torch.bool, device="cuda").scatter_(1, best, True) & vis
    have = torch.zeros(T, P, dtype=torch.int32, device="cuda").scatter_add_(1, got[0], got[1].int())
    assert have.max() == 1 and torch.equal(have.sum(1), want.sum(1).int()) and (want ^ have.bool()).sum() <= 2      # fp32 ties of the cut
