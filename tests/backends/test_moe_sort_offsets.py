"""backends/moe_sort.sort_offsets: the one stable expert sort of every MoE prefill path (fq, grouped situ, mxfp4), on the CPU."""
import pytest
torch = pytest.importorskip("torch")

from kyojin_core.backends.moe_sort import sort_offsets


@pytest.mark.parametrize("n_bins,A", [(8, 37), (256, 4096), (40000, 3000)])
def test_matches_argsort_bincount(n_bins, A):
    g = torch.Generator().manual_seed(n_bins + A)
    flat = torch.randint(0, n_bins, (A,), generator=g)
    flat[: A // 7] = flat[0]                                   # a hot expert
    cache = {}
    for _ in range(2):                                         # second call reuses the cached bounds
        order, offs = sort_offsets(flat, n_bins, cache)
        ref = torch.zeros(n_bins + 1, dtype=torch.int64)
        ref[1:] = torch.cumsum(torch.bincount(flat, minlength=n_bins), 0)
        assert torch.equal(order, torch.argsort(flat, stable=True)) and torch.equal(offs, ref) and offs.dtype == torch.int64
    assert len(cache) == 1
    assert sort_offsets(flat, n_bins)[1].equal(ref)            # no cache: same result
