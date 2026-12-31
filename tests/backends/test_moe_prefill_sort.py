"""backends/moe_sort.sort_offsets: the stable expert order and the per-expert counts (slot E = masked) of the grouped prefill, without host sync,
equal to torch.argsort(stable) + torch.bincount on both key widths (int16 keys when E < 32767, int64 above)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


@pytest.mark.parametrize("E,A", [(256, 8192), (8, 37), (40000, 4096)])
def test_sort_count_matches_argsort_bincount(E, A):
    from kyojin_core.backends.moe_sort import sort_offsets
    g = torch.Generator(device="cuda").manual_seed(E + A)
    flat = torch.randint(0, E + 1, (A,), device="cuda", generator=g, dtype=torch.long)   # E itself = masked slot
    flat[: A // 7] = flat[0]                                                             # a hot expert: long equal-key runs
    cache = {}
    for _ in range(2):                                                                   # second call reuses the cached bounds
        order, offs = sort_offsets(flat, E + 1, cache)
        cnt = offs.diff()
        assert torch.equal(order, torch.argsort(flat, stable=True))
        assert torch.equal(cnt, torch.bincount(flat, minlength=E + 1))
        assert cnt.dtype == torch.long and cnt.numel() == E + 1
