"""Dense decode / verify top-K order: tokidx_stream.topk_ids (unique-key top-K) == torch.sort(..., descending=True, stable=True).indices[:, :K]
bit-identical, including relu-0 ties, duplicate rows and invisible (-inf) keys."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm device", allow_module_level=True)
from kyojin_core.backends.tokidx_stream import topk_ids  # noqa: E402


def _scores(T, N, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    sc = torch.randn(T, N, device="cuda", generator=g)
    sc[:, ::13] = 0.0                                            # relu-0 ties
    if T > 1:
        sc[1] = sc[0]                                            # identical rows
    sc[:, -17:] = float("-inf")                                  # invisible tail
    return sc


@pytest.mark.parametrize("T", [1, 2, 4, 8])
@pytest.mark.parametrize("N", [512, 4096])
def test_topk_ids_bit_identical_to_stable_sort(T, N):
    sc = _scores(T, N)
    K = 128
    ref = torch.sort(sc, dim=-1, descending=True, stable=True).indices[:, :K]
    got = topk_ids(sc, K)
    assert torch.equal(got, ref)
