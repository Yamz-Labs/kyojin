"""GLM-form (NoPE) k-pool indexer scores, graph/kpool_block.step_scores: the masked chain `sum_h wt * relu(iq . pk * d^-0.5)` on CPU; the fused GPU kernel selects the same top-n pooled blocks."""
import math

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef
from kyojin_core.graph.kpool_block import step_scores
from kyojin_core.graph.ops import get_ops


def _kpool_ln_sc(iq, wt, pk, pos, k, tail, gend, d):
    return step_scores(TorchRef(), get_ops("torch"), iq, wt, pk, pos, k, tail, gend, d ** -0.5)


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")


def _old(iq, wt, pk, pos, select_tail, gend, d):
    R, H, _ = iq.shape
    sc = (torch.relu(torch.matmul(iq.reshape(R * H, d), pk.T).reshape(R, H, pk.shape[0]) * (d ** -0.5)) * wt[:, :, None]).sum(1)
    vis = (gend[None, :] < pos[:, None]) if select_tail else (gend[None, :] <= pos[:, None])
    return torch.where(vis, sc, torch.full_like(sc, -math.inf))


@pytest.mark.parametrize("tail", [True, False])
def test_cpu_chain_is_the_masked_einsum(tail):
    g = torch.Generator().manual_seed(1)
    H, d, k, cap = 32, 128, 4, 300
    pk, iq, wt = torch.randn(cap, d, generator=g), torch.randn(3, H, d, generator=g), torch.randn(3, H, generator=g)
    gend = torch.arange(cap) * k + (k - 1)
    pos = torch.tensor([0, 700, cap * k + 9])
    assert torch.equal(_kpool_ln_sc(iq, wt, pk, pos, k, tail, gend, d), _old(iq, wt, pk, pos, tail, gend, d))


@gpu
@pytest.mark.parametrize("tail", [True, False])
def test_fused_selects_the_same_blocks(tail):
    g = torch.Generator(device="cuda").manual_seed(2)
    H, d, k, cap, n = 32, 128, 4, 4096, 512
    pk = torch.randn(cap, d, generator=g, device="cuda")
    iq, wt = torch.randn(4, H, d, generator=g, device="cuda"), torch.randn(4, H, generator=g, device="cuda").abs()
    gend = torch.arange(cap, device="cuda") * k + (k - 1)
    pos = torch.tensor([9000, 12000, 16000, cap * k + 7], device="cuda")
    got, want = _kpool_ln_sc(iq, wt, pk, pos, k, tail, gend, d), _old(iq, wt, pk, pos, tail, gend, d)
    assert torch.equal(torch.isfinite(got), torch.isfinite(want))
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    a, b = got.topk(n, dim=1).indices.sort(1).values, want.topk(n, dim=1).indices.sort(1).values
    assert (a == b).float().mean() > 0.995
