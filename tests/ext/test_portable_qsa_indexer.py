"""portable_qsa_qnorm / portable_qsa_score (QSA indexer decode row, 2 launches replacing ~16 torch ops) vs the torch chain they replace."""
import math

import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.graph import block_math as BM
from kyojin_core.graph.ops import get_ops

_O = get_ops("torch")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU + the built ext")


def _pg():
    from kyojin_core.ext import portable_glue
    return portable_glue


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
def test_qnorm_matches_torch(dt):
    g = torch.Generator().manual_seed(1)
    q = (torch.randn(4, 128, generator=g) * 3).to(dt).cuda()
    w = torch.randn(128, generator=g).cuda()
    y = _pg().try_portable_qsa_qnorm(q, w, 1e-6)
    if y is None:
        pytest.skip("ext without portable_qsa_qnorm")
    want = BM.rms_norm(_O, q.float(), None, 1e-6, cast_f32=True) * (1.0 + w)
    torch.testing.assert_close(y, want, rtol=2e-6, atol=1e-6)


@pytest.mark.parametrize("pos,cap", [(0, 64), (7, 64), (1000, 2056), (8191, 2056), (100000, 300)])
def test_score_matches_torch_and_selects_same_blocks(pos, cap):
    g = torch.Generator().manual_seed(2)
    q = torch.randn(4, 128, generator=g).cuda()
    blk = torch.randn(cap, 128, generator=g).cuda()
    p = torch.tensor([pos], dtype=torch.long, device="cuda")
    sc = _pg().try_portable_qsa_score(q, blk, p, 4, 128 ** -0.5)
    if sc is None:
        pytest.skip("ext without portable_qsa_score")
    want = torch.relu(torch.matmul(q, blk.T)).sum(0, keepdim=True) * (128 ** -0.5)
    valid = torch.arange(cap, device="cuda")[None, :] < (p // 4)[:, None]
    want = torch.where(valid, want, torch.full_like(want, -math.inf))
    assert torch.equal(torch.isinf(sc), torch.isinf(want))
    fin = torch.isfinite(want)
    torch.testing.assert_close(sc[fin], want[fin], rtol=1e-5, atol=1e-5)
    k = min(512, cap, int(fin.sum()))                              # -inf entries tie at random: compare the finite selection only
    a, b = set(sc.topk(k, 1).indices[0].tolist()), set(want.topk(k, 1).indices[0].tolist())
    assert len(a ^ b) <= 2                                       # only exact score ties at the k-th place may differ
