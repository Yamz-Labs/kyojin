"""Reduced draft head on the gfx11.5 decode GEMV: the first N output rows of an EXL3 head, bound as their own linear (spec/heads/draft_vocab),
run the same dec kernel on 1..8 rows (the MTP draft step is 1 row, a verify head check R rows) and give the full head's first N logits
(argmax identical, values within the k-split reduction order: N changes the launch's block count, so the sums are not bitwise)."""
import pytest

torch = pytest.importorskip("torch")


def _hip_gpu():
    return torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


pytestmark = pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")

KIN, OUT, N, BITS = 2048, 8192, 2048, 5


def _lin(XL, nout, tr, svh, suh):
    return XL.LinearEXL3(None, KIN, nout, suh=suh, svh=svh, trellis=tr, mul1=torch.zeros(1, dtype=torch.int32).cuda())


def _pair():
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    g = torch.Generator().manual_seed(11)
    tr = torch.randint(-32768, 32767, (KIN // 16, OUT // 16, 16 * BITS), generator=g, dtype=torch.int16).cuda()
    suh = torch.where(torch.rand(KIN, generator=g) < 0.5, -1.0, 1.0).half().cuda()
    svh = (torch.rand(OUT, generator=g) * 0.02 + 0.01).half().cuda()
    full = _lin(XL, OUT, tr, svh, suh)
    cut = _lin(XL, N, tr[:, : N // 16].contiguous(), svh[:N].contiguous(), suh)
    return full, cut, g


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8])
def test_cut_head_takes_the_dec_kernel_and_matches_the_full_heads_first_rows(rows):
    full, cut, g = _pair()
    assert cut.dec_ok and full.dec_ok
    x = (torch.randn(rows, KIN, generator=g) * 0.5).half().cuda()
    a = full.forward(x, out_dtype=torch.float16)[:, :N].float()
    b = cut.forward(x, out_dtype=torch.float16).float()
    assert b.shape == (rows, N)
    assert torch.equal(a.argmax(-1), b.argmax(-1))
    assert ((a - b).norm() / a.norm()).item() < 1e-3


def test_cut_head_mutant_other_rows_fail():
    """not vacuous: the cut head against the full head's LAST N rows is far outside the tolerance"""
    full, cut, g = _pair()
    x = (torch.randn(2, KIN, generator=g) * 0.5).half().cuda()
    a = full.forward(x, out_dtype=torch.float16)[:, -N:].float()
    b = cut.forward(x, out_dtype=torch.float16).float()
    assert ((a - b).norm() / a.norm()).item() > 0.1
