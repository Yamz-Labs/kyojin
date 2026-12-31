"""kpool_pf.scores_f32 -> kpool_triton.kpool_pf_scores_f32): the fp32-grade fused k-pool indexer prefill scorer (GEMM form,
fp16 hi/lo split x3, no [T * H, P] temporary). GPU: against an fp64 reference (error at fp32 level, same visibility, same
top-k groups); CPU: the dispatch declines (the einsum stays the path)."""
import math

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import kpool_pf as KP  # noqa: E402


def _ref64(iq, pk, wt, start, k, tail):
    T, P = iq.shape[0], pk.shape[0]
    sc = (torch.relu(torch.einsum("nhd,pd->nhp", iq.double(), pk.double())) * wt.double()[:, :, None]).sum(1)
    pos = torch.arange(start, start + T, device=iq.device)
    gend = torch.arange(P, device=iq.device) * k + (k - 1)
    vis = (gend[None] < pos[:, None]) if tail else (gend[None] <= pos[:, None])
    return torch.where(vis, sc, torch.full_like(sc, -math.inf))


def test_cpu_and_unsupported_shapes_decline(monkeypatch):
    iq, pk, wt = torch.randn(64, 4, 16), torch.randn(20, 16), torch.randn(64, 4)
    assert KP.scores_f32(iq, pk, wt, 0, 4, True) is None                       # CPU rows: never
    monkeypatch.setattr(KP, "rows_ok", lambda t, min_rows=17: t.shape[0] >= min_rows)
    assert KP.scores_f32(torch.randn(64, 3, 16), pk, torch.randn(64, 3), 0, 4, True) is None     # H not a power of two
    assert KP.scores_f32(torch.randn(64, 4, 24), torch.randn(20, 24), wt, 0, 4, True) is None    # d not a power of two


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("tail", [True, False])
@pytest.mark.parametrize("T,H,d,P,start,scale", [(300, 32, 128, 150, 37, 1.0), (64, 4, 16, 16, 0, 1.0), (2051, 32, 128, 700, 777, 1e-3),
                                                  (1000, 64, 64, 1300, 4200, 300.0)])
def test_fused_f32_scorer_matches_fp64(tail, T, H, d, P, start, scale):
    pytest.importorskip("triton")
    g = torch.Generator(device="cuda").manual_seed(7)
    k = 4
    iq = torch.randn(T, H, d, device="cuda", generator=g) * scale
    pk = torch.randn(P, d, device="cuda", generator=g)
    pk[::7] *= 1e-3                                                            # small rows next to large ones: the split must keep them
    wt = torch.randn(T, H, device="cuda", generator=g) * H ** -0.5
    got = KP.scores_f32(iq, pk, wt, start, k, tail)
    assert got is not None and got.dtype == torch.float32 and got.shape == (T, P)
    ref = _ref64(iq, pk, wt, start, k, tail)
    fin = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(got), fin)                               # same visibility (-inf elsewhere, skipped tiles too)
    mag = ref[fin].abs().max().item() if bool(fin.any()) else 1.0
    err = (got[fin].double() - ref[fin]).abs().max().item() if bool(fin.any()) else 0.0
    assert err <= 2e-5 * mag                                                   # fp32 grade (the fp16 scorer is ~1e-3)
    n_top = min(P, 64)
    rows = fin.sum(1) >= n_top                                                 # rows with a full top-k: the selected groups
    if bool(rows.any()):
        a = got[rows].topk(n_top, 1).indices.sort(1).values
        b = ref[rows].topk(n_top, 1).indices.sort(1).values
        assert (a != b).any(1).float().mean().item() <= 1e-3



def _split16_ref(x):
    """Host reference: fp32 x -> (hi, lo, s): fp16 parts of x * s with s a power of two putting max |x * s| near 2^14 (lo stays out of the fp16 subnormals for
    every element within 2^-10 of the max); hi + lo == x * s to ~2^-22 relative. One host sync (the max)."""
    amax = float(x.abs().max()) if x.numel() else 0.0
    s = 2.0 ** math.floor(math.log2(16384.0 / amax)) if amax > 0 and math.isfinite(amax) else 1.0
    xs = x * s
    hi = xs.half()
    return hi.contiguous(), (xs - hi.float()).half().contiguous(), s


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
@pytest.mark.parametrize("shape,scale", [((4096 * 32, 128), 1.0), ((700, 128), 1e-3), ((333, 64), 300.0), ((50, 16), 1e-20), ((50, 16), 3e12)])
def test_split16_fused_bit_identical(shape, scale):
    pytest.importorskip("triton")
    from kyojin_core.backends.kpool_triton import _split16
    x = torch.randn(*shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(3)) * scale
    hi, lo, s = _split16(x)
    rh, rl, rs = _split16_ref(x)
    assert float(s) == rs and torch.equal(hi, rh) and torch.equal(lo, rl)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU only")
def test_split16_fused_zero_and_empty():
    pytest.importorskip("triton")
    from kyojin_core.backends.kpool_triton import _split16
    hi, lo, s = _split16(torch.zeros(8, 16, device="cuda"))
    assert float(s) == 1.0 and not bool(hi.any()) and not bool(lo.any())
    hi, lo, s = _split16(torch.zeros(0, 16, device="cuda"))
    assert hi.numel() == 0 and float(s) == 1.0
