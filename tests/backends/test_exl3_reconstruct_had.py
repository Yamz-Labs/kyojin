"""EXL3 reconstruct_had_slice (fused trellis decode + both-side Hadamard, the prefill weight reconstruct) against the CPU oracle
kyojin_core.ref.exl3.dequant on every bitrate / codebook family, and an n-offset slice equal to the same columns of the whole matrix."""
import pytest
pytest.importorskip("torch")
import torch

cuda = pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs an NVIDIA GPU")

CASES = [(K, cb, False) for K in (1, 2, 4, 5, 8) for cb in (0, 1, 2)] + [(K, 2, True) for K in (1, 3)]


def _ext():
    from kyojin_core.ext import load_ext
    ext = load_ext()
    if ext is None or not hasattr(ext, "reconstruct_had_slice"):
        pytest.skip("kyojin_ext without reconstruct_had_slice")
    return ext


@cuda
@pytest.mark.parametrize("K,cb,half", CASES)
def test_reconstruct_had_matches_oracle(K, cb, half):
    from kyojin_core.ref.exl3 import dequant
    ext = _ext()
    g = torch.Generator().manual_seed(K * 7 + cb + 50 * half)
    k, n = 256, 384
    ps = 16 * K + (8 if half else 0)
    trellis = torch.randint(-(1 << 15), 1 << 15, (k // 16, n // 16, ps), generator=g, dtype=torch.int32).to(torch.int16)
    suh = (torch.rand(k, generator=g) + 0.5).half()
    svh = (torch.rand(n, generator=g) * 0.02 + 0.01).half()
    ref = dequant(trellis, suh, svh, cb).float()
    t, su, sv = trellis.cuda().view(torch.uint16), suh.cuda(), svh.cuda()
    Kf = K + 0.5 if half else float(K)
    w = torch.full((k, n), float("nan"), dtype=torch.float16, device="cuda")
    ext.reconstruct_had_slice(w, t, su, sv, Kf, cb == 1, cb == 2, 0)
    got = w.float().cpu()
    assert torch.isfinite(got).all()
    rel = ((got - ref).norm() / ref.norm()).item()
    assert rel < 2e-3, rel
    ws = torch.full((k, 128), float("nan"), dtype=torch.float16, device="cuda")      # slice: columns 256..383 of the same matrix
    ext.reconstruct_had_slice(ws, t, su, sv[256:], Kf, cb == 1, cb == 2, 256)
    assert torch.equal(ws, w[:, 256:])
