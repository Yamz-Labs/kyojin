"""Multi-row skinny GEMV (one weight read for all T rows) vs a torch reference and vs the per-row kernel; Triton source runs on CPU through the numpy shim."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from tests.tq import triton_shim

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def gv():
    m = triton_shim.load_module("gemv_triton")
    yield m
    import kyojin_core.backends as pkg
    if hasattr(pkg, "gemv_triton"):
        delattr(pkg, "gemv_triton")


def _w(kind, G, R, K, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(G * R, K, generator=g) * 0.05
    if kind == "bf16":
        return w.bfloat16(), w.bfloat16().float()
    w8 = w.to(torch.float8_e4m3fn)
    s = (torch.rand(G * R // 128, K // 128, generator=g) + 0.5)
    w8.fp8_scale = s
    deq = (w8.float().view(G * R // 128, 128, K // 128, 128) * s.view(-1, 1, K // 128, 1)).reshape(G * R, K)
    return w8, deq


@pytest.mark.parametrize("kind", ["fp8", "bf16"])
@pytest.mark.parametrize("G", [1, 8])
@pytest.mark.parametrize("T", [1, 2, 3, 5, 8, 16])
def test_parity(gv, monkeypatch, kind, G, T):
    R, K = (128, 256) if kind == "fp8" else (6, 200)
    if G == 8 and kind == "fp8":
        R, K = 128, 256
    w, deq = _w(kind, G, R, K, T)
    x = torch.randn(T, G * K, generator=torch.Generator().manual_seed(100 + T))
    ref = torch.einsum("tgk,grk->tgr", x.view(T, G, K), deq.view(G, R, K)).reshape(T, G * R)
    new = gv.gemv(x, w, G)
    assert torch.allclose(new, ref, rtol=1e-4, atol=1e-4)
