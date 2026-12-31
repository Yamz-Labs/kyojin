"""triton_swa_prefill.swa_prefill (one flash kernel: window + pool + sink, k = v) vs the torch blocked path in fp64, and the kill flag."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import attn_kernels as ak
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.swa_block import OpKit, swa_blocks


def _case(n0, T, ratio, H, hd, W, dev, dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    tail = min(n0, W - 1)
    keys = torch.randn(tail + T, hd, generator=g)
    q = torch.randn(T, H, hd, generator=g)
    npool = (n0 + T) // ratio if ratio else 0
    pool = torch.randn(npool, hd, generator=g) if ratio else None
    sinks = torch.randn(H, generator=g)
    p = n0 + torch.arange(T)
    mv = lambda x: None if x is None else x.to(dev)
    return dict(q=q.to(dev, dtype), keys=keys.to(dev, dtype), pool=None if pool is None else pool.to(dev, dtype), p=p.to(dev), kbase=n0 - tail, W=W,
                ratio=ratio, scale=hd ** -0.5, sinks=mv(sinks))


def _ref(c):
    d = {k: (v.cpu().double() if torch.is_tensor(v) and v.is_floating_point() else v.cpu() if torch.is_tensor(v) else v) for k, v in c.items()}
    return swa_blocks(get_ops("torch"), OpKit("torch"), d["q"], d["keys"], d["kbase"], d["p"], d["pool"], d["sinks"], window=d["W"], ratio=d["ratio"], scale=d["scale"], qb=min(d["W"], 64))


gpu = pytest.mark.skipif(not torch.cuda.is_available() or ak.triton_attn is None, reason="needs CUDA / ROCm + triton")


@gpu
@pytest.mark.parametrize("n0,T,ratio,H,hd,W", [(0, 2048, 128, 64, 512, 128), (8192, 2048, 128, 64, 512, 128), (30000, 200, 128, 64, 512, 128),
                                                (517, 70, 0, 16, 256, 128), (40, 130, 8, 16, 128, 64), (300, 150, 16, 8, 512, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_swa_prefill_matches_blocked(n0, T, ratio, H, hd, W, dtype):
    from kyojin_core.backends import triton_swa_prefill as tsp
    c = _case(n0, T, ratio, H, hd, W, "cuda", dtype)
    o = tsp.swa_prefill(**c).double().cpu()
    r = _ref(c)
    rel = ((o - r).norm() / r.norm()).item()
    assert rel < (1e-2 if dtype == torch.bfloat16 else 2e-3), rel


@gpu
@pytest.mark.parametrize("n0,T,ratio,H,W,dtype", [(0, 300, 128, 64, 128, torch.bfloat16), (5, 70, 0, 16, 128, torch.bfloat16),
                                                  (8192, 512, 128, 64, 128, torch.bfloat16), (700, 129, 16, 32, 64, torch.float16),
                                                  (8192, 512, 128, 64, 128, torch.float32)])
def test_swa_prefill_hip_route_vs_fp64(n0, T, ratio, H, W, dtype):
    """the gfx11 WMMA route (dsa_lat_gather_pf, gathered window + pool ids) vs fp64"""
    if not getattr(torch.version, "hip", None):
        pytest.skip("ROCm only")
    from kyojin_core.backends import triton_swa_prefill as tsp
    c = _case(n0, T, ratio, H, 512, W, "cuda", dtype, seed=7)
    o = tsp.swa_prefill(**c)
    assert o.dtype == dtype
    r = _ref(c)
    e_o = ((o.double().cpu() - r).norm() / r.norm()).item()
    assert e_o < 1e-2, e_o
