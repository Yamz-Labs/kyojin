"""portable_idx_score_post_core (ONE source: Metal via ext/mlx/gpu_port_glue.idx_score_post, CUDA / HIP via ext.portable_idx_score_post): the DSA indexer score
epilogue sum_h relu(mm) * w with the causal -inf mask, vs the maths written out in numpy (fp32 sum over h ascending)."""
import numpy as np
import pytest

CASES = [("float16", 4, 8, 300, 0, 0), ("float16", 7, 64, 1000, 5, 1), ("bfloat16", 3, 8, 129, 0, 0), ("float32", 5, 4, 513, 17, 1)]


def _ref(mm, w, lim, n0, zinit):
    R, H, W = mm.shape
    acc = np.zeros((R, W), np.float32)
    for h in range(H):
        p = (np.maximum(mm[:, h, :].astype(np.float32), 0.0) * w[:, h, None]).astype(np.float32)
        acc = p if (h == 0 and not zinit) else (acc + p).astype(np.float32)
    vis = (np.arange(W)[None, :] + n0) < lim[:, None]
    return np.where(vis, acc, -np.inf).astype(np.float32)


def _data(dt, R, H, W, n0):
    g = np.random.default_rng(3)
    mm = (g.standard_normal((R, H, W)) * 2).astype(np.float32)
    w = g.standard_normal((R, H)).astype(np.float32)
    lim = g.integers(0, W + n0 + 8, size=R).astype(np.int32)
    return mm, w, lim


@pytest.mark.parametrize("dt,R,H,W,n0,z", CASES)
def test_metal_matches_contract(dt, R, H, W, n0, z):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import gpu_port_glue as G
    mm, w, lim = _data(dt, R, H, W, n0)
    m = mx.array(mm).astype(getattr(mx, dt))
    got = np.array(G.idx_score_post(m.reshape(R * H, W), mx.array(w), mx.array(lim), n0, bool(z)))
    assert np.array_equal(got, _ref(np.array(m.astype(mx.float32)).reshape(R, H, W), w, lim, n0, z))


@pytest.mark.parametrize("dt,R,H,W,n0,z", CASES)
def test_cuda_hip_matches_contract(dt, R, H, W, n0, z):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU + the built ext")
    from kyojin_core.ext import portable_glue
    mm, w, lim = _data(dt, R, H, W, n0)
    m = torch.from_numpy(mm).cuda().to(getattr(torch, dt)).contiguous()
    got = portable_glue.try_portable_idx_score_post(m, torch.from_numpy(w).cuda(), torch.from_numpy(lim).cuda(), n0, bool(z))
    if got is None:
        pytest.skip("ext without portable_idx_score_post")
    assert np.array_equal(got.cpu().numpy(), _ref(m.float().cpu().numpy(), w, lim, n0, z))


def test_tokidx_dec_fp16_switched_caller():
    """torch_tokidx.tokidx_scores_dec_fp16 on a GPU runs the one epilogue: same -inf mask and scores within fp32 rounding of the old torch chain."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from kyojin_core.backends.torch_tokidx import tokidx_scores_dec_fp16
    g = torch.Generator(device="cuda").manual_seed(1)
    R, H, d, N = 3, 4, 64, 2000
    q = torch.randn(R, H, d, device="cuda", generator=g)
    ik = torch.randn(N, d, device="cuda", generator=g).half()
    w = torch.randn(R, H, device="cuda", generator=g)
    ipos = torch.arange(N, device="cuda")
    pos = torch.tensor([10, 999, 1999], device="cuda")
    got = tokidx_scores_dec_fp16(q, ik, w, pos, ipos)
    s = torch.matmul(q.half(), ik.t())
    want = (torch.relu(s).float() * w[:, :, None]).sum(1).masked_fill(~(ipos[None, :] <= pos[:, None]), float("-inf"))
    assert torch.equal(torch.isinf(got), torch.isinf(want))
    fin = torch.isfinite(want)
    assert (got[fin] - want[fin]).abs().max().item() < 1e-3
