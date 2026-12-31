"""CUDA blocks vs the eager references (parity oracle). Skipped without a CUDA device.
The experts test needs the real GGUF (KYOJIN_TEST_GGUF): real layer-0 NVFP4 expert tensors, oracle = the served fp64 reference (experts_micro.ref_moe)."""
import os

import pytest
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import reference as R

from kyojin_core.backends.torch_kernels import CUDA as cuda  # noqa: E402
pytestmark = pytest.mark.skipif(not cuda.available(), reason="no CUDA device / served kernels")


def cos(a, b):
    a, b = a.double().flatten().cpu(), b.double().flatten().cpu()
    return float(a @ b / (a.norm() * b.norm()))


def test_rmsnorm_matches_eager():
    torch.manual_seed(0)
    for T in (1, 3, 8, 20):
        x, w = torch.randn(T, 2304, device="cuda"), torch.randn(2304, device="cuda")
        ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
        assert torch.allclose(cuda.rmsnorm(x, w, 1e-6), ref, atol=1e-5, rtol=1e-5), T


@pytest.mark.parametrize("swa", [False, True])
def test_attention_relbias_window_matches_reference(swa):
    torch.manual_seed(1)
    T, nh, nkv, hd, N, ext, win, pos0, ks = 8, 8, 2, 128, 700, 256, 128, 640, 0
    q = torch.randn(T, nh, hd, device="cuda").half()
    k, v = torch.randn(nkv, N, hd, device="cuda").half(), torch.randn(nkv, N, hd, device="cuda").half()
    tab, sk = (torch.randn(T, nh, ext, device="cuda") * 0.5).half(), torch.randn(T, nh, device="cuda")
    ref = R.attention_relbias_window(q.float(), k.float(), v.float(), tab.float(), sk, pos0, ks, swa, win, ext)
    got = cuda.attention_relbias_window(q, k, v, tab, sk, pos0, ks, swa, win, ext)
    assert cos(got, ref) >= 0.99999, cos(got, ref)
    assert (got.float() - ref).abs().max() < 2e-3


def test_router_matches_reference():
    torch.manual_seed(2)
    for T in (1, 2, 5, 8):
        x = torch.randn(T, 2304, device="cuda")
        Rw = torch.randn(128, 2304, device="cuda") * 0.05
        b = torch.randn(128, device="cuda") * 0.1
        sel, wt = cuda.moe_route(x, Rw, b, top_k=8, score="sigmoid", norm=True, scale=8.0, eps=1e-20)
        sc = torch.sigmoid(x @ Rw.T)
        rsel = torch.topk(sc + b, 8, dim=-1).indices
        rw = torch.gather(sc, 1, rsel)
        rw = rw / (rw.sum(-1, keepdim=True) + 1e-20) * 8.0
        for t in range(T):
            assert set(sel[t].tolist()) == set(rsel[t].tolist()), (T, t)
            order = {int(e): i for i, e in enumerate(sel[t].tolist())}
            got = torch.stack([wt[t, order[int(e)]] for e in rsel[t].tolist()])
            assert torch.allclose(got, rw[t], atol=1e-4, rtol=1e-4), (T, t)


@pytest.mark.skipif(not os.environ.get("KYOJIN_TEST_GGUF"), reason="KYOJIN_TEST_GGUF not set")
def test_experts_real_layer0_matches_served_oracle():
    import numpy as np
    import experts_micro as M     # served tree micro: CPU-only top level, Layer loader + fp64 reference
    from exllamav3.loader.gguf_collection import GGUFCollection   # served tree import path
    g = GGUFCollection(os.environ["KYOJIN_TEST_GGUF"])
    beta, lb = float(g.meta["inkling2.activation.situ_beta"]), float(g.meta["inkling2.activation.situ_linear_beta"])
    lay = M.Layer(g, 0, torch.device("cuda"))
    rng = np.random.default_rng(3)
    for T in (1, 2, 4, 8):
        sel = np.stack([rng.choice(128, 8, replace=False) for _ in range(T)]).astype(np.int32)
        wt = rng.random((T, 8)).astype(np.float32)
        wt = wt / wt.sum(1, keepdims=True) * 8.0
        x = torch.randn(T, 2304, device="cuda")
        ref, _ = M.ref_moe(lay, x, sel, wt, beta, lb)
        out = cuda.moe_experts_decode(x, torch.from_numpy(sel).cuda(), torch.from_numpy(wt).cuda(), lay.gu, lay.dn, lay.s_gu, lay.s_dn, beta, lb, q8=lay.ty == 8)
        torch.cuda.synchronize()
        rel = np.linalg.norm(out.cpu().numpy() - ref) / np.linalg.norm(ref)
        assert rel < 2e-3, (T, rel)


@pytest.mark.parametrize("swa", [False, True])
def test_decode_attention_over_static_cache_matches_reference(swa):
    """the served decode attention (CudaBackend._attn_static -> attention_relbias_window_static, shared Triton attn_relbias_sink_pf.attn_static):
    3 sequences with different histories in their own static fp16 KV, one decode row each at its own device position: rel-bias table
    (r [nh, 16] @ proj_t [16, 1024]) + in-place append + attend with the sink in the denominator vs the eager reference on the same K / V."""
    torch.manual_seed(4)
    NKV, NH, HD, EXT, WIN = 8, 24, 128, 1024, 256
    lens = [37, 300, 1300]
    cap = 1536
    for n in lens:
        k, v = torch.randn(NKV, n + 1, HD, device="cuda"), torch.randn(NKV, n + 1, HD, device="cuda")
        kk = torch.zeros(NKV, cap, HD, dtype=torch.half, device="cuda")
        vv = torch.zeros_like(kk)
        kk[:, :n], vv[:, :n] = k[:, :n].half(), v[:, :n].half()
        q = torch.randn(1, NH, HD, device="cuda").half()
        r, proj_t = torch.randn(1, NH, 16, device="cuda") * 0.3, torch.randn(16, EXT, device="cuda") * 0.3
        tab = torch.einsum("bhr,re->bhe", r, proj_t)
        sink = torch.randn(1, NH, device="cuda")
        pos = torch.tensor([n], dtype=torch.int32, device="cuda")
        out = cuda.attention_relbias_window_static(q, k[:, n].reshape(1, NKV, HD), v[:, n].reshape(1, NKV, HD), kk, vv, tab.half(), sink, pos,
                                                   swa, WIN, EXT)
        assert torch.equal(kk[:, n], k[:, n].half()) and torch.equal(vv[:, n], v[:, n].half())       # the new row was appended in place
        ref = R.attention_relbias_window(q.float(), k.half().float(), v.half().float(), tab.half().float(), sink, n, 0, swa, WIN, EXT)
        c = cos(out, ref)
        assert c >= 0.99999, (swa, n, c)
