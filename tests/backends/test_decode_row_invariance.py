"""Row-count invariance of the decode ops (a speculative verify row T >= 2 is bit-identical to the same row computed alone at T = 1): the dense linear
kernels of the ROCm decode path (gemv_triton one-row GEMV and fastops dense_gemv) and the split-K Triton GQA decode."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("triton")


@pytest.mark.parametrize("N,K,wdt", [(3072, 12288, torch.float16), (3072, 4096, torch.float16), (3072, 12288, torch.bfloat16), (2048, 4096, torch.bfloat16)])
@pytest.mark.parametrize("xdt,xr,odt", [(torch.float32, None, torch.float16), (torch.float32, torch.bfloat16, torch.float16), (torch.bfloat16, None, torch.bfloat16)])
def test_backend_linear_rows_match_single(N, K, wdt, xdt, xr, odt):
    """TorchRocmBackend.linear_cast: row 0 of T rows equals the 1-row call (fp32 activation stream, big weight: the gemv_triton 1-row kernel at every
    T with the same warps; xround bf16: fastops dense_gemv with one split / tile / warp config at every T)"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    B = TorchRocmBackend("cuda")
    g = torch.Generator().manual_seed(N + K)
    w = (torch.randn(N, K, generator=g) * 0.02).to(wdt).cuda().contiguous()
    x1 = (torch.randn(1, K, generator=g) * 0.5).to(xdt).cuda()
    y1 = B.linear_cast(x1, weight=w, xround=xr, out_dtype=odt)
    for T in (2, 3, 5, 8):
        xT = torch.cat([x1, (torch.randn(T - 1, K, generator=g) * 0.5).to(xdt).cuda()], 0)
        yT = B.linear_cast(xT, weight=w, xround=xr, out_dtype=odt)
        assert yT.dtype == y1.dtype, (T, yT.dtype, y1.dtype)
        assert torch.equal(yT[0], y1[0]), (T, float((yT[0].float() - y1[0].float()).abs().max()))


@pytest.mark.skipif(not getattr(torch.version, "hip", None), reason="ROCm: the T = 1 decode row takes the same split-K kernel as the verify rows")
@pytest.mark.parametrize("n_head,n_kv,hd,n0", [(32, 8, 128, 1000), (32, 4, 128, 300), (16, 4, 64, 1)])
def test_attn_gqa_decode_row_matches_verify_row(n_head, n_kv, hd, n0):
    """TorchRocmBackend.attn_gqa (ROCm): the T = 1 decode row equals row 0 of a T = 3 pass on the same KV state (one kernel, same split / tile config)"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend("cuda")
    dev = "cuda"
    g = torch.Generator().manual_seed(7)
    cap = 2048

    k0 = (torch.randn(n0, n_kv * hd, generator=g) * 0.2).half().to(dev)
    v0 = (torch.randn(n0, n_kv * hd, generator=g) * 0.2).half().to(dev)

    def fresh():
        st = {"kk": torch.zeros(n_kv, cap, hd, dtype=torch.float16, device=dev), "vv": torch.zeros(n_kv, cap, hd, dtype=torch.float16, device=dev), "n": 0}
        st["kk"][:, :n0] = k0.reshape(n0, n_kv, hd).transpose(0, 1)
        st["vv"][:, :n0] = v0.reshape(n0, n_kv, hd).transpose(0, 1)
        st["n"] = n0
        return st

    q1 = (torch.randn(1, n_head * hd, generator=g) * 0.2).half().to(dev)
    k1 = (torch.randn(1, n_kv * hd, generator=g) * 0.2).half().to(dev)
    v1 = (torch.randn(1, n_kv * hd, generator=g) * 0.2).half().to(dev)
    s1, s3 = fresh(), fresh()
    a1 = be.attn_gqa(q1, k1, v1, torch.tensor([n0], dtype=torch.long, device=dev), n_head=n_head, n_kv=n_kv, head_dim=hd, window=0, state=s1)
    q3 = torch.cat([q1, (torch.randn(2, n_head * hd, generator=g) * 0.2).half().to(dev)], 0)
    k3 = torch.cat([k1, (torch.randn(2, n_kv * hd, generator=g) * 0.2).half().to(dev)], 0)
    v3 = torch.cat([v1, (torch.randn(2, n_kv * hd, generator=g) * 0.2).half().to(dev)], 0)
    a3 = be.attn_gqa(q3, k3, v3, torch.arange(n0, n0 + 3, dtype=torch.long, device=dev), n_head=n_head, n_kv=n_kv, head_dim=hd, window=0, state=s3)
    assert torch.equal(a3[0], a1[0]), (n_head, n_kv, hd, n0, float((a3[0].float() - a1[0].float()).abs().max()))
