"""NVFP4 q8_1 GEMV, multi-row form (1..16 rows: one weight read for all rows): dp4a rows (M below the tensor-core threshold) are bit-identical to the same row computed alone (M = 1); tensor-core rows (CUDA sm_80+, M >= 2) are a different fp32 add tree: equal to the exact fp64 group-dot sum to fp32 rounding, and a row's result is still independent of
the other rows / M (bitwise). All rows close to the fp16 dequant oracle."""
import pytest

torch = pytest.importorskip("torch")


def _gpu():
    return torch.cuda.is_available()


def _ext():
    from kyojin_core.ext import load_ext
    return load_ext()


def _mma_rows(M):
    if getattr(torch.version, "hip", None) or torch.cuda.get_device_capability()[0] < 8:
        return False
    return M >= 2


def _packed(n, k, seed):
    g = torch.Generator().manual_seed(seed)
    packed = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    scales = torch.randint(0, 126, (n, k // 16), generator=g, dtype=torch.uint8)   # finite e4m3 bytes (0x7f is NaN)
    return packed.cuda(), scales.cuda()


def _run(ext, x, packed, scales, gscale=0.5, out_dtype=torch.float16):
    out = torch.empty((x.shape[0], packed.shape[0]), dtype=out_dtype, device=x.device)
    ext.fq_gemv_nvfp4(x.contiguous(), packed, scales, gscale, out)
    return out


def _exact_dot(ext, x, packed, scales, gscale):
    """fp64 value of the q8_1 x NVFP4 dot both kernels compute: per 16-group ue4m3 * 0.5 * gscale * da * exact integer dot (2*E2M1 x q8)."""
    M, K = x.shape
    N = packed.shape[0]
    nb = K // 32
    qb = torch.empty(M, nb * 36, dtype=torch.uint8, device="cuda")
    ext.fq_quant_q8_1_rows(x.float().contiguous(), qb)
    qa = qb.view(M, nb, 36)
    da = qa[:, :, :2].contiguous().view(torch.float16).double().view(M, nb)
    ia = qa[:, :, 4:].contiguous().view(torch.int8).double().view(M, nb * 2, 16)
    dbl = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], device="cuda", dtype=torch.float64)
    b = packed.view(N, nb, 2, 8)
    iw = torch.stack([dbl[(b & 15).long()], dbl[((b >> 4) & 15).long()]], -1).reshape(N, nb * 2, 16)
    u = scales.view(N, nb * 2).long()
    e, m = (u >> 3) & 15, u & 7
    sc = torch.where(e == 0, torch.where(m == 0, torch.zeros_like(u, dtype=torch.float64), m.double() * 2.0 ** -9),
                     (1.0 + m.double() / 8.0) * torch.pow(2.0, e.double() - 7.0)) * (0.5 * gscale)
    dots = torch.einsum("mgi,ngi->mng", ia, iw).view(M, N, nb, 2)
    return (dots * da[:, None, :, None] * sc.view(N, nb, 2)[None, :, :, :]).sum(-1).sum(-1)


@pytest.mark.skipif(not _gpu(), reason="GPU only")
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_nvfp4_mt_rows(out_dtype):
    ext = _ext()
    if not hasattr(ext, "fq_gemv_nvfp4"):
        pytest.skip("no fq_gemv_nvfp4 kernel in this extension")
    n, k = 387, 2048                                                 # 387: tail blocks for the output-row grid (16-row MMA tile + guard)
    packed, scales = _packed(n, k, seed=5)
    x = torch.randn(16, k, generator=torch.Generator().manual_seed(7)).half().cuda()
    rows = torch.cat([_run(ext, x[r:r + 1], packed, scales, out_dtype=out_dtype).clone() for r in range(16)])
    assert torch.isfinite(rows).all()
    big16 = _run(ext, x, packed, scales, out_dtype=out_dtype).clone()
    for M in range(1, 17):
        got = _run(ext, x[:M], packed, scales, out_dtype=out_dtype).clone()
        assert torch.equal(got, _run(ext, x[:M], packed, scales, out_dtype=out_dtype)), M   # repeatable
        if _mma_rows(M):
            assert torch.equal(got, big16[:M]), M                    # tensor-core: row independent of M and of the other rows
        else:
            assert torch.equal(got, rows[:M]), M                     # dp4a: row bit-identical to its one-row call
        if out_dtype == torch.float32 and _mma_rows(M):
            ref = _exact_dot(ext, x[:M], packed, scales, 0.5)
            rel = ((got.double() - ref).abs().max() / ref.abs().max()).item()
            assert rel < 1e-5, (M, rel)


@pytest.mark.skipif(not _gpu(), reason="GPU only")
def test_nvfp4_mt_matches_dequant_oracle():
    ext = _ext()
    n, k = 256, 1024
    packed, scales = _packed(n, k, seed=11)
    w = torch.empty((n, k), dtype=torch.float16, device="cuda")
    ext.fq_dequant_nvfp4(packed, scales, 0.5, w)
    for M in (1, 3, 12):                                             # dp4a row and tensor-core rows (default threshold 2)
        x = torch.randn(M, k, generator=torch.Generator().manual_seed(3 + M)).half().cuda()
        ref = x.float() @ w.float().T
        got = _run(ext, x, packed, scales, out_dtype=torch.float32)
        err = (got - ref).norm(dim=1) / ref.norm(dim=1)
        assert err.max().item() < 2e-2, (M, err)                     # q8_1 activation quantization
