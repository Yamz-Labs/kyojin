"""fq_gemv_q8_0 multi-token kernel (2 <= M <= 16): each dp4a row (M below the tensor-core threshold) is
bit-identical to the same row computed alone (M = 1); tensor-core rows (CUDA sm_80+, M >= 5) are a different fp32 add tree:
equal to the exact block-dot sum to fp32 rounding instead. All rows close to an fp32 reference."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

ext = pytest.importorskip("kyojin_core.ext")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
try:
    from kyojin_core.backends.foreign_quant_kernels import _ext
    E = _ext()
except Exception:                                                  # noqa: BLE001
    E = None
if not E or not hasattr(E, "fq_gemv_q8_0"):
    pytest.skip("kyojin_ext without fq_gemv_q8_0", allow_module_level=True)


def _q8_0(N, K, g):
    nb = K // 32
    d = (torch.rand(N, nb, generator=g) * 0.02 + 0.001).to(torch.float16)
    q = torch.randint(-127, 128, (N, nb, 32), generator=g, dtype=torch.int8)
    packed = torch.cat([d.view(torch.uint8).reshape(N, nb, 2), q.view(torch.uint8)], -1).contiguous()
    w = d.float()[..., None] * q.float()
    return packed.cuda(), w.reshape(N, K).cuda()


def _mma_rows(M):
    if getattr(torch.version, "hip", None) or torch.cuda.get_device_capability()[0] < 8:
        return False
    return M >= 5


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
@pytest.mark.parametrize("N,K", [(1024, 3072), (300, 1536), (4096, 512)])
def test_q8_multitoken_rows_match_single(N, K, dt):
    assert E is not None
    g = torch.Generator().manual_seed(N + K)
    packed, w = _q8_0(N, K, g)
    for M in range(2, 17):
        x = torch.randn(M, K, generator=g).to(dt).cuda()
        odt = torch.float16 if dt == torch.float16 else torch.float32
        out = torch.empty(M, N, dtype=odt, device="cuda")
        E.fq_gemv_q8_0(x, packed, out)
        if _mma_rows(M):
            qb = torch.empty(M, K // 32 * 36, dtype=torch.uint8, device="cuda")
            E.fq_quant_q8_1_rows(x.float().contiguous(), qb)
            o32 = torch.empty(M, N, device="cuda")
            E.fq_gemv_q8_0_q8(qb, packed.view(N, K // 32, 34), o32)
            ref = _exact(qb, packed.view(N, K // 32, 34), M, N, K)
            assert ((o32.double() - ref).abs().max() / ref.abs().max()).item() < 1e-5, M
        else:
            for m in range(M):
                o1 = torch.empty(1, N, dtype=odt, device="cuda")
                E.fq_gemv_q8_0(x[m:m + 1].contiguous(), packed, o1)
                assert torch.equal(out[m], o1[0]), (M, m)
        ref = x.float() @ w.T
        rel = (out.float() - ref).norm() / ref.norm()
        assert rel < 2e-2, (M, float(rel))


def _exact(qb, packed, M, N, K):
    """fp64 value of the q8_1 x Q8_0 dot both kernels compute: sum over 32-blocks of d_w * d_a * (exact integer block dot)"""
    nb = K // 32
    qa = qb.view(M, nb, 36)
    da = qa[:, :, :2].contiguous().view(torch.float16).double().view(M, nb)
    ia = qa[:, :, 4:].contiguous().view(torch.int8).double()
    dw = packed[:, :, :2].contiguous().view(torch.float16).double().view(N, nb)
    iw = packed[:, :, 2:].contiguous().view(torch.int8).double()
    return (torch.einsum("mck,nck->mnc", ia, iw) * da[:, None, :] * dw[None, :, :]).sum(-1)


@pytest.mark.parametrize("N,K", [(1024, 3072), (301, 1440), (2304, 768)])
def test_q8_wmma_rows(N, K, monkeypatch):
    """gfx11 integer-WMMA Q8_0 GEMV (fq_q8_wmma.hip), 1..16 rows: == the exact fp64 block-dot sum to fp32 rounding, == the dp4a multi-token kernel to
    ~1e-6, a row's result independent of the other rows (bitwise), odd N / odd block count (last 34 B block on a 4-byte boundary), and linear() takes it
    for 2..16 rows where the few-row kernel (backends/fp4_rows: fp16 rows x the dequantized fp16 weights) does not serve the matrix"""
    from kyojin_core.backends import foreign_quant_kernels as FQ
    lib = FQ._q8w_lib()
    if lib is None:
        pytest.skip("fq_q8_wmma needs ROCm gfx11")
    g = torch.Generator().manual_seed(N * 7 + K)
    packed, w = _q8_0(N, K, g)
    st = torch.cuda.current_stream().cuda_stream
    single = {}
    for M in (1, 2, 5, 8, 9, 16):
        x = torch.randn(M, K, generator=g).cuda()
        qb = torch.empty(M, K // 32 * 36, dtype=torch.uint8, device="cuda")
        E.fq_quant_q8_1_rows(x, qb)
        o = torch.empty(M, N, device="cuda")
        assert lib.fq_q8w_launch(qb.data_ptr(), packed.data_ptr(), o.data_ptr(), M, N, K, 0, st) == 0
        ref = _exact(qb, packed, M, N, K)
        assert ((o.double() - ref).abs().max() / ref.abs().max()).item() < 1e-6, M
        mt = torch.empty(M, N, device="cuda")
        E.fq_gemv_q8_0_q8(qb, packed, mt)
        assert ((o - mt).abs().max() / mt.abs().max()).item() < 2e-6, M
        oh = torch.empty(M, N, dtype=torch.float16, device="cuda")
        assert lib.fq_q8w_launch(qb.data_ptr(), packed.data_ptr(), oh.data_ptr(), M, N, K, 1, st) == 0
        assert torch.equal(oh, o.half()), M
        for m in range(M):
            o1 = torch.empty(1, N, device="cuda")
            assert lib.fq_q8w_launch(qb[m:m + 1].data_ptr(), packed.data_ptr(), o1.data_ptr(), 1, N, K, 0, st) == 0
            assert torch.equal(o[m], o1[0]), (M, m)
        single[M] = (x, o)
    assert lib.fq_q8w_launch(qb.data_ptr(), packed.data_ptr(), o.data_ptr(), 17, N, K, 0, st) != 0

    class Owner:
        pass
    calls = []
    real = FQ._q8_wmma
    monkeypatch.setattr(FQ, "_q8_wmma", lambda *a: (lambda r: calls.append((a[4], r)) or r)(real(*a)))
    monkeypatch.setattr(FQ, "_upload_dense", lambda owner, weight, dev: FQ.FqMatrix.of("q8_0", N, K, qs=packed, meta=None, gs=1.0))
    ent = FQ._upload_dense(None, None, None)
    if FQ._fp4_rows.span(ent, torch.device("cuda", 0)):               # K % its window == 0: the route moved there from 2 rows on (linear_route)
        for M in (2, 5, 16):
            x, _ = single[M]
            y = FQ.linear(Owner(), x, object())
            assert y.dtype == torch.float32, M
            xh, wh = x.half().double(), w.half().double()             # the bound of test_fp4_rows for q8_0: fp32 sums, against the fp64 sum of the same operands
            assert float((y.double() - xh @ wh.T).abs().max()) <= 5e-7 * float((xh.abs() @ wh.abs().T).max()), M
        assert calls == []
        monkeypatch.setattr(FQ._fp4_rows, "span", lambda m, dev: ())  # widths that kernel does not serve: the WMMA rows
    for M in (2, 5, 16):
        x, o = single[M]
        y = FQ.linear(Owner(), x, object())
        assert y.dtype == torch.float32 and torch.equal(y, o), M
    assert calls == [(2, True), (5, True), (16, True)]
