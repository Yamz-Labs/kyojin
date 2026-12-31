"""gfx11 integer-WMMA K-quant GEMV (rocm/kernels/fq_kq_wmma.hip): Q4_K / Q5_K / Q6_K / Q3_K x q8_1 rows, 1..16 rows."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

pytest.importorskip("kyojin_core.ext")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
from kyojin_core.backends import foreign_quant_kernels as FQ      # noqa: E402

try:
    E = FQ._ext()
except Exception:                                                  # noqa: BLE001
    E = None
if not E or not hasattr(E, "fq_quant_q8_1_rows"):
    pytest.skip("kyojin_ext without the q8_1 GEMVs", allow_module_level=True)
LIB = FQ._kqw_lib()
if LIB is None:
    pytest.skip("fq_kq_wmma needs ROCm gfx11", allow_module_level=True)

BLK = {"q4_k": (144, (0, 2)), "q5_k": (176, (0, 2)), "q6_k": (210, (208,)), "q3_k": (110, (108,))}   # block bytes, fp16 scale field offsets


def _packed(fmt, N, K, g):
    bb, offs = BLK[fmt]
    p = torch.randint(0, 256, (N, K // 256, bb), generator=g, dtype=torch.int32).to(torch.uint8)
    for o in offs:
        p[:, :, o:o + 2] = (torch.rand(N, K // 256, generator=g) * 0.01 + 0.001).half().view(torch.uint8).view(N, K // 256, 2)
    return p.reshape(N, -1).contiguous().cuda()


def _scr(K):
    s = torch.empty(16 * K + K // 32 * 128, dtype=torch.uint8, device="cuda")
    return s, s.data_ptr(), s.data_ptr() + 16 * K


def test_kqw_quant_matches_q8_1():
    """the WMMA operand quantization == fq_quant_q8_1_rows: same int8 values, same fp16 scale, sum = the exact integer sum; rows >= M zero"""
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator().manual_seed(1)
    K = 768
    for M, dt in ((1, torch.float16), (5, torch.float32), (16, torch.float16)):
        x = (torch.randn(M, K, generator=g) * 3).to(dt).cuda()
        x[0, :32] = 0                                              # an all-zero block
        qb = torch.empty(M, K // 32 * 36, dtype=torch.uint8, device="cuda")
        E.fq_quant_q8_1_rows(x, qb)
        s, aq, ds = _scr(K)
        s[: 16 * K].fill_(0x55)
        assert LIB.fq_kqw_quant(x.data_ptr(), int(dt == torch.float16), aq, ds, M, K, st) == 0
        torch.cuda.synchronize()
        q = s[: 16 * K].view(torch.int8).view(16, K)
        d = s[16 * K:].view(torch.float32).view(K // 32, 2, 16)
        pos = [(r & 1) * 8 + r // 2 for r in range(16)]
        qa = qb.view(M, K // 32, 36)
        ref_q = qa[:, :, 4:].contiguous().view(torch.int8).reshape(M, K)
        ref_d = qa[:, :, :2].contiguous().view(torch.float16).float().view(M, K // 32)
        assert torch.equal(q[:M], ref_q), M
        assert not q[M:].any(), M
        for r in range(16):
            if r < M:
                assert torch.equal(d[:, 0, pos[r]], ref_d[r]), (M, r)
                assert torch.equal(d[:, 1, pos[r]], ref_q[r].view(K // 32, 32).sum(-1).float()), (M, r)
            else:
                assert not d[:, :, pos[r]].any(), (M, r)
    assert LIB.fq_kqw_quant(x.data_ptr(), 1, aq, ds, 17, K, st) != 0


@pytest.mark.parametrize("fmt", ["q4_k", "q5_k", "q6_k", "q3_k"])
@pytest.mark.parametrize("N,K", [(1024, 2304), (301, 512), (48, 6144)])
def test_kqw_rows(fmt, N, K):
    """== the dp4a multi-token kernel to ~1e-6 (same per-term values, sum order differs), ~= the fp32 dequant reference, fp16 out == fp32 out rounded,
    a row's result independent of the other rows (bitwise), odd N; bad args refused"""
    st = torch.cuda.current_stream().cuda_stream
    fid = FQ._KQW_FMT[fmt]
    g = torch.Generator().manual_seed(N * 3 + K + fid)
    packed = _packed(fmt, N, K, g)
    w = torch.empty(N, K, dtype=torch.float16, device="cuda")
    getattr(E, f"fq_dequant_{fmt}")(packed, w)
    mt_kern = getattr(E, f"fq_gemv_{fmt}_q8")
    _, aq, ds = _scr(K)
    single = {}
    for M in (1, 2, 5, 8, 9, 16):
        x = torch.randn(M, K, generator=g).cuda()
        o = torch.empty(M, N, device="cuda")
        assert LIB.fq_kqw_quant(x.data_ptr(), 0, aq, ds, M, K, st) == 0
        assert LIB.fq_kqw_launch(fid, aq, ds, packed.data_ptr(), o.data_ptr(), M, N, K, 0, st) == 0
        oh = torch.empty(M, N, dtype=torch.float16, device="cuda")
        assert LIB.fq_kqw_launch(fid, aq, ds, packed.data_ptr(), oh.data_ptr(), M, N, K, 1, st) == 0
        assert torch.equal(oh, o.half()), M
        qb = torch.empty(M, K // 32 * 36, dtype=torch.uint8, device="cuda")
        E.fq_quant_q8_1_rows(x, qb)
        mt = torch.empty(M, N, device="cuda")
        for a in range(0, M, 8):
            mt_kern(qb[a:a + 8], packed, mt[a:a + 8])
        assert ((o - mt).abs().max() / mt.abs().max()).item() < 3e-6, M
        ref = x @ w.float().T
        assert ((o - ref).norm() / ref.norm()).item() < 2e-2, M
        single[M] = o
        for m in range(M):
            o1 = torch.empty(1, N, device="cuda")
            assert LIB.fq_kqw_quant(x[m:m + 1].data_ptr(), 0, aq, ds, 1, K, st) == 0
            assert LIB.fq_kqw_launch(fid, aq, ds, packed.data_ptr(), o1.data_ptr(), 1, N, K, 0, st) == 0
            assert torch.equal(o[m], o1[0]), (M, m)
    assert LIB.fq_kqw_launch(fid, aq, ds, packed.data_ptr(), o.data_ptr(), 17, N, K, 0, st) == -1
    assert LIB.fq_kqw_launch(fid, aq, ds, packed.data_ptr(), o.data_ptr(), 4, N, K + 32, 0, st) == -1
    assert LIB.fq_kqw_launch(9, aq, ds, packed.data_ptr(), o.data_ptr(), 4, N, K, 0, st) == -2


@pytest.mark.parametrize("N,K", [(1024, 6656), (301, 512), (48, 6144), (17, 32), (33, 1184), (64, 160), (300, 4096), (300, 2048)])       # rows that end inside a chunk pair, rows read from a rotated start
def test_nv4w_rows(N, K):
    """NVFP4 on the gfx11 WMMA == the dp4a NVFP4 kernel to ~3e-5 of max (same per-term values, fp32 sum order differs), ~= the fp32 weight
    oracle (q8_1 activation quantization), fp16 out == fp32 out rounded, a row's result independent of the other rows / M (bitwise),
    odd N; bad args refused"""
    st = torch.cuda.current_stream().cuda_stream
    g = torch.Generator().manual_seed(N * 5 + K)
    packed = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.int32).to(torch.uint8).cuda()
    scales = torch.randint(1, 120, (N, K // 16), generator=g, dtype=torch.int32).to(torch.uint8).cuda()
    gs = 0.7
    # independent fp32 oracle for the packed weights: true e2m1 values x ue4m3 group scale x global scale
    e2m1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    wq = torch.stack((e2m1[(packed & 15).long()], e2m1[(packed >> 4).long()]), -1).reshape(N, K)
    scl = scales.long()
    se, sm = (scl >> 3) & 15, scl & 7
    e4 = torch.where(se == 0, sm.float() * 2.0 ** -9, (1 + sm.float() / 8) * torch.pow(2.0, se.float() - 7))
    w_or = (wq.view(N, K // 16, 16) * e4[:, :, None]).reshape(N, K) * gs
    w = torch.empty(N, K, dtype=torch.float16, device="cuda")
    E.fq_dequant_nvfp4(packed, scales, gs, w)
    assert ((w.float() - w_or).abs().max() / w_or.abs().max()).item() < 5e-4, "ext dequant (fp16 out) == oracle"
    scr, aq, ds = _scr(K)                                           # scr stays referenced: aq / ds are raw pointers into it
    for M in (1, 2, 5, 8, 9, 16):
        x = torch.randn(M, K, generator=g).cuda()
        o = torch.empty(M, N, device="cuda")
        assert LIB.fq_kqw_quant(x.data_ptr(), 0, aq, ds, M, K, st) == 0
        assert LIB.fq_nv4w_launch(aq, ds, packed.data_ptr(), scales.data_ptr(), gs, o.data_ptr(), M, N, K, 0, st) == 0
        oh = torch.empty(M, N, dtype=torch.float16, device="cuda")
        assert LIB.fq_nv4w_launch(aq, ds, packed.data_ptr(), scales.data_ptr(), gs, oh.data_ptr(), M, N, K, 1, st) == 0
        assert torch.equal(oh, o.half()), M
        dp = torch.empty(M, N, device="cuda")
        E.fq_gemv_nvfp4(x, packed, scales, gs, dp)
        assert ((o - dp).abs().max() / dp.abs().max()).item() < 3e-5, M
        ref = x @ w_or.T
        assert ((o - ref).norm() / ref.norm()).item() < 2e-2, M
        for m in range(M):
            o1 = torch.empty(1, N, device="cuda")
            assert LIB.fq_kqw_quant(x[m:m + 1].data_ptr(), 0, aq, ds, 1, K, st) == 0
            assert LIB.fq_nv4w_launch(aq, ds, packed.data_ptr(), scales.data_ptr(), gs, o1.data_ptr(), 1, N, K, 0, st) == 0
            assert torch.equal(o[m], o1[0]), (M, m)
    assert LIB.fq_nv4w_launch(aq, ds, packed.data_ptr(), scales.data_ptr(), gs, o.data_ptr(), 17, N, K, 0, st) == -1
    assert LIB.fq_nv4w_launch(aq, ds, packed.data_ptr(), scales.data_ptr(), gs, o.data_ptr(), 4, N, K + 16, 0, st) == -1


def test_nv4w_linear_dispatch(monkeypatch):
    """on widths the few-row kernel leaves to the int8 rows, linear() takes the NVFP4 WMMA kernel for 5..16 rows (fp16 and fp32 activations), dp4a below; both match dp4a"""
    N, K = 300, 8192
    g = torch.Generator().manual_seed(9)
    packed = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.int32).to(torch.uint8).cuda()
    scales = torch.randint(1, 120, (N, K // 16), generator=g, dtype=torch.int32).to(torch.uint8).cuda()
    gs = 0.7

    class Owner:
        pass
    calls = []
    real = FQ._nv4_wmma
    monkeypatch.setattr(FQ, "_nv4_wmma", lambda *a: (lambda r: calls.append((a[6], r)) or r)(real(*a)))
    monkeypatch.setattr(FQ, "_upload_dense", lambda owner, weight, dev: FQ.FqMatrix.of("nvfp4", N, K, qs=packed, meta=scales, gs=gs))
    for M, dt in ((1, torch.float16), (3, torch.float16), (4, torch.float32), (5, torch.float16), (8, torch.float32), (12, torch.float16), (16, torch.float32)):
        x = torch.randn(M, K, generator=g).to(dt).cuda()
        y = FQ.linear(Owner(), x, object())
        dp = torch.empty(M, N, dtype=torch.float32, device="cuda")
        E.fq_gemv_nvfp4(x.float(), packed, scales, gs, dp)
        assert y.dtype == dt and y.shape == (M, N)
        tol = 3e-5 if dt == torch.float32 else 6e-4                 # fp16 out: one fp16 rounding on top (2^-11 relative)
        assert ((y.float() - dp).abs().max() / dp.abs().max()).item() < tol, M
    assert calls == [(1, False), (3, False), (4, False), (5, True), (8, True), (12, True), (16, True)]


@pytest.mark.parametrize("fmt", ["q4_k", "q6_k"])
def test_kqw_linear_dispatch(fmt, monkeypatch):
    """linear() takes the WMMA kernel for 2..16 rows (fp16 and fp32 activations), not for 1 row"""
    N, K = 300, 1024
    g = torch.Generator().manual_seed(7)
    packed = _packed(fmt, N, K, g)

    class Owner:
        pass
    calls = []
    real = FQ._kq_wmma
    monkeypatch.setattr(FQ, "_kq_wmma", lambda *a: (lambda r: calls.append((a[4], r)) or r)(real(*a)))
    monkeypatch.setattr(FQ, "_upload_dense", lambda owner, weight, dev: FQ.FqMatrix.of(fmt, N, K, qs=packed, meta=None, gs=1.0))
    st = torch.cuda.current_stream().cuda_stream
    _, aq, ds = _scr(K)
    for M, dt in ((1, torch.float16), (3, torch.float16), (8, torch.float32), (12, torch.float16), (16, torch.float32)):
        x = torch.randn(M, K, generator=g).to(dt).cuda()
        y = FQ.linear(Owner(), x, object())
        assert y.dtype == dt and y.shape == (M, N)
        if M >= 2:
            o = torch.empty(M, N, dtype=dt, device="cuda")
            assert LIB.fq_kqw_quant(x.data_ptr(), int(dt == torch.float16), aq, ds, M, K, st) == 0
            assert LIB.fq_kqw_launch(FQ._KQW_FMT[fmt], aq, ds, packed.data_ptr(), o.data_ptr(), M, N, K, int(dt == torch.float16), st) == 0
            assert torch.equal(y, o), M
    assert calls == [(1, False), (3, True), (8, True), (12, True), (16, True)]
