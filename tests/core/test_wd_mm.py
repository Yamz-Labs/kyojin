"""Stored-weight fp32-result product x.float() @ w.float().T (backends/wdtype_mm.py): the ROCm gfx11 bf16-WMMA kernel (rocm/kernels/wd_mm.hip, hip_mm)
and its dispatch (mm_wdtype, mm_f32, MultiRouter, attn_swa_pool compressor). CPU tests check the guards / fallbacks; GPU tests need ROCm gfx11."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.backends import wdtype_mm as WD

ROCM = torch.cuda.is_available() and getattr(torch.version, "hip", None) is not None
LIB = WD._hip_lib() if ROCM else None
gpu = pytest.mark.skipif(LIB is None, reason="wd_mm needs ROCm gfx11")


def _rel(y, ref):
    return ((y.double() - ref).abs().max() / ref.abs().max().clamp_min(1e-30)).item()


def test_hip_mm_cpu_and_refusals(monkeypatch):
    """off ROCm / on CPU tensors hip_mm is None and mm_f32 is exactly the widening; the shape / dtype / layout guards refuse before any launch"""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(5, 64, generator=g)
    w = torch.randn(48, 64, generator=g).bfloat16()
    assert WD.hip_mm(x, w) is None
    if not ROCM:
        assert torch.equal(WD.mm_f32(x, w), x @ w.float().T)
    monkeypatch.setattr(WD, "_hip_lib", lambda: pytest.fail("lib touched by a refused call"))
    xs = x.to("cuda") if torch.cuda.is_available() else None
    if xs is not None:
        wc = w.cuda()
        assert WD.hip_mm(xs, wc.half()) is None                    # fp16 weight
        assert WD.hip_mm(xs[:, :48], wc[:, :48].contiguous()) is None   # K % 32
        assert WD.hip_mm(xs.double(), wc) is None                  # fp64 x
        assert WD.hip_mm(xs.t().contiguous().t(), wc) is None      # column-major x
        assert WD.hip_mm(xs, wc.view(-1)[4:4 + 48 * 64 - 64].view(47, 64)) is None   # weight base not 16-byte aligned
        assert WD.hip_mm(xs.view(-1)[1:1 + 4 * 64].view(4, 64), wc) is None     # fp32 x rows not 16-byte aligned


@gpu
@pytest.mark.parametrize("dt,pieces", [(torch.float32, 3), (torch.float16, 2), (torch.bfloat16, 1)])
@pytest.mark.parametrize("M,N,K", [(1, 1, 32), (3, 130, 64), (37, 257, 96), (16, 4100, 1152), (64, 5000, 2048), (200, 1000, 4096), (600, 640, 2304)])
def test_wd_mm_exact(dt, pieces, M, N, K):
    """every tile shape on ragged M / N: the result is the fp32 product, within the fp32 SGEMM's own error of the fp64 product"""
    g = torch.Generator(device="cuda").manual_seed(M * 7 + N)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.05).bfloat16()
    x = (torch.randn(M, K, device="cuda", generator=g) * 3).to(dt)
    ref = x.double() @ w.double().T
    tol = max(2 * _rel(x.float() @ w.float().T, ref), 1e-6)
    kind = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[dt]
    st = torch.cuda.current_stream().cuda_stream
    first = {}
    for mt, ks, hp, rot in [(*t, r) for r in (0, WD.ROT) for t in ((1, 32, 1), (2, 32, 1), (1, 64, 1), (2, 64, 1), (1, 128, 1), (1, 32, 4), (1, 64, 4), (2, 32, 4))]:
        y = torch.full((M, N + 3), float("nan"), device="cuda")    # ldy > N: the pad columns stay untouched
        assert LIB.wdmm_launch(x.data_ptr(), kind, pieces, w.data_ptr(), y.data_ptr(), M, N, K, K, K, N + 3, mt, ks, hp, rot, 0, 1, st) == (-1 if K % ks or (pieces == 3 and hp == 4 and (mt, ks) != (1, 32)) else 0)
        if K % ks or (pieces == 3 and hp == 4 and (mt, ks) != (1, 32)):
            continue
        assert torch.equal(y[:, :N], first.setdefault((hp, rot), y)[:, :N]), (mt, ks, hp, rot)      # the tile is a matter of speed only; another start over K = another order of the sum
        assert _rel(y[:, :N], ref) <= tol, (mt, ks, _rel(y[:, :N], ref), tol)
        assert torch.isnan(y[:, N:]).all()
    yy = WD.hip_mm(x, w)
    assert yy is not None and yy.dtype == torch.float32 and _rel(yy, ref) <= tol


@gpu
@pytest.mark.parametrize("M,N,K", [(9, 3072, 1536), (16, 257, 2304), (32, 1536, 3072), (64, 520, 96)])
@pytest.mark.parametrize("dt", [torch.float32, torch.float16, torch.bfloat16])
def test_rows_of_a_batched_step_carry_the_casts_of_the_16_bit_gemm(dt, M, N, K):
    """one launch = x cast, product, casts of the result, bit for bit; and the fp32 sum behind it is no further from fp64 than the GEMM's"""
    g = torch.Generator(device="cuda").manual_seed(M + N)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.05).bfloat16()
    x = (torch.randn(M, K, device="cuda", generator=g) * 3).to(dt)
    xb = x.bfloat16()
    want = WD.hip_mm(xb, w).bfloat16().to(dt)
    got = WD.wide_rows_mm(x, w, torch.bfloat16, dt)
    assert got.dtype == dt and torch.equal(got, want)
    ref = xb.double() @ w.double().T
    assert _rel(got, ref) <= 1.02 * _rel((xb @ w.T).to(dt), ref)
    if dt == torch.float16:
        got = WD.wide_rows_mm(x, w, dt, dt)
        assert got.dtype == dt and torch.equal(got, WD.hip_mm(x, w).half())


@pytest.mark.parametrize("args, ok", [((9, 2048, 2048), 1), ((128, 2048, 2048), 1), ((129, 2048, 2048), 0), ((64, 2048, 512), 0), ((32, 2048, 512), 1), ((16, 5120, 2560), 0), ((64, 5120, 5120), 1),
                                      ((33, 8192, 2048), 0), ((32, 8192, 2048), 1), ((128, 2560, 2560), 0), ((64, 2560, 2560), 1), ((128, 2048, 4096), 0)])
def test_rows_an_fp16_weight_leaves_the_gemm_for(args, ok):
    assert WD.wide_f16_ok(*args, args[2]) == bool(ok)


@gpu
@pytest.mark.parametrize("M,N,K", [(9, 3072, 1536), (32, 256, 8192), (64, 520, 96), (200, 2048, 1024)])
def test_an_fp16_weight_takes_exact_fp16_products(M, N, K):
    """x fp16 as it is, x fp32 only rounded (one_piece); the fp32 sum is as close to fp64 as an fp32 product; a row does not depend on the rows beside it"""
    g = torch.Generator(device="cuda").manual_seed(M + N)
    w = (torch.randn(N, K, device="cuda", generator=g) * 0.05).half()
    xf = torch.randn(M, K, device="cuda", generator=g) * 3
    x = xf.half()
    y, ref = WD.hip_mm(x, w), x.double() @ w.double().T
    assert y.dtype == torch.float32 and _rel(y, ref) <= max(1e-6, 4 * _rel(x.float() @ w.float().T, ref))
    assert WD.hip_mm(xf, w) is None and torch.equal(WD.hip_mm(xf, w, one_piece=True), y) and WD.hip_mm(x.bfloat16(), w) is None
    assert torch.equal(WD.wide_rows_mm(x, w, torch.float16, torch.float16), y.half())
    if 9 < M <= 64:
        assert torch.equal(WD.hip_mm(x[:9], w), y[:9])


@pytest.mark.parametrize("args, tile", [((16, 262144, 3072, 3), (1, 64, 1)), ((64, 262144, 3072, 3), (2, 64, 1)), ((64, 512, 2048, 3), (1, 64, 1)), ((16, 4096, 4096, 1), (1, 64, 4)),
                                        ((64, 5120, 2048, 1), (2, 32, 4)), ((32, 128000, 2048, 2), (1, 64, 4)), ((32, 128000, 2048, 3), (1, 32, 4)), ((64, 128000, 2048, 2), (2, 64, 1)), ((32, 512, 2048, 1), (1, 64, 1)), ((64, 3072, 4096, 1), (1, 64, 4)), ((16, 4096, 3072, 1), (1, 128, 1)), ((32, 4096, 3072, 1), (1, 64, 1)),
                                        ((64, 9216, 3072, 1), (2, 32, 4)), ((64, 262144, 3072, 1), (2, 32, 4)), ((512, 4096, 4096, 1), (2, 32, 1)), ((16, 4096, 4128, 3), (1, 32, 1)),
                                        ((600, 640, 96, 2), (2, 32, 1)), ((9, 100, 64, 1), (1, 64, 1)), ((2048, 512, 4096, 2), (2, 32, 1)), ((2048, 512, 4096, 3), (2, 64, 1))])
def test_the_tile_divides_the_width_and_reads_a_large_weight_once(args, tile):
    assert WD.wdmm_tile(*args) == tile and args[2] % tile[1] == 0


@gpu
@pytest.mark.parametrize("dt,pieces", [(torch.float32, 3), (torch.float16, 2), (torch.bfloat16, 1)])
@pytest.mark.parametrize("M,N,K", [(9, 260, 8192), (64, 132, 3072), (200, 260, 12288)])
def test_cut_columns_add_up_to_the_product(dt, pieces, M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M)
    w, x = (torch.randn(N, K, device="cuda", generator=g) * 0.05).bfloat16(), torch.randn(M, K, device="cuda", generator=g).to(dt)
    ref, st, one = x.double() @ w.double().T, torch.cuda.current_stream().cuda_stream, torch.full((8, M, N + 3), float("nan"), device="cuda")
    kind = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}[dt]
    assert LIB.wdmm_launch(x.data_ptr(), kind, pieces, w.data_ptr(), one.data_ptr(), M, N, K, K, K, N + 3, 1, 64, 1, 3, 0, 8, st) == 0
    c = K // 8
    for i in range(8):
        part = x[:, i * c:(i + 1) * c].double() @ w[:, i * c:(i + 1) * c].double().T
        assert _rel(one[i, :, :N], part) < 2e-6 and torch.isnan(one[i, :, N:]).all()
    assert WD.wdmm_cuts(M, N, K) > 1 and _rel(WD.hip_mm(x, w), ref) < 2e-6
    assert LIB.wdmm_launch(x.data_ptr(), kind, pieces, w.data_ptr(), one.data_ptr(), M, N, K, K, K, N, 1, 64, 1, 3, 1, 8, st) == -1      # partial sums are fp32


@pytest.mark.parametrize("args, cuts", [((9, 260, 8192), 16), ((32, 132, 8192), 16), ((64, 260, 8192), 16), ((32, 768, 3072), 4), ((64, 768, 3072), 4), ((64, 2048, 4096), 2), ((32, 3072, 4096), 1),
                                        ((32, 256, 3072), 8), ((64, 128, 2048), 8), ((256, 256, 3072), 4), ((512, 260, 8192), 1), ((16, 9216, 3072), 1), ((9, 100, 64), 1), ((256, 260, 8192), 16)])
def test_the_columns_are_cut_until_the_card_is_full(args, cuts):
    assert WD.wdmm_cuts(*args) == cuts


@gpu
def test_wd_mm_lead_dims_strided_rows_and_refusals():
    """[B, T, K] x; a row-strided x view (ldx > K); launch-level refusals (pieces / kind / K)"""
    g = torch.Generator(device="cuda").manual_seed(3)
    w = (torch.randn(160, 128, device="cuda", generator=g) * 0.05).bfloat16()
    x = torch.randn(2, 9, 128, device="cuda", generator=g)
    y = WD.hip_mm(x, w)
    assert y.shape == (2, 9, 160) and _rel(y, x.double() @ w.double().T) < 1e-6
    big = torch.randn(9, 256, device="cuda", generator=g)
    xv = big[:, 64:192]                                            # stride 256, 16-byte aligned start
    assert _rel(WD.hip_mm(xv, w), xv.double() @ w.double().T) < 1e-6
    st = torch.cuda.current_stream().cuda_stream
    o = torch.empty(4, 160, device="cuda")
    assert LIB.wdmm_launch(x.data_ptr(), 0, 4, w.data_ptr(), o.data_ptr(), 4, 160, 128, 128, 128, 160, 1, 32, 1, 0, 0, 1, st) == -2
    assert LIB.wdmm_launch(x.data_ptr(), 1, 3, w.data_ptr(), o.data_ptr(), 4, 160, 128, 128, 128, 160, 1, 32, 1, 0, 0, 1, st) == -2
    assert LIB.wdmm_launch(x.data_ptr(), 5, 1, w.data_ptr(), o.data_ptr(), 4, 160, 128, 128, 128, 160, 1, 32, 1, 0, 0, 1, st) == -2
    assert LIB.wdmm_launch(x.data_ptr(), 0, 3, w.data_ptr(), o.data_ptr(), 4, 160, 112, 128, 128, 160, 1, 32, 1, 0, 0, 1, st) == -1
    assert LIB.wdmm_launch(x.data_ptr(), 0, 3, w.data_ptr(), o.data_ptr(), 4, 160, 128, 128, 128, 160, 3, 32, 1, 0, 0, 1, st) == -1


@gpu
def test_mm_wdtype_and_mm_f32_take_the_kernel(monkeypatch):
    """on ROCm mm_wdtype / mm_f32 return the kernel's product (no torch.mm(out_dtype=)); fp16 weights keep the widening; kill flag -> widening"""
    g = torch.Generator(device="cuda").manual_seed(4)
    x = torch.randn(33, 256, device="cuda", generator=g)
    w = (torch.randn(96, 256, device="cuda", generator=g) * 0.05).bfloat16()
    calls = []
    real = WD.hip_mm
    monkeypatch.setattr(WD, "hip_mm", lambda a, b: (lambda r: calls.append(r is not None) or r)(real(a, b)))
    y = WD.mm_wdtype(x, w)
    assert calls == [True] and torch.equal(y, real(x, w))
    assert torch.equal(WD.mm_f32(x, w), real(x, w))
    wh = w.half()
    assert torch.equal(WD.mm_f32(x, wh), x @ wh.float().T)
    monkeypatch.setattr(WD, "hip_mm", lambda a, b: None)               # no gfx11 kernel: the widening
    assert torch.equal(WD.mm_f32(x, w), x @ w.float().T)


@gpu
@pytest.mark.parametrize("T", [2, 16, 300])
def test_moe_route_multi_kernel_vs_widening(T, monkeypatch):
    """ERNIE-style multi-router top-k: same experts as the fp32 widening, weights within 1e-6"""
    from kyojin_core.backends.torch_fastops import MultiRouter
    from kyojin_core.graph.logits_op import RouteCall
    g = torch.Generator(device="cuda").manual_seed(T)
    E, R, H, k = 64, 2, 512, 8
    x = torch.randn(T, H, device="cuda", generator=g)
    router = (torch.randn(R * E, H, device="cuda", generator=g) * 0.05).bfloat16()
    bias = torch.randn(E, device="cuda", generator=g) * 0.01
    call = RouteCall(x, k, "sigmoid", True, torch.full((E,), 2.5, device="cuda"), router, bias, n_routers=R)
    sel, w = MultiRouter(None).run(call)
    monkeypatch.setattr(WD, "hip_mm", lambda a, b: None)               # no gfx11 kernel: the widening
    sel0, w0 = MultiRouter(None).run(call)
    assert torch.equal(sel, sel0)
    assert (w - w0).abs().max().item() < 1e-6


def test_torch_rocm_keeps_compressor_and_router_stored():
    """TorchRocmBackend binds the router and the attn_swa_pool compressor (ckv / cgate) in their stored dtype (graph_engine.stored_dtype_names)"""
    from types import SimpleNamespace as NS
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.server.graph_engine import stored_dtype_names
    g = NS(nodes=[NS(block="attn_swa_pool", weights={"ckv": "l.attn.ckv", "cgate": "l.attn.cgate", "cape": "l.attn.cape", "wq": "l.attn.q"}), NS(block="moe_route", weights={"router": "l.moe.router"})])
    assert stored_dtype_names(g, TorchRocmBackend) == {"l.attn.ckv", "l.attn.cgate", "l.moe.router"}


@pytest.mark.parametrize("top,bits", [(1.0, 0), (1.99, 0), (2.0, 0), (0.008, 0), (0.001, 3), (1e-9, 14), (3000.0, 0), (1e6, -5)])
def test_scale_of_a_bf16_weight(top, bits):
    """the scaled weight stays finite in fp16 and its factor is an fp16 number"""
    s = WD._shift(torch.tensor([[-top, top / 3]]))
    assert s == bits and top * 2.0 ** s < 32768 and float(torch.tensor(2.0 ** -s).half()) == 2.0 ** -s
    assert WD._shift(torch.tensor([[float("inf")]])) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("scale", [1e-3, 0.05, 40.0])
def test_scaled_mm_is_nearer_than_the_casts(scale):
    """prompt rows on a bf16 weight as scaled fp16: a smaller error than bf16(x) @ w.T cast back; few rows and other dtypes are refused"""
    g = torch.Generator(device="cuda").manual_seed(3)
    M, N, K = 2048, 640, 1024
    w = (torch.randn(N, K, device="cuda", generator=g) * torch.randn(N, K, device="cuda", generator=g).exp() * scale).bfloat16()
    x = torch.randn(M, K, device="cuda", generator=g).half()
    y = WD.scaled_mm(x, w)
    if y is None:
        pytest.skip("no native ext")
    ref = x.double() @ w.double().T
    err = lambda a: float((a.double() - ref).norm() / ref.norm())
    assert y.dtype == torch.float16 and err(y) < 4e-4 and err(y) < err((x.bfloat16() @ w.T).half())
    assert WD.scaled_mm(x[:64], w) is None and WD.scaled_mm(x.float(), w) is None and WD.scaled_mm(x, w.half()) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_scaled_mm_starts_sooner_on_rows_on_the_row_period():
    """one block of output columns over a stored stride the card's memory channels repeat on: casts from fewer rows when the rows are long or both sides are on 4 KB; else as before"""
    if not WD.caps.of(torch.device("cuda")).row_period:
        pytest.skip("no row period on this card")
    g = torch.Generator(device="cuda").manual_seed(5)
    for M, N, K, taken in ((384, 3072, 16384, True), (384, 3072, 16896, False), (282, 2048, 6144, True), (300, 2560, 5120, False),
                              (300, 3072, 4096, False), (300, 3072, 8192, False), (417, 4096, 7168, False)):
        w = (torch.randn(N, K, device="cuda", generator=g) * 0.02).bfloat16()
        x = torch.randn(M, K, device="cuda", generator=g).half()
        y = WD.scaled_mm(x, w)
        if y is None and taken:
            assert WD.try_portable_rows_cast(w[:1], 1.0) is None, "refused with the native launch present"
            pytest.skip("no native ext")
        assert (y is not None) == taken
        if taken:
            ref = x.double() @ w.double().T
            assert (y.double() - ref).norm() / ref.norm() < 6e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("M,N", [(64, 24), (1000, 24), (1500, 24), (1000, 72), (2048, 72), (1500, 256)])
def test_scaled_mm_of_a_narrow_output_stays_finite(M, N):
    """the gates of a recurrent layer: few output columns whose sums reach 20-30. The vendor GEMM may hold its partial sums in fp16 before the factor"""
    g, K = torch.Generator(device="cuda").manual_seed(0), 3072
    w = torch.randn(N, K, device="cuda", generator=g) * 0.02
    w[:, :4] *= 8
    w = w.bfloat16()
    d = w.float() / w.float().norm(dim=1, keepdim=True)
    x = (torch.randn(M, K, device="cuda", generator=g) + (torch.randn(M, N, device="cuda", generator=g) * 5 / w.float().norm(dim=1)) @ d).half()
    y = WD.scaled_mm(x, w)
    if y is None:
        pytest.skip("not taken here")
    ref = x.float() @ w.float().T
    assert ref.abs().max() < 100 and torch.isfinite(y).all() and (y.float() - ref).norm() / ref.norm() < 4e-4


def test_row_pad_follows_the_stride_and_the_card(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(WD.caps, "of", lambda dev: SimpleNamespace(row_period=2048))
    assert [WD.row_pad(k, "cuda") for k in (1024, 3072, 4096, 5120, 6656, 1536)] == [64, 64, 64, 64, 0, 0]
    monkeypatch.setattr(WD.caps, "of", lambda dev: SimpleNamespace(row_period=0))
    assert WD.row_pad(4096, "cuda") == 0
    x = torch.randn(3, 8)
    assert WD.spread(x, 0) is x


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_rows_cast(dt):
    """a scaled fp16 copy on another row stride: the values of the torch cast, from a strided source too"""
    from kyojin_core.ext.portable_glue import try_portable_rows_cast as cast
    w = torch.randn(37, 104, device="cuda").to(dt)
    for a, pad in ((w, 0), (w, 64), (w[:, 8:96], 24)):
        y = cast(a, 4.0, pad)
        if y is None:
            pytest.skip("no native ext")
        assert y.stride(0) == a.shape[1] + pad and torch.equal(y, (a.float() * 4).half())
    assert cast(w[:, :100].contiguous()) is None and cast(w.float()) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_same_rows_spreads_x_once_and_keeps_the_bits(monkeypatch):
    """several weights on the same prompt rows: one spread copy inside same_rows, the same outputs as alone; other rows and the next block get their own"""
    x, other = torch.randn(2048, 1024, device="cuda").half(), torch.randn(2048, 1024, device="cuda").half()
    ws = [(torch.randn(n, 1024, device="cuda") * 0.02).bfloat16() for n in (640, 24)]
    monkeypatch.setattr(WD, "row_pad", lambda K, dev: 64)
    alone = [WD.scaled_mm(a, w) for a in (x, other) for w in ws]
    if alone[0] is None:
        pytest.skip("no native ext")
    made = []
    spread = WD.spread
    monkeypatch.setattr(WD, "spread", lambda a, pad: made.append(a) or spread(a, pad))
    with WD.same_rows(x):
        with WD.same_rows(x):
            first = WD.scaled_mm(x, ws[0])
        got = [first, WD.scaled_mm(x, ws[1])] + [WD.scaled_mm(other, w) for w in ws]
    assert len(made) == 3 and made[0] is x and made[1] is other and made[2] is other
    x.mul_(0.5)
    with WD.same_rows(x):
        inside = WD.scaled_mm(x, ws[0])
    assert torch.equal(inside, WD.scaled_mm(x, ws[0]))       # outside: the rewritten x is spread anew
    assert all(torch.equal(a, b) for a, b in zip(got, alone))


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="needs a ROCm GPU")
@pytest.mark.parametrize("scale", [1e-4, 0.02, 40.0])
def test_half_rows_take_one_piece_at_the_error_of_three(scale):
    """a router over fp16 prompt rows: its bf16 weight written as fp16 gives the fp32 sums of the exact split"""
    g = torch.Generator(device="cuda").manual_seed(5)
    w = (torch.randn(512, 3072, device="cuda", generator=g) * scale).bfloat16()
    x = torch.randn(300, 3072, device="cuda", generator=g).half()
    ref = x.double() @ w.double().T
    err = lambda a: float((a.double() - ref).norm() / ref.norm())
    y = WD._half_mm(x, w)
    if y is None:
        pytest.skip("no native ext")
    assert y.dtype == torch.float32 and err(y) < 1e-6 and err(WD.mm_wdtype(x.float(), w)) < 1e-6 and torch.equal(WD.mm_wdtype(x, w), y)
    assert WD._half_mm(x[:16], w) is None and WD._half_mm(x.float(), w) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_scaled_mm_by_blocks_of_columns(monkeypatch):
    """a weight of many output columns under 1024 rows: its blocks give the values of the whole product, x is spread once"""
    from types import SimpleNamespace
    g = torch.Generator(device="cuda").manual_seed(9)
    w, x = (torch.randn(9000, 1024, device="cuda", generator=g) * 0.02).bfloat16(), torch.randn(1024, 1024, device="cuda", generator=g).half()
    monkeypatch.setattr(WD.caps, "of", lambda dev: SimpleNamespace(row_period=2048))
    made, spread = [], WD.spread
    monkeypatch.setattr(WD, "spread", lambda a, pad: made.append(pad) or spread(a, pad))
    y = WD.scaled_mm(x, w)
    if y is None:
        pytest.skip("no native ext")
    ref = x.double() @ w.double().T
    assert y.shape == (1024, 9000) and made == [64] and float((y.double() - ref).norm() / ref.norm()) < 4e-4
    assert WD.scaled_mm(x[:300], w) is None and WD.scaled_mm(x[:300], w[:1536]) is not None
