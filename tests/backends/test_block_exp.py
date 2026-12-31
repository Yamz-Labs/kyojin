"""Decode rows by a large matrix of bf16 values read as 8.25 or 12.25 bits a weight on the torch cards (graph/block_exp, backends/block_exp_triton): the rounded fp32
product, a row's bits do not depend on the row count, other weights keep their route."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("triton")
from kyojin_core.backend import get_backend  # noqa: E402
from kyojin_core.backends import block_exp_triton as B  # noqa: E402
from kyojin_core.graph import device_dense as DD  # noqa: E402


def _rand(N, K, seed=0, scale=0.02):
    return torch.randn(N, K, generator=torch.Generator().manual_seed(seed)) * scale


@pytest.mark.parametrize("N,K", [(5000, 3072), (300, 4096), (64, 12288), (40, 1088), (40, 576)])
@pytest.mark.parametrize("wdt", [torch.bfloat16, torch.float16])
def test_product_and_rows(N, K, wdt):
    w = _rand(N, K).to(torch.bfloat16).to(wdt).cuda()
    x = _rand(8, K, 1, 1.0).cuda()
    planes = B.pack(w)
    y = B.gemv(x, planes)
    ref = x.double() @ w.double().T
    assert (y - ref).norm() / ref.norm() < 3e-6
    for T in (1, 2, 3, 5):
        assert torch.equal(B.gemv(x[:T], planes), y[:T]), T
    r = B.gemv(x, planes, xround=torch.bfloat16, out_dtype=torch.float16)
    assert torch.equal(r, B.gemv(x.to(torch.bfloat16), planes).to(torch.float16))


@pytest.mark.parametrize("N,K", [(5000, 3072), (64, 12288), (40, 1088), (40, 576)])
@pytest.mark.parametrize("wdt", [torch.bfloat16, torch.float16])
def test_integer_codes(N, K, wdt):
    """8.25 bits: every weight within half a step of its unit, the kernel = the fp32 product of the codes, a row's bits do not depend on the row count"""
    w = _rand(N, K)
    w[1] *= 1e-3
    w[2, :64] = 0
    w = w.to(torch.bfloat16).to(wdt).to(torch.bfloat16).to(wdt).cuda()
    x = _rand(8, K, 1, 1.0).cuda()
    q, code, base = planes = B.pack(w, 8)
    step = ((code.to(torch.int32) + base) << 19).view(torch.float32)
    top = w.float().abs().reshape(N, -1, 32).amax(-1)
    assert (step * 127 >= top * (1 - 1e-6)).all() and (step[0] * 127 <= top[0] * 1.07).all()
    back = (q.float().reshape(N, -1, 32) * step[..., None]).reshape(N, K)
    assert ((back - w.float()).abs().reshape(N, -1, 32).amax(-1) <= step * 0.50001).all()
    y, ref = B.gemv(x, planes), x.double() @ back.double().T
    assert (y - ref).norm() / ref.norm() < 3e-6
    for T in (1, 2, 3, 5):
        assert torch.equal(B.gemv(x[:T], planes), y[:T]), T
    r = B.gemv(x, planes, xround=torch.bfloat16, out_dtype=torch.float16)
    assert torch.equal(r, B.gemv(x.to(torch.bfloat16), planes).to(torch.float16))


def test_other_weights_are_refused(monkeypatch):
    assert B.pack(_rand(300, 1088).to(torch.float16).cuda(), 8) is None
    assert B.pack(_rand(300, 1088).to(torch.float16).cuda()) is None                    # 10 mantissa bits in use
    monkeypatch.setattr(B.BX, "FILL", 0.0)                                              # a model that fills the card keeps its stored bytes only
    monkeypatch.setattr(B.BX, "HEADROOM", None)
    assert B.pack(_rand(300, 1088).to(torch.bfloat16).cuda()) is None


@pytest.mark.parametrize("bits", [8, 12, 16])
def test_dispatch(bits, monkeypatch):
    monkeypatch.setenv("KYOJIN_DENSE_BITS", str(bits))
    be = get_backend("rocm" if getattr(torch.version, "hip", None) else "cuda")
    most = be.DEVICE.block_exp[0]
    if not most:
        pytest.skip("this card keeps its 16-bit route")
    w, x = _rand(4096, 2304).to(torch.bfloat16).cuda(), _rand(8, 2304, 1, 1.0).to(torch.bfloat16).cuda()
    if bits == 16:
        assert DD._w12(be, x[:1], w) is None
        return
    y = be.linear_cast(x[:most], weight=w, out_dtype=torch.float32)
    assert torch.equal(y, B.gemv(x[:most], B.pack(w, bits), out_dtype=torch.float32))
    assert torch.equal(be.linear_cast(x[:1], weight=w, out_dtype=torch.float32), y[:1])
    monkeypatch.delenv("KYOJIN_DENSE_BITS")
    assert isinstance(DD._w12(be, x[:1], w)[2], int)                                    # unset: integer codes on every stream
    assert isinstance(DD._w12(be, x[:1].half(), w)[2], int)
    monkeypatch.setenv("KYOJIN_DENSE_BITS", str(bits))
    small = _rand(256, 2304).to(torch.bfloat16).cuda()
    assert DD._w12(be, x[:1], small) is None and DD._w12(be, x[:1], w) is not None
    ys = be.linear_multi(x[:2], [w, small])
    if ys is not None:                                                                  # one launch for the small one, the copy for the large one
        ap = be.K._kern("fused_proj")
        fused_b8 = (bits == 8 and hasattr(ap, "F_B8") and hasattr(ap, "f_b8_planes")
                    and ap.f_b8_planes(DD._w12(be, x[:2], w)))
        if fused_b8:
            assert (ys[0] - y[:2]).abs().max().item() < 1e-6
        else:
            assert torch.equal(ys[0], y[:2])
        assert ys[1].shape == (2, 256)


@pytest.mark.parametrize("N,K", [(3072, 4096), (64, 12288), (4096, 1088), (704, 3072)])
def test_by_input_equals_the_product_and_skips_only_zeros(N, K):
    """the planes stored by input: the product of the same codes to the rounding of the fp32 sums, a row's bits at any row count and beside any other row, every dtype"""
    if B._cols_lib() is None:
        pytest.skip("no library")
    w = _rand(N, K, seed=3).to("cuda", torch.bfloat16)
    rows, cols = B.pack(w, 8, cols=False), B.pack(w, 8, cols=True)
    assert torch.equal(rows[0], cols[0].t()) and torch.equal(rows[1], cols[1].t()) and rows[2] == cols[2]
    W = rows[0].double() * ((rows[1].int() + rows[2]) << 19).view(torch.float32).double().repeat_interleave(32, 1)
    M = B.rows_a_launch(cols)
    for live in (0.0, 0.15, 1.0):
        x = _rand(M, K, seed=5, scale=1.0) * (torch.rand(M, K, generator=torch.Generator().manual_seed(9)) < live)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            v = x.to("cuda", dt)
            y, ref = B.gemv(v, cols, None, torch.float32), v.double() @ W.T
            assert (y - ref).abs().max() <= 2e-6 * max(float((v.double().abs() @ W.abs().T).max()), 1e-30)
            for T in {T for T in (1, 2, 3, 5, 8, 12, 16, 17, 20, M - 5, M) if T <= M}:          # every row tile of the launch
                assert torch.equal(B.gemv(v[M - T:], cols, None, torch.float32), y[M - T:])
            for r in (torch.bfloat16, torch.float16):
                z = v.to(r)
                f = B.gemv(z, cols, None, torch.float32)
                assert torch.equal(B.gemv(z, cols, r), f.to(r)) and torch.equal(B.gemv(z, cols, r, torch.float32), f.to(r).float())


def test_wide_products_go_by_input_through_the_backend():
    """the route of a wide matrix on a card whose rule takes it: under an fp32 stream the backend's product is the by-input one at any row count; a 16-bit stream
    past one decode launch of 8 rows is one piece on the matrix unit, which is faster there, and takes it"""
    if not B.by_input(3072, 4096, "cuda"):
        pytest.skip("by output on this card")
    from kyojin_core.backends.wdtype_mm import b8_rows
    be, w = get_backend("rocm" if getattr(torch.version, "hip", None) else "cuda"), _rand(3072, 4096, seed=4).to("cuda", torch.bfloat16)
    x = (_rand(16, 4096, seed=6, scale=1.0) * (_rand(16, 4096, seed=7) > 0)).to("cuda")
    planes = B.pack(w, 8)
    assert len(planes) == 4 and planes[0].shape == (4096, 3072)
    y = B.gemv(x, planes, None, torch.float32)
    for T in (1, 4, 12, 16):
        assert torch.equal(be.linear_cast(x[:T], weight=w, out_dtype=torch.float32), y[:T]), T
    for dt in (torch.bfloat16, torch.float16):
        z = x.to(dt)
        for T, ref in ((1, B.gemv), (8, B.gemv), (12, b8_rows), (16, b8_rows)):
            want = ref(z[:T], planes, None, torch.float32)
            assert torch.equal(be.linear_cast(z[:T], weight=w, out_dtype=torch.float32), want), (dt, T)
        assert torch.equal(be.linear_cast(x, weight=w, xround=dt, out_dtype=torch.float32), b8_rows(z, planes, None, torch.float32)), dt


@pytest.mark.parametrize("N,K,cols", [(3072, 4096, True), (2048, 8192, True), (7168, 8192, True), (4096, 6144, False), (2304, 9216, False), (6144, 12288, False), (12288, 4096, False)])
def test_by_input_takes_the_shapes_measured_faster(N, K, cols):
    if B.caps.of(torch.device("cuda")).matrix_unit != B.WMMA or B._cols_lib() is None:
        assert not B.by_input(N, K, "cuda")
    else:
        assert B.by_input(N, K, "cuda") is cols
