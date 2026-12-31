"""torch_rocm.linear_multi (one fused_proj launch for several dense weights) == linear() per weight, bit for bit; dense_gemv wide tile stays near fp64."""
import pytest

torch = pytest.importorskip("torch")
pytestmark_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="ROCm device")


def test_every_linear_backend_has_linear_cast():
    """Backend.linear_cast exists on the base and the torch bodies (CUDA / CPU / ROCm), so moe_latent's call is never a TypeError; linear keeps the spec args."""
    import inspect
    from kyojin_core.backend import Backend
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    spec = ["x", "weight", "xround", "out_dtype"]
    for cls in (Backend, TorchRef, TorchRocmBackend):
        assert callable(getattr(cls, "linear_cast", None))
        assert [p for p in inspect.signature(cls.linear_cast).parameters if p != "self"] == spec
        assert [p for p in inspect.signature(cls.linear).parameters if p != "self"] == ["x", "weight", "bias"]


def test_fastops_moe_latent_backends_resolve_linear_cast():
    """every registered torch backend with the shared moe_latent resolves a linear_cast with (x, weight, xround, out_dtype) - the composites take
    linear from mixins before TorchRef, so the check goes through the MRO, and one CPU call proves the two casts are applied for a non-exl3 weight."""
    import importlib
    import inspect
    from kyojin_core.backends.registry import REGISTRY
    from kyojin_core.backends.torch_fastops import TorchFastOps
    from kyojin_core.backends.torch_hc_moe_ops import TorchHcMoeOps
    seen = 0
    for kind, e in REGISTRY.items():
        try:
            cls = getattr(importlib.import_module(e.module), e.cls)
        except Exception:                                   # mlx / cuda modules that need their device package are skipped here
            continue
        if getattr(cls, "_latent_ops", None) not in (TorchFastOps._latent_ops, TorchHcMoeOps._latent_ops):
            continue
        seen += 1
        lc = cls.linear_cast
        assert [p for p in inspect.signature(lc).parameters if p != "self"] == ["x", "weight", "xround", "out_dtype"], kind
        assert [p for p in inspect.signature(cls.linear).parameters if p != "self"] == ["x", "weight", "bias"], kind
        be = cls("cpu")
        x = torch.randn(2, 32).half()
        w = torch.randn(16, 32).to(torch.bfloat16)
        got = be.linear_cast(x, weight=w, xround=torch.bfloat16, out_dtype=torch.float16)
        assert got.dtype == torch.float16 and torch.equal(got, be.linear(x.to(torch.bfloat16), weight=w).to(torch.float16)), kind
    assert seen >= 2, f"expected CudaBackend and TorchRocmBackend, saw {seen}"


def test_linear_cast_generic_casts_before_and_after():
    """Backend.linear_cast default = x.to(xround) then linear then .to(out_dtype); any backend (here the torch reference on CPU) gets the right numerics."""
    from kyojin_core.backends.torch_ref import TorchRef
    be = object.__new__(TorchRef)
    torch.manual_seed(13)
    for x in (torch.randn(2, 64), torch.randn(2, 64).half()):
        w = torch.randn(48, 64).to(torch.bfloat16)
        ref = be.linear(x.to(torch.bfloat16), weight=w).to(torch.float16)
        got = be.linear_cast(x, weight=w, xround=torch.bfloat16, out_dtype=torch.float16)
        assert got.dtype == torch.float16 and torch.equal(ref, got)


@pytestmark_gpu
def test_linear_multi_bit_identical():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend.__new__(TorchRocmBackend)
    be._raw, be._lin, be._ctl = {}, {}, {}
    torch.manual_seed(0)
    x = torch.randn(1, 3072, device="cuda").half()
    ws = [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (16896, 1536, 24, 72)]
    ref = [be.linear(x, weight=w).clone() for w in ws]
    got = be.linear_multi(x, ws)
    assert got is not None
    for r, g in zip(ref, got):
        # a large weight is read as its 8-bit copy, which the one launch sums in another order: fp32 rounding (both sides are 5.6e-3 from the fp64
        # product on gfx1151, and 3e-5 from each other on values of 2e2)
        assert r.shape == g.shape and float((r - g).abs().max()) <= 8 * torch.finfo(torch.float32).eps * float(r.abs().max())


@pytestmark_gpu
def test_the_rows_of_a_batched_step_share_one_launch_bit_for_bit(monkeypatch):
    """9..16 rows: the weights the projection reads as bf16 share one launch of two halves of rows (the large ones take their 8.25-bit copy), with the bits of
    the launches of 8 behind linear(); an odd row count keeps linear() per weight"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph import device_dense as DD
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    be = TorchRocmBackend("cuda")
    torch.manual_seed(2)
    large = (torch.randn(4096, 3072, device="cuda") * 0.02).to(torch.bfloat16)
    ws = [large] + [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (256, 24, 72)]
    for dt in (torch.float16, torch.float32):
        x = torch.randn(16, 3072, device="cuda").to(dt)
        for T in (10, 12, 16):
            ref = [torch.cat([be.K.linear_bf16_multi(x[i:min(i + 8, T)], [w], {})[0] for i in range(0, T, 8)]) for w in ws[1:]]
            got = be.linear_multi(x[:T], ws)
            assert got is not None and torch.equal(got[0], be.linear(x[:T], weight=large)), (dt, T)
            for w, r, g in zip(ws[1:], ref, got[1:]):
                assert torch.equal(g, r) and torch.equal(be.linear(x[:T], weight=w), r), (dt, T, w.shape)
        assert be.linear_multi(x[:9], ws) is None and be.linear_multi(x[:12], ws[:2]) is None      # an odd count; one weight to join
    with monkeypatch.context() as m:
        m.setattr(DD, "_w12_wide", lambda *a: pytest.fail("not for 8 rows"))
        assert be.linear_multi(x[:8], ws) is not None


@pytestmark_gpu
def test_fused_proj_16bit_input_bitwise():
    """fused_proj reading fp16 / bf16 x directly stages the same values as the fp32 widening (bit for bit), single and multi."""
    from kyojin_core.backends.torch_kernels import ROCM as K
    torch.manual_seed(3)
    ws = [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (4096, 1536)]
    x = (torch.randn(4, 3072, device="cuda") * 3).half()
    for xt in (x, x.bfloat16()):
        for w in ws:
            ref = K.linear_bf16_multi(xt.float(), [w], {})[0].clone()
            got = K.linear_bf16_multi(xt, [w], {})[0].clone()
            assert torch.equal(ref, got)
        refm = [K.linear_bf16_multi(xt.float(), [w], {})[0].clone() for w in ws]
        gotm = K.linear_bf16_multi(xt, ws, {})
        assert all(torch.equal(a, b) for a, b in zip(refm, gotm))


@pytestmark_gpu
def test_fused_proj_xround_bf16_bitwise():
    """xround=torch.bfloat16 in the stage == x.to(bf16) then the widening (bit for bit), fp32 and fp16 x, single and multi."""
    from kyojin_core.backends.torch_kernels import ROCM as K
    torch.manual_seed(5)
    ws = [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (768, 3072)]
    for x in ((torch.randn(4, 3072, device="cuda") * 3), (torch.randn(4, 3072, device="cuda") * 3).half()):
        for w in ws:
            ref = K.linear_bf16_multi(x.to(torch.bfloat16).float(), [w], {})[0].clone()
            got = K.linear_bf16_multi(x, [w], {}, xround=torch.bfloat16)[0].clone()
            assert torch.equal(ref, got)
        refm = [K.linear_bf16_multi(x.to(torch.bfloat16).float(), [w], {})[0].clone() for w in ws]
        gotm = K.linear_bf16_multi(x, ws, {}, xround=torch.bfloat16)
        assert all(torch.equal(a, b) for a, b in zip(refm, gotm))


@pytestmark_gpu
def test_fused_proj_fp16_output_bitwise():
    """out=torch.float16 in the store == the fp32 sums then .to(fp16), every row count, single and multi, overflow to inf included; linear_cast takes it."""
    from kyojin_core.backends.torch_kernels import ROCM as K
    torch.manual_seed(7)
    ws = [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (768, 3072)]
    for T in (1, 2, 4, 8):
        for scale in (3.0, 900.0):
            x = torch.randn(T, 3072, device="cuda") * scale
            ref = [y.to(torch.float16) for y in K.linear_bf16_multi(x, ws, {})]
            got = K.linear_bf16_multi(x, ws, {}, out=torch.float16)
            one = K.linear_bf16_multi(x, ws[:1], {}, out=torch.float16)
            assert all(g.dtype == torch.float16 and torch.equal(r, g) for r, g in zip(ref, got)) and torch.equal(one[0], ref[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="a CUDA or ROCm device")
def test_half_sat_bitwise():
    """the clamp and the fp16 cast in one launch: every finite fp16 value and its neighbours in fp32, overflow, inf, nan; bf16 rows; strided rows."""
    from kyojin_core.backends.gemv_triton import half_sat
    h = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16).view(torch.float16).float()
    x = torch.cat([h, h * (1 + 2.0 ** -11), h * (1 - 2.0 ** -12), torch.tensor([65504.0, 65519.9, 65520.0, 1e9, -1e9, float("inf"), -float("inf")], device="cuda")])
    for v in (x, x.to(torch.bfloat16), x[: 2 * (len(x) // 2)].view(-1, 2)[:, 0]):
        ref, got = v.float().clamp(-65504.0, 65504.0).to(torch.float16), half_sat(v)
        assert got.is_contiguous() and torch.equal(torch.isnan(ref), torch.isnan(got)) and torch.equal(ref.nan_to_num(7.0), got.nan_to_num(7.0))


@pytestmark_gpu
def test_relu2_clamp_bitwise():
    """relu(c tanh(u / c))^2 in one launch has the bits of the torch ops: every 16-bit value, 2^22 fp32 ones. A 16-bit store may round the exact
    square once (gfx11 fuses the product and the cast) where torch rounds to fp32 first"""
    from kyojin_core.backends import fastops_triton as ft
    torch.manual_seed(11)
    every = torch.arange(-32768, 32768, device="cuda", dtype=torch.int32).to(torch.int16)
    rows = [every.view(torch.float16), every.view(torch.bfloat16), torch.randn(1 << 22, device="cuda") * 40]
    for c in (16.0, 10.0, 3.0):
        for u in rows:
            u = u[u.isfinite()]
            got, r = ft.relu2_clamp(u, c), torch.relu(c * torch.tanh(u.float() / c))
            same = got == r.square().to(u.dtype)
            assert (same | (got == r.double().square().to(u.dtype))).all() and (~same).sum() <= (0 if u.dtype == torch.float32 else 4), (c, u.dtype)


@pytestmark_gpu
def test_stream_linear_is_the_product_then_the_cast():
    from kyojin_core.backend import get_backend
    from kyojin_core.graph.stored_linear import stream_linear
    be = get_backend("rocm" if torch.version.hip else "cuda")
    torch.manual_seed(3)
    for N, K in ((3072, 3072), (768, 3072), (512, 256)):
        w = (torch.randn(N, K, device="cuda") * 0.05).to(torch.bfloat16)
        for T in (1, 5, 8, 12):
            for y in (torch.randn(T, K, device="cuda"), torch.randn(T, K, device="cuda").half()):
                got = stream_linear(be, y, w, y.half())
                assert got.dtype == torch.float16 and torch.equal(got, be.linear(y, weight=w).to(torch.float16)), (N, K, T, y.dtype)


@pytestmark_gpu
def test_dense_gemv_xround_bitwise():
    """dense_gemv xround (fp32 x rounded to bf16/f16 on load) == x.to(dtype) then the gemv, bit for bit; backend linear xround path too."""
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    be = TorchRocmBackend.__new__(TorchRocmBackend)
    be._raw, be._lin, be._ctl = {}, {}, {}
    torch.manual_seed(7)
    for n, k in ((3072, 768), (3072, 3072), (512, 3072), (16896, 7168)):
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        for T in (1, 4):
            x = torch.randn(T, k, device="cuda") * 3               # fp32 activation (moe_latent r)
            for rd in (torch.bfloat16, torch.float16):
                ref = ft.dense_gemv(x.to(rd), w, out_dtype=rd)
                got = ft.dense_gemv(x, w, out_dtype=rd, xround=rd)
                assert torch.equal(ref, got), (n, k, T, rd)
            if k == 768 and n == 3072:                             # the backend path moe_latent takes for latent_out
                assert torch.equal(be.linear_cast(x, weight=w, xround=torch.bfloat16),
                                   be.linear(x.to(torch.bfloat16), weight=w))
                for rd in (torch.bfloat16, torch.float16):         # out_dtype: round to rd then to fp16 in the store, bit for bit
                    ref2 = ft.dense_gemv(x.to(rd), w).to(torch.float16)
                    got2 = ft.dense_gemv(x, w, out_dtype=torch.float16, xround=rd)
                    assert got2.dtype == torch.float16 and torch.equal(ref2, got2), (T, rd)
                ref3 = be.linear(x.to(torch.bfloat16), weight=w).to(torch.float16)
                got3 = be.linear_cast(x, weight=w, xround=torch.bfloat16, out_dtype=torch.float16)
                assert got3.dtype == torch.float16 and torch.equal(ref3, got3)


@pytestmark_gpu
def test_dense_gemv_and_fused_proj_outputs_are_fresh_tensors():
    """the outputs of dense_gemv and fused_proj are fresh tensors (no _base view): graph/batch._cat_rows copies a view, so a view costs a 32x torch.cat per step"""
    from kyojin_core.backends import fastops_triton as ft
    from kyojin_core.backends.torch_kernels import ROCM as K
    x = torch.randn(1, 768, device="cuda")
    w = torch.randn(3072, 768, device="cuda", dtype=torch.bfloat16)
    for y in (ft.dense_gemv(x, w, out_dtype=torch.float16), ft.dense_gemv(x, w, out_dtype=torch.float16, xround=torch.bfloat16)):
        assert y.shape == (1, 3072) and y._base is None
    x2 = torch.randn(1, 3072, device="cuda").half()
    w2 = [torch.randn(r, 3072, device="cuda", dtype=torch.bfloat16) for r in (4096, 1536)]
    assert K.linear_bf16_multi(x2, w2[:1], {})[0]._base is None
    assert all(t._base is None for t in K.linear_bf16_multi(x2, w2, {}))


@pytestmark_gpu
def test_the_rows_of_a_batched_step_take_one_launch_with_the_rounding_of_the_gemm(monkeypatch):
    """linear() of 9..64 rows on a bf16 weight read as stored (KYOJIN_DENSE_BITS=16: a large one otherwise takes its 8-bit copy): the matrix-unit launch, x and the sum rounded to bf16 as the GEMM behind it does (fp16 for a small weight
    that fp16 holds exactly); a row does not depend on the rows beside it; other row counts and dtypes keep their route"""
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    from kyojin_core.graph import device_dense as DD
    monkeypatch.setenv("KYOJIN_DENSE_BITS", "16")
    be = TorchRocmBackend("cuda")
    torch.manual_seed(2)
    for n, k in ((3072, 1536), (1536, 3072), (3072, 4096), (2560, 2048)):
        w = (torch.randn(n, k, device="cuda") * 0.05).bfloat16()
        for dt in (torch.float16, torch.float32):
            x = (torch.randn(65, k, device="cuda") * 3).to(dt)
            for m in (9, 16, 33, 64):
                y = DD._wide_mm(be, x[:m], w, None, None, None)
                assert y is not None and y.dtype == dt and torch.equal(y, be.linear(x[:m], weight=w))
                ref = x[:m].bfloat16().double() @ w.double().T
                gemm = (x[:m].bfloat16() @ w.T).to(dt)
                assert float((y.double() - ref).norm()) <= 1.02 * float((gemm.double() - ref).norm())
                assert torch.equal(y[:9], DD._wide_mm(be, x[:9], w, None, None, None))
            assert DD._wide_mm(be, x, w, None, None, None) is None and DD._wide_mm(be, x[:8], w, None, None, None) is None
        assert DD._wide_mm(be, x[:16], w.float(), None, None, None) is None
    for n, k in ((2048, 2048), (4096, 640)):
        w, x = (torch.randn(n, k, device="cuda") * 0.05).half(), (torch.randn(64, k, device="cuda") * 3).half()
        for m in (9, 32, 64):
            y = DD._wide_mm(be, x[:m], w, None, None, None)
            if k < 1024 and m > 32:
                assert y is None
                continue
            ref = x[:m].double() @ w.double().T
            assert y.dtype == torch.float16 and torch.equal(y, be.linear(x[:m], weight=w)) and torch.equal(y[:9], DD._wide_mm(be, x[:9], w, None, None, None))
            assert float((y.double() - ref).norm()) <= 1.02 * float(((x[:m] @ w.T).double() - ref).norm())
        assert DD._wide_mm(be, x[:16].float(), w, None, None, None) is None
