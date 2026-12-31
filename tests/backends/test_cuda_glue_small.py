"""CUDA glue (sigmoid_gate: decode and prefill rows; backends/cuda/glue_small, graph/batch._cat_rows, attn_relbias_sink_pf fp32 loads): bit-exact with the paths they replace."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available() or getattr(torch.version, "hip", None):
    pytest.skip("needs a CUDA device", allow_module_level=True)

from kyojin_core.backends.cuda import glue_small as GS  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.graph import batch  # noqa: E402


@pytest.mark.parametrize("rows", [3, 8192])                              # decode rows and an Inkling2 prefill chunk
@pytest.mark.parametrize("dt,gdt", [(torch.float32, torch.float32), (torch.float16, torch.float32), (torch.float32, torch.float16),
                                    (torch.float32, torch.bfloat16)])
def test_sigmoid_gate_bits_equal_torch(dt, gdt, rows):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = (torch.randn(rows, 3072, device="cuda", generator=g) * 4).to(dt)
    gate = (torch.randn(rows, 3072, device="cuda", generator=g) * 8).to(gdt)
    assert GS.sigmoid_gate_ok(x, gate)
    assert torch.equal(GS.sigmoid_gate(x, gate), TorchRef().sigmoid_gate(x, gate))


# Inkling2 global layers: alpha 0.1, floor 8192; positions sweep below / across / far above the floor (tau = 1 below it)
@pytest.mark.parametrize("pdt", [torch.int64, torch.int32])
@pytest.mark.parametrize("T", [1, 3, 8])
def test_pos_scale_bits_equal_torch(pdt, T):
    g = torch.Generator(device="cuda").manual_seed(1)
    ref = TorchRef()
    for alpha, floor in ((0.1, 8192.0), (0.37, 3000.0)):
        for p0 in list(range(0, 300_000, 977)) + [8190, 8191, 8192, 16383, 1 << 20]:
            pos = torch.arange(p0, p0 + T, device="cuda", dtype=pdt)
            x = torch.randn(T, 16, 128, device="cuda", generator=g) * 3
            assert GS.pos_scale_ok(x, pos)
            y, r = GS.pos_scale(x, pos, alpha=alpha, floor=floor), ref.pos_scale(x, pos, alpha=alpha, floor=floor)
            assert torch.equal(y, r), (alpha, floor, p0, float((y - r).abs().max()))


def test_pos_scale_mutants_caught():
    # a kernel without the +1 or with a perturbed alpha must differ somewhere
    ref = TorchRef()
    pos = torch.arange(8192, 8192 + 4096, device="cuda")
    x = torch.ones(pos.shape[0], 2, 8, device="cuda")
    assert GS.pos_scale_ok(x[:64], pos[:64]) and not GS.pos_scale_ok(x[:, 0], pos)   # 2-D x: the reference broadcasts differently
    r = ref.pos_scale(x, pos, alpha=0.1, floor=8192.0)
    assert r.shape == x.shape
    assert torch.equal(GS.pos_scale(x, pos, alpha=0.1, floor=8192.0), r)
    assert not torch.equal(GS.pos_scale(x, pos - 1, alpha=0.1, floor=8192.0), r)
    assert not torch.equal(GS.pos_scale(x, pos, alpha=0.1001, floor=8192.0), r)


def test_sigmoid_gate_guards():
    x = torch.zeros(1, 128, device="cuda")
    assert GS.sigmoid_gate_ok(x, x)
    assert not GS.sigmoid_gate_ok(x, x[:, :64]) and not GS.sigmoid_gate_ok(x.reshape(2, 1, 64), x.reshape(2, 1, 64))


def test_small_linear_default_on_and_keeps_bf16_roundings(monkeypatch):
    w = torch.randn(24, 2304, device="cuda").bfloat16()
    x = torch.randn(2, 2304, device="cuda")
    assert GS.small_linear_ok(x, w)
    ref = (x.bfloat16() @ w.T).float()
    assert torch.allclose(GS.small_linear(x, w), ref, rtol=8e-3, atol=1e-3)      # bf16 output: one ulp at most (sum order)


def test_small_linear_takes_narrow_weights_only():
    x = torch.randn(1, 2304, device="cuda")
    w = (torch.randn(32, 2304, device="cuda") / 48).bfloat16()                  # conv-tap projection shape: 73728 elements > SMALL_W
    assert GS.small_linear_ok(x, w)
    assert not GS.small_linear_ok(x, torch.randn(512, 2304, device="cuda").bfloat16())
    assert not GS.small_linear_ok(torch.randn(1, 10240, device="cuda"), torch.randn(32, 10240, device="cuda").bfloat16())
    ref = (x.double().bfloat16().double() @ w.double().T).bfloat16().float()   # the fp64 sum with the same input / output roundings
    assert (GS.small_linear(x, w) - ref).abs().max() <= ref.abs().max() * 2 ** -7


def test_cat_rows_single_session_no_copy():
    a = torch.randn(1, 64, device="cuda")
    assert batch._cat_rows([a]) is a                                              # fresh tensor: returned as is
    v = torch.randn(4, 64, device="cuda")[1:2]
    out = batch._cat_rows([v])
    assert torch.equal(out, v) and out.data_ptr() != v.data_ptr()               # a view (may alias state): copied
    b = torch.randn(2, 64, device="cuda")
    assert torch.equal(batch._cat_rows([a, b]), torch.cat([a, b]))


@pytest.mark.parametrize("swa,T", [(True, 1), (False, 1), (True, 4)])
def test_attn_static_fp32_rows_equal_fp16_rows(monkeypatch, swa, T):
    """fp32 q / k_new / v_new cast inside the kernels' loads == the old host .half() copies, bit for bit (KV cache and output)"""
    from kyojin_core.backends.rocm.kernels import attn_relbias_sink_pf as M
    NH, NKV, HD, EXT, pos0 = 24, 8, 128, 1024, 700
    g = torch.Generator(device="cuda").manual_seed(3)
    cap = pos0 + 64
    kk0 = torch.randn(NKV, cap, HD, device="cuda", generator=g).half()
    vv0 = torch.randn(NKV, cap, HD, device="cuda", generator=g).half()
    q, kn, vn = (torch.randn(T, n, HD, device="cuda", generator=g) for n in (NH, NKV, NKV))
    tab = torch.randn(T, NH, EXT, device="cuda", generator=g)
    sinks = torch.randn(T, NH, device="cuda", generator=g)
    pos = torch.arange(pos0, pos0 + T, device="cuda")
    outs = []
    for cast in (lambda t: t, lambda t: t.half()):
        kk, vv = kk0.clone(), vv0.clone()
        outs.append((M.attn_static(cast(q), cast(kn), cast(vn), kk, vv, tab, sinks, pos, swa, 1024 if swa else 0, EXT), kk, vv))
    (o0, k0, v0), (o1, k1, v1) = outs
    assert torch.equal(o0, o1) and torch.equal(k0, k1) and torch.equal(v0, v1)


@pytest.mark.parametrize("T", [1, 2, 4])
@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("layout", ["E_NR", "NR_E", "E_NR_view"])
def test_rel_table_bits_equal_torch(T, dt, layout):
    """glue_small.rel_table == TorchRef.rel_bias_table bit for bit at the served row counts (T x H >= 24: the cuBLAS sgemm accumulates
    k = 0..15 with one fma each from 0): the Inkling layout [extent, 16], the transposed [16, extent] and a row slice of a longer table, extent
    1024 and a non-multiple. Below 24 rows cuBLAS switches algorithm (another sum order): rel_table_ok refuses them (cuBLAS path kept)."""
    g = torch.Generator(device="cuda").manual_seed(T)
    for H, E in ((24, 1024), (24, 200), (5, 200), (8, 1024)):
        R = torch.randn(T, H, 16, device="cuda", generator=g) * 3
        if layout == "NR_E":
            tab = torch.randn(16, E, device="cuda", generator=g).to(dt)
        elif layout == "E_NR":
            tab = torch.randn(E, 16, device="cuda", generator=g).to(dt)
        else:
            tab = torch.randn(E + 64, 16, device="cuda", generator=g).to(dt)[:E]
        assert GS.rel_table_ok(R, tab) == (T * H >= 24)
        if T * H >= 24:
            want = TorchRef().rel_bias_table(R, extent=E, table=tab)
            got = GS.rel_table(R, tab, E)
            assert got.shape == want.shape and torch.equal(got, want)


def test_rel_table_mutant_and_guards(monkeypatch):
    """a swapped column (k order) is caught by the bitwise check; T > 4, NR != 16, fp16 rows and the kill switch fall back to TorchRef"""
    R = torch.randn(1, 24, 16, device="cuda")
    tab = torch.randn(1024, 16, device="cuda")
    want = TorchRef().rel_bias_table(R, extent=1024, table=tab)
    assert not torch.equal(GS.rel_table(R, tab[:, [1, 0] + list(range(2, 16))].contiguous(), 1024), want)
    assert not GS.rel_table_ok(torch.randn(5, 24, 16, device="cuda"), tab)
    assert not GS.rel_table_ok(torch.randn(1, 24, 8, device="cuda"), torch.randn(1024, 8, device="cuda"))
    assert not GS.rel_table_ok(R.half(), tab)
    assert GS.rel_table_ok(R, tab)


def test_small_linear_serves_fp16_rows_over_an_fp32_weight():
    x, w = torch.randn(3, 1024, device="cuda").half(), torch.randn(24, 1024, device="cuda")
    assert GS.small_linear_ok(x, w) and not GS.small_linear_ok(x.bfloat16(), w)
    y, ref = GS.small_linear(x, w), x.double() @ w.double().T
    assert y.dtype == torch.float16 and (y.double() - ref).abs().max() <= ref.abs().max() * 2 ** -10


@pytest.mark.parametrize("dt,wdt", [(a, b) for a in (torch.float16, torch.bfloat16) for b in (torch.float16, torch.bfloat16)])
@pytest.mark.parametrize("T", [1, 2, 8])
@pytest.mark.parametrize("N", [1, 8])
def test_small_linear_on_16_bit_rows_rounds_as_the_reference(N, T, dt, wdt):
    g = torch.Generator(device="cuda").manual_seed(N * 10 + T)
    x = torch.randn(T, 2048, device="cuda", generator=g).to(dt)
    w = (torch.randn(N, 2048, device="cuda", generator=g) * 0.02).to(wdt)
    assert GS.small_linear_ok(x, w) and not GS.small_linear_ok(x, w.repeat(64, 1))
    y, exact = GS.small_linear(x, w), x.to(wdt).double() @ w.double().T
    ulp = 2.0 ** (-10 if dt == wdt == torch.float16 else -7)
    assert y.dtype == dt and bool(((y.double() - exact).abs() <= 1.01 * ulp * exact.abs() + 1e-5).all())


@pytest.mark.parametrize("exact", [True, False])
def test_the_linear_of_the_backend_takes_a_tiny_weight_in_one_launch(exact, monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    be, calls, run = CudaBackend(), [], GS.small_linear
    monkeypatch.setattr(GS, "small_linear", lambda x, w: (calls.append(w.dtype), run(x, w))[1])
    x, w = torch.randn(1, 2048, device="cuda").half(), (torch.randn(1, 2048, device="cuda") * 0.02).bfloat16()
    w = torch.where(w.abs() < 1e-3, torch.zeros_like(w), w) if exact else w.index_fill(1, torch.tensor([0], device="cuda"), 1e-9)
    y, ref = be.linear(x, weight=w), TorchRef().linear(x, weight=w)
    assert calls == [torch.float16 if exact else torch.bfloat16] and y.dtype == ref.dtype == torch.float16          # its fp16 copy when fp16 holds the weight
    assert bool(((y - ref).abs() <= 2.0 ** -7 * ref.abs() + 1e-4).all())
