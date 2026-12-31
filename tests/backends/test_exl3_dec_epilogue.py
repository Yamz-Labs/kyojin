"""EXL3 dense decode GEMV epilogue: out = [sigmoid(gate) *] y [+ add] folded into the GEMV store (shared-expert down: gate kernel + add<Half> gone).
The contract is BITWISE equality with the unfused sequence: y = dec_gemv (fp16), t = sigmoid_gate(y, gate) (fp32 sigmoid, product rounded to fp16), t + add (add<Half>)."""
import pytest

torch = pytest.importorskip("torch")


def _hip_gpu():
    return torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


pytestmark = pytest.mark.skipif(not _hip_gpu(), reason="HIP GPU only")

# (K bits, kin, nout): shared-expert down shapes of the served MoEs plus the K the dense kernel instantiates
CASES = ((4, 512, 2048), (4, 1024, 2048), (5, 1536, 2048), (6, 512, 2048), (3, 2048, 2048), (8, 512, 2048), (4, 2048, 5120), (4, 512, 640))


def _lin(bits, kin, nout, seed):
    from kyojin_core.ext import exl3_linear as XL
    from kyojin_core.graph import exl3_linear as G
    if G.wmma_family(XL.load_ext(), torch.device("cuda")) != 2:
        pytest.skip("gfx11.5 dec kernel only")
    g = torch.Generator().manual_seed(seed)
    tr = torch.randint(-32768, 32767, (kin // 16, nout // 16, 16 * bits), generator=g, dtype=torch.int16).cuda()
    suh = torch.where(torch.rand(kin, generator=g) < 0.5, -1.0, 1.0).half().cuda()
    svh = (torch.rand(nout, generator=g) * 0.02 + 0.01).half().cuda()
    lin = XL.LinearEXL3(None, kin, nout, suh=suh, svh=svh, trellis=tr, mul1=torch.zeros(1, dtype=torch.int32).cuda())
    if not lin.dec_ok:
        pytest.skip("no dec path for this K")
    return lin, g


def _unfused(lin, x, gate, add):
    from kyojin_core.backends import fuse_triton as FT
    y = lin.dec_gemv(x, 1, torch.float16)
    if gate is not None:
        y = FT.sigmoid_gate(y, gate.view(1, 1))
    return y + add if add is not None else y


@pytest.mark.parametrize("bits,kin,nout", CASES)
def test_epilogue_bitwise_vs_three_op_sequence(bits, kin, nout):
    lin, g = _lin(bits, kin, nout, kin + nout + bits)
    for r in range(4):
        x = (torch.randn(1, kin, generator=g) * 0.5).half().cuda()
        add = (torch.randn(1, nout, generator=g) * 2.0).half().cuda()
        gate = (torch.randn(1, generator=g) * 3.0).half().cuda()
        ref = _unfused(lin, x, gate, add)
        got = lin.dec_gemv(x, 1, torch.float16, epi_gate=gate, epi_add=add)
        assert torch.equal(got, ref), (bits, kin, nout, (got.float() - ref.float()).abs().max().item())
        assert torch.equal(lin.dec_gemv(x, 1, torch.float16, epi_add=add), _unfused(lin, x, None, add))     # add alone (plain shared expert)
        assert torch.equal(lin.dec_gemv(x, 1, torch.float16, epi_gate=gate), _unfused(lin, x, gate, None))  # gate alone


def test_epilogue_gate_sweep_over_fp16_values():
    """every 29th fp16 bit pattern as the gate logit (saturated sigmoid, subnormal, negative, +-inf excluded as nan-producing in both paths)"""
    lin, g = _lin(4, 512, 2048, 77)
    x = (torch.randn(1, 512, generator=g) * 0.5).half().cuda()
    add = (torch.randn(1, 2048, generator=g)).half().cuda()
    bad = 0
    for bitpat in range(0, 65536, 29):
        gate = torch.tensor([bitpat], dtype=torch.int32).to(torch.int16).view(torch.float16).cuda()
        if not torch.isfinite(gate).all():
            continue
        if not torch.equal(lin.dec_gemv(x, 1, torch.float16, epi_gate=gate, epi_add=add), _unfused(lin, x, gate, add)):
            bad += 1
    assert bad == 0


def test_epilogue_off_is_the_plain_gemv_and_inputs_are_checked():
    lin, g = _lin(4, 512, 2048, 3)
    x = (torch.randn(1, 512, generator=g) * 0.5).half().cuda()
    assert torch.equal(lin.dec_gemv(x, 1, torch.float16), lin.dec_gemv(x, 1, torch.float16, epi_gate=None, epi_add=None))
    with pytest.raises(Exception):
        lin.dec_gemv(x, 1, torch.float16, epi_add=torch.zeros(1, 1024, dtype=torch.float16).cuda())      # wrong N
    with pytest.raises(Exception):
        lin.dec_gemv(x, 1, torch.float16, epi_gate=torch.zeros(2, dtype=torch.float16).cuda())           # not one value


def test_epilogue_mutant_is_caught():
    """the equality is not vacuous: a gate of the wrong sign differs"""
    lin, g = _lin(4, 512, 2048, 5)
    x = (torch.randn(1, 512, generator=g) * 0.5).half().cuda()
    add = torch.zeros(1, 2048, dtype=torch.float16).cuda()
    gate = torch.tensor([1.5], dtype=torch.float16).cuda()
    assert not torch.equal(lin.dec_gemv(x, 1, torch.float16, epi_gate=-gate, epi_add=add), _unfused(lin, x, gate, add))


def test_epilogue_refuses_epi_add_aliasing_out_and_exports_the_capability_flag():
    lin, g = _lin(4, 512, 2048, 11)
    assert lin.ext.dec_gemv_epi is True
    x = (torch.randn(1, 512, generator=g) * 0.5).half().cuda()
    buf = torch.zeros(1, 2048, dtype=torch.float16).cuda()
    from kyojin_core.graph.exl3_linear import dec_workspace
    scratch, counters = dec_workspace(x.device)
    with pytest.raises(Exception):
        lin.ext.exl3_dec_gemv(x, lin.trellis, lin.suh, lin.svh, buf, scratch, counters, float(lin.K), lin.mcg, epi_add=buf)
    # a view of the routed [1, N] tensor is a valid epi_add
    routed = torch.randn(1, 2048, generator=g).half().cuda()
    assert torch.equal(lin.dec_gemv(x, 1, torch.float16, epi_add=routed.view(-1)), lin.dec_gemv(x, 1, torch.float16) + routed)
