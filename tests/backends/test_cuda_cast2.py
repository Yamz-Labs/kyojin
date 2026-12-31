"""glue_triton.cast2_bf16 (the GDN conv input + norm gate fp16 -> bf16 casts in one launch, KYOJIN_QG_CAST2): bit-identical to torch .to(bf16)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("needs a torch GPU", allow_module_level=True)

from kyojin_core.backends.cuda.glue_triton import cast2_bf16  # noqa: E402


@pytest.mark.parametrize("na,nb", [(10240, 6144), (1, 3), (4096, 1)])
def test_cast2_bf16_bits_equal_torch(na, nb):
    g = torch.Generator(device="cuda").manual_seed(na + nb)
    a = (torch.randn(1, 1, na, device="cuda", generator=g) * 300).half()
    b = (torch.randn(1, 1, nb, device="cuda", generator=g) * 1e-3).half()
    if na >= 8:                                                         # rounding ties, subnormals, extremes, inf / nan
        a[0, 0, :8] = torch.tensor([65504.0, -65504.0, 6e-8, -6e-8, float("inf"), float("-inf"), 1.00390625, float("nan")]).half()
    ya, yb = cast2_bf16(a, b)
    ra, rb = a.to(torch.bfloat16), b.to(torch.bfloat16)
    assert ya.shape == a.shape and yb.shape == b.shape
    nan = ra.isnan()                                                    # a NaN stays a NaN; its payload is the card's own (gfx1151 differs from torch)
    assert torch.equal(ya.isnan(), nan) and torch.equal(ya[~nan].view(torch.int16), ra[~nan].view(torch.int16))
    assert torch.equal(yb.view(torch.int16), rb.view(torch.int16))


@pytest.mark.parametrize("na,nb", [(10240, 6144), (1, 3)])
def test_gdn_ba_gate_cast_bits_equal_two_launches(na, nb):
    """gdn_ba_gate(cast=(a, b)) = gdn_ba_gate + cast2_bf16 in one launch: every output bit-identical to the two launches it replaces."""
    from kyojin_core.backends.cuda.glue_triton import gdn_ba_gate
    g = torch.Generator(device="cuda").manual_seed(na)
    K, n0, n1 = 5120, 48, 48
    x = torch.randn(K, device="cuda", generator=g).half()
    w = (torch.randn(n0 + n1, K, device="cuda", generator=g) * 0.05).half()
    dtb, alog = torch.randn(n1, device="cuda", generator=g), torch.randn(n1, device="cuda", generator=g)
    a = (torch.randn(1, 1, na, device="cuda", generator=g) * 300).half()
    b = (torch.randn(1, 1, nb, device="cuda", generator=g) * 1e-3).half()
    beta, gg, ya, yb = gdn_ba_gate(x, w, n0, dtb, alog, 1.0, (a, b))
    rb, rg = gdn_ba_gate(x, w, n0, dtb, alog, 1.0)
    ra2, rb2 = cast2_bf16(a, b)
    assert torch.equal(beta.view(torch.int16), rb.view(torch.int16)) and torch.equal(gg, rg)
    assert torch.equal(ya.view(torch.int16), ra2.view(torch.int16)) and torch.equal(yb.view(torch.int16), rb2.view(torch.int16))
    assert torch.equal(ya.view(torch.int16), a.to(torch.bfloat16).view(torch.int16))
    assert na < 8 or not torch.equal(yb.view(torch.int16), b.to(torch.bfloat16).flip(-1).view(torch.int16))     # mutant: a reversed cast differs


@pytest.mark.parametrize("T", [1, 2, 3, 8, 16, 17, 33, 64])
def test_gdn_ba_gate_rows_bits_equal_one_row(T):
    """a spec verify row gives the bits of the plain decode row: gdn_ba_gate over T rows == T one-row launches, and one row is not another's."""
    from kyojin_core.backends.cuda.glue_triton import gdn_ba_gate
    g = torch.Generator(device="cuda").manual_seed(T)
    K, n0, n1 = 5120, 48, 32
    x = torch.randn(T, K, device="cuda", generator=g).half()
    w = (torch.randn(n0 + n1, K, device="cuda", generator=g) * 0.05).half()
    dtb, alog = torch.randn(n1, device="cuda", generator=g), torch.randn(n1, device="cuda", generator=g)
    beta, gg = gdn_ba_gate(x, w, n0, dtb, alog, 0.5)
    assert beta.shape == (T, n0) and gg.shape == (T, n1)
    for t in range(T):
        rb, rg = gdn_ba_gate(x[t], w, n0, dtb, alog, 0.5)
        assert torch.equal(beta[t].view(torch.int16), rb.view(torch.int16)) and torch.equal(gg[t], rg)
    assert T == 1 or not torch.equal(gg[0], gg[1])
