"""The split of `dec_gemv_r` rows whose partials overflow the scratch, on the real kernel (gfx11.5): same bits as the one launch."""
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("cap", [3, 0])
def test_split_rows_equal_the_one_launch(monkeypatch, cap):
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    from kyojin_core.ext.exl3_linear import LinearEXL3
    g = torch.Generator().manual_seed(0)
    trellis = torch.randint(-32768, 32767, (32, 32, 64), dtype=torch.int16, generator=g).cuda()
    suh, svh = (torch.randn(512, generator=g).half().cuda() for _ in range(2))
    lin = LinearEXL3(None, 512, 512, suh=suh, svh=svh * 0.01, trellis=trellis, mcg=torch.ones(1))
    if not (lin.dec_ok and hasattr(lin.ext, "exl3_dec_gemv_r")):
        pytest.skip("no decode row kernel on this device")
    x = torch.randn(8, 512, generator=g).half().cuda()
    want = lin.dec_gemv_r(x, 8, torch.float16).clone()
    real = lin._try_rows
    monkeypatch.setattr(lin, "_try_rows", lambda x2, *a: x2.shape[0] <= cap and real(x2, *a))
    assert torch.equal(lin.dec_gemv_r(x, 8, torch.float16), want)
