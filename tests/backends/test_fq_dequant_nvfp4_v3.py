"""NVFP4 -> fp16 dequant (fq_dequant_nvfp4, v3 vector path): equal (every nonzero bit; zeros up to sign) to the host reference
w = fp16((e2m1 * e4m3) * global), fp32 op order, for aligned shapes and shapes that fall back to the per-value kernel."""
import pytest

torch = pytest.importorskip("torch")

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _ref(packed, scales, gscale):
    lut = torch.tensor(E2M1, dtype=torch.float32)
    p = packed.cpu().to(torch.int64)
    lo, hi = lut[p & 15], lut[p >> 4]
    vals = torch.stack([lo, hi], dim=-1).reshape(p.shape[0], -1)
    sc = scales.cpu().view(torch.float8_e4m3fn).to(torch.float32).repeat_interleave(16, dim=1)
    g = torch.tensor(gscale, dtype=torch.float32)
    return ((vals * sc) * g).to(torch.float16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("n,k", [(64, 256), (12288, 3072), (7, 48), (33, 4112)])
def test_dequant_nvfp4_bitwise(n, k):
    from kyojin_core.ext import load_ext
    ext = load_ext()
    g = torch.Generator().manual_seed(n + k)
    packed = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8)
    scales = torch.randint(0, 0x70, (n, k // 16), generator=g, dtype=torch.uint8)
    out = torch.empty((n, k), dtype=torch.float16, device="cuda")
    ext.fq_dequant_nvfp4(packed.cuda(), scales.cuda(), 0.37, out)
    ref = _ref(packed, scales, 0.37)
    # equal as values (the kernel writes +0 where the E2M1 -0 nibble gives -0: signed zero is not compared)
    assert torch.equal(out.cpu(), ref)
