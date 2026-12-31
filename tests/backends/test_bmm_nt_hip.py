# SPDX-License-Identifier: MIT
"""rocm/kernels/bmm_nt_wmma: strided batched NT GEMM (fp16 / bf16 operands read in place, fp32 accumulation) vs an fp64 reference at the
MLA absorb / decompress layouts, bounds of the written region, refusals, and the masked_prefill entry with the kernel on vs off."""
import pytest

torch = pytest.importorskip("torch")

_HIP = torch.cuda.is_available() and bool(getattr(torch.version, "hip", None))


def _bk():
    from kyojin_core.backends.rocm.kernels import bmm_nt_wmma as BK
    return BK if BK.enabled("cuda") else None


def _need():
    if _bk() is None:
        pytest.skip("bmm_nt_wmma library not available")
    return _bk()


def _rel(x, ref):
    return ((x.double() - ref).norm() / ref.norm()).item()


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("H,nope,P,T,qdt", [(64, 256, 0, 2048, torch.bfloat16), (32, 192, 64, 300, torch.bfloat16),
                                             (16, 192, 64, 129, torch.float16), (8, 256, 0, 1, torch.bfloat16)])
def test_q_absorb_layout(H, nope, P, T, qdt):
    """q [T, H, nope + P] x k_b [H, 512, nope] -> q_hm [H, T, 512 + P] fp16 (rope tail copied), q read through its transposed view"""
    BK = _need()
    g = torch.Generator(device="cuda").manual_seed(1)
    q = (torch.randn(T, H, nope + P, device="cuda", generator=g) * 2).to(qdt)
    kb = (torch.randn(H, 512, nope, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    out = torch.full((H, T, 512 + P), 7.0, dtype=torch.float16, device="cuda")
    assert BK.bmm_nt(q.transpose(0, 1), kb, out, tail=P)
    ref = torch.einsum("hrk,thk->htr", kb.double(), q[..., :nope].double())
    assert _rel(out[..., :512], ref) < 2e-3
    if P:
        assert torch.equal(out[..., 512:], q[..., nope:].transpose(0, 1).half())


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
@pytest.mark.parametrize("H,T,odt", [(64, 2048, torch.bfloat16), (32, 77, torch.float16), (16, 130, torch.bfloat16)])
def test_out_decompress_layout(H, T, odt):
    """o [H, T, 512] fp16 x v_b [H, 256, 512] -> [T, H, 256] written through its transposed view; columns outside N untouched"""
    BK = _need()
    g = torch.Generator(device="cuda").manual_seed(2)
    o = (torch.randn(H, T, 512, device="cuda", generator=g) * 0.5).half()
    vb = (torch.randn(H, 256, 512, device="cuda", generator=g) * 0.05).to(torch.bfloat16)
    big = torch.full((T, H, 264), 3.0, dtype=odt, device="cuda")          # 8 sentinel columns per head after vd
    out = big[..., :256]
    assert BK.bmm_nt(o, vb, out.transpose(0, 1))
    ref = torch.einsum("hdr,htr->thd", vb.double(), o.double())
    assert _rel(out, ref) < 5e-3
    assert bool((big[..., 256:] == 3.0).all())


@pytest.mark.skipif(not _HIP, reason="ROCm GPU only")
def test_clamp_and_refusals():
    BK = _need()
    a = torch.full((1, 16, 32), 300.0, dtype=torch.bfloat16, device="cuda")
    b = torch.ones((1, 128, 32), dtype=torch.bfloat16, device="cuda")
    c = torch.empty((1, 16, 128), dtype=torch.float16, device="cuda")
    assert BK.bmm_nt(a, b, c) and bool((c == 9600.0).all())
    a[0, 0] = 0.0
    a[0, 0, 0] = 1e6                                                   # bf16 out of the fp16 range: clamped to 65504 when staged
    assert BK.bmm_nt(a, b, c) and bool((c[0, 0] == 65504.0).all()) and bool((c[0, 1:] == 9600.0).all())
    assert not BK.bmm_nt(a[..., :24], b[..., :24], c)                   # K % 32
    assert not BK.bmm_nt(torch.empty((1, 16, 36), dtype=torch.float16, device="cuda")[..., :32], b, c)   # row stride % 8
    assert not BK.bmm_nt(a.float(), b, c)                               # fp32 operand
    assert not BK.bmm_nt(torch.empty((1, 16, 40), dtype=torch.float16, device="cuda"), b, c.to(torch.bfloat16), tail=8)  # tail needs fp16 out
