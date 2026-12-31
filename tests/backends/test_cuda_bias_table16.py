"""attention.gqa.relbias table for prefill rows on CUDA (glue_loop_misc.bias_table16 via CudaBackend.rel_bias_table): the fp32 product rounded once
to fp16 (the flash prefill kernel's input), any row count / extent / stored table length; decode / verify rows (<= 8) and KYOJIN_CUDA_OFF_BIAS16
keep the fp32 reference table. GPU + Triton only (skipped elsewhere)."""
import pytest
pytest.importorskip("torch")
import torch
from tests.backends.cuda_gate import cuda_ready


pytestmark = pytest.mark.skipif(not cuda_ready(), reason="needs CUDA + served kernels")


def _ref(R, table, extent):
    return torch.einsum("thr,er->the", R.float(), table.float()[:extent])


def _assert_rounded_fp32(got, R, table, extent):
    """every value is the fp16 rounding of an fp32 sum of the exact products: inside the fp32 error bound in any summation order. Not `== _ref().half()`:
    cuBLAS sums in another order on sm_80 at some shapes (108 of 166725 values one rounding apart, both as close to the exact product)."""
    r, t = R.double(), table.double()[:extent]
    x = torch.einsum("thr,er->the", r, t)
    err = t.shape[1] * 2.0 ** -24 * torch.einsum("thr,er->the", r.abs(), t.abs())
    bad = (got < (x - err).half()) | (got > (x + err).half())
    assert not bad.any(), f"{bad.sum().item()} fp16 values outside the fp32 rounding"


@pytest.mark.parametrize("T,H,rk,stored,extent", [(9, 24, 16, 1024, 1024), (37, 3, 16, 2048, 1024), (300, 24, 16, 1024, 1000),
                                                  (8192, 24, 16, 1024, 1024), (65, 5, 32, 600, 513)])
def test_bias_table16_is_the_rounded_fp32_product(T, H, rk, stored, extent):
    from kyojin_core.backends.torch_kernels import CUDA as B
    torch.manual_seed(T + rk)
    R = torch.randn(T, H, rk, device="cuda") * 0.7
    table = torch.randn(stored, rk, device="cuda") * 0.5
    got = B.bias_table16(R, table, extent)
    assert got.dtype == torch.float16 and got.shape == (T, H, extent)
    _assert_rounded_fp32(got, R, table, extent)


def test_bias_table16_non_contiguous_inputs():
    from kyojin_core.backends.torch_kernels import CUDA as B
    torch.manual_seed(1)
    R = torch.randn(64, 16, 8, device="cuda").transpose(1, 2)        # [64, 8, 16] non-contiguous
    table = torch.randn(16, 1100, device="cuda").t()                   # [1100, 16], column stride != 1
    _assert_rounded_fp32(B.bias_table16(R, table, 1024), R, table, 1024)


def test_backend_rel_bias_table_routing(monkeypatch):
    from kyojin_core.backends.cuda.backend import CudaBackend
    from kyojin_core.backends.cuda.kernels import glue_loop_misc as G
    be = CudaBackend("cuda")
    torch.manual_seed(2)
    table = torch.randn(1024, 16, device="cuda")
    for T in (8, 9, 512):
        R = torch.randn(T, 24, 16, device="cuda")
        n0 = G.FIRES["bias_table16"]
        out = be.rel_bias_table(R, extent=1024, table=table)
        if T > 8:
            assert out.dtype == torch.float16 and G.FIRES["bias_table16"] == n0 + 1
            _assert_rounded_fp32(out, R, table, 1024)
        else:
            assert out.dtype == torch.float32 and G.FIRES["bias_table16"] == n0
            torch.testing.assert_close(out, _ref(R, table, 1024))


def test_prefill_attention_same_with_fp16_table():
    """attn_gqa_bias_sink over prefill rows gives the same output from the fp16 table as from the fp32 reference table (it is cast to fp16 inside)"""
    from kyojin_core.backends.cuda.backend import CudaBackend
    be = CudaBackend("cuda")
    torch.manual_seed(3)
    T, nh, nkv, hd, ext = 200, 24, 8, 128, 64
    q, k, v = (torch.randn(T, n, hd, device="cuda") * 0.3 for n in (nh, nkv, nkv))
    R, table = torch.randn(T, nh, 16, device="cuda"), torch.randn(ext, 16, device="cuda")
    sinks = torch.randn(T, nh, device="cuda")
    kw = dict(n_head=nh, n_kv=nkv, head_dim=hd, glob=False, window=48, ext=ext)
    pos = torch.arange(T, device="cuda")
    a = be.attn_gqa_bias_sink(q, k, v, be.rel_bias_table(R, extent=ext, table=table), sinks, pos, state={}, **kw)
    b = be.attn_gqa_bias_sink(q, k, v, _ref(R, table, ext), sinks, pos, state={}, **kw)
    assert torch.equal(a, b)
