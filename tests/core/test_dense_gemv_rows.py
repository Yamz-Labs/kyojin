"""gemv_triton.dense_rows, the dense GEMV from 512 columns: a row has the bits it has alone at every row count, the sum is an fp32 sum, bias and roundings are those
of separate launches; below 512 columns the tile serves."""
import pytest
pytest.importorskip("torch")
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")
F32, F16, B16 = torch.float32, torch.float16, torch.bfloat16


def _w(N, K, dt, g):
    return (torch.randn(N, K, generator=g) * 0.05).to(dt).cuda()


@pytest.mark.parametrize("N,K,dt", [(1, 2560, F16), (40, 6144, F16), (512, 3072, F32), (513, 2048, B16), (300, 1000, B16), (3072, 1536, B16), (2048, 4096, F16),
                                    (4100, 2048, F32), (3072, 12288, B16), (96, 256, B16)])
def test_a_row_has_the_bits_it_has_alone_and_an_fp32_sum(N, K, dt):
    g = torch.Generator().manual_seed(N + K)
    w, x = _w(N, K, dt, g), torch.randn(17, K, generator=g).cuda()
    one = torch.cat([ft.dense_gemv(x[t:t + 1], w, out_dtype=F32) for t in range(17)])
    for T in (2, 3, 5, 8, 9, 12, 16, 17):
        assert torch.equal(ft.dense_gemv(x[:T], w, out_dtype=F32), one[:T]), T
    ref = x.double() @ w.double().T
    assert (one.double() - ref).norm() / ref.norm() < 4e-7


@pytest.mark.parametrize("N,K", [(700, 2048), (64, 640), (128, 320)])
@pytest.mark.parametrize("rnd", [B16, F16])
@pytest.mark.parametrize("bias", [False, True])
def test_the_roundings_and_the_bias_are_those_of_separate_launches(N, K, rnd, bias):
    g = torch.Generator().manual_seed(N)
    w, b = _w(N, K, B16, g), torch.randn(N, generator=g).cuda().half() if bias else None
    for T in (1, 4, 10):
        x = torch.randn(T, K, generator=g).cuda() * 3
        full = ft.dense_gemv(x.to(rnd), w, out_dtype=F32)
        full = full if b is None else full + b.float()
        assert torch.equal(ft.dense_gemv(x, w, b, xround=rnd), full.to(rnd))
        assert torch.equal(ft.dense_gemv(x, w, b, xround=rnd, out_dtype=F32), full.to(rnd).float())
        assert torch.equal(ft.dense_gemv(x.to(rnd), w, b, out_dtype=F16), full.half())
