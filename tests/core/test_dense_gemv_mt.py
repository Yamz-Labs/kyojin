"""fastops_triton.dense_gemv multi-row kernel (T = 2..8): every row is bit-identical to the same row computed alone (T = 1, per-row kernel), and close to a matmul."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
ft = pytest.importorskip("kyojin_core.backends.fastops_triton")


@pytest.mark.parametrize("N,K,dt,bias", [(3072, 4096, torch.bfloat16, False), (3072, 1536, torch.bfloat16, True), (3072, 12288, torch.bfloat16, False), (2100, 1700, torch.float16, False), (512, 1536, torch.float16, True), (1000, 300, torch.float32, False), (64, 2048, torch.bfloat16, True)])
def test_dense_gemv_rows_match_single(N, K, dt, bias):
    g = torch.Generator().manual_seed(N * 7 + K)
    w = (torch.randn(N, K, generator=g) * 0.05).to(dt).cuda()
    b = torch.randn(N, generator=g).to(dt).cuda() if bias else None
    for T in range(2, 9):
        x = torch.randn(T, K, generator=g).to(dt).cuda()
        y = ft.dense_gemv(x, w, b)
        for t in range(T):
            one = ft.dense_gemv(x[t:t + 1], w, b)[0]
            assert torch.equal(y[t], one), (T, t)           # row-count invariant: the tile / split config does not depend on T
        ref = x.float() @ w.float().T + (b.float() if b is not None else 0.0)
        rel = (y.float() - ref).norm() / ref.norm()
        assert rel < 1e-2, (T, float(rel))


@pytest.mark.parametrize("N,K,dt,bias", [(2048, 4096, torch.bfloat16, False), (2048, 4096, torch.float16, True), (4096, 2048, torch.float16, False), (8192, 2048, torch.bfloat16, False)])
def test_dense_gemv_mtsk_big(N, K, dt, bias):
    """split-K multi-row path (big dense [N, K]): close to a matmul at every T and each row bit-identical to the same row alone (same split / warps at every T)"""
    g = torch.Generator().manual_seed(N + K)
    w = (torch.randn(N, K, generator=g) * 0.05).to(dt).cuda()
    b = torch.randn(N, generator=g).to(dt).cuda() if bias else None
    for T in range(1, 9):
        x = torch.randn(T, K, generator=g).to(dt).cuda()
        y = ft.dense_gemv(x, w, b)
        ref = x.float() @ w.float().T + (b.float() if b is not None else 0.0)
        assert (y.float() - ref).norm() / ref.norm() < 1e-2, T
        for t in range(T):
            one = ft.dense_gemv(x[t:t + 1], w, b)[0]
            assert torch.equal(y[t], one), (T, t)


@pytest.mark.parametrize("N,K,dt,odt", [(1, 2560, torch.float16, torch.float16), (48, 2560, torch.float16, torch.float16),
                                        (512, 2560, torch.float16, torch.float32), (300, 1000, torch.bfloat16, torch.bfloat16), (40, 6144, torch.float16, torch.float16)])
def test_dense_gemv_batched_decode_rows_bit_identical(N, K, dt, odt):
    """past 8 rows on a small weight (a batched decode step): every row is bit-identical to the same row alone, and close to a matmul"""
    last = min(ft.DEC_ROWS, max(16, ft._caps.build().small_gemv_work // (N * K)))
    assert ft.dense_gemv_ok(last, N, K) and not ft.dense_gemv_ok(last + 1, N, K)
    g = torch.Generator().manual_seed(N * 3 + K)
    w = (torch.randn(N, K, generator=g) * 0.05).to(dt).cuda()
    for T in (9, 10, 13, 16, 17, last):
        x = torch.randn(T, K, generator=g).to(dt).cuda()
        y = ft.dense_gemv(x, w, out_dtype=odt)
        for t in range(T):
            assert torch.equal(y[t], ft.dense_gemv(x[t:t + 1], w, out_dtype=odt)[0]), (T, t)
        ref = x.float() @ w.float().T
        assert (y.float() - ref).norm() / ref.norm() < 1e-2, T


def test_dense_gemv_ok_rows_and_sizes():
    assert all(ft.dense_gemv_ok(T, 8192, 8192) for T in range(1, 9))     # 1..8 rows: any weight (unchanged)
    assert not ft.dense_gemv_ok(9, 2048, 2048) and not ft.dense_gemv_ok(0, 1, 64)
    assert ft.dense_gemv_ok(10, 512, 2560) and ft.dense_gemv_ok(128, 1, 2560) and not ft.dense_gemv_ok(129, 1, 2560)
    rows = ft._caps.build().small_gemv_work >> 18
    assert ft.dense_gemv_ok(rows, 128, 2048) and not ft.dense_gemv_ok(rows + 1, 128, 2048)
