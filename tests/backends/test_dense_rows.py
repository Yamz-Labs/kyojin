# SPDX-License-Identifier: MIT
"""backends/dense_rows: decode rows on dense 16-bit weights, casts / SwiGLU / residual add inside the one launch, against the operations it stands for."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import dense_rows as D  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
BF, HF, F32 = torch.bfloat16, torch.float16, torch.float32


def _rows(T, K, dt):
    return torch.randn(T, K, device="cuda").to(dt)


def _w(n, K, dt):
    return (torch.randn(n, K, device="cuda") * 0.03).to(dt)


def test_outside_the_contract_is_none():
    x, w = torch.zeros(1, 64), torch.zeros(8, 64, dtype=BF)
    assert D.rows_products(x, [w], [F32]) is None and D.linear(x, w) is None          # host tensors


FED_ROWS = D.FED_ROWS


@pytest.fixture(autouse=True)
def every_row_count(monkeypatch):
    """the kernel is right at every row count, also where a card has a faster product (last_rows)"""
    monkeypatch.setattr(D, "FED_ROWS", D.MAX_ROWS)


@gpu
@pytest.mark.parametrize("wdt", [BF, HF])
@pytest.mark.parametrize("xdt", [HF, BF, F32])
@pytest.mark.parametrize("T,K", [(1, 1024), (3, 3584), (8, 1024), (8, 3584), (2, 72)])
def test_products_round_as_the_cast_and_the_matmul(T, K, xdt, wdt):
    torch.manual_seed(T * K)
    x, ws = _rows(T, K, xdt), [_w(n, K, wdt) for n in (513, 16, 1)]
    ys = D.rows_products(x, ws, [F32, BF, HF])
    for y, w, dt in zip(ys, ws, (F32, BF, HF)):
        exact = x.to(wdt).double() @ w.double().T
        assert y.dtype == dt and y.shape == exact.shape
        ulp = 2.0 ** (-8 if BF in (wdt, dt) else -11)                      # half a unit of the coarser rounding, and the fp32 sum
        tol = ulp * exact.abs() + 1e-5 * (x.to(wdt).double().abs() @ w.double().abs().T) + 1e-6
        assert bool(((y.double() - exact).abs() <= tol).all())


@gpu
@pytest.mark.parametrize("wdt", [BF, HF])
def test_a_row_has_the_same_bits_at_every_row_count(wdt):
    x, w = _rows(8, 2560, HF), _w(300, 2560, wdt)
    full = D.rows_products(x, [w], [F32])[0]
    for T in range(1, 9):
        assert torch.equal(D.rows_products(x[:T], [w], [F32])[0], full[:T])


@gpu
@pytest.mark.parametrize("T", [1, 5, 8])
def test_the_folded_operations_are_the_separate_ones(T):
    x, g, u = _rows(T, 1024, HF), _w(700, 1024, BF), _w(700, 1024, BF)
    a, b = D.rows_products(x, [g, u], [HF, HF])
    got = D.rows_products(x, [g], [HF], ups=[u])[0]
    want = (torch.nn.functional.silu(a.float()) * b.float()).half()
    assert bool(((got.float() - want.float()).abs() <= 2.0 ** -10 * want.float().abs() + 1e-7).all())      # expf of two libraries
    for rdt in (HF, F32):
        r = _rows(T, 700, rdt)
        assert torch.equal(D.rows_products(x, [g], [HF], adds=[r])[0], (r.float() + a.float()).half())


@gpu
@pytest.mark.parametrize("wdt", [BF, HF])
def test_linear_has_the_type_of_the_product_it_stands_for(wdt):
    x, w = _rows(4, 512, F32), _w(96, 512, wdt)
    assert D.linear(x, w).dtype == (x.to(wdt) @ w.T).dtype == wdt and D.linear(x, w, F32).dtype == F32
    assert torch.equal(D.linear(x.view(2, 2, 512), w), D.linear(x, w).view(2, 2, -1))
    assert D.linear(_rows(9, 512, F32), w) is None and D.linear(x[:, 1:], w[:, 1:]) is None          # rows past the kernel; columns that are not whole words


@gpu
def test_rows_past_the_crossing_of_a_fed_card_go_to_the_product(monkeypatch):
    x, w = _rows(8, 512, F32), _w(4096, 512, BF)
    for fed, last in ((False, D.MAX_ROWS), (True, FED_ROWS)):
        monkeypatch.setattr(D._caps, "fed", lambda dev: fed)
        monkeypatch.setattr(D, "FED_ROWS", FED_ROWS)
        assert [t for t in range(1, 9) if D.linear(x[:t], w) is not None] == list(range(1, last + 1))
        ref, exact = x[:3].to(BF) @ w.T, x[:3].to(BF).double() @ w.double().T
        assert float((D.linear(x[:3], w) - exact).norm()) <= 1.01 * float((ref - exact).norm())


@gpu
@pytest.mark.skipif(torch.version.hip is not None, reason="the CUDA stack")
@pytest.mark.parametrize("T", [1, 8])
def test_a_block_of_the_stack_takes_the_kernel(T, monkeypatch):
    from kyojin_core.backends.cuda.backend import _FastRef
    from kyojin_core.backends.torch_ref import TorchRef
    be, x, ws = _FastRef("cuda"), _rows(T, 2048, F32), [_w(640, 2048, BF), _w(320, 2048, BF)]
    calls = []
    run = D.products
    monkeypatch.setattr(D, "products", lambda *a, **k: (calls.append(len(a[1])), run(*a, **k))[1])
    ys = be.linear_multi(x, ws)
    assert calls == [2]
    for y, w in zip(ys, ws):
        assert torch.equal(y, be.linear(x, weight=w)) and y.dtype == F32
        ref, exact = TorchRef.linear(be, x, weight=w), x.to(BF).double() @ w.double().T
        assert float((y - exact).norm()) <= 1.01 * float((ref - exact).norm())          # no further from the exact product than the matmul it replaces
