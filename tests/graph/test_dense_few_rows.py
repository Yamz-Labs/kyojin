"""the decode rows of a dense weight take the dense GEMV up to the row count of the build, whatever backend class serves the pack"""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import wdtype_mm  # noqa: E402
from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as B  # noqa: E402
from kyojin_core.graph import device_dense as DD  # noqa: E402


@pytest.mark.parametrize("limit", [0, 8])
def test_linear_and_head_take_the_gemv_up_to_the_limit(monkeypatch, limit):
    calls, wide = [], []

    def gemv(x, w, bias=None, out_dtype=None, xround=None):
        calls.append((x.shape[0], tuple(w.shape)))
        x = x if xround is None else x.to(xround)
        return (x.float() @ w.float().T).to(out_dtype)
    monkeypatch.setattr(DD, "fastops", lambda: NS(dense_gemv=gemv))
    monkeypatch.setattr(DD.caps, "on_accel", lambda x: True)
    monkeypatch.setattr(DD.caps, "build", lambda: NS(dense_gemv_rows=limit, hip_mm=False))
    monkeypatch.setattr(wdtype_mm, "available", lambda dev: True)
    monkeypatch.setattr(wdtype_mm, "wide_rows_mm", lambda x, w, rnd, out: wide.append(x.shape[0]))          # a card without the wide product: None
    monkeypatch.setattr(wdtype_mm, "mm_wdtype", lambda x, w: x.float() @ w.float().T)
    g = torch.Generator().manual_seed(0)
    w = torch.randn(96, 64, generator=g).bfloat16()
    be = B.Backend("cpu")
    be.T = be.Wraw = lambda h, dtype=None: h.t
    weight = NS(name="w", fmt="bf16", shape=w.shape, t=w)
    for rows in (1, 2, 8, 9):
        x = torch.randn(rows, 64, generator=g).half()
        calls.clear(); wide.clear()
        y = be.linear(x, weight=weight)
        lg = B.StoredHead(be, None).dense(NS(x=x, weight=weight, vocab=90))
        assert wide == ([9] if rows == 9 else [])
        assert calls == ([(rows, (96, 64)), (rows, (90, 64))] if rows <= limit else [])
        assert y.dtype == torch.bfloat16 and torch.allclose(y.float(), x.bfloat16().float() @ w.float().T, atol=2e-1)
        assert lg.dtype == torch.float32 and torch.allclose(lg, x.float() @ w[:90].float().T, atol=1e-4)
