"""Masked absorbed-MLA prompt rows under 64 (a normal follow-up message) take the selected-keys route, not the dense fp32 attention over every key.
CPU, numpy Triton shim: the route choice of mla_forward.mla_rows at T = 16 / 17 / 40 / 63 / 64 rows (seg_prefill, the mask route) and the gathered
key-list kernel at the same ragged row counts; both against an fp64 or dense reference."""
import math

import pytest

torch = pytest.importorskip("torch")
from tests.core import test_dsa_gather as dsa  # noqa: E402
from tests.core import test_mla_allow_flash as flash  # noqa: E402
from tests.core.test_mla_allow_flash import seg  # noqa: E402,F401  (fixture: the shim seg_prefill, device check off)
from tests.core.test_dsa_gather import G  # noqa: E402,F401  (fixture: the shim triton_dsa_gather)

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.mark.parametrize("T,selected", [(16, False), (17, True), (40, True), (63, True), (64, True)])
def test_masked_prompt_rows_take_the_selected_keys_route(seg, monkeypatch, T, selected):
    monkeypatch.setattr(flash, "T", T)
    B, calls, orig = flash.backend(), [], seg.seg_prefill
    monkeypatch.setattr(seg, "seg_prefill", lambda *a, **k: calls.append(a[0].shape[0]) or orig(*a, **k))
    dense = flash.run(B, 16, "rows", True, False, monkeypatch)
    assert calls == []
    got = flash.run(B, 16, "rows", True, True, monkeypatch)
    assert calls == ([T, T] if selected else [])
    for d, f in zip(dense, got):
        assert f.shape == d.shape and torch.isfinite(f).all()
        assert float((f - d).abs().max() / d.abs().max()) < 3e-3


@pytest.mark.parametrize("T", [17, 40, 63, 64])
def test_gathered_lists_at_ragged_row_counts(G, T):
    """the card's route (list_kernel): lists and attention of T rows, one of them with no visible key"""
    n, H, D = 150, 4, 64
    g = torch.Generator().manual_seed(T)
    q = (torch.randn(H, T, D, generator=g) * 0.4).half()
    pool = (torch.randn(n + T, D, generator=g) * 0.4).half()
    am = dsa.mask_case(T, n, 0.2, T)
    am[3] = False
    idx, cnt = dsa.gather_indices(G, am, n)
    assert cnt.shape == (T,) and int(cnt[3]) == 0 and int(idx.max()) < n + T
    scale = 1.0 / math.sqrt(D)
    o = G.latent_attn(q.contiguous(), pool.contiguous(), idx, cnt, scale)
    assert o.shape == (H, T, D) and torch.isfinite(o).all() and (o[:, 3] == 0).all()
    assert torch.allclose(o.double(), dsa.ref_latent(q, pool, am, n, scale), atol=4e-3, rtol=1e-2)
