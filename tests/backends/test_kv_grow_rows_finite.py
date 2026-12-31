"""A grown MLA latent store must not hand out garbage rows: rows past n are read by the masked attention (0 x NaN = NaN), and stale allocator memory can
hold NaN (hy4 spec drafter, layer mtp42.attn: bad rows above and below n -> NaN draft rows). Garbage is simulated by making every uninitialised
allocation NaN. CPU-only."""
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def garbage(monkeypatch):
    real_empty, real_new_empty = torch.empty, torch.Tensor.new_empty
    monkeypatch.setattr(torch, "empty", lambda *a, **k: real_empty(*a, **k).fill_(float("nan")))
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda self, *a, **k: real_new_empty(self, *a, **k).fill_(float("nan")))


def test_grow_keeps_rows_past_n_finite(garbage):
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_rows
    b = torch.ones(8, 4)
    nb = grow_rows(_O, b, 8, 100)
    assert nb.shape[0] >= 108 and torch.equal(nb[:8], b)
    assert torch.isfinite(nb).all()


def test_grow_k_store_rows_finite(garbage):
    from kyojin_core.backends.torch_ref import _O
    from kyojin_core.graph.mla_state import grow_latent
    st = {"k": torch.ones(8, 4, dtype=torch.float16), "n": 8}
    grow_latent(_O, st, 50)
    assert st["k"].shape[0] >= 58 and torch.isfinite(st["k"]).all()


def test_grow_state_k_rows_finite(garbage):
    from kyojin_core.backends.cuda.graph_decode import _grow_state
    st = {"k": torch.ones(8, 4, dtype=torch.float16), "n": 8}
    _grow_state(st, 8, 64)
    assert st["k"].shape[0] >= 64 and torch.isfinite(st["k"]).all() and torch.equal(st["k"][:8], torch.ones(8, 4, dtype=torch.float16))
