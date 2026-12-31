import pytest


@pytest.fixture(autouse=True)
def _mlx_alternating_ticks(monkeypatch):
    """the MLX fake-stepper traces here pin the alternating prefill / decode ticks; the mixed step has its own test (test_mlx_batch_mixed.py)"""
    monkeypatch.setenv("KYOJIN_MLX_MIX_ROWS", "0")
