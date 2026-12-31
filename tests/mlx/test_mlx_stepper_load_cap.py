"""A state capacity above the swa pool's default grows POOL_CAP at stepper load (the rope tables are keyed by it)."""
import pytest

pytest.importorskip("mlx")


def test_begin_stepper_load_grows_the_pool_cap(monkeypatch):
    from kyojin_core.backends import mlx_runtime, mlx_swa_pool as SP
    monkeypatch.setattr(SP, "POOL_CAP", 16384)
    mlx_runtime.begin_stepper_load(65536)
    assert SP.POOL_CAP == 65536
