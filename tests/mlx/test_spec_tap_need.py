from kyojin_core.server import mlx_engine as ME
from kyojin_core.server import mlx_meta


def test_tap_need_defaults_to_small_floor(monkeypatch):
    assert mlx_meta.spec_tap_need(8000, 128) == 16
    assert mlx_meta.spec_tap_need(5, 128) == 5          # short prompt: all of it
    assert mlx_meta.spec_tap_need(8000, 8) == 8
