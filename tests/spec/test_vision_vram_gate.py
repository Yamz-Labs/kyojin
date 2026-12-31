"""vision/base.py tower_vram_short: the tower is skipped on tight free VRAM (a 245K k6v6 Q27 has ~1.9 GiB free), loaded otherwise."""
import pytest

from kyojin_core.vision import base
from kyojin_core.backends import caps


def test_tight_vram_skips_the_tower(monkeypatch):
    monkeypatch.setattr(caps, "free_vram_bytes", lambda d: int(1.9 * 2 ** 30))
    assert base.tower_vram_short("cuda:0") == pytest.approx(1.9)


def test_ample_vram_or_unknown_loads(monkeypatch):
    monkeypatch.setattr(caps, "free_vram_bytes", lambda d: int(6.3 * 2 ** 30))
    assert base.tower_vram_short("cuda:0") is None
    monkeypatch.setattr(caps, "free_vram_bytes", lambda d: None)
    assert base.tower_vram_short("mlx") is None
