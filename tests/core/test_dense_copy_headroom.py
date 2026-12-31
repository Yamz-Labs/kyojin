# SPDX-License-Identifier: MIT
"""graph/block_exp.fits: a model past FILL of a large memory still gets its decode copies while `headroom` stays free; small cards and callers
without a headroom keep the FILL rule."""
from types import SimpleNamespace

import pytest

from kyojin_core.graph import block_exp as BX

G = 1 << 30
W = SimpleNamespace(shape=(3072, 16384))            # 50 M weights: 52 MB of 8.25-bit planes


@pytest.mark.parametrize("used,total,want", [
    (93, 120, True),        # past 0.6 of a large memory, 27 GiB free
    (105, 120, False),      # the copy would leave less than the headroom
    (9, 24, True),          # a 24 GiB card under FILL, as before
    (15, 24, False),        # over FILL: the headroom never opens a small card
])
def test_headroom(used, total, want):
    assert BX.fits(used * G, total * G, W, 0, headroom=BX.HEADROOM) is want


def test_without_headroom_fill_decides():
    assert not BX.fits(93 * G, 120 * G, W, 0)
    assert BX.fits(60 * G, 120 * G, W, 0)


def test_planned_kv_raises_the_headroom(monkeypatch):
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    assert BX.keep_free() == BX.HEADROOM
    monkeypatch.setattr(BX, "KV_PLANNED", 20 * G)
    assert BX.keep_free() == 28 * G
    assert not BX.fits(93 * G, 120 * G, W, 0, headroom=BX.keep_free())


@pytest.mark.parametrize("total,free", [(24, 4), (96, 16), (128, 16), (256, 16)])
def test_the_headroom_scales_with_the_memory(monkeypatch, total, free):
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    assert BX.keep_free(total * G) == free * G
    monkeypatch.setattr(BX, "KV_PLANNED", 20 * G)                       # the planned KV stays reserved, next to half the headroom
    assert BX.keep_free(total * G) == (20 + free // 2) * G


@pytest.mark.parametrize("used,total,want", [(17, 24, True), (20, 24, False), (200, 256, True), (241, 256, False)])
def test_past_fill_the_scaled_headroom_decides(monkeypatch, used, total, want):
    monkeypatch.setattr(BX, "KV_PLANNED", 0)
    assert BX.fits(used * G, total * G, W, 0, headroom=BX.keep_free(total * G)) is want


@pytest.mark.parametrize("name", ["gemv_b8", "gemv_bx"])
def test_the_metal_copies_keep_the_same_headroom(name):
    """static: the MLX packers pass keep_free (the module needs Metal to import a matrix)"""
    from pathlib import Path
    src = (Path(BX.__file__).parents[1] / "ext" / "mlx" / f"{name}.py").read_text()
    assert "headroom=BX.keep_free(total)" in src


def test_cuda_copies_are_opt_in(monkeypatch):
    from kyojin_core.graph.device_dense import _w12_limits
    be = SimpleNamespace(DEVICE=SimpleNamespace(block_exp=(0, 0), block_exp_opt=(2, 8 << 20)))
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    assert _w12_limits(be) == (0, 0)
    for v, want in (("8", (2, 8 << 20)), ("12", (2, 8 << 20)), ("16", (0, 0))):
        monkeypatch.setenv("KYOJIN_DENSE_BITS", v)
        assert _w12_limits(be) == want
