"""CPU tests of the model-agnostic recipe strings (tools/decensor/recipe.py parse_cfg)."""
import os, sys
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools", "decensor"))
import recipe  # noqa: E402


def test_hk_kernel_depth_fractions():
    """hk: positions and widths are fractions of depth: the same string gives the same shape on any layer count; weight = max at the peak,
    min at the edge of the width, 0 outside; a trailing scale multiplies every weight."""
    S = {"hk_dir": lambda f: torch.ones(1, 4) / 2}
    for n in (32, 64):
        aw, mw, R = recipe.parse_cfg("hk:0.667:4.0:0.5:2.0:0.25:2.0:0.5:1.0:0.1", n, S)
        pk = 0.5 * (n - 1)
        assert len(aw) == n and abs(max(aw) - 4.0) < 0.2 and aw[0] == 0.0 and aw[int(pk)] > aw[int(pk) - 4] > 0
        assert sum(x > 0 for x in mw) < sum(x > 0 for x in aw) and R.shape == (1, 4)
    aw, mw, _ = recipe.parse_cfg("hk:0.667:1:0.5:1:1:1:0.5:1:1", 64, S)        # classic: weight 1 on every layer
    assert aw == [1.0] * 64 and mw == [1.0] * 64
    aw2, _, _ = recipe.parse_cfg("hk:0.667:1:0.5:1:1:1:0.5:1:1:0.7", 64, S)
    assert all(abs(x - 0.7) < 1e-9 for x in aw2)


def test_iter_dispatch():
    seen = {}
    S = {"iter": lambda N, base: seen.setdefault("a", (N, base)) and ([0.0], [0.0], torch.zeros(1, 4))}
    recipe.parse_cfg("iter:3:hk:0.667:1:0.5:1:1:1:0.5:1:1", 1, S)
    assert seen["a"] == (3, "hk:0.667:1:0.5:1:1:1:0.5:1:1")
