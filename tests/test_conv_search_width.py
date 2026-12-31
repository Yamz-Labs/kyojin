"""Beam width of the trellis search (conv_viterbi CFG['width']) and the cold-expert list. Toy sizes, Metal only."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
ROOT = Path(__file__).resolve().parent.parent


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


V = _load("conv_viterbi_sw", "tools/conv/vendor/conv_viterbi.py")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


@pytest.mark.parametrize("K", [2, 3])
def test_beam_close_to_full_and_default_untouched(K):
    x = np.random.default_rng(K).standard_normal((24, 256)).astype(np.float32)
    old = dict(V.CFG)
    try:
        assert V.CFG["width"] == 1.0
        w0, i0 = V.quantize_tiles(x, K)
        V.CFG["width"] = 1.0
        w1, i1 = V.quantize_tiles(x, K)
        assert np.array_equal(np.array(i0), np.array(i1)) and np.array_equal(np.array(w0), np.array(w1))   # default = dense, deterministic
        e_full = float(np.mean((np.array(w0) - x) ** 2))
        for width, tol in ((0.5, 1.02), (0.125, 1.10)):
            V.CFG["width"] = width
            w, i = V.quantize_tiles(x, K)
            w, i = np.array(w), np.array(i)
            assert i.shape == (24, 256) and int(i.max()) < 65536
            assert np.array_equal(w, np.array(V.quantize_tiles(x, K)[0]))                                   # deterministic
            assert float(np.mean((w - x) ** 2)) <= tol * e_full
    finally:
        V.CFG.clear(); V.CFG.update(old)


def test_cold_list():
    cold = _load("cold_experts_sw", "tools/conv/cold_experts.py")
    # counts 1,1,2,100: the three coldest hold 4/104 = 3.8 % of the mass
    assert cold.cold_list([100, 1, 2, 1], 0.05) == [1, 2, 3]
    assert cold.cold_list([100, 1, 2, 1], 0.02) == [1, 3]
    assert cold.cold_list([0, 0], 0.5) == []
