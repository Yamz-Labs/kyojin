"""Pins _concat_rows_exact: stored-block formats (nvfp4 / q8_0) concatenate qs, meta rows as stored, one global scale per group."""
import numpy as np
import pytest

pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.ext.mlx import foreign_pack as FP  # noqa: E402


def _nv(n, k, g, seed):
    r = np.random.default_rng(seed)
    return FP.Pack("nvfp4", n, k, r.integers(0, 256, (n, k // 2), dtype=np.uint8), r.integers(0, 65535, (n, k // 32), dtype=np.uint16), g)


def _q8(n, k, g, seed):
    r = np.random.default_rng(seed)
    return FP.Pack("q8_0", n, k, r.integers(0, 256, (n, k), dtype=np.uint8), r.integers(0, 65535, (n, k // 32), dtype=np.uint16), g)


@pytest.mark.parametrize("mk", [_nv, _q8])
def test_concat_stored_rows(mk):
    a, b = mk(8, 128, 0.5, 1), mk(16, 128, 0.5, 2)
    c = FL._concat_rows_exact([a, b])
    assert (c.fmt, c.n, c.k, float(c.gscale)) == (a.fmt, 24, 128, 0.5)
    assert np.array_equal(c.qs, np.concatenate([a.qs, b.qs])) and np.array_equal(c.meta, np.concatenate([a.meta, b.meta]))


def test_nvfp4_global_scale_mismatch_raises():
    with pytest.raises(ValueError, match="global scales"):
        FL._concat_rows_exact([_nv(8, 128, 0.5, 1), _nv(8, 128, 1.0, 2)])
