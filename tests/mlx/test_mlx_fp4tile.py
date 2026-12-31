import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import fp4tile as FT  # noqa: E402
from kyojin_core.weights.formats import E2M1  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs the Metal GPU")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)          # tests/mlx/conftest.py pins mx.cpu and restores it after the test
    yield


@pytest.mark.parametrize("k,nsg", [(512, 8), (1152, 8), (1152, 6), (2304, 8)])   # 1152 / nsg 8: ragged chunk schedule
def test_fp4tile_gather_matches_dense(k, nsg):
    """NVFP4 experts in tile layout against a numpy decode of the stored nibbles and e4m3 group scales."""
    E, n, T, kk = 6, 96, 2, 3
    rng = np.random.default_rng(k + nsg)
    q = rng.integers(0, 2 ** 32, size=(E, n, k // 8), dtype=np.uint64).astype(np.uint32)
    sc = rng.integers(0x30, 0x48, size=(E, n, k // 16), dtype=np.uint8)
    gs = rng.uniform(0.5, 1.5, size=(E,)).astype(np.float32)
    nib = np.stack([(q >> (4 * t)) & 15 for t in range(8)], axis=-1).reshape(E, n, k)
    mag = np.asarray(E2M1, np.float64)[nib & 7]
    W = np.where(nib & 8, -mag, mag) * np.repeat(np.array(mx.from_fp8(mx.array(sc), mx.float32)), 16, axis=-1)
    x = (rng.standard_normal((T, k)) * 0.5).astype(np.float16)
    eids = rng.integers(0, E, size=(T * kk,)).astype(np.uint32)
    xrows = (np.arange(T * kk) // kk).astype(np.uint32)
    tl = FT.to_tile(mx.array(q), mx.array(sc).view(mx.uint16), 2)
    got = np.array(FT.gather(mx.array(x), mx.array(xrows), mx.array(eids), tl, mx.array(gs), n, k, 2, nsg), np.float64)
    ref = np.stack([W[e] @ x[r].astype(np.float64) * gs[e] for e, r in zip(eids, xrows)])
    np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-3 * np.abs(ref).max())
