"""Routed-expert gather of the one-row GEMVs reads x straight from device memory (foreign_metal.x_direct): no per-chunk threadgroup staging or barrier in the
chunk loop of the gather text (K class and legacy formats), the staged text stays for the dense GEMV / glu / partial kernels, and the gather output
matches the float64 math on the dequantised GGUF bytes. Metal for the numeric part."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import foreign_gguf as FG, foreign_linear as FL, foreign_metal as FM, foreign_pack as FP  # noqa: E402

from tests.weights import foreign_synth as SY  # noqa: E402
from tests import pack_ref  # noqa: E402

E, N, K = 6, 256, 1024


def _loop(src):
    return src[src.index("for (uint c = 0; c < NC; ++c)"):]


def test_gather_text_has_no_chunk_staging():
    for f in FM.FORMATSK:
        s = FM.x_direct(FM.gemv_source(f, 2, True))
        assert "threadgroup_barrier" not in _loop(s) and "threadgroup const half* xr" not in s, f
    for f in FM.FORMATS:
        s = FM.x_direct(FM.gemv_source(f, 2, True))
        assert "threadgroup_barrier" not in _loop(s) and "threadgroup const half* xr" not in s, f


def test_staged_text_kept_elsewhere():
    assert "threadgroup const half* xr" in FM.gemv_source("q3_k", 2, False)            # dense GEMV
    assert "threadgroup const half* xr" in FM.gemv_source("q3_k", 2, True, True)       # glu down gather
    assert "threadgroup const half* xr" in FM.gemv_source("q4_k", 2, False)


def _stack(tname, n, k, seed):
    r = np.random.default_rng(seed)
    _, be, bb = SY.GF.TYPES_BY_NAME[tname]
    packs = []
    for _ in range(E):
        b = SY.random_blocks(tname, n, k, r).reshape(n, k // be, bb)
        SY.set_scales(tname, b, r.uniform(0.2, 1.0, (n, k // be)) * 1e-2)
        packs.append(FG.to_pack(tname, np.ascontiguousarray(b.reshape(n, -1)), k))
    return FL.DevPack(packs), [pack_ref.dequant(p).astype(np.float64) for p in packs]


@pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")
@pytest.mark.parametrize("fmt", ["IQ2_S", "IQ3_S", "IQ3_XXS", "Q3_K", "Q5_K", "Q6_K", "Q4_K", "Q4_0", "IQ4_NL"])
def test_gather_matches_reference(fmt):
    dp, ws = _stack(fmt, N, K, 3)
    r = np.random.default_rng(11)
    S = 8
    x = mx.array(r.normal(0, 1.0, (2, K)).astype(np.float16))
    xrows = mx.array((np.arange(S) % 2).astype(np.uint32))
    eids = mx.array(r.integers(0, E, S).astype(np.uint32))
    with mx.stream(mx.gpu):
        y = dp.gather(x, xrows, eids)
        mx.eval(y)
    xs, got = np.array(x).astype(np.float64), np.array(y).astype(np.float64)
    ref = np.stack([ws[int(e)] @ xs[int(i)] for e, i in zip(np.array(eids), np.array(xrows))])
    top = np.abs(ref).max()
    assert np.isfinite(got).all() and top > 0 and np.abs(got - ref).max() <= 3e-3 * top + 1e-6, (np.abs(got - ref).max(), top)
