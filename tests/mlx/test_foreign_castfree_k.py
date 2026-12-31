"""flag foreign_castfree on the K-class GEMV: x read as float32 / bfloat16 and y written as float32 in ONE launch equals cast + GEMV + cast bit for bit."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_gguf as FG  # noqa: E402
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402

ROW_BYTES = {"q3_k": 110, "q4_k": 144, "q5_k": 176, "q6_k": 210}


@pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")
@pytest.mark.parametrize("fmt", sorted(ROW_BYTES))
@pytest.mark.parametrize("xdt", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("R", [1, 2])
def test_k_castfree_bit_exact(monkeypatch, fmt, xdt, R):
    k, n = 1024, 128
    raw = np.random.default_rng(3).integers(0, 256, size=(n, k // 256 * ROW_BYTES[fmt]), dtype=np.uint8)
    lin = FL.make_linear(FG.to_pack(fmt.upper(), raw, k), None, mx.float32)
    x = (mx.random.normal((R, k), key=mx.random.key(1)) * 3).astype(xdt)
    assert lin.dev.cf_ok(R), "the cast-free route must be taken for this shape"
    monkeypatch.setattr(FL, "CASTFREE", True)
    a = lin(x)
    monkeypatch.setattr(FL, "CASTFREE", False)
    b = lin(x)
    mx.eval(a, b)
    assert a.dtype == b.dtype == mx.float32
    assert np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))
