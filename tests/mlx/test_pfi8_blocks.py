# SPDX-License-Identifier: MIT
"""foreign_pfi8.gemm_i8: int8 x int8 -> int32 dense prefill GEMM on the M5 NAX, per-row weight scale (v1) and block-scaled weights (one scale per
(column, K block of 64 / 128), template WB). Reference = the same int8 codes and scales dequantized in fp32 and multiplied by mx (the kernel's only
rounding left is its fp32 accumulation order and the fp16 output)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_pfi8 as PI8  # noqa: E402
from kyojin_core.ext.mlx import foreign_pfq8 as Q8  # noqa: E402


def _gpu_nax():
    try:
        return mx.metal.is_available() and "M5" in str(mx.device_info().get("device_name", ""))
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not _gpu_nax(), reason="needs an M5 GPU (matmul2d int8)")


class _Dense:
    def __init__(self, w):
        self.w, self.fmt, self.n, self.k = w, "dense", int(w.shape[0]), int(w.shape[1])


def _ref(xi, xs, w8, ws, qb):
    S, K = xi.shape
    N = w8.shape[0]
    xf = (xi.astype(mx.float32).reshape(S, K // qb, qb) * xs[:, :, None]).reshape(S, K)
    if ws.ndim == 2:
        wf = (w8.astype(mx.float32).reshape(N, K // qb, qb) * ws[:, :, None]).reshape(N, K)
    else:
        wf = w8.astype(mx.float32) * ws[:, None]
    return xf @ wf.T


@pytest.mark.parametrize("qb", [0, 64, 128])
@pytest.mark.parametrize("S,K,N", [(256, 1024, 512), (300, 2048, 384)])
def test_gemm_i8_matches_dequant_reference(qb, S, K, N):
    with mx.stream(mx.gpu):
        mx.random.seed(qb + S)
        x = (mx.random.normal((S, K)) * 0.5).astype(mx.float16)
        x[:, 5] = x[:, 5] * 30                                        # an outlier channel: the block scales must stay per block
        w = ((mx.random.normal((N, K // 16, 1)) * 0.5).exp() * mx.random.normal((N, K // 16, 16)) * 0.02).reshape(N, K).astype(mx.float16)   # per-16 magnitudes vary
        bk = qb or PI8.BK
        xi, xs = Q8.quant_rows(x, bk)
        w8, ws = PI8.weights(_Dense(w), qb)
        assert ws.shape == ((N, K // qb) if qb else (N,))
        y = PI8.gemm_i8(xi, xs, w8, ws, bk, bk).astype(mx.float32)
        r = _ref(xi, xs, w8, ws, bk)
        rel = float(mx.sqrt(mx.mean((y - r) ** 2)) / mx.sqrt(mx.mean(r ** 2)))
        assert rel < 2e-3, rel                                      # fp16 output rounding only
        assert float(mx.max(mx.abs(y - r))) <= 2e-3 * float(mx.max(mx.abs(r))) + 1e-3


def test_block_scales_beat_row_scale_on_heterogeneous_rows():
    """the point of WB: weight rows whose K blocks differ in magnitude lose less precision with one scale per block"""
    with mx.stream(mx.gpu):
        mx.random.seed(7)
        S, K, N = 256, 2048, 256
        x = mx.random.normal((S, K)).astype(mx.float16)
        g = mx.where(mx.arange(K // 64) % 4 == 0, 8.0, 0.25).reshape(1, K // 64, 1)
        w = (mx.random.normal((N, K // 64, 64)) * g * 0.02).reshape(N, K).astype(mx.float16)
        ref = x.astype(mx.float32) @ w.astype(mx.float32).T
        errs = {}
        for qb in (0, 64):
            bk = qb or PI8.BK
            xi, xs = Q8.quant_rows(x, bk)
            w8, ws = PI8.weights(_Dense(w), qb)
            y = PI8.gemm_i8(xi, xs, w8, ws, bk, bk).astype(mx.float32)
            errs[qb] = float(mx.sqrt(mx.mean((y - ref) ** 2)) / mx.sqrt(mx.mean(ref ** 2)))
        assert errs[64] < 0.6 * errs[0], errs


@pytest.mark.parametrize("rowgs", [False, True])
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
def test_stored_to_int8_matches_dequant_then_quant(fmt, rowgs):
    """quant_stored (4-bit bytes -> int8 + block scales, one launch) == quant_rows(dequant), bit for bit"""
    from kyojin_core.ext.mlx import foreign_linear as FL, foreign_pack as FP
    rng = np.random.default_rng(3)
    N, K = 96, 1024
    q = rng.integers(0, 256, (N, K // 2), dtype=np.uint8)
    if fmt == "nvfp4":      # subnormal block scales included
        pack = FP.Pack(fmt, N, K, q, meta=rng.integers(0, 0x50, (N, K // 16), dtype=np.uint8).view(np.uint16), gscale=0.37)
    else:
        pack = FP.Pack(fmt, N, K, q, meta=rng.integers(112, 128, (N, K // 32), dtype=np.uint8), gscale=0.37)
    with mx.stream(mx.gpu):
        dev = FL.DevPack(pack)
        if rowgs:
            dev.gs, dev.rowgs = mx.array(rng.uniform(0.1, 2.0, N).astype(np.float32)), True
        want, got = Q8.quant_rows(dev.dequant(), PI8.QB), PI8.weights(dev, PI8.QB)
        assert mx.array_equal(want[0], got[0]) and mx.array_equal(want[1], got[1])
