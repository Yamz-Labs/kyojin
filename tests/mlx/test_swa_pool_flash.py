"""attn_swa_pool prompt chunks through the swa_pool_flash NAX kernel vs the exact fp32 per-block loop (tools/bench_swa_pool.loop_ref with
KYOJIN_FP32_MM=exact): window ring empty / partial / full, pool on / off, many pool entries, window not a multiple of the key tile,
H 16 / 32 / 64, hd 128 / 512, fp32 and bf16 outputs. fp16 inputs: same rounding class as the fused-SDPA fp16 form it replaces."""
import os
import sys

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from bench_swa_pool import loop_ref  # noqa: E402

from kyojin_core.ext.mlx import swa_pool_flash as SF  # noqa: E402

pytestmark = pytest.mark.skipif(not SF.enabled(), reason="needs the M5 neural accelerators (Metal 4 matmul2d)")


def _case(T, p0, W, ratio, H, hd, seed):
    mx.random.seed(seed)
    q3 = mx.random.normal((T, H, hd)) * 0.3
    keys = mx.random.normal((W + T, hd))
    pos = mx.arange(p0, p0 + T, dtype=mx.int32)
    wpos = mx.arange(p0 - W, p0, dtype=mx.int32)
    kpos = mx.concatenate([mx.where(wpos >= 0, wpos, -1), pos])
    pool = mx.random.normal(((p0 + T) // ratio, hd)) if ratio else None
    sinks = mx.random.normal((H,))
    return q3, keys, kpos, pos, pool, sinks


@pytest.mark.parametrize("T,p0,W,ratio,H,hd", [(300, 0, 128, 128, 16, 128), (517, 200, 128, 128, 32, 128), (256, 1000, 64, 0, 16, 128),
                                               (400, 90, 128, 32, 16, 128), (333, 77, 100, 16, 16, 128), (260, 5000, 128, 128, 64, 512),
                                               (200, 0, 128, 128, 16, 512)])
@pytest.mark.parametrize("odt", ["float32", "bfloat16"])
def test_flash_matches_exact_loop(T, p0, W, ratio, H, hd, odt, monkeypatch):
    with mx.stream(mx.gpu):
        q3, keys, kpos, pos, pool, sinks = _case(T, p0, W, ratio, H, hd, T + H)
        kw = dict(window=W, ratio=ratio, scale=hd ** -0.5)
        assert SF.supported(q3, keys, pool, window=W)
        out = SF.attend(q3, keys, kpos, pos, pool, sinks, out_dtype=getattr(mx, odt), **kw)
        monkeypatch.setenv("KYOJIN_FP32_MM", "exact")
        ref = loop_ref(q3, keys, kpos, pos, pool, sinks, qb=min(W, 128), **kw).reshape(T, -1)
        assert out.shape == ref.shape and out.dtype == getattr(mx, odt)
        err = mx.abs(out.astype(mx.float32) - ref)
        tol = 5e-3 if odt == "float32" else 2e-2                       # fp16 inputs (sdpa fp16 form: 2.4e-3 max at these scales); bf16 output
        assert float(mx.max(err)) < tol and float(mx.mean(err)) < 3e-4


def test_flash_no_sink_and_unsupported():
    with mx.stream(mx.gpu):
        T, p0, W, ratio, H, hd = 300, 50, 128, 64, 16, 128
        q3, keys, kpos, pos, pool, _ = _case(T, p0, W, ratio, H, hd, 7)
        kw = dict(window=W, ratio=ratio, scale=hd ** -0.5)
        out = SF.attend(q3, keys, kpos, pos, pool, None, **kw)
        os.environ["KYOJIN_FP32_MM"] = "exact"
        try:
            ref = loop_ref(q3, keys, kpos, pos, pool, mx.full((H,), -1e30), qb=128, **kw).reshape(T, -1)   # sink at -inf = no sink
        finally:
            os.environ.pop("KYOJIN_FP32_MM")
        assert float(mx.max(mx.abs(out - ref))) < 5e-3
        assert not SF.supported(mx.zeros((8, 8, 128)), mx.zeros((136, 128)), None, window=128)          # H % 16
        assert not SF.supported(mx.zeros((8, 16, 96)), mx.zeros((136, 96)), None, window=128)           # hd % DC
