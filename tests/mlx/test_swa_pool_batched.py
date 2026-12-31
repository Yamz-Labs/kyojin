"""attn_swa_pool prompt chunks: the batched block form (swa_blocks_batched) vs the per-block loop it replaces (tools/bench_swa_pool.loop_ref,
qb 128 = the old default), window ring partly empty / full, pool on / off, chunk not a multiple of the block."""
import os
import sys

import pytest

mx = pytest.importorskip("mlx.core")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from bench_swa_pool import loop_ref  # noqa: E402

from kyojin_core.backends import mlx_swa_pool as SP  # noqa: E402
from kyojin_core.graph import swa_block as SB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


@pytest.mark.parametrize("T,p0,W,ratio,bqb", [(300, 0, 128, 128, 64), (517, 200, 128, 128, 64), (256, 1000, 64, 0, 64), (400, 90, 128, 32, 128)])
def test_batched_matches_loop(T, p0, W, ratio, bqb):
    with mx.stream(mx.gpu):
        mx.random.seed(T)
        H, hd = 4, 64
        q3 = mx.random.normal((T, H, hd)) * 0.3
        keys = mx.random.normal((W + T, hd))
        pos = mx.arange(p0, p0 + T, dtype=mx.int32)
        wpos = mx.arange(p0 - W, p0, dtype=mx.int32)
        kpos = mx.concatenate([mx.where(wpos >= 0, wpos, -1), pos])
        pool = mx.random.normal(((p0 + T) // ratio, hd)) if ratio else None
        sinks = mx.random.normal((H,))
        kw = dict(window=W, ratio=ratio, scale=hd ** -0.5)
        out = SB.swa_blocks(get_ops("mlx"), SP._KIT, q3, keys, kpos, pos, pool, sinks, qb=bqb, **kw)
        same = loop_ref(q3, keys, kpos, pos, pool, sinks, qb=bqb, **kw)            # same blocks: same fp32 math (GEMM shape rounding ~1e-5)
        old = loop_ref(q3, keys, kpos, pos, pool, sinks, qb=min(W, 128), **kw)     # the old default blocks: fp32 GEMM rounding only (~3e-5)
        assert out.shape == old.shape
        assert float(mx.max(mx.abs(out - same))) < 2e-5
        assert float(mx.max(mx.abs(out - old))) < 1e-4


@pytest.mark.parametrize("dt,tol", [("float32", 2e-3), ("float16", 5e-3), ("bfloat16", 2e-2)])
@pytest.mark.parametrize("T,p0,W,ratio,bqb", [(300, 0, 128, 128, 64), (517, 200, 128, 128, 32), (256, 1000, 64, 0, 64), (400, 90, 128, 32, 128)])
def test_sdpa_matches_loop(T, p0, W, ratio, bqb, dt, tol):
    """the fused-SDPA form vs the fp32 loop: same blocks / masks / pool / sinks, input rounding of the chosen dtype only
    (measured max: fp32 9.7e-4, fp16 2.4e-3, bf16 8.4e-3; the fused fp32 kernel is not exact fp32)"""
    with mx.stream(mx.gpu):
        mx.random.seed(T + 1)
        H, hd = 4, 64
        q3 = mx.random.normal((T, H, hd)) * 0.3
        keys = mx.random.normal((W + T, hd))
        pos = mx.arange(p0, p0 + T, dtype=mx.int32)
        wpos = mx.arange(p0 - W, p0, dtype=mx.int32)
        kpos = mx.concatenate([mx.where(wpos >= 0, wpos, -1), pos])
        pool = mx.random.normal(((p0 + T) // ratio, hd)) if ratio else None
        sinks = mx.random.normal((H,))
        kw = dict(window=W, ratio=ratio, scale=hd ** -0.5)
        out = SB.swa_blocks_fused(get_ops("mlx"), SP._KIT, q3, keys, kpos, pos, pool, sinks, qb=bqb, dtype=getattr(mx, dt), **kw)
        ref = loop_ref(q3, keys, kpos, pos, pool, sinks, qb=min(W, 128), **kw)
        assert out.shape == ref.shape and out.dtype == getattr(mx, dt)
        err = float(mx.max(mx.abs(out.astype(mx.float32) - ref)))
        assert err < tol
