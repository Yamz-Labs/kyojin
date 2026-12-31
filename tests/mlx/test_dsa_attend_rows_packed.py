# SPDX-License-Identifier: MIT
"""Multi-row verify attention (dsa_attend.attend_rows vs attend_rows_packed) reads the fp4-packed pool directly in the staging copy:
same output as the dense pool path over the unpacked rows (-1 holes, full and short lists, n = 2..4)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

D, W, RD = 512, 128, 64


def _case(n, H, K, pos, seed):
    from kyojin_core.ext.mlx import fuse_attn as fa
    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    N = 4 * K + 9
    posv = np.arange(pos, pos + n, dtype=np.int32)
    idx = rng.integers(0, N, size=(n, K)).astype(np.int32)
    idx[rng.random((n, K)) < 0.08] = -1
    ang = rng.standard_normal((n, RD // 2)).astype(np.float32)
    rt = mx.array(np.stack([np.cos(ang), np.sin(ang)], -1).reshape(n, RD))
    it = mx.array(np.stack([np.cos(-ang), np.sin(-ang)], -1).reshape(n, RD))
    sink = mx.array(rng.standard_normal(H).astype(np.float32))
    return f16(n, H * D), f16(n, W, D), f16(n, D), f16(1, N, D), mx.array(idx), sink, rt, it, mx.array(posv)


def _bits(x):
    mx.eval(x)
    return np.array(x).view(np.uint16)


@pytest.mark.parametrize("n,H,K,pos", [(2, 64, 512, 9000), (4, 64, 512, 9000), (3, 64, 40, 300), (2, 16, 512, 4000)])
def test_attend_rows_packed_bitwise(n, H, K, pos):
    from kyojin_core.ext.mlx import sparse_attn as DA, fuse_attn as fa, fp4pack
    q, ring, kvp, pool, idx, sink, rt, it, p = _case(n, H, K, pos, n * 100 + H + K + pos)
    codes, scales = fp4pack.pack(pool.reshape(-1, D), 16, True)
    pool_q = fp4pack.unpack(codes, scales, 16, True, mx.float16)[None]
    rings = fa.kv_apply(ring, kvp, p)
    trunc = fa.tensor_unit_trunc()
    dense = _bits(DA.attend_rows(q, rings, pool_q, idx, sink, rt, it, p, H, RD, 0.0441941738, trunc))
    packed = _bits(DA.attend_rows(q, rings, codes[None], idx, sink, rt, it, p, H, RD, 0.0441941738, trunc, scales[None]))
    assert np.array_equal(dense, packed)
