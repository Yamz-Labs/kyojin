# SPDX-License-Identifier: MIT
"""One-row DSA decode attention (dsa_attend.attend, dense and fp4) with the P V output dims split over DS threadgroups per (head group, chunk): every DS
gives the bit-identical result of DS = 1 (each threadgroup recomputes the same chunk scores and writes its own dims), dense and fp4-packed pool, at the
DS4.1 shape (64 heads) and a small one, positions inside and past the window, a full and a short top-k list with -1 holes; and the auto choice."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("needs Metal", allow_module_level=True)

D, W, RD = 512, 128, 64


def _case(H, K, pos, seed):
    from kyojin_core.ext.mlx import fuse_attn as fa
    rng = np.random.default_rng(seed)
    f16 = lambda *s: mx.array((rng.standard_normal(s) * 0.5).astype(np.float16))
    n = 4 * K + 9
    idx = np.sort(rng.choice(n, K, replace=False)).astype(np.int32)
    idx[rng.random(K) < 0.1] = -1
    ang = rng.standard_normal(RD // 2).astype(np.float32)
    rt = mx.array(np.stack([np.cos(ang), np.sin(ang)], 1).reshape(-1))
    it = mx.array(np.stack([np.cos(-ang), np.sin(-ang)], 1).reshape(-1))
    sink = mx.array(rng.standard_normal(H).astype(np.float32))
    return f16(1, 1, H * D), f16(1, W, D), f16(1, n, D), mx.array(idx), sink, rt, it, fa.pos_array(pos)


def _bits(x):
    mx.eval(x)
    return np.array(x).view(np.uint16)


@pytest.mark.parametrize("H,K,pos", [(64, 512, 9000), (64, 512, 50), (64, 40, 300), (16, 512, 4000)])
def test_pv_split_bitwise(H, K, pos):
    from kyojin_core.ext.mlx import sparse_attn as DA, fuse_attn as fa, fp4pack
    q, ring, pool, idx, sink, rt, it, p = _case(H, K, pos, H + K + pos)
    trunc = fa.tensor_unit_trunc()
    codes, scales = fp4pack.pack(pool.reshape(-1, D), 16, True)
    prev = DA.PV_SPLIT
    try:
        ref = {}
        for ds in (1, 2, 4, 8):
            DA.PV_SPLIT = ds
            dense = _bits(DA.attend(q, ring, pool, idx, sink, rt, it, p, H, RD, 0.0441941738, trunc))
            packed = _bits(DA.attend(q, ring, codes, idx, sink, rt, it, p, H, RD, 0.0441941738, trunc, scales))
            if not ref:
                ref = dict(dense=dense, packed=packed)
                assert np.isfinite(np.array(DA.attend(q, ring, pool, idx, sink, rt, it, p, H, RD, 0.0441941738, trunc).astype(mx.float32))).all()
            assert np.array_equal(dense, ref["dense"]), f"dense DS={ds}"
            assert np.array_equal(packed, ref["packed"]), f"packed DS={ds}"
    finally:
        DA.PV_SPLIT = prev


def test_pv_split_auto():
    from kyojin_core.ext.mlx import sparse_attn as DA
    prev = DA.PV_SPLIT
    try:
        DA.PV_SPLIT = -1
        assert DA._pv_split(8 * 10, 512) == 2                          # DS4.1 step at CK=64: 64 heads, 640 keys -> 80 groups -> 160 threadgroups
        assert DA._pv_split(8 * 20, 512) == 1                          # one-row CK=32 at K=512: 160 groups already fill the GPU, no QK/decode redo
        assert DA._pv_split(2 * 10, 512) == 8                          # capped at D / 64
        assert DA._pv_split(300, 512) == 1
        assert DA._pv_split(8 * 10, 128) == 2
    finally:
        DA.PV_SPLIT = prev
