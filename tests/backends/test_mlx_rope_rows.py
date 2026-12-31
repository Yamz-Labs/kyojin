# SPDX-License-Identifier: MIT
"""The multi-row decode attention reads its rope tables as one (p0, T) range (ext/mlx/fuse_attn.rope_range): same bits as the per-row tables stacked."""
import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")


@pytest.mark.parametrize("p0,T", [(0, 2), (127, 6), (8191, 8)])
def test_rope_range_equals_stacked_rows(p0, T):
    from kyojin_core.ext.mlx import fuse_attn as fa

    rope = nn.RoPE(64, base=10000.0)
    rope.freq_scale, rope._freqs = 1.0, None
    freqs = mx.array([10000.0 ** (i / 32) for i in range(32)], dtype=mx.float32)     # inverse form of mx.fast.rope's `freqs`
    rope._freqs, rope._get_freqs = freqs, lambda d, inv: freqs
    for got, i in zip(fa.rope_range(rope, p0, T), (0, 1)):
        want = mx.stack([fa.rope_tables(rope, p0 + r)[i] for r in range(T)], axis=0)
        assert got.shape == want.shape and got.dtype == want.dtype
        assert mx.array_equal(got, want).item()
    assert mx.array_equal(fa.pos_range(p0, T), mx.arange(p0, p0 + T, dtype=mx.int32)).item()
    assert fa.pos_range(p0, T) is fa.pos_range(p0, T)
