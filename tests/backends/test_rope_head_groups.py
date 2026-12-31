"""portable_rope_heads: one block of the launch serves several heads; every head count, ragged last group included, against the fp64 rotation"""
import numpy as np
import pytest


def _launch(x, pos, kw):
    try:
        import mlx.core as mx
        from kyojin_core.ext.mlx import gpu_port_glue as G
        if mx.metal.is_available():
            y = G.rope_heads(mx.array(x), mx.array(pos), **kw)
            return None if y is None else np.array(y)
    except ImportError:
        pass
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from kyojin_core.ext.portable_glue import try_portable_rope_heads
    y = try_portable_rope_heads(torch.from_numpy(x).cuda(), torch.from_numpy(pos).cuda(), **kw)
    return None if y is None else y.cpu().numpy()


@pytest.mark.parametrize("mode,dims,hd", [("neox", 64, 64), ("norm", 32, 96), ("norm", 192, 192), ("proportional", 32, 64)])
@pytest.mark.parametrize("H", [1, 7, 8, 9, 34])
def test_every_head_count(H, mode, dims, hd):
    T, base = 5, 1e4
    x = np.random.default_rng(H).standard_normal((T, H, hd)).astype(np.float32)
    pos = np.array([0, 3, 40, 1000, 30000], dtype=np.int32)
    y = _launch(x, pos, dict(dims=dims, base=base, mode=mode, rot_first=False))
    if y is None:
        pytest.skip("no native ext")
    half, off = dims // 2, 0 if mode == "proportional" else hd - dims
    p = np.arange(half)
    lo, hi = (off + 2 * p, off + 2 * p + 1) if mode == "norm" else (off + p, off + half + p) if mode == "neox" else (p, hd // 2 + p)
    a = pos[:, None, None] * base ** (-2.0 * p / (hd if mode == "proportional" else dims))
    ref = x.astype(np.float64)
    ref[..., lo], ref[..., hi] = x[..., lo] * np.cos(a) - x[..., hi] * np.sin(a), x[..., lo] * np.sin(a) + x[..., hi] * np.cos(a)
    assert np.abs(y - ref).max() < 2e-2 and np.abs(y - ref)[:3].max() < 1e-4
