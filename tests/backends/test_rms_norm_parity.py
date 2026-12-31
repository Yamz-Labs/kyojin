"""Private rms-norm copies that now call block_math.rms_norm == their former bodies (bit-equal)."""
import numpy as np
import pytest
torch = pytest.importorskip("torch")


def test_kpool_rms_w_matches_old_body():
    from kyojin_core.graph.block_math import rms_norm
    from kyojin_core.graph.ops import get_ops
    _rms_w = lambda v, w, eps: rms_norm(get_ops("torch"), v.float(), w, eps)
    g = torch.Generator().manual_seed(0)
    for dt in (torch.float32, torch.float16, torch.bfloat16):
        v = torch.randn(7, 64, generator=g).to(dt)
        w = torch.randn(64, generator=g)
        vf = v.float()
        old = vf * torch.rsqrt(vf.square().mean(-1, keepdim=True) + 1e-6) * w
        new = _rms_w(v, w, 1e-6)
        assert new.dtype == old.dtype and torch.equal(new, old)


def test_mlx_unweighted_matches_old_body():
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_hc_qsa_ple import _OPS
    rng = np.random.default_rng(0)
    for dt in (mx.float32, mx.float16, mx.bfloat16):
        x = mx.array(rng.standard_normal((5, 3, 64)).astype(np.float32)).astype(dt)
        old1 = x * mx.rsqrt(mx.mean(mx.square(x), axis=-1, keepdims=True) + 1e-6)
        old2 = x * mx.rsqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        assert mx.array_equal(_OPS.rms(x, 1e-6), old1) and _OPS.rms(x, 1e-6).dtype == old1.dtype
        assert mx.array_equal(_OPS.rms(x, 1e-6), old2)
