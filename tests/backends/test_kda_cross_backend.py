"""kda: the MLX layer (stock op-by-op path) and the torch reference layer give the same output and the same state on random weights.
State layouts differ by design (mlx S [1, H, dv, dk], torch S [H, dk, dv]); the test maps one to the other."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)                                  # fp32 oracle on both sides

H, DK, DV, CK, D = 2, 8, 8, 4, 16


def _w(rng, *shape, s=0.3):
    return (rng.standard_normal(shape) * s).astype(np.float32)


def test_kda_mlx_matches_torch_ref():
    from kyojin_core.backends import mlx_kda
    from kyojin_core.backends.torch_ref import TorchRef
    rng = np.random.default_rng(0)
    C = 3 * H * DK
    w = dict(qkv=_w(rng, C, D), f_a=_w(rng, 6, D), f_b=_w(rng, H * DK, 6), g_a=_w(rng, 6, D), g_b=_w(rng, H * DV, 6), b=_w(rng, H, D),
             o=_w(rng, D, H * DV), conv=_w(rng, C, CK, s=0.5), A_log=_w(rng, H), dt_bias=_w(rng, H * DK), o_norm=np.abs(_w(rng, DV)) + 0.5)
    x = _w(rng, 5, D, s=1.0)
    kw = dict(heads=H, dk=DK, dv=DV, conv_k=CK, eps=1e-6, lower_bound=-5.0)

    class Mlx(mlx_kda.MlxKdaBlocks):
        def _linear(self, x, wt):
            return x @ wt.T

    class Ref(TorchRef):
        def linear(self, x, *, weight, bias=None):
            return x @ weight.T

    names = ("qkv", "f_a", "f_b", "g_a", "g_b", "b", "o", "conv", "A_log", "dt_bias", "o_norm")
    st_m, st_t = {}, {}
    orig = mlx_kda.dec_fused_why
    mlx_kda.dec_fused_why = lambda *a, **k: "test: stock path"
    try:
        ym = Mlx().kda(mx.array(x), state=st_m, **kw, **{n: mx.array(w[n]) for n in names})
    finally:
        mlx_kda.dec_fused_why = orig
    ref = Ref.__new__(Ref)
    yt = ref.kda(torch.from_numpy(x), state=st_t, **kw, **{n: torch.from_numpy(w[n]) for n in names})
    np.testing.assert_allclose(np.array(ym), yt.numpy(), rtol=2e-4, atol=2e-5)
    S_m = np.array(st_m["S"])[0]                        # [H, dv, dk]
    np.testing.assert_allclose(S_m.transpose(0, 2, 1), st_t["S"].numpy(), rtol=2e-4, atol=2e-5)
    np.testing.assert_allclose(np.array(st_m["hist"]), st_t["hist"].numpy(), rtol=1e-5, atol=1e-6)
