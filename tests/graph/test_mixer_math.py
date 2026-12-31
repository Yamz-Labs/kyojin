"""The shared mixer bodies (graph/mixer_math, gdn_block.gdp_rows) give one result on the torch and MLX op tables, and the MLX gdn block
keeps the DeltaProduct grid when no GDP kernel takes the call."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")
from kyojin_core.graph import mixer_math as MM                      # noqa: E402
from kyojin_core.graph.conv_ring import conv_taps                   # noqa: E402
from kyojin_core.graph.ops import get_ops                           # noqa: E402

TO, MO = get_ops("torch"), get_ops("mlx")
RNG = np.random.default_rng(7)


def arr(*shape):
    return RNG.standard_normal(shape).astype(np.float32)


def both(fn, *arrays):
    t = fn(TO, *[torch.from_numpy(a.copy()) for a in arrays])
    m = fn(MO, *[mx.array(a) for a in arrays])
    np.testing.assert_allclose(np.array(m), t.numpy(), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("shape", [(8, 4), (4, 8), (8, 1, 4)])
def test_conv_taps(shape):
    both(lambda o, t: conv_taps(t, 4, 8), arr(*shape))


@pytest.mark.parametrize("dynamic", [False, True])
def test_short_conv_mix(dynamic):
    a = [arr(5, 8), arr(8, 8), arr(8, 4)] + ([arr(5, 2, 4)] if dynamic else [])
    both(lambda o, x, ext, taps, *d: MM.short_conv_mix(o, x, ext, taps, k=4, heads=2, dyn=d[0] if d else None), *a)


def test_depth_mix():
    both(lambda o, q, *s: MM.depth_mix(o, s, q, n_query=1, eps=1e-6), arr(1, 8), arr(5, 8), arr(5, 8), arr(5, 8))


def test_engram_mix():
    a = [arr(4, 3, 8), arr(4, 32), arr(4, 8), arr(3, 8), arr(3, 1), arr(8), arr(4, 1)]
    both(lambda o, x, kp, kv_b, gate, hcs, pg, v: MM.engram_mix(o, x, kp, kv_b=kv_b, gate=gate, hc_scale=hcs, pre_gamma=pg, valid=v, hc=3, eps=1e-6), *a)


@pytest.mark.parametrize("gate_first", [False, True])
def test_mlx_gdn_block_gdp_fallback_matches_torch(monkeypatch, gate_first):
    from kyojin_core.backends.mlx_gqa_gdn import RecState
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.torch_ref import TorchRef
    monkeypatch.setattr(MLXBackend, "gdp_kernels", lambda *a, **k: None)              # no kernel: the reference rows
    n_k, n_v, dk, dv, n_hh, D = 2, 4, 8, 8, 3, 16
    C = n_k * dk + n_k * n_hh * dk + n_v * n_hh * dv
    w = dict(qkv=arr(C, D), z=arr(n_v * dv, D), a=arr(n_v, D), b=arr(n_v * n_hh, D), conv=arr(C, 4), A_log=arr(n_v),
             dt_bias=arr(n_v), norm=arr(dv), o=arr(D, n_v * dv))
    w = {k: v * 0.2 for k, v in w.items()}
    kw = dict(n_k=n_k, n_v=n_v, dk=dk, dv=dv, conv_k=4, eps=1e-6, n_hh=n_hh, gate_first=gate_first)
    tw, mw = {k: torch.from_numpy(v.copy()) for k, v in w.items()}, {k: mx.array(v) for k, v in w.items()}
    ts, ms, ref, mb = {"spec": {}}, RecState(), TorchRef("cpu"), MLXBackend()
    for T in (5, 1):                                                               # prompt then one row: the carried state agrees too
        x = arr(T, D)
        t = ref.gdn(torch.from_numpy(x.copy()), state=ts, **kw, **tw)
        m = mb.gdn(mx.array(x), state=ms, **kw, **mw)
        np.testing.assert_allclose(np.array(m), t.numpy(), rtol=1e-3, atol=1e-3)
