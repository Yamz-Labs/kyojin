"""The gated-delta kernels with small weights stored in fp32 (a GGUF container keeps its 1-D / conv tensors so) on a 16-bit stream: the kernels build,
and the same values give the bits of fp16 weights, for prompt, decode and verify rows. No mlx_lm needed: this file runs wherever Metal does."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
if not mx.metal.is_available():
    pytest.skip("Metal kernels", allow_module_level=True)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402

NK, NV, D, H = 2, 4, 128, 512
C = 2 * NK * D + NV * D


@pytest.fixture(autouse=True)
def gpu(monkeypatch):
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    dev0 = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev0)


def _half(a):
    return mx.array(np.asarray(a, dtype=np.float32)).astype(mx.float16)


def _run(chunks, stored):
    rs = np.random.RandomState(0)
    step = lambda shape: rs.randint(-1, 2, size=shape) * 2.0 ** -6                                # noqa: E731
    w = dict(qkv=_half(step((C, H))), z=_half(step((NV * D, H))), a=_half(step((NV, H))), b=_half(step((NV, H))), o=_half(np.eye(H, NV * D)),
             conv=_half(rs.normal(0, 0.3, (C, 1, 4))), A_log=_half(rs.normal(0, 0.5, NV)), dt_bias=_half(rs.normal(0, 0.5, NV)),
             norm=_half(1 + rs.normal(0, 0.1, D)))
    w.update({k: w[k].astype(mx.float32) for k in stored})
    be, st = MLXBackend(), types.SimpleNamespace(hist=None, S=None)
    ys = [be.gdn(_half(rs.randint(-1, 2, size=(T, H)) * 0.125), n_k=NK, n_v=NV, dk=D, dv=D, conv_k=4, eps=1e-6, state=st, **w) for T in chunks]
    return [np.array(y.astype(mx.float32)) for y in ys + [st.S, st.hist]]


@pytest.mark.parametrize("stored", [("conv",), ("conv", "A_log", "dt_bias", "norm")], ids=["conv", "all-small"])
@pytest.mark.parametrize("chunks", [(64, 1, 3, 8), (1, 2)], ids=["prompt+decode+verify", "decode-only"])
def test_fp32_small_weights_give_the_bits_of_fp16_ones(chunks, stored):
    for got, want in zip(_run(chunks, stored), _run(chunks, ())):
        assert np.isfinite(want).all() and np.array_equal(got, want)
