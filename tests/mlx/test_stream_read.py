"""The one-launch stream read (portable_stream_read_core) gives the bits of the array form: rms_norm of the sigmoid-gated stream sum."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx import MLXBackend            # noqa: E402
from kyojin_core.ext.mlx import gpu_port_glue as G         # noqa: E402

@pytest.fixture(autouse=True)
def _gpu():
    """tests/mlx/conftest.py runs this directory on the CPU: these compare Metal kernels"""
    if not mx.metal.is_available():
        pytest.skip("Metal kernel")
    dev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(dev)


@pytest.mark.parametrize("dt", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("R,S,D", [(1, 3, 3072), (7, 3, 3072), (300, 3, 3072), (5, 2, 1000), (3, 4, 4096), (2, 3, 44)])
def test_stream_read_bit_equal(dt, R, S, D, monkeypatch):
    mx.random.seed(R + D)
    x = (mx.random.normal((R, S, D)) * mx.array([3.0, 0.5, 0.1, 1.0])[None, :S, None]).astype(dt)
    logit, norm, eps = mx.random.normal((S,)), mx.random.normal((D,)) * 0.3 + 1, 1e-5
    gate = mx.sigmoid(logit).astype(dt)[None, :, None]
    ref = mx.fast.rms_norm((x * gate).sum(1), norm.astype(dt), eps)
    ran = []
    kernel = G.stream_read
    monkeypatch.setattr(G, "stream_read", lambda *a: ran.append(1) or kernel(*a))
    got = MLXBackend().stream_read(x, eps=eps, logit=logit, norm=norm)
    assert ran and got.dtype == dt and mx.array_equal(got, ref)
