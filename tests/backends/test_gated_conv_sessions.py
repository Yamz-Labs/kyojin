"""gated_short_conv over N sessions in one call: each session's rows and history are those of its own calls, and both products run once whatever N."""
import numpy as np
import pytest

from kyojin_core.graph.ops import get_ops

K, D = 3, 64


def _torch():
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import torch_mixers as M
    from kyojin_core.backends.torch_ref import TorchRef

    class Be(TorchRef):
        gated_short_conv, gated_short_conv_batch = M.gated_short_conv, M.gated_short_conv_batch
    return get_ops("torch"), Be(), torch.from_numpy


def _mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    from kyojin_core.backends.mlx import MLXBackend
    return get_ops("mlx"), MLXBackend(), lambda a: mx.array(a).astype(mx.float16)


@pytest.mark.parametrize("lib", [_torch, _mlx])
@pytest.mark.parametrize("n", [2, 5, 18])
def test_sessions_have_the_rows_of_their_own_calls(lib, n):
    o, be, mk = lib()
    r = np.random.default_rng(n)
    a = lambda *s: mk(r.standard_normal(s).astype(np.float32) / s[-1] ** 0.5)
    kw = dict(k=K, in_proj=a(3 * D, D), out_proj=a(D, D), conv=a(D, 1, K))
    one, many = [{} for _ in range(n)], [{} for _ in range(n)]
    for i in range(1, n):                                             # session 0 starts without a history
        x = a(1 + i % 4, D)
        be.gated_short_conv(x, state=one[i], **kw), be.gated_short_conv(x, state=many[i], **kw)
    host = lambda x: np.asarray(o.to_numpy(x))
    for rows in (1, 1, 3):
        x = a(n * rows, D)
        calls, real = [], be.linear
        be.linear = lambda *p, **q: calls.append(1) or real(*p, **q)
        got = be.gated_short_conv_batch(x, states=many, rows=rows, **kw)
        assert len(calls) == 2
        be.linear = real
        want = np.concatenate([host(be.gated_short_conv(x[i * rows:(i + 1) * rows], state=one[i], **kw)) for i in range(n)])
        np.testing.assert_allclose(host(got), want, atol=2e-3 if lib is _mlx else 1e-5)
        for p, q in zip(one, many):
            np.testing.assert_allclose(host(q["conv"]), host(p["conv"]), atol=2e-3 if lib is _mlx else 1e-6)


def test_the_histories_are_the_buffers_a_captured_step_holds():
    torch = pytest.importorskip("torch")
    _, be, _ = _torch()
    kw = dict(k=K, in_proj=torch.randn(3 * D, D), out_proj=torch.randn(D, D), conv=torch.randn(D, 1, K))
    S = [{} for _ in range(3)]
    be.gated_short_conv_batch(torch.randn(3, D), states=S, rows=1, **kw)
    bufs = [s["conv"] for s in S]
    be.gated_short_conv_batch(torch.randn(3, D), states=S, rows=1, **kw)
    assert all(s["conv"] is b for s, b in zip(S, bufs)) and len({b.data_ptr() for b in bufs}) == 3
