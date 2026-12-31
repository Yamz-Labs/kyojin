"""gated-delta / kda q, k L2 norm: one helper per framework, bit-equal to the formula it replaced."""
import pytest


def test_torch_qk_l2norm_matches_formula():
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.block_math import qk_l2norm
    from kyojin_core.graph.ops import get_ops
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(5, 4, 128, generator=g), torch.randn(5, 4, 128, generator=g)
    rq = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) * 128 ** -0.5
    rk = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    oq, ok = qk_l2norm(get_ops("torch"), q, k, 128)
    assert torch.equal(oq, rq) and torch.equal(ok, rk)


@pytest.mark.parametrize("cast", [None, "bfloat16"])
def test_mlx_qk_l2norm_matches_formula(cast):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.graph.block_math import qk_l2norm as _qk
    from kyojin_core.graph.ops import get_ops
    qk_l2norm = lambda q, k, dk: _qk(get_ops("mlx"), q, k, dk)  # noqa: E731
    q = mx.random.normal((5, 4, 64), key=mx.random.key(1))
    k = mx.random.normal((5, 4, 64), key=mx.random.key(2))
    dt = None if cast is None else mx.bfloat16
    if dt is not None:
        q, k = q.astype(dt), k.astype(dt)
    q32, k32 = q.astype(mx.float32), k.astype(mx.float32)
    rq = q32 * mx.rsqrt((q32 * q32).sum(-1, keepdims=True) + 1e-6) * 64 ** -0.5
    rk = k32 * mx.rsqrt((k32 * k32).sum(-1, keepdims=True) + 1e-6)
    oq, ok = qk_l2norm(q.astype(mx.float32) if dt else q, k.astype(mx.float32) if dt else k, 64)
    if dt:
        oq, ok = oq.astype(dt), ok.astype(dt)
    if dt is None:
        rq, rk = (q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * 64 ** -0.5), (k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6))
    else:
        rq, rk = rq.astype(dt), rk.astype(dt)
    assert mx.array_equal(oq, rq).item() and mx.array_equal(ok, rk).item()
