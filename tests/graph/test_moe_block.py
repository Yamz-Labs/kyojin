"""graph/moe_block.py: routing + latent-expert composition, one body: mlx table == torch table == a numpy reference (tiny fixed-seed tensors),
and the torch backend's moe_route / moe_latent (which go through it) == the same reference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

from kyojin_core.graph import moe_block as MB  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

M, T = get_ops("mlx"), get_ops("torch")


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _ref_pick(sc, bias, k, norm, scale, eps):
    sel = np.argsort(-(sc + (0 if bias is None else bias)), axis=-1, kind="stable")[:, :k]
    w = np.take_along_axis(sc, sel, -1)
    if norm:
        w = w / (w.sum(-1, keepdims=True) + eps)
    return sel, w * (scale[sel] if isinstance(scale, np.ndarray) else scale)


@pytest.mark.parametrize("score", ["softmax", "sigmoid", "sigmoid_stable"])
@pytest.mark.parametrize("per_expert", [False, True])
def test_route_single(score, per_expert):
    R = np.random.default_rng(3)
    lg = R.standard_normal((5, 16)).astype(np.float32)
    lg[2, 3:6] = lg[2, 3]                                                   # exact ties: lowest expert id first
    b = R.standard_normal(16).astype(np.float32)
    sc = R.random(16).astype(np.float32) + 0.5 if per_expert else 1.5
    e = np.exp(lg - lg.max(-1, keepdims=True))
    s0, w0 = _ref_pick(_sig(lg) if score != "softmax" else e / e.sum(-1, keepdims=True), b, 4, True, sc, 1e-20)
    for o in (M, T):
        s, w = MB.route(o, o.asarray(lg), top_k=4, score=score, norm=True, scale=o.asarray(sc) if per_expert else sc, bias=o.asarray(b))
        np.testing.assert_array_equal(o.to_numpy(s).astype(np.int64), s0)
        np.testing.assert_allclose(o.to_numpy(w), w0, rtol=1e-5, atol=1e-6)


def test_route_multi_and_dispatch():
    R = np.random.default_rng(4)
    lg = R.standard_normal((4, 2 * 12)).astype(np.float32)
    b = R.standard_normal(12).astype(np.float32)
    sc = R.random(12).astype(np.float32) + 0.5
    s0, w0 = _ref_pick(_sig(lg[:, :12]) + _sig(lg[:, 12:]), b, 3, True, sc, 0.0)
    for o in (M, T):
        kw = dict(top_k=3, score="sigmoid", norm=True, scale=o.asarray(sc), bias=o.asarray(b))
        s, w = MB.route(o, o.asarray(lg), n_routers=2, **kw)
        np.testing.assert_array_equal(o.to_numpy(s).astype(np.int64), s0)
        np.testing.assert_allclose(o.to_numpy(w), w0, rtol=1e-5, atol=1e-6)
        with pytest.raises(ValueError):
            MB.route(o, o.asarray(lg), n_routers=2, **dict(kw, score="softmax"))
        assert MB.is_multi(1, "sigmoid", o.asarray(sc)) and not MB.is_multi(1, "sigmoid", 1.0) and not MB.is_multi(1, "softmax", o.asarray(sc))


def test_torch_backend_route_is_the_shared_body():
    from kyojin_core.backends.torch_ref import TorchRef
    R = np.random.default_rng(5)
    x, r = R.standard_normal((3, 8)).astype(np.float32), R.standard_normal((2 * 10, 8)).astype(np.float32)
    sc = (R.random(10) + 0.5).astype(np.float32)
    s0, w0 = _ref_pick(_sig(x @ r[:10].T) + _sig(x @ r[10:].T), None, 4, True, sc, 0.0)
    s, w = TorchRef.moe_route(None, torch.tensor(x), top_k=4, score="sigmoid", norm=True, scale=torch.tensor(sc), router=torch.tensor(r), n_routers=2)
    np.testing.assert_array_equal(s.numpy().astype(np.int64), s0)
    np.testing.assert_allclose(w.numpy(), w0, rtol=1e-5, atol=1e-6)


def test_latent_moe():
    R = np.random.default_rng(6)
    x = R.standard_normal((3, 8)).astype(np.float32)
    li, lo = R.standard_normal((4, 8)).astype(np.float32), R.standard_normal((8, 4)).astype(np.float32)
    ln = (R.random(4) + 0.5).astype(np.float32)
    lat = x @ li.T
    y = lat * 2.0                                                           # stand-in experts: any fixed function of the latent
    ref = (y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-6) * ln) @ lo.T
    for o in (M, T):
        tol = 1e-2 if o is M else 1e-5                                      # Metal fp32 matmul / rsqrt: 0.3 % off the fp64 reference, the torch table is exact
        out = MB.latent_moe(o, o.asarray(x), None, None, lambda a, s, w: a * 2.0, lambda a, m: a @ m.T, latent_in=o.asarray(li), latent_out=o.asarray(lo),
                            latent_norm=o.asarray(ln), latent_eps=1e-6)
        np.testing.assert_allclose(o.to_numpy(out), ref, rtol=tol, atol=tol)
        plain = MB.latent_moe(o, o.asarray(x), None, None, lambda a, s, w: a * 2.0, lambda a, m: a @ m.T, latent_in=o.asarray(li), latent_out=o.asarray(lo))
        np.testing.assert_allclose(o.to_numpy(plain), (lat * 2.0) @ lo.T, rtol=tol, atol=tol)


@pytest.mark.parametrize("act", ["swiglu", "swiglu_clamp@0.3", "geglu", "situ"])
@pytest.mark.parametrize("rows", [3, 200])                                   # decode rows | prompt rows (MLX groups them by expert)
def test_dense_experts_mlx_equals_torch(act, rows):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.torch_ref import TorchRef
    R = np.random.default_rng(7)
    E, H, F, k = 5, 8, 12, 2
    gate, up = (R.standard_normal((E, F, H)).astype(np.float32) * 0.5 for _ in range(2))
    down = R.standard_normal((E, H, F)).astype(np.float32) * 0.3
    x, w = R.standard_normal((rows, H)).astype(np.float32), R.random((rows, k)).astype(np.float32)
    sel = np.stack([R.choice(E, k, replace=False) for _ in range(rows)]).astype(np.int32)
    kw = dict(act=act, n_expert=E, beta=2.0 if act == "situ" else 0.0, linear_beta=3.0 if act == "situ" else 0.0)
    y_t = TorchRef().moe_experts(*map(torch.tensor, (x, sel, w)), gate=torch.tensor(gate), up=torch.tensor(up), down=torch.tensor(down), **kw)
    y_m = MLXBackend().moe_experts(*map(mx.array, (x, sel, w)), gate=mx.array(gate), up=mx.array(up), down=mx.array(down), **kw)
    np.testing.assert_allclose(np.array(y_m), y_t.numpy(), rtol=2e-2, atol=2e-2)


def test_kernel_table_lookup_order_and_row_class():
    from types import SimpleNamespace as NS

    from kyojin_core.graph import moe_block as MB
    seen = []

    def k(name, out):
        def kernel(c):
            seen.append(name)
            return out
        return kernel
    table = {"q": (("decode", k("q-decode", None)), ("prefill", k("q-prefill", "P"))), "*": (("any", k("generic", "G")),)}
    assert MB.pick(table, "q", 1, None) == "G" and seen == ["q-decode", "generic"]      # declined decode kernel -> '*'
    seen.clear()
    assert MB.pick(table, "q", MB.DECODE_ROWS + 1, None) == "P" and seen == ["q-prefill"]
    assert MB.pick(table, "other", 1, None) == "G"
    with pytest.raises(LookupError):
        MB.pick({}, "q", 1, None)
    assert MB.expert_fmt(NS(gate_up=None, down=NS(fmt="nvfp4"), up=None)) == "nvfp4"
    assert MB.expert_fmt(NS(gate_up=None, down=None, up=None)) == "dense"
