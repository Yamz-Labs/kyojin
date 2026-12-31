# SPDX-License-Identifier: MIT
"""weights/pack_objects: one body over an OpTable. The packed-experts FFN equals a numpy reference on every backend (sorted and unsorted
routes, with a dense stand-in for the backend's grouped gather matmul); the stacked quantised switch equals mlx-lm's SwiGLU."""
import numpy as np
import pytest

from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_objects import PackedExpertsBase, QuantStack

E, D, N = 4, 8, 16


def _dense(seed, out, inp):
    return (np.random.default_rng(seed).standard_normal((E, out, inp)) * 0.3).astype(np.float32)


@pytest.mark.parametrize("framework", ["torch", "mlx"])
@pytest.mark.parametrize("sort_min", [1, 1000])
def test_packed_experts_equals_numpy(framework, sort_min):
    pytest.importorskip("torch" if framework == "torch" else "mlx.core")
    o = get_ops(framework)
    W = {"w1": _dense(1, N, D), "w3": _dense(2, N, D), "w2": _dense(3, D, N)}

    class Dense(PackedExpertsBase):
        SORT_MIN = sort_min

        def __init__(self):
            self.beta, self.lb, self.o = 2.0, 1.5, o

        def _qmm(self, x, which, idx, srt):
            w = W[which][np.asarray(o.host(idx)).reshape(-1)]                 # [slots, out, in]
            xs = np.asarray(o.host(o.cast(x, "float32")))
            if xs.size != w.shape[0] * w.shape[2]:                            # unsorted w1 / w3: one input row serves its k experts
                xs = np.broadcast_to(xs.reshape(xs.shape[0], 1, w.shape[2]), tuple(idx.shape) + (w.shape[2],))
            y = np.einsum("si,soi->so", xs.reshape(w.shape[0], w.shape[2]), w).astype(np.float32)
            return o.put(y.reshape(tuple(idx.shape) + (1, w.shape[1])))

    rng = np.random.default_rng(0)
    x = rng.standard_normal((5, D)).astype(np.float32)
    sel = np.stack([rng.permutation(E)[:2] for _ in range(5)]).astype(np.int32)
    wt = rng.random((5, 2)).astype(np.float32)
    want = np.zeros((5, D), np.float32)
    for t in range(5):
        for j, e in enumerate(sel[t]):
            g, u = W["w1"][e] @ x[t], W["w3"][e] @ x[t]
            a = 2.0 * np.tanh(g / 2.0) / (1 + np.exp(-g)) * (1.5 * np.tanh(u / 1.5))
            want[t] += wt[t, j] * (W["w2"][e] @ a)
    got = Dense()(o.put(x), o.put(sel), o.put(wt))
    np.testing.assert_allclose(np.asarray(o.host(got)), want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("clamp", [0.0, 0.5])
def test_quant_stack_switch_equals_mlx_lm_swiglu(clamp):
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from kyojin_core.backends.mlx_pack_backend import MlxQuantLinear

    def layer(seed, out, inp):
        w = mx.array(_dense(seed, out, inp * 8))                                # in = 64 (a quantisation group of 64)
        q = mx.quantize(w, group_size=64, bits=4)
        return MlxQuantLinear(q[0], q[1], q[2], 64, 4, "affine"), q

    (g, qg), (u, qu), (d, qd) = layer(1, 64, 8), layer(2, 64, 8), layer(3, 64, 8)
    x = mx.array(np.random.default_rng(0).standard_normal((5, 64)).astype(np.float32))
    sel = mx.array([[0, 1], [2, 3], [1, 0], [3, 3], [0, 2]], dtype=mx.uint32)
    stack = QuantStack(d).switch(QuantStack(g), QuantStack(u), clamp)

    def qmm(v, q):
        return mx.gather_qmm(v, *q, rhs_indices=sel, transpose=True, group_size=64, bits=4)

    xe = mx.expand_dims(x, (-2, -3))
    a, b = qmm(xe, qg), qmm(xe, qu)
    h = nn.silu(a) * b if not clamp else nn.silu(mx.minimum(a, clamp)) * mx.clip(b, -clamp, clamp)
    want = qmm(h, qd).squeeze(-2)
    got = stack(x, sel)
    assert got.shape == want.shape == (5, 2, 64)
    np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-5, atol=1e-5)
