"""graph/exl3_experts.RoutedKernels: one routed-expert call for every holder and array library (the holder here multiplies plain matrices)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.engine.moe_policy import MoeCostTable
from kyojin_core.graph.exl3_experts import Holder, RoutedKernels
from kyojin_core.graph.expert_pass import run_switch
from kyojin_core.graph.ops import get_ops

E, H, F, K = 6, 16, 8, 2


@pytest.fixture(autouse=True)
def _exact_matmul():
    """MLX on the CPU: the fp32 GPU matmul of recent chips is only good to 1e-3"""
    try:
        import mlx.core as mx
    except ImportError:
        yield
        return
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


class _Plain(Holder):
    def __init__(self, lib, gated=True, few=False, prompt=False):
        self.o, self.n_expert, self.gated, self.few, self.many, self.calls = get_ops(lib), E, gated, few, prompt, []
        r = np.random.default_rng(1)
        self.w = {p: r.standard_normal((E, *s)).astype(np.float32) * 0.3 for p, s in (("gate", (F, H)), ("up", (F, H)), ("down", (H, F)))}
        self.w_o = {p: self.o.put(v) for p, v in self.w.items()}

    def table(self): return MoeCostTable(8, 0.0, 2, 64, 4, 8)
    def decodes(self, c, act): return self.few

    def decode(self, c, act):
        self.calls.append("few")
        return self.o.zeros((c.T, H), "float32", c.x)

    def prompt(self, c, act):
        self.calls.append("prompt")
        return self.o.zeros((c.T, H), "float32", c.x) if self.many else None

    def inner(self, e, x): return (self.linear("gate", e, x) if self.gated else None), self.linear("up", e, x)

    def linear(self, role, e, x):
        assert self.o.is_dtype(x, "float16")
        self.calls.append(role)
        return self.o.cast(self.o.cast(x, "float32") @ self.w_o[role][e].T, "float16")


def _call(lib, T, act, **k):
    pytest.importorskip("mlx.core" if lib == "mlx" else "torch")
    h, r = _Plain(lib, **k), np.random.default_rng(2)
    x, sel, w = r.standard_normal((T, H)).astype(np.float32), np.stack([r.permutation(E)[:K] for _ in range(T)]).astype(np.int32), r.random((T, K)).astype(np.float32)
    return h, (x, sel, w), h.o.host(run_switch(RoutedKernels(h, *act), *map(h.o.put, (x, sel, w))))


@pytest.mark.parametrize("lib", ["mlx", "torch"])
@pytest.mark.parametrize("act", [("swiglu",), ("swiglu", 0.2), ("situ", 0.0, 2.0, 3.0), ("relu2_clamp@1.5",)])
def test_expert_by_expert_body(lib, act):
    gated = not act[0].startswith("relu2")
    h, (x, sel, w), y = _call(lib, 9, act, gated=gated)
    half = lambda a: a.astype(np.float16).astype(np.float32)
    ref = np.zeros((9, H), np.float32)
    for t in range(9):
        for j, e in enumerate(sel[t]):
            g, u = (half(half(x[t]) @ h.w[p][e].T) for p in ("gate", "up"))
            s = half(g / (1 + np.exp(-g)))
            if act[0] == "situ":
                v = 2.0 * np.tanh(g / 2.0) / (1 + np.exp(-g)) * 3.0 * np.tanh(u / 3.0)
            elif gated:
                v = np.minimum(s, act[1]) * np.clip(u, -act[1], act[1]) if len(act) > 1 else s * u
            else:
                v = np.maximum(1.5 * np.tanh(u / 1.5), 0) ** 2
            ref[t] += half(half(v) @ h.w["down"][e].T) * w[t, j]
    assert np.abs(y - ref).max() < 2e-3
    assert "few" not in h.calls and h.calls[0] == "prompt"


@pytest.mark.parametrize("lib", ["mlx", "torch"])
def test_order_of_the_ways(lib, monkeypatch):
    pytest.importorskip("mlx.core" if lib == "mlx" else "torch")
    monkeypatch.setattr(type(get_ops(lib)), "stream_capturing", lambda self: False)          # a torch build without CUDA has no such query
    assert _call(lib, 3, ("swiglu",), few=True, prompt=True)[0].calls == ["few"]
    assert _call(lib, 9, ("swiglu",), few=True, prompt=True)[0].calls == ["prompt"]       # >= pf_min rows
    assert _call(lib, 3, ("swiglu",), few=False, prompt=True)[0].calls == ["prompt"]
