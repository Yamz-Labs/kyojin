import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.weights import vendor_input as VI
from kyojin_core.weights import nvfp4 as NV
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_ops import nvfp4_materialize

N, K = 64, 256


def test_materialize_mx_matches_vendor_decode():
    rs = np.random.RandomState(5)
    g = np.float32(0.0037)
    w = rs.randint(0, 256, (N, K // 2)).astype(np.uint8)
    s = rs.randint(0x28, 0x48, (N, K // 16)).astype(np.uint8)
    raw = {"p.weight": mx.array(w), "p.weight_scale": mx.array(s), "p.weight_scale_2": mx.array(g), "keep": mx.ones((3,))}
    out = nvfp4_materialize(get_ops("mlx"), raw)
    assert "p.weight_scale" not in out and "p.weight_scale_2" not in out and out["p.weight"].dtype == mx.bfloat16
    ref = mx.array(VI.dequant_nvfp4(w, s, float(g))).astype(mx.bfloat16)
    assert bool(mx.all(out["p.weight"] == ref).item())
    assert out["keep"].shape == (3,)


def test_mlx_binder_rowtable_decodes_a_composite(monkeypatch):
    from types import SimpleNamespace
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights as B
    rs = np.random.RandomState(3)
    parts = {"weight": rs.randint(0, 256, (4, 16)).astype(np.uint8), "scale": rs.randint(0x28, 0x48, (4, 2)).astype(np.uint8),
             "weight_scale_2": np.float32([1.0]).view(np.uint8)}
    from kyojin_core.weights.tensor import Tensor
    comp = Tensor("p", "p.weight", "nvfp4", (4, 32), 0, None, parts={k: Tensor(k, k, "u8", v.shape, v.nbytes, lambda v=v: v) for k, v in parts.items()})
    monkeypatch.setattr(NV, "composite", lambda ws, t: comp)
    fake = SimpleNamespace(ws=set(), bound={}, kit=B.kit, _is_kind=lambda kind: kind == "safetensors")
    arr = B._route_byte_pair(fake, "embed.weight", SimpleNamespace(native=None))
    assert arr.shape == (4, 32) and arr.dtype == mx.bfloat16
    fake.ws = {"head.weight"}                                           # an untied head: the rows stay packed, same values
    rows = B._route_byte_pair(fake, "embed.weight", SimpleNamespace(native=None))
    assert fake.bound["embed.weight"] == "rows-nvfp4" and rows.shape == (4, 32)
    assert bool(mx.array_equal(rows[mx.arange(4)], arr).item())
