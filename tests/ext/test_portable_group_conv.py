# SPDX-License-Identifier: MIT
"""Grouped dynamic causal convolution of block rows: the one-launch core (portable_group_conv_core) against the written-out form of spec/head_ops, on the
accelerator of the machine; and packed matrices joined by rows (weights/pack_ops.join_rows) against the products one by one."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.graph.ops import get_ops
from kyojin_core.spec import head_ops as HO
from kyojin_core.weights.pack_ops import join_rows
from kyojin_core.weights.tensor import Tensor


def _device():
    try:
        import torch
        if torch.cuda.is_available():
            return "torch", "cuda"
    except ImportError:
        pass
    if os.environ.get("KOPS_RUN_METAL") == "1":
        return "mlx", None
    pytest.skip("no accelerator")


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
@pytest.mark.parametrize("N,B,D,gs,KS", [(1, 16, 6656, 16, 4), (3, 8, 256, 4, 3), (1, 2, 64, 32, 5)])
def test_one_launch_equals_the_written_form(dtype, N, B, D, gs, KS):
    kind, dev = _device()
    o, r = get_ops(kind), np.random.default_rng(1)
    x, base, dyn = (o.to(o.asarray(r.standard_normal(s).astype(np.float32) * k), dev) for s, k in (((N * B, D), 1.0), ((KS, D), 0.5), ((N * B, 2, KS, D // gs), 0.5)))
    for side in (0, 1):
        y = o.group_conv(o.cast(x, dtype), base, o.cast(dyn, dtype), gs, B, side)
        assert y is not None and o.dtype_of(y) == dtype
        ref = HO.group_conv(SimpleNamespace(group_conv=lambda *a: None, zeros_like=o.zeros_like, concat=o.concat, cast_like=o.cast_like),
                            o.cast(o.cast(x, dtype), "float32"), base, o.cast(o.cast(dyn, dtype), "float32"), gs, B, side)
        ref, eps = o.to_numpy(ref), {"float32": 2e-6, "bfloat16": 2 ** -8, "float16": 2 ** -11}[dtype]
        np.testing.assert_allclose(o.to_numpy(o.cast(y, "float32")), ref, atol=2e-6 + eps * np.abs(ref).max() * 0.1, rtol=eps)


def _nv(name, w, s, g):
    def part(fmt, a, shape):
        return Tensor(name, name, fmt, shape, a.nbytes, lambda: a)
    gs = np.array([g], np.float32).view(np.uint8)
    return Tensor(name, name, "nvfp4", (w.shape[0], w.shape[1] * 2), w.nbytes, None,
                  parts={"weight": part("u8", w, w.shape), "scale": part("f8_e4m3", s, s.shape), "weight_scale_2": part("f32", gs, (1,))}, meta={"group_size": 16})


def test_joined_rows_are_the_same_matrix():
    r = np.random.default_rng(2)
    ms = [_nv(f"m{i}", r.integers(0, 256, (n, 64), np.uint8), r.integers(8, 120, (n, 8), np.uint8), g) for i, (n, g) in enumerate([(32, 0.5), (8, 0.5), (8, 0.5), (16, 0.25)])]
    a, b = join_rows(ms)
    assert a.shape == (48, 128) and b is ms[3]                   # another matrix scale starts another matrix
    for p in ("weight", "scale"):
        assert np.array_equal(a.parts[p].view(), np.concatenate([m.parts[p].view() for m in ms[:3]]))
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        return
    from kyojin_core.backends import foreign_quant_kernels as FQ
    x, own = torch.randn(16, 128, device="cuda"), SimpleNamespace()
    y = torch.cat([FQ.linear(own, x, m) for m in ms[:3]], -1)
    assert torch.allclose(FQ.linear(own, x, a), y, rtol=2e-3, atol=2e-3 * float(y.abs().max()))
