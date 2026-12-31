"""MLXBackend.moe_experts over dense [E, out, in] expert stacks (mx.array: BF16 / F16 GGUF experts, e.g. the Hy4 nextn layer): prompt chunks
group their (row, expert) pairs by expert (gather_mm sorted_indices) and match the per-pair gather; decode-sized calls are that gather, bitwise."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
import mlx.nn as nn  # noqa: E402

from kyojin_core.backends import mlx_moe_dispatch as MD  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402


def _ref(x, sel, w, gate, up, down, act, clamp):
    """the per-pair gather (the dense branch before grouping)"""
    f = mx.float32 if mx.default_device() == mx.cpu else down.dtype
    xe = mx.expand_dims(x.astype(f), (-2, -3))
    g = mx.gather_mm(xe, gate.astype(f).swapaxes(-1, -2), rhs_indices=sel)
    u = mx.gather_mm(xe, up.astype(f).swapaxes(-1, -2), rhs_indices=sel)
    h = nn.silu(mx.minimum(g, clamp)) * mx.clip(u, -clamp, clamp) if clamp else nn.silu(g) * u
    y = mx.gather_mm(h, down.astype(f).swapaxes(-1, -2), rhs_indices=sel).squeeze(-2)
    return (y.astype(mx.float32) * w[..., None]).sum(-2).astype(x.dtype)


def _case(T, K, E=12, D=64, F=48, seed=0, dt=mx.bfloat16):
    rng = np.random.default_rng(seed)
    gate = mx.array(rng.normal(size=(E, F, D)).astype(np.float32) * 0.1).astype(dt)
    up = mx.array(rng.normal(size=(E, F, D)).astype(np.float32) * 0.1).astype(dt)
    down = mx.array(rng.normal(size=(E, D, F)).astype(np.float32) * 0.1).astype(dt)
    x = mx.array(rng.normal(size=(T, D)).astype(np.float32)).astype(mx.float16)
    sel = mx.array(np.stack([rng.choice(E, K, replace=False) for _ in range(T)]).astype(np.uint32))
    w = mx.softmax(mx.array(rng.normal(size=(T, K)).astype(np.float32)), axis=-1)
    return x, sel, w, gate, up, down


@pytest.mark.parametrize("clamp", [0.0, 7.0])
@pytest.mark.parametrize("T,K", [(64, 4), (200, 6), (33, 2)])
def test_prompt_rows_grouped_match_the_per_pair_gather(T, K, clamp):
    x, sel, w, gate, up, down = _case(T, K, seed=T + K)
    assert T * K >= MD.DENSE_MOE_SORT_ROWS
    act = "swiglu_clamp" if clamp else "swiglu"
    y = MLXBackend().moe_experts(x, sel, w, act=act, n_expert=12, down=down, gate=gate, up=up, clamp=clamp)
    r = _ref(x, sel, w, gate, up, down, act, clamp)
    assert y.shape == r.shape and y.dtype == r.dtype
    yn, rn = np.array(y.astype(mx.float32)), np.array(r.astype(mx.float32))
    err = float(np.abs(yn - rn).max()) / float(np.abs(rn).max())
    assert err <= 3e-3, err                                              # another reduction order only (Hy4 nextn shapes measured 2.4e-3)


@pytest.mark.parametrize("T,K", [(1, 8), (3, 16)])
def test_decode_rows_are_the_per_pair_gather_bitwise(T, K):
    x, sel, w, gate, up, down = _case(T, K, E=20, seed=5)
    assert T * K < MD.DENSE_MOE_SORT_ROWS
    y = MLXBackend().moe_experts(x, sel, w, act="swiglu", n_expert=20, down=down, gate=gate, up=up)
    assert np.array_equal(np.array(y.astype(mx.float32)), np.array(_ref(x, sel, w, gate, up, down, "swiglu", 0.0).astype(mx.float32)))
