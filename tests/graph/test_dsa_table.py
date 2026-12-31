# SPDX-License-Identifier: MIT
"""graph/mla_dsa.DsaTable on every array library: the index tables, the pair rotary against its per-pair definition, the window ring."""
import numpy as np
import pytest

from kyojin_core.backends.yarn_bounds import yarn_ramp
from kyojin_core.graph import mla_block as MB
from kyojin_core.kv.mla_dsa_plan import build_index_cos_sin_np

YARN = (1.0, 32.0, 1.0, 0)


def _table(kind):
    if kind == "mlx":
        pytest.importorskip("mlx.core")
        from kyojin_core.backends.mlx_mla_dsa import MlxDsaOps
        return MlxDsaOps()
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    return TorchRef("cuda" if torch.cuda.is_available() else "cpu").dsa_ops


@pytest.fixture(params=["torch", "mlx"])
def o(request):
    return _table(request.param)


def test_index_rows_do_not_depend_on_the_capacity_and_few_tables_stay(o):
    for n in range(8192, 262144 + 1, 8192):                     # one call per 8K chunk
        cos, sin = o.index_cos_sin(n, 64, 160000.0, YARN)
        assert cos.shape[0] == sin.shape[0] == n
    assert len(o.index_tables) <= 2 and max(k[0] for k in o.index_tables) == 1 << 18
    for got, want in zip(o.index_cos_sin(1000, 64, 160000.0, YARN), build_index_cos_sin_np(1000, 64, 160000.0, YARN, yarn_ramp)):
        np.testing.assert_array_equal(o.to_numpy(got), want)


def test_rotary_and_rope_rotate_the_trailing_pairs(o):
    x = np.random.default_rng(0).standard_normal((1, 40, 96)).astype(np.float32)
    ang = np.arange(100, 140)[:, None] / 10000.0 ** (np.arange(0, 64, 2) / 64)
    a, b = x[..., 32::2], x[..., 33::2]
    want = x.copy()
    want[..., 32::2], want[..., 33::2] = a * np.cos(ang) - b * np.sin(ang), a * np.sin(ang) + b * np.cos(ang)
    ax = o.put(x, o.device)
    cos, sin = o.index_cos_sin(140, 64, 10000.0, YARN)
    np.testing.assert_allclose(o.to_numpy(o.rotary(ax, cos[100:140][None], sin[100:140][None], 64)), want, atol=2e-4)
    rope = o.make_rope(64, 10000.0, None)
    np.testing.assert_allclose(o.to_numpy(rope(ax, 100)), want, atol=2e-4)
    np.testing.assert_allclose(o.to_numpy(rope(rope(ax, 100), 100, inverse=True)), x, atol=2e-4)


@pytest.mark.parametrize("batch", [1, 2])
def test_ring_equals_the_slot_by_slot_ring(o, batch):
    win, r = 8, np.random.default_rng(1)
    ref = r.standard_normal((2, win, 3)).astype(np.float32)
    ring = o.put(ref, o.device)
    for end in range(8, 26):
        for n in (1, 3, win):
            tail = r.standard_normal((batch, n, 3)).astype(np.float32)
            before = o.to_numpy(ring).copy()
            new = MB.ring_write(o, ring, batch, o.put(tail, o.device), end, win)
            np.testing.assert_array_equal(o.to_numpy(ring), before)            # a snapshot of the old ring stays valid
            ref[:batch, np.arange(end - n, end) % win] = tail
            ring = new
            np.testing.assert_array_equal(o.to_numpy(ring), ref)
            got = MB.ring_read(o, ring, batch, end - n, end, win)
            np.testing.assert_array_equal(o.to_numpy(got), ref[:batch, np.arange(end - n, end) % win])
