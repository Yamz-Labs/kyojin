"""Batched DSA decode attention (graph/mla_dsa.DsaBlock on MLX) over more sessions than the fused row cap: balanced groups of at most
kernels.fuse_rows() sessions, each through the same per-group path, outputs concatenated in session order; at or under the cap one group."""
from types import SimpleNamespace

import pytest
pytest.importorskip("mlx")
import mlx.core as mx
import pytest

from kyojin_core.backends import mlx_mla_dsa as MD
from kyojin_core.ext.mlx import fuse_attn as FA
from kyojin_core.ext.mlx import kernels as KN
from kyojin_core.graph import mla_dsa as G

_BLOCK = MD.MlxAttnMlaDsa.__new__(MD.MlxAttnMlaDsa)


@pytest.fixture(autouse=True)
def _cpu():
    """CPU arrays only (no GPU use from unit tests); the hook's GPU gate is faked per test"""
    dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(dev)


@pytest.mark.parametrize("n,want", [(1, [1]), (8, [8]), (9, [5, 4]), (10, [5, 5]), (16, [8, 8]), (17, [6, 6, 5])])
def test_lane_groups_are_balanced_and_capped(n, want, monkeypatch):
    monkeypatch.setattr(KN, "FUSE_ROWS", 8)
    g = _BLOCK._groups(n)
    assert [b - a for a, b in g] == want and g[0][0] == 0 and g[-1][1] == n
    assert all(g[i][1] == g[i + 1][0] for i in range(len(g) - 1))


def _states(n):
    attn = SimpleNamespace(compress_ratio=4, head_dim=512)
    return [SimpleNamespace(attn=attn, n=100 + i, layer=3, spec={"mla_dsa": {}}, cache=SimpleNamespace(n_layers=40)) for i in range(n)]


@pytest.mark.parametrize("n", [2, 8, 9, 10, 17])
def test_hook_splits_sessions_by_the_row_cap(n, monkeypatch):
    monkeypatch.setattr(MD.mx, "default_device", lambda: mx.gpu)         # the hook's GPU-only gate; the arrays stay on the current device (CPU in CI)
    monkeypatch.setattr(KN, "FUSE_ROWS", 8)
    monkeypatch.setattr(FA, "ENABLED", True)
    monkeypatch.setattr(G.CED, "plan", lambda spec: None)
    seen = []

    def rows(self, x, xh, states, rows):
        seen.append([st.n for st in states])
        assert x.shape[0] == xh.shape[0] == len(states) <= KN.fuse_rows()
        return x + 1

    monkeypatch.setattr(MD.MlxAttnMlaDsa, "_session_rows", rows)
    sts = _states(n)
    x = mx.arange(n * 4, dtype=mx.float32).reshape(n, 4)
    y = _BLOCK._attn_mla_dsa_batch(x, None, states=sts, rows=1)
    assert mx.array_equal(y, x + 1).item()
    assert [s for g in seen for s in g] == [st.n for st in sts]               # every session once, in order
    assert [len(g) for g in seen] == [b - a for a, b in _BLOCK._groups(n)]
