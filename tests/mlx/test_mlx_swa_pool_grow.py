"""the compressed-entry pool of attn_swa_pool starts small and grows (ensure_pool, called by Stepper._set_live / the eager prefill):
a decode step copies the pool, so a 1M-token cap must not allocate 250K rows at 8K context."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends import mlx_swa_pool as SP  # noqa: E402
from tests.mlx.test_mlx_swa_pool_batch import R, _kw, _rows, _weights  # noqa: E402


def _run(monkeypatch):
    monkeypatch.setattr(SP, "POOL_CAP", 256)
    monkeypatch.setattr(SP, "POOL_MIN_ROWS", 4)
    rng = np.random.default_rng(5)
    be = SP.MlxSwaPool()
    kw = _kw(_weights(rng), R)
    st, outs, sizes = {}, [], []
    q, kv, x = _rows(rng, 40)                                          # eager prefill chunk (T > SMALL_T): grows itself from the host offset
    outs.append(be.attn_swa_pool(q, kv, x, mx.arange(40, dtype=mx.int32), **kw, state=st))
    for n in range(40, 200):                                           # decode: the Stepper's _set_live hook runs before each step
        SP._KIT.ensure_pool(st, n + 1)
        q, kv, x = _rows(rng, 1)
        outs.append(be.attn_swa_pool(q, kv, x, mx.array([n], dtype=mx.int32), **kw, state=st))
        sizes.append(int(st["pool"].shape[0]))
    mx.eval(outs)
    return [np.array(o.astype(mx.float32)) for o in outs], sizes


def test_pool_grows_in_pow2_steps(monkeypatch):
    outs, sizes = _run(monkeypatch)
    assert all(np.isfinite(o).all() for o in outs)
    whole = 256 // R + 1
    assert sizes[0] < sizes[-1] <= whole and sizes[0] >= 4              # smaller early, pow2 steps, never above the whole pool
    assert all(n & (n - 1) == 0 or n == whole for n in sizes)


def test_ensure_pool_noop_and_cap(monkeypatch):
    monkeypatch.setattr(SP, "POOL_CAP", 64)
    monkeypatch.setattr(SP, "POOL_MIN_ROWS", 4)
    st = {"pk": mx.zeros((4, 8)), "pool": mx.zeros((4, 8))}
    assert not SP._KIT.ensure_pool(st, 4)
    assert SP._KIT.ensure_pool(st, 30) and st["pool"].shape[0] == 16
    assert SP._KIT.ensure_pool(st, 10_000) and st["pool"].shape[0] == 64 // 4 + 1
    assert not SP._KIT.ensure_pool({}, 10)
