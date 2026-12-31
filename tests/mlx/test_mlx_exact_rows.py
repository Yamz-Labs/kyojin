"""Row-exact settings of the speculative verify (mlx_exact_rows) with a stand-in for kyojin_mlx.exl3_linear (no kernel, mx.cpu): what apply() sets, idempotence, and the router that
follows the fp32 matmul mode (KYOJIN_FP32_MM=exact hi/lo split) without changing its default output."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
from kyojin_core.backends import mlx_exact_rows as X  # noqa: E402
from kyojin_core.backends import mlx_swa_pool  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts  # noqa: E402


@pytest.fixture
def fake(monkeypatch):
    EL = types.SimpleNamespace(ROWS_NAX=True, ROW_SPLIT_MAX=0, kn=types.SimpleNamespace(MAX_ROWS=4))
    monkeypatch.setattr("kyojin_core.engine.kernel_load.load_mlx_kernel", lambda m: types.SimpleNamespace(Exl3Linear=EL))
    monkeypatch.setattr(mlx_swa_pool, "FAST", True)
    monkeypatch.setattr(Exl3MlxExperts, "PIN_ROWS", None)
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 8)
    return EL


def test_apply_sets_everything_once(fake):
    done = X.apply()
    assert mlx_swa_pool.FAST is False and done["fp32_mm"] == "exact"
    assert Exl3MlxExperts.PIN_ROWS == 1 and Exl3MlxExperts.PF_MIN == 9                    # 8 verify rows stay on the gather path, prompt chunks on the prefill path
    assert fake.ROWS_NAX is False and fake.ROW_SPLIT_MAX == 16                          # 5..16 rows = GEMV launches of <= 4 rows (solo bits)
    assert set(done) == {"fp32_mm", "experts", "exl3_linear"}
    assert X.apply() == {}                                                              # idempotent


def test_apply_without_kyojin_mlx(monkeypatch):
    def boom(m):
        raise ImportError(m)
    monkeypatch.setattr("kyojin_core.engine.kernel_load.load_mlx_kernel", boom)
    monkeypatch.setattr(mlx_swa_pool, "FAST", True)
    monkeypatch.setattr(Exl3MlxExperts, "PIN_ROWS", None)
    monkeypatch.setattr(Exl3MlxExperts, "PF_MIN", 8)
    assert set(X.apply()) == {"fp32_mm", "experts"}


def test_scope_sets_inside_and_restores(fake):
    with X.scope():
        assert mlx_swa_pool.FAST is False and Exl3MlxExperts.PIN_ROWS == 1 and Exl3MlxExperts.PF_MIN == 9
        assert fake.ROWS_NAX is False and fake.ROW_SPLIT_MAX == 16
        with X.scope():                                                                 # re-entrant: the inner exit does not restore
            pass
        assert mlx_swa_pool.FAST is False
    assert mlx_swa_pool.FAST is True and Exl3MlxExperts.PIN_ROWS is None and Exl3MlxExperts.PF_MIN == 8
    assert fake.ROWS_NAX is True and fake.ROW_SPLIT_MAX == 0
    with pytest.raises(RuntimeError):
        with X.scope():
            raise RuntimeError("x")
    assert mlx_swa_pool.FAST is True and fake.ROWS_NAX is True                          # restored on an exception too


def test_router_same_rows_both_modes(monkeypatch):
    r = np.random.default_rng(0)
    x = mx.array(r.normal(size=(5, 32)).astype(np.float32))
    router = mx.array(r.normal(size=(16, 32)).astype(np.float32))
    kw = dict(top_k=3, score="sigmoid", norm=True, scale=1.0, router=router, bias=mx.zeros((8,)), n_routers=2)
    out = {}
    for fast in (True, False):
        monkeypatch.setattr(mlx_swa_pool, "FAST", fast)
        sel, w = MLXBackend().moe_route(x, **kw)
        one = [MLXBackend().moe_route(x[i:i + 1], **kw) for i in range(5)]                          # a row alone == the row inside the block
        assert (np.array(mx.concatenate([o[0] for o in one])) == np.array(sel)).all()
        np.testing.assert_allclose(np.array(mx.concatenate([o[1] for o in one])), np.array(w), atol=1e-6)
        out[fast] = np.array(sel)
    assert (out[True] == out[False]).all()
