"""pf_pool_lazy (default on): lazy on-grid check == checked append, bit for bit, with 1/chunk-count host syncs."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import fp4pack, fp4pool as P  # noqa: E402


def _run(monkeypatch, lazy, off_grid_at=None, cls="PoolSlots", flag="LAZY_POOL"):
    monkeypatch.setattr(P, flag, lazy)
    mx.random.seed(0)
    n = {"b": 0}
    orig = mx.array.__bool__
    monkeypatch.setattr(mx.array, "__bool__", lambda self: (n.__setitem__("b", n["b"] + 1), orig(self))[1])
    blk, e4 = (16, True) if cls == "PoolSlots" else (32, False)
    s = getattr(P, cls)([None] * 2)
    for k in range(6):
        for l in range(2):
            x = (mx.random.normal((1, 64, 128)) * 3).astype(mx.float16)
            if k != off_grid_at or l:
                x = fp4pack.unpack(*fp4pack.pack(x, blk, e4), blk, e4, mx.float16)
            s.append_rows(l, x)
    return [mx.array(s[l]) for l in range(2)], n["b"]


@pytest.mark.parametrize("cls,flag", [("PoolSlots", "LAZY_POOL"), ("KeySlots", "LAZY_KEYS")])
@pytest.mark.parametrize("off", [None, 3])
def test_lazy_matches_checked(monkeypatch, off, cls, flag):
    a, sa = _run(monkeypatch, False, off, cls, flag)
    b, sb = _run(monkeypatch, True, off, cls, flag)
    for x, y in zip(a, b):
        assert x.shape == y.shape and x.dtype == y.dtype and mx.array_equal(x, y).item()
    assert sb < sa
    print(cls, off, "syncs checked/lazy", sa, sb)


def test_default_on():
    assert P.LAZY_POOL and P.LAZY_KEYS
