"""graph/weight_cache: one derived copy per weight, the same rule on every array library (values, one computation, version, exact 16-bit cast)."""
import numpy as np
import pytest

from kyojin_core.graph import weight_cache as WC
from kyojin_core.graph.ops import get_ops

LIBS = ["torch", "mlx"]


def _lib(name):
    pytest.importorskip("mlx.core" if name == "mlx" else name)
    return get_ops(name)


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _weight(o, name, dtype="bfloat16", n=64):
    a = np.random.default_rng(0).standard_normal((n,)).astype(np.float32)
    return o.cast(o.put(a, _device()) if name == "torch" else o.put(a), dtype)


@pytest.mark.parametrize("lib", LIBS)
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("stored_add", [False, True])
def test_value_once_and_offset(lib, dtype, stored_add):
    o = _lib(lib)
    w, cache = _weight(o, lib), {}
    got = WC.cast_weight(o, cache, w, dtype, 1.0, stored_add=stored_add)
    want = o.cast(w + 1.0, dtype) if stored_add else o.cast(w, dtype) + 1.0
    assert got.dtype == want.dtype and np.array_equal(np.array(o.host(got)), np.array(o.host(want)))
    assert WC.cast_weight(o, cache, w, dtype, 1.0, stored_add=stored_add) is got and len(cache) == 1
    assert WC.cast_weight(o, cache, w, dtype, 0.5, stored_add=stored_add) is not got and len(cache) == 2
    assert WC.cast_weight(o, cache, w, w.dtype) is w and len(cache) == 2


def test_exact_cast_is_remembered_both_ways():
    torch = pytest.importorskip("torch")
    dev, cache = _device(), {}
    good, bad = torch.ones(4, 8, device=dev) * 0.5, torch.full((4, 8), 1.0 + 2.0 ** -20, device=dev)
    a = WC.w16_exact(cache, good, torch.float16)
    assert a.dtype == torch.float16 and WC.w16_exact(cache, good, torch.float16) is a
    assert WC.w16_exact(cache, bad, torch.float16) is None and len(cache) == 2
    bad.fill_(0.25)                                                 # an in-place write is another weight
    assert WC.w16_exact(cache, bad, torch.float16) is not None


def test_nothing_is_kept_inside_a_capture(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(WC, "_capturing", lambda w: True)
    cache, w = {}, torch.randn(8, 8, dtype=torch.float16)
    assert torch.equal(WC.cast_weight(get_ops("torch"), cache, w, "float32", 1.0), w.float() + 1.0) and not cache
    assert WC.w16_exact(cache, w.float(), torch.float16) is None and not cache


def test_derived_of_several_weights_follows_each_of_them():
    """a copy made from (a, b) is remade when any source is freed, rewritten in place or replaced"""
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.graph.weight_cache import derived, joined
    cache, made = {}, []
    a, b = torch.ones(2, 4), torch.zeros(3, 4)

    def get():
        return derived(cache, (a, b), "t", lambda: made.append(1) or torch.cat([a, b]))
    assert get() is get() and len(made) == 1
    b.add_(1)
    assert torch.equal(get()[2:], b) and len(made) == 2
    (refs, _), = [v for v in cache.values() if v[1] is get()]
    assert len(refs) == 2
    b = torch.full((3, 4), 5.0)                                  # the old b is freed: its entry is dead even if the address comes back
    assert any(r() is None for r in refs)
    assert torch.equal(get()[2:], b)
    o = get_ops("torch")
    assert joined(o, cache, a, b) is joined(o, cache, a, b) and torch.equal(joined(o, cache, a, b), torch.cat([a, b]))
