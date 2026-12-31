"""MLX sibling merge keeps one copy: dense members become row views of the concatenation, under every name that held them, bit-equal."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_linear_merge import _share  # noqa: E402


class _Weights:
    def __init__(self, cache):
        self.cache = cache


def test_members_become_views_of_the_concatenation():
    a = mx.random.normal((512, 256)).astype(mx.bfloat16)
    b = mx.random.normal((128, 256)).astype(mx.bfloat16)
    mx.eval(a, b)
    W = _Weights({"a": a, "a.alias": a, "b": b})
    cat = mx.concatenate([a, b], 0)
    mx.eval(cat)
    share = _share(W)
    before = mx.get_active_memory()
    views = share(cat, [512, 128], [a, b])
    assert mx.get_active_memory() <= before
    assert W.cache["a"] is views[0] and W.cache["a.alias"] is views[0] and W.cache["b"] is views[1]
    same = mx.array_equal(views[0], a).item() and mx.array_equal(views[1], b).item()      # no array inside an assert: pytest holds its operands
    assert same
    held = mx.get_active_memory()
    del a, b
    mx.synchronize()                                                    # a finished command buffer lets its inputs go
    assert held - mx.get_active_memory() >= (512 + 128) * 256 * 2       # the originals are gone, the concatenation stays


def test_a_weight_the_cache_does_not_hold_keeps_the_originals():
    a, b = mx.zeros((8, 4)), mx.zeros((8, 4))
    assert _share(_Weights({"a": a}))(mx.concatenate([a, b]), [8, 8], [a, b]) is None
    assert _share(lambda n: None) is None
