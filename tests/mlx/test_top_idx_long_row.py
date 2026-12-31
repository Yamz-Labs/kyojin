"""MlxOps.top_idx on a long float row runs the top-k kernel: same indices in the same order as the full argsort (ties -> lowest index), traced or not."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernels")
from kyojin_core.backends import mlx_graph_ops as MG  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402


def _ref(x, k):
    return np.array(mx.argsort(-x, axis=-1)[..., :k])


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("shape", [(1, MG.TOPK_KERNEL_MIN), (15, 40000), (2, 60, 70001), (130, 20000)])
@pytest.mark.parametrize("kind", ["random", "ties", "neg_inf"])
def test_long_rows_match_argsort(dtype, shape, kind):
    rng = np.random.default_rng(7)
    a = rng.standard_normal(shape).astype(np.float32)
    if kind == "ties":
        a = np.round(a * 2) / 2
        a[..., ::3] *= 0.0                                  # zeros of both signs
    elif kind == "neg_inf":
        a[..., 5:] = -np.inf                                # fewer finite scores than k
    x = mx.array(a).astype(dtype)
    got = get_ops("mlx").top_idx(x, 16)
    assert got.shape == (*shape[:-1], 16)
    np.testing.assert_array_equal(np.array(got), _ref(x, 16))


def test_compiled_pass_matches_argsort():
    x = mx.random.normal((2, 15, 50000), key=mx.random.key(3))
    y = mx.random.normal((2, 15, 50000), key=mx.random.key(4))
    fn = mx.compile(lambda v: get_ops("mlx").top_idx(v, 16))
    for v in (x, y):                                        # traced once, replayed on other scores
        np.testing.assert_array_equal(np.array(fn(v)), _ref(v, 16))
