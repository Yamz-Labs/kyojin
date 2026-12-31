"""portable_tok_topk_core (ONE source: Metal via ext/mlx/gpu_port_glue, CUDA / HIP via ext.portable_tok_topk): the K best FINITE scores of each row, ties to the
lower key id, key ids ASCENDING, -1 tail when a row has fewer than K finite scores. Same expected output on every backend."""
import numpy as np
import pytest

CASES = [
    ("float32", 5000, 2048, 3),
    ("float16", 20000, 2048, 3),
    ("bfloat16", 3000, 2048, 2),
    ("float16", 1500, 1024, 3),
    ("float16", 2048, 2048, 2),
    ("float32", 777, 1, 2),
    ("float32", 6, 2, 1),
    ("float16", 7, 7, 1),
    ("float32", 65536, 2048, 2),
    ("bfloat16", 32768, 2048, 2),
    ("float16", 131072, 2048, 1),
    ("float32", 240000, 2048, 1),
    ("float16", 16385, 1, 8),
    ("bfloat16", 65537, 64, 8),
    ("float32", 7, 3, 2),                       # fewer than 8 keys, and k = 1..7 picks
    ("float16", 6, 5, 2),
    ("float32", 2060, 7, 8),
    ("float16", 300, 4, 3),
]


def _ref(a, k):
    out = np.full((a.shape[0], k), -1, np.int32)
    for r in range(a.shape[0]):
        fin = np.where(np.isfinite(a[r]))[0]
        o = fin[np.lexsort((fin, -a[r][fin].astype(np.float64)))][:k]
        out[r, :len(o)] = np.sort(o)
    return out


def _scores(dt, P, R):
    rng = np.random.default_rng(P)
    a = np.round(rng.standard_normal((R, P)).astype(np.float32) * 8) / 8          # many exact ties
    a[0, ::7] = -np.inf
    if R > 1:
        a[1, : max(0, P - 100)] = -np.inf                                              # fewer than K finite scores
    a[-1, 5] = np.inf
    return a


def _piles(P, R):
    """rows a sampled bound misleads: one value, a few values, one value above a pile, one value among keys that are never picked"""
    a = np.zeros((R, P), np.float32)
    a[1::4] = np.arange(P) % 3
    a[2::4, P // 2] = 1.0
    a[3::4, : P - 5000] = -np.inf
    return a


@pytest.mark.parametrize("P,k", [(20000, 2048), (200000, 2048), (250001, 1), (40000, 30000)])
def test_piles_of_equal_scores(P, k):
    a = _piles(P, 5)
    try:
        import mlx.core as mx
        from kyojin_core.ext.mlx import gpu_port_glue as G
        with mx.stream(mx.gpu):
            got = np.array(G.tok_topk(mx.array(a), k))
    except ImportError:
        torch = pytest.importorskip("torch")
        from kyojin_core.ext import portable_glue
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU + the built ext")
        got = portable_glue.try_portable_tok_topk(torch.from_numpy(a).cuda(), k).cpu().numpy()
    assert np.array_equal(got, _ref(a, k))


@pytest.mark.parametrize("dt,P,k,R", CASES)
def test_mlx_matches_contract(dt, P, k, R):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import gpu_port_glue as G
    m = mx.array(_scores(dt, P, R)).astype(getattr(mx, dt))
    want = _ref(np.array(m.astype(mx.float32)), k)
    assert np.array_equal(np.array(G.tok_topk(m, k)), want)


@pytest.mark.parametrize("dt,P,k,R", CASES)
def test_cuda_hip_matches_contract(dt, P, k, R):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU + the built ext")
    from kyojin_core.ext import portable_glue
    t = torch.from_numpy(_scores(dt, P, R)).cuda().to(getattr(torch, dt))
    got = portable_glue.try_portable_tok_topk(t, k)
    if got is None:
        pytest.skip("ext without portable_tok_topk")
    assert np.array_equal(got.cpu().numpy(), _ref(t.float().cpu().numpy(), k))


def test_mlx_two_same_shape_splitp_calls_one_eval_and_compile():
    """Two split-P calls of the SAME shape in one mx.eval and under mx.compile: no work-buffer aliasing / CSE between them."""
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx import gpu_port_glue as G
    R, P, k = 1, 32768, 64
    a = _scores("float32", P, R); b = np.ascontiguousarray(a[:, ::-1]); b[0, 11] = 7.5
    x1, x2 = mx.array(a), mx.array(b)
    w1, w2 = _ref(a, k), _ref(b, k)
    assert not np.array_equal(w1, w2)
    y1, y2 = G.tok_topk(x1, k), G.tok_topk(x2, k)
    mx.eval(y1, y2)
    assert np.array_equal(np.array(y1), w1) and np.array_equal(np.array(y2), w2)
    f = mx.compile(lambda u, v: (G.tok_topk(u, k), G.tok_topk(v, k)))
    for _ in range(2):
        c1, c2 = f(x1, x2); mx.eval(c1, c2)
        assert np.array_equal(np.array(c1), w1) and np.array_equal(np.array(c2), w2)
    s1, s2 = f(x1, x1); mx.eval(s1, s2)                              # identical inputs, same shape: both must still be right
    assert np.array_equal(np.array(s1), w1) and np.array_equal(np.array(s2), w1)
