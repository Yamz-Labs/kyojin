"""the fused scores of a prompt slice (ext/mlx/idx_score.slice_scores) == the matmul + score_post pair, bit for bit: a ragged last group of rows, a tail of keys."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_score as IS  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available() or not IS._nax(), reason="needs the matrix unit")


@pytest.fixture(autouse=True)
def _gpu():
    mx.set_default_device(mx.gpu)                    # the suite may run on the CPU device (tests/conftest.py puts it back)


@pytest.mark.parametrize("T,N,H,D", [(33, 1000, 4, 128), (512, 4096, 4, 128), (100, 5003, 8, 64), (40, 700, 32, 128), (128, 1025, 1, 96)])
def test_slice_scores_are_the_matmul_ones(monkeypatch, T, N, H, D):
    mx.random.seed(T)
    q, w, keys = mx.random.normal((T, H, D)), mx.random.normal((T, H)), mx.random.normal((N, D)).astype(mx.float16)
    lens = mx.arange(N - T, N) + 1
    for W in (N, N - 40):
        assert IS._slice_takes(q, w, keys, "dense", W)
        got = IS.score_rows(q, w, keys, lens, W)
        with monkeypatch.context() as m:
            m.setattr(IS, "_slice_takes", lambda *a: False)
            want = IS.score_rows(q, w, keys, lens, W)
        assert mx.array_equal(got, want).item()


@pytest.mark.parametrize("layout", ["dense", "trans"])
@pytest.mark.parametrize("H,D", [(4, 128), (32, 128), (8, 64), (1, 96)])
def test_a_step_of_few_rows_scores_like_the_matmul(monkeypatch, layout, H, D):
    """1 to 8 rows over the first W keys of a longer buffer, stored by key or by width: the scores of the pair of launches, within the last bit of a product"""
    mx.random.seed(H)
    keys = (mx.random.normal((5003, D)) * 0.1).astype(mx.float16)
    stored = mx.contiguous(keys.T) if layout == "trans" else keys
    for T in (1, 2, 3, 8):
        q, w = mx.random.normal((T, H, D)), mx.random.uniform(shape=(T, H))
        for W in (130, 1000, 4097, 5003):
            lens = mx.maximum(W - mx.arange(T) * 3, 1)
            assert IS._slice_takes(q, w, stored, layout, W)
            got = IS.score_rows(q, w, stored, lens, W, layout=layout)
            with monkeypatch.context() as m:
                m.setattr(IS, "_slice_takes", lambda *a: False)
                want = IS.score_rows(q, w, stored, lens, W, layout=layout)
            assert got.shape == want.shape == (T, W) and mx.array_equal(mx.isinf(got), mx.isinf(want)).item()
            seen = ~mx.isinf(want)
            assert mx.max(mx.where(seen, mx.abs(got - want), 0)).item() <= 2e-3 * mx.max(mx.where(seen, mx.abs(want), 0)).item()


def test_rows_between_a_step_and_a_prompt_keep_the_matmul():
    q, w, keys = mx.zeros((16, 4, 128)), mx.zeros((16, 4)), mx.zeros((1000, 128), dtype=mx.float16)
    assert not IS._slice_takes(q, w, keys, "dense", 1000) and not IS._slice_takes(q, w, keys.T, "trans", 1000)


def test_a_width_past_the_threadgroup_memory_keeps_the_matmul():
    q, w, keys = mx.zeros((32, 1, 256)), mx.zeros((32, 1)), mx.zeros((256, 256), dtype=mx.float16)
    assert not IS._slice_takes(q, w, keys, "dense", 256) and IS.score_rows(q, w, keys, mx.arange(32), 256).shape == (32, 256)
