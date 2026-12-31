"""ext/mlx/idx_score.score_post: the one indexer score epilogue (token keys fp32 weights / ratio-pooled keys half weights) is bit-identical to a sequential
mx reference of sum_h relu(M) * w with the per-row visible-key mask, for both accumulator starts and tile offsets."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import idx_score as IS  # noqa: E402


def _ref(m, w, lim, n0, H, W, zinit):
    rows = w.shape[0]
    mm = m.reshape(rows, H, W).astype(mx.float32)
    wf = w.astype(mx.float32)
    acc = mx.zeros((rows, W), dtype=mx.float32) if zinit else None
    for h in range(H):
        p = mx.maximum(mm[:, h], 0.0) * wf[:, h, None]
        acc = p if acc is None else acc + p
    vis = (mx.arange(W, dtype=mx.int32)[None, :] + n0) < lim[:, None]
    return mx.where(vis, acc, -mx.inf)


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernel")
@pytest.mark.parametrize("H,W,rows,wdt,zinit,n0", [(8, 1000, 5, mx.float32, False, 0), (32, 700, 9, mx.float16, True, 128), (32, 4096, 4, mx.float16, True, 0), (4, 33, 3, mx.float32, False, 7)])
def test_score_post_bit_identical(H, W, rows, wdt, zinit, n0):
    mx.random.seed(H * W)
    m = mx.random.normal((rows * H, W)).astype(mx.float16)
    w = (mx.random.normal((rows, H)) * 0.3).astype(wdt)
    lim = (mx.arange(rows, dtype=mx.int32) * 97 + W // 2).astype(mx.int32)
    got = IS.score_post(m, w, lim, n0, H, W, zinit=zinit)
    ref = _ref(m, w, lim, n0, H, W, zinit)
    mx.eval(got, ref)
    assert np.array_equal(np.array(got).view(np.uint32), np.array(ref).view(np.uint32))
    assert np.array_equal(np.array(IS.causal_lim(10, 4, 3, 5)), (10 + 3 + 1 + np.arange(5)) // 4)


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernel")
def test_score_post_builds_one_kernel_for_every_key_count(monkeypatch):
    """the key count is a new number at every sequence length: as a template constant each one built a kernel (~40 ms of Metal compile)"""
    from kyojin_core.ext.mlx import gpu_port_glue as G
    real, seen = G.get_kernel, set()

    def spy(op):
        kernel = real(op)

        def call(**kw):
            seen.add((op, tuple((n, str(v)) for n, v in kw["template"])))
            return kernel(**kw)
        return call

    monkeypatch.setattr(G, "get_kernel", spy)
    mx.random.seed(5)
    H, rows = 4, 3
    for W in (33, 511, 512, 513, 4097):
        m = mx.random.normal((rows * H, W)).astype(mx.float16)
        w = mx.random.normal((rows, H))
        lim = mx.array([W // 2, W - 1, W + 9], dtype=mx.int32)
        got, ref = IS.score_post(m, w, lim, 2, H, W), _ref(m, w, lim, 2, H, W, False)
        mx.eval(got, ref)
        assert np.array_equal(np.array(got).view(np.uint32), np.array(ref).view(np.uint32))
    assert len(seen) == 1, sorted(seen)


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="Metal kernel")
def test_block_budget_does_not_change_scores():
    """matmul + shared epilogue over row blocks of 96 / 32 / 4 rows (what a bigger block budget changes): the same bits"""
    mx.random.seed(3)
    T, Tc, H = 96, 9000, 32
    q = mx.random.normal((T * H, 128)).astype(mx.float16)
    kT = mx.random.normal((Tc, 128)).astype(mx.float16).T
    w = (mx.random.normal((T, H)) * 0.1).astype(mx.float16)
    lim = IS.causal_lim(Tc * 4 - T, 4, 0, T)
    outs = []
    for bt in (96, 32, 4):
        blocks = []
        for r0 in range(0, T, bt):
            m = q[r0 * H:(r0 + bt) * H] @ kT
            blocks.append(IS.score_post(m, w[r0:r0 + bt], lim[r0:r0 + bt], 0, H, Tc, zinit=True))
        outs.append(mx.concatenate(blocks, 0))
    mx.eval(outs)
    for o in outs[1:]:
        assert np.array_equal(np.array(outs[0]).view(np.uint32), np.array(o).view(np.uint32))
    assert IS.block_elems() == 1 << 29
