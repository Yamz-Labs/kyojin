"""rope_head_norm_sessions (batched decode: all sessions' rows in one call) == one rope_head_norm call per session (bitwise without the head norm)."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_swa_pool import MlxSwaPool  # noqa: E402


@pytest.mark.parametrize("norm,inverse,n_head", [(True, False, 4), (False, False, 1), (False, True, 4)])
@pytest.mark.parametrize("rows", [1, 3])
def test_sessions_equal_per_session(norm, inverse, n_head, rows):
    be = MlxSwaPool()
    N, hd, rd = 5, 128, 64
    starts = [0, 7, 130, 4095, 16000]
    x = mx.array(np.random.default_rng(2).standard_normal((N * rows, n_head * hd)).astype(np.float32)).astype(mx.float16)
    pos = mx.array([p + i for p in starts for i in range(rows)], dtype=mx.int32)
    kw = dict(n_head=n_head, head_dim=hd, rope_dim=rd, base=1e4, norm=norm, inverse=inverse)
    got = be.rope_head_norm_sessions(x, pos, sessions=N, rows=rows, **kw)
    ref = mx.concatenate([be.rope_head_norm(x[r * rows:(r + 1) * rows], pos[r * rows:(r + 1) * rows], **kw) for r in range(N)])
    assert got.shape == x.shape and got.dtype == x.dtype
    if norm:                                                    # the CPU rms_norm sums in a row-count dependent order: <= 1 fp16 ulp
        np.testing.assert_allclose(np.array(got.astype(mx.float32)), np.array(ref.astype(mx.float32)), rtol=1e-3, atol=1e-4)
    else:
        assert mx.array_equal(got, ref).item()


def test_batch_runner_uses_the_hook():
    """run_batch_mx takes the *_sessions hook for a positional block (no per-session loop)."""
    from kyojin_core.graph import batch
    src = open(batch.__file__).read()
    assert 'getattr(be, n.block + "_sessions", None)' in src
