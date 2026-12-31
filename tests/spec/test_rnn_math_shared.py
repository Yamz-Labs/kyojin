"""spec/heads/rnn_math.gru_step: one function, mlx and torch tables agree (fixed seed, no model)."""
import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mlx.core")

from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec.heads.rnn_math import gru_step  # noqa: E402


def test_gru_step_mlx_equals_torch():
    R = np.random.default_rng(1)
    r = 16
    st, j = R.standard_normal(r).astype(np.float32), R.standard_normal(3 * r).astype(np.float32)
    outs = []
    for k in ("mlx", "torch"):
        o = get_ops(k)
        s2, lat = gru_step(o, o.asarray(st), o.asarray(j), r)
        outs.append((o.to_numpy(s2), o.to_numpy(lat)))
    for a, b in zip(*outs):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    ref = np.tanh(j[r:2 * r]) + (1 / (1 + np.exp(-j[:r]))) * (st - np.tanh(j[r:2 * r]))
    np.testing.assert_allclose(outs[0][0], ref, rtol=1e-5, atol=1e-6)
