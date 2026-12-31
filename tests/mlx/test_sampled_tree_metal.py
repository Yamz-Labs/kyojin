# SPDX-License-Identifier: MIT
"""The sampled rows of a draft tree on Metal: the Gumbel kernel's token never looks at the drafts, so each row is one plain draw of its own law."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.ext.mlx import gumbel_sample as G  # noqa: E402
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402
from tests.spec.test_rejection_sampling import check_dist  # noqa: E402

T, V, N = 16, 9000, 4000
MUSE = Sampling(temperature=1.0, top_p=0.95, top_k=4)


@pytest.fixture(autouse=True)
def _gpu():
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    mx.set_default_device(mx.gpu)


def _logits():
    x = np.random.default_rng(0).normal(size=(T, V)).astype(np.float32) * 2
    x[1] = x[0]                                                            # two rows of one law: their draws must still be independent
    return x


def test_the_drafts_do_not_change_the_draw():
    x, keys = mx.array(_logits()), np.random.default_rng(1).integers(0, 2 ** 32, size=(T, 6), dtype=np.uint32)
    a = G.reject(x, [0] * T, MUSE, keys)[:, 1].tolist()
    assert a == G.reject(x, a, MUSE, keys)[:, 1].tolist() == G.reject(x, list(range(T)), MUSE, keys)[:, 1].tolist()


def test_every_row_is_a_plain_draw_on_the_device(monkeypatch):
    def host(*a):
        raise AssertionError("a row was drawn on the host")
    monkeypatch.setattr(S, "sample_np", host)
    x, pk = _logits(), S.make_pick(MUSE)
    pk.krng = np.random.default_rng(2)
    lg, got = mx.array(x), []

    def rows():
        r = S.target_row(lg, [0] * (T - 1), pk)
        pk.took(T)
        return r
    for _ in range(N // 200):
        part = mx.stack([rows() for _ in range(200)])
        got.append(np.array(part))
    got = torch.as_tensor(np.concatenate(got).astype(np.int64))
    P = S.target_probs(torch.as_tensor(x), MUSE).double()
    P = P / P.sum(-1, keepdim=True)
    for r in (0, 7, T - 1):
        check_dist(torch.bincount(got[:, r], minlength=V), P[r], f"row {r}")
    ids = torch.nonzero(P[0]).reshape(-1)
    joint = torch.stack([((got[:, 0] == a) & (got[:, 1] == b)).sum() for a in ids for b in ids])
    assert int(joint.sum()) == N
    check_dist(joint, torch.outer(P[0][ids], P[0][ids]).reshape(-1), "two rows")
