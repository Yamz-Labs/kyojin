"""The mlx law now lives in spec/sampler.target_probs (one law for torch / numpy / mlx rows): bit for bit the frozen old picker
(tests/mlx/old_mx_pick.py) on probabilities, ambiguity flags and seeded draws, with and without the flag hook."""
import itertools
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
sys.path.insert(0, os.path.dirname(__file__))
from kyojin_core.server.api import Sampling  # noqa: E402
from kyojin_core.spec import sampler as S  # noqa: E402

import old_mx_pick as OLD  # noqa: E402

VOCABS = (7, 300, 1500, 5000)
LAWS = [dict(temperature=t, top_k=k, top_p=p, min_p=m) for t, k, p, m in itertools.product((0.4, 1.0, 1.7), (0, 5), (None, 0.7, 0.95), (0.0, 0.05))]


def _logits(V, seed):
    r = np.random.default_rng(seed)
    x = (r.standard_normal(V) * 2).astype(np.float32)
    if seed % 5 == 0:
        x[: min(4, V)] = x[0]                                  # ties at the top
    return x


def _sp(law, seed=None):
    return Sampling(law["temperature"], top_k=law["top_k"], top_p=law["top_p"], min_p=law["min_p"], seed=seed)


@pytest.mark.parametrize("V", VOCABS)
def test_law_and_flags_are_bit_equal(V):
    for i, law in enumerate(LAWS):
        sp, x = _sp(law), mx.array(_logits(V, i))
        for exact in (True, False):
            old_p, old_a = OLD._probs(x, sp, exact=exact)
            acc = [mx.array(False)]
            new_p = S.target_probs(x, sp, lambda a: acc.__setitem__(0, acc[0] | a), exact)
            assert np.array_equal(np.array(old_p), np.array(new_p)) and bool(old_a.item()) == bool(acc[0].item())
        assert np.array_equal(np.array(S.target_probs(x, sp)), np.array(OLD._probs(x, sp)[0]))   # no hook: same probabilities


@pytest.mark.parametrize("V", VOCABS)
def test_seeded_draws_are_bit_equal(monkeypatch, V):
    monkeypatch.setattr(OLD, "_gpu_gumbel", lambda sp: False)
    monkeypatch.setattr(S, "_gpu_gumbel", lambda sp: False)    # the seeded numpy-aligned stream (the Gumbel kernel serves unseeded rows only)
    laws = LAWS[::2] if V > 300 else LAWS
    for n in range(210 // len(laws) + 1):
        for i, law in enumerate(laws):
            seed = 1000 * n + i
            x = mx.array(_logits(V, seed))
            a, b = OLD.mx_pick(_sp(law, seed)), S.make_pick(_sp(law, seed))
            ta, tb = [a(x) for _ in range(3)], [b(x) for _ in range(3)]
            assert ta == tb and a.host == b.host and a.rng.random() == b.rng.random()
