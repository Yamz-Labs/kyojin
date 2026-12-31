"""ple_peek_ids gives exactly the ids ple_feed reads next, without advancing the PLE state."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from kyojin_core.backends.mlx_hc_qsa_ple import ple_feed  # noqa: E402
from kyojin_core.engine.ngram_hash import ple_advance, ple_peek_ids  # noqa: E402


class _Table:
    def __init__(self):
        self.read = []

    def rows(self, ids):
        import mlx.core as mx
        self.read.append(np.array(ids))
        return mx.zeros((len(ids), 4))


def _cfg():
    return dict(ngram_size=3, heads_per_ngram=2, eos=0, mult=np.array([7, 11, 13], dtype=np.int64),
                sizes=np.array([101, 103, 107, 109], dtype=np.int64), offs=np.array([0, 101, 204, 311], dtype=np.int64))


def test_prefetch_ids_match_the_read_and_do_not_advance_state():
    rng = np.random.default_rng(0)
    toks = rng.integers(1, 500, size=40)
    t, st = _Table(), {}
    a, b, c = toks[:16], toks[16:32], toks[32:]
    pa, pb = ple_peek_ids(st, [a, b], _cfg())                             # b: the chunk after `a`, before `a` ran
    assert "toks" not in st and "ntok" not in st
    ple_feed([[(st, t, ple_advance(st, a, _cfg())[0])]])
    ple_feed([[(st, t, ple_advance(st, b, _cfg())[0])]])
    assert np.array_equal(pa, t.read[0]) and np.array_equal(pb, t.read[1])
    pc = ple_peek_ids(st, [c], _cfg())[0]                                 # own tail, state advanced
    ple_feed([[(st, t, ple_advance(st, c, _cfg())[0])]])
    assert np.array_equal(pc, t.read[2])


def test_a_round_of_lanes_reads_what_each_lane_prefetched():
    """two lanes on one table, different row counts: one request per lane, exactly the ids its read-ahead asked for; the rows come back in lane order"""
    import mlx.core as mx
    t, sts, toks = _Table(), [{}, {}], [[5, 9], [7, 2, 4]]
    t.rows = lambda ids: (t.read.append(np.array(ids)), mx.array(np.repeat(np.asarray(ids, np.float32)[:, None], 4, 1)))[1]
    want = [ple_peek_ids(st, [tk], _cfg())[0] for st, tk in zip(sts, toks)]
    got = ple_feed([[(st, t, ple_advance(st, tk, _cfg())[0])] for st, tk in zip(sts, toks)])
    assert len(t.read) == 2 and all(np.array_equal(a, b) for a, b in zip(t.read, want))
    for g, ids, tk in zip(got, want, toks):
        assert np.array_equal(np.asarray(g), np.repeat(ids.astype(np.float32)[:, None], 4, 1).reshape(len(tk), -1))
