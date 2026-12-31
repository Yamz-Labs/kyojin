"""hc / QSA / PLE graph blocks against a fake numpy-backed op table (no mlx, no torch)."""
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.engine.ngram_hash import ple_ids_np
from kyojin_core.graph import ple_block as PB, qsa_allow as QA, qsa_block as QB
from kyojin_core.graph.ops import _Shared


class NumpyOps(PB.ArrayPleOps, QB.ArrayQsaOps, _Shared):
    """the op table vocabulary on numpy: what the blocks call and nothing else"""
    xp, TRACES, array = np, True, staticmethod(np.asarray)

    def is_tensor(self, x): return isinstance(x, np.ndarray)
    def device_of(self, x): return None
    def capturing(self, x): return False
    def to(self, x, device): return x
    def own_copy(self, x): return x.copy()
    def cast(self, x, dtype): return x.astype(dtype)
    def arange(self, a, b, device=None, dtype=None): return np.arange(a, b, dtype=dtype or np.int32)
    def as_long(self, values, dev): return np.asarray(values, np.int32)
    def zeros(self, shape, dtype, ref=None): return np.zeros(shape, dtype)
    def falses(self, shape, like): return np.zeros(shape, bool)
    def where(self, c, a, b): return np.where(c, a, b)
    def clamp_min(self, x, v): return np.maximum(x, v)
    def ssum(self, x, axis=-1): return x.sum(axis, keepdims=True)
    def cummax(self, x, axis): return np.maximum.accumulate(x, axis=axis)
    def sigmoid(self, x): return 1 / (1 + np.exp(-x))
    def gather(self, x, idx, axis=0): return np.take(x, idx, axis)
    def take_along(self, x, idx, axis=-1): return np.take_along_axis(x, idx, axis)
    def top_any(self, x, k): return np.argsort(-x, axis=-1, kind="stable")[..., :k]
    def overwrite(self, bufs, rows): return [rows[r] for r in range(len(bufs))]
    def rms(self, x, eps): return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    def rope_at(self, x, positions, dims, base): return x
    rope_q = rope_at

    def put_along(self, x, idx, src, axis):
        out = x.copy()
        np.put_along_axis(out, idx, src, axis)
        return out

    def set_rows(self, buf, start, rows):
        out = buf.copy()
        out[start:start + len(rows)] = rows
        return out


OPS = NumpyOps()
PLE = dict(ngram_size=3, heads_per_ngram=2)
MULT, SIZES, OFFS = np.array([3, 5, 7]), np.array([11, 13, 17, 19]), np.array([0, 11, 24, 41])


def test_device_hash_matches_host_hash_with_eos():
    ctx, eos = 2, 1
    hist = np.array([[4, 1, 9, 6, 1, 8], [2, 3, 1, 1, 7, 5]])
    ids, tails = PB.hash_ids(OPS, hist[:, :ctx], hist[:, ctx:].astype(np.int32), eos=eos, mult=MULT, sizes=SIZES, offs=OFFS, **PLE)
    for s in range(2):
        ref = ple_ids_np(hist[s], 4, eos=eos, mult=MULT, sizes=SIZES, offs=OFFS, **PLE)
        np.testing.assert_array_equal(ids[s], ref)
    np.testing.assert_array_equal(tails, hist[:, -ctx:])


def test_ple_batch_equals_per_session():
    rng = np.random.default_rng(0)
    N, T, n, D = 3, 2, 2, 4
    r = lambda *s: rng.standard_normal(s).astype(np.float32)
    w = dict(key=r(5, n * D), value=r(5, D), norm_key=r(n, D), norm_query=r(n, D), norm_conv=r(n, D), conv1d=r(n * D, 1, 3))
    be = SimpleNamespace(linear=lambda x, weight: x @ weight)
    kw = dict(hc=n, eps=1e-6, eos_token_id=1, conv_k=3, **PLE, **w)
    x = r(N * T, n, D)
    states = [{} for _ in range(N)]
    be._ple_rows = {id(st): r(T, 5) for st in states}
    singles, ref_states = [], []
    for i, st in enumerate(states):
        s = {}
        be._ple_rows[id(s)] = be._ple_rows[id(st)]
        singles.append(PB.ple_ngram(be, OPS, x[i * T:(i + 1) * T], None, state=s, **kw))
        ref_states.append(s)
    out = PB.ple_ngram_batch(be, OPS, x, None, states=states, rows=T, **kw)
    np.testing.assert_allclose(out, np.concatenate(singles), rtol=1e-6)
    for st, s in zip(states, ref_states):
        np.testing.assert_allclose(st["conv"], s["conv"], rtol=1e-6)
    assert PB.ple_ngram_batch(be, OPS, x[:T], None, states=states[:1], rows=T, **kw) is None


def test_allow_mask_completed_blocks_and_partial_tail():
    # r=2, 3 completed blocks of which block 1 is selected; position 6 is in the partial block
    mask = QA.BlockRows(OPS, np.array([[1]]), np.array([7]), 3, 2, S=8).mask
    assert mask.tolist() == [[False, False, True, True, False, False, True, False]]


@pytest.mark.parametrize("T,k_sel", [(1, 2), (9, 3)])
def test_top_ids_segmented_is_global_top_k(monkeypatch, T, k_sel):
    monkeypatch.setattr(QA, "TOP_SEG", 4)
    rng = np.random.default_rng(1)
    qn, blk = rng.standard_normal((T, 2, 6)), rng.standard_normal((19, 6))
    cc = np.full((T, 1), 17)
    top = QA.top_ids(OPS, QA.block_scores(OPS, qn, blk, cc, 6), k_sel)
    best = np.argsort(-QA.block_scores(OPS, qn, blk, cc, 6), axis=1)[:, :k_sel]
    np.testing.assert_array_equal(np.sort(top, 1), np.sort(best, 1))


def test_growing_indexer_is_chunk_invariant():
    rng = np.random.default_rng(2)
    D, n_head, hd = 6, 2, 4
    qk = rng.standard_normal((D, (n_head + 1) * hd)).astype(np.float32)
    x = rng.standard_normal((10, D)).astype(np.float32)
    be = SimpleNamespace(linear=lambda v, weight: v @ weight)
    kw = dict(n_head=n_head, head_dim=hd, budget=100, compress_ratio=4, rope_dim=2, rope_base=1e4, eps=1e-6, qk=qk,
              q_norm=np.zeros((n_head, hd), np.float32), k_norm=np.zeros(hd, np.float32))
    whole, split = {}, {}
    assert QB.qsa_indexer(be, OPS, x, np.arange(10), state=whole, **kw) is None
    for a, b in ((0, 3), (3, 7), (7, 10)):
        QB.qsa_indexer(be, OPS, x[a:b], np.arange(a, b), state=split, **kw)
    assert split["n"] == whole["n"] == 10
    np.testing.assert_allclose(split["blk_k"], whole["blk_k"], rtol=1e-6)
    np.testing.assert_allclose(split["tail_k"][:10 % 4], whole["tail_k"][:10 % 4], rtol=1e-6)            # the open block's rows; older slots are never read
