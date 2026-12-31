"""PLE rows on the device (pipelined decode): raw-block decode == ggml_dequant, device n-gram hash + tail == the host reference (incl. eos resets), host tail flush."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_hc_qsa_ple import FixedPleState, KEEP_ROWS, ple_feed, ple_rows_dev  # noqa: E402
from kyojin_core.engine.ngram_hash import ple_advance  # noqa: E402
from kyojin_core.weights import ggml_dequant as GD  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxGgufRowTable  # noqa: E402

BLK = {"q5_0": 22, "q4_0": 18, "q8_0": 34}


def _table(fmt, n_rows, dim, seed=0):
    rng = np.random.default_rng(seed)
    nb = dim // 32
    raw = rng.integers(0, 256, size=(n_rows, nb, BLK[fmt]), dtype=np.uint8)
    d = (rng.standard_normal((n_rows, nb)) * 0.05).astype(np.float16)
    raw[..., 0:2] = d.view(np.uint8).reshape(n_rows, nb, 2)
    raw = raw.reshape(n_rows, nb * BLK[fmt])
    t = object.__new__(MlxGgufRowTable)
    t.fmt, t.n_rows, t.dim, t.row_bytes, t._raw_dev, t._rt = fmt, n_rows, dim, raw.shape[1], mx.array(raw), None
    t._ref = lambda ids: np.asarray(GD.dequant(fmt.upper(), raw[np.asarray(ids).reshape(-1)], dim), dtype=np.float32).reshape(*np.shape(ids), dim)
    t.rows = lambda ids: mx.array(t._ref(np.asarray(ids)))             # the host read (ple_feed takes table.rows)
    return t


@pytest.mark.parametrize("fmt", ["q5_0", "q4_0", "q8_0"])
def test_take_raw_matches_ggml_dequant(fmt):
    t = _table(fmt, 50, 64)
    ids = np.array([[0, 7, 49], [3, 3, 21]])
    got = np.asarray(t.take_raw(mx.array(ids)))
    assert np.array_equal(got, t._ref(ids))


def test_ple_rows_dev_matches_host_and_flushes():
    ngram, heads, eos, dim = 3, 2, 5, 32
    V = 997
    tab = _table("q5_0", 4 * V + 16, dim, seed=1)
    mult = np.array([0x9E3779B1, 0x85EBCA6B, 0xC2B2AE35], dtype=np.int64) * 1000003
    sizes = np.array([V, V + 2, V + 4, V + 6], dtype=np.int64)
    offs = np.array([0, V, 2 * V + 3, 3 * V + 9], dtype=np.int64)
    kw = dict(table=tab, ngram_size=ngram, heads_per_ngram=heads, eos=eos)
    hp = dict(ngram_size=ngram, heads_per_ngram=heads, eos=eos, mult=mult, sizes=sizes, offs=offs)
    a, b = FixedPleState(), FixedPleState()
    b.dev_init(ngram, eos)
    rng = np.random.default_rng(3)
    prefix = [int(x) for x in rng.integers(0, 40, 6)]
    for st in (a, b):
        ple_feed([[(st, tab, ple_advance(st, prefix, hp)[0])]])
    toks = [int(x) for x in rng.integers(0, 12, 14)]
    toks[3] = toks[8] = eos                                            # n-gram resets
    b.dev_begin()
    for t in toks:
        want = np.asarray(ple_feed([[(a, tab, ple_advance(a, [t], hp)[0])]])[0])
        got = np.asarray(ple_rows_dev([b], mx.array([t], dtype=mx.int32), mult=mx.array(mult), sizes=mx.array(sizes), offs=mx.array(offs), **kw)).reshape(1, -1)
        b.dev_launched()
        assert np.array_equal(got, want)
    assert b._ahead == len(toks)
    assert np.array_equal(b["toks"], a["toks"]) and b["ntok"] == a["ntok"] and b._ahead == 0     # reading the host tail flushes the device one
    assert len(b["toks"]) == ngram
