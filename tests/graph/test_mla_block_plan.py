"""graph/mla_block plan helpers (pure Python, CPU): window base, topk padding, trivial index, verify flags, compressor slot plan."""
from types import SimpleNamespace as NS

import pytest

from kyojin_core.graph.mla_block import compress_chunk_plan, pad_count, trivial_index, verify_flags, window_base


def test_window_base():
    assert window_base(0, 128) == 0 and window_base(100, 128) == 0 and window_base(300, 128) == 173
    assert window_base(300, 128, True) == 300


def test_pad_count():
    assert pad_count(5, 8, 16) == 3 and pad_count(8, 8, 16) == 0 and pad_count(5, 32, 16) == 0


def test_trivial_index():
    assert trivial_index(4, 8, False, 0, False, False)
    assert not trivial_index(0, 8, False, 0, False, False) and not trivial_index(9, 8, False, 0, False, False)
    assert not trivial_index(6, 8, True, 4, False, False) and trivial_index(4, 8, True, 4, False, False)
    assert not trivial_index(4, 8, False, 0, True, True) and trivial_index(4, 8, False, 0, True, False)


def _cache(lv=False, light_p0=None):
    c = NS(_light_verify=lv, _verify_light_p0=light_p0, _verify_p0=7, _verify_M=7, _rewound_snap_id=3, log=[])
    c.record_light_verify = lambda *a: c.log.append(("rec",) + a)
    c.clear_light_verify = lambda: c.log.append("clr")
    return c


def test_verify_flags():
    c = _cache(); verify_flags(c, 1, 10, 4, 1)
    assert (c._verify_p0, c._verify_M) == (7, 7)                       # other layers untouched
    verify_flags(c, 0, 10, 4, 1)
    assert (c._verify_p0, c._verify_M, c._rewound_snap_id) == (10, 4, None) and not c.log
    verify_flags(c, 0, 10, 1, 1)
    assert (c._verify_p0, c._verify_M) == (None, 0)
    c = _cache(lv=True); verify_flags(c, 0, 10, 1, 2)
    assert c.log == [("rec", 10, 1, 2)] and c._light_verify is False and c._verify_M == 1
    c = _cache(lv=True); verify_flags(c, 0, 10, 20, 1)
    assert c.log == ["clr"] and c._light_verify is False
    c = _cache(light_p0=5); verify_flags(c, 0, 10, 1, 1)
    assert c.log == ["clr"]


@pytest.mark.parametrize("lv,seqlen", [(False, 1), (False, 12), (True, 12)])
def test_a_pass_of_any_size_forgets_the_last_rewind(lv, seqlen):
    """the note is the id() of a snapshot: kept past a pass, a later snapshot at that address would be taken as already rewound"""
    c = _cache(lv=lv); verify_flags(c, 0, 10, seqlen, 1)
    assert c._rewound_snap_id is None


@pytest.mark.parametrize("start,seqlen,ratio", [(0, 5, 4), (3, 1, 4), (3, 9, 4), (6, 20, 8), (5, 2, 4), (8, 7, 4)])
def test_compress_chunk_plan_covers_rows(start, seqlen, ratio):
    p = compress_chunk_plan(start, seqlen, ratio)
    assert p["take"] + p["n_full"] * ratio + p["tail"] == seqlen
    assert p["closes"] == (p["slot0"] > 0 and p["slot0"] + p["take"] == ratio)
    assert 0 <= p["tail"] < ratio
    if p["slot0"] == 0:
        assert p["take"] == 0


def _compress_ref(kv, sc, ratio):
    import numpy as np
    n = kv.shape[1] // ratio
    k, s = kv[:, :n * ratio].reshape(kv.shape[0], n, ratio, -1), sc[:, :n * ratio].reshape(kv.shape[0], n, ratio, -1)
    p = np.exp(s - s.max(2, keepdims=True))
    return (k * p / p.sum(2, keepdims=True)).sum(2)


@pytest.mark.parametrize("fw", ["torch", "mlx"])
@pytest.mark.parametrize("chunks", [(13,), (4, 4, 4), (3, 7, 1, 9), (2, 2, 2, 5), (9, 1, 1, 1, 6)])
def test_compress_chunk_matches_whole_sequence(fw, chunks):
    import numpy as np
    from kyojin_core.graph.mla_block import compress_chunk
    from kyojin_core.graph.ops import get_ops
    if fw == "mlx":
        pytest.importorskip("mlx.core")
    if fw == "torch":
        pytest.importorskip("torch")
    o, ratio, D = get_ops(fw), 4, 5
    g = np.random.default_rng(1)
    tot = sum(chunks)
    kv, sc = g.normal(size=(1, tot, D)).astype(np.float32), g.normal(size=(1, tot, D)).astype(np.float32)
    ref = _compress_ref(kv, sc, ratio)
    init = lambda: (o.asarray(np.zeros((1, ratio, D), np.float32)), o.asarray(np.full((1, ratio, D), -np.inf, np.float32)))
    sk = ss = None
    outs, pos = [], 0
    for c in chunks:
        p, sk, ss = compress_chunk(o, sk, ss, o.asarray(kv[:, pos:pos + c]), o.asarray(sc[:, pos:pos + c]), pos, ratio, init)
        if p is not None:
            outs.append(o.to_numpy(p))
        pos += c
    got = np.concatenate(outs, 1) if outs else np.zeros((1, 0, D))
    assert got.shape == ref.shape
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_short_and_trivial_index():
    from kyojin_core.graph.mla_block import short_index, trivial_index
    assert short_index(0, 4, False, 0, False, False) and not trivial_index(0, 4, False, 0, False, False)
    assert trivial_index(4, 4, False, 0, False, False) and not trivial_index(5, 4, False, 0, False, False)
    assert not trivial_index(4, 4, True, 3, False, False) and trivial_index(3, 4, True, 3, False, False)
    assert not trivial_index(2, 4, False, 0, True, True) and trivial_index(2, 4, False, 0, True, False)


def test_slice_rows():
    import numpy as np
    from kyojin_core.graph.mla_block import slice_rows
    a, b = np.arange(12).reshape(1, 6, 2), np.arange(6).reshape(1, 6, 1)
    assert slice_rows(None, 1, 3) is None
    assert slice_rows(a, 1, 3).shape == (1, 2, 2)
    x, y = slice_rows((a, b), 2, 5)
    assert x.shape == (1, 3, 2) and y[0, 0, 0] == 2


def test_decode_and_fused_predicates():
    from kyojin_core.graph.mla_block import decode_index_ok, fused_decode_ok, pooled_idx_ok
    ok = dict(batch=1, enabled=True, n_heads=32, head_dim=128, n=5, half=True, gpu=True)
    assert decode_index_ok(seqlen=1, is_cand_src=True, block_size=8, **ok)
    assert not decode_index_ok(seqlen=1, is_cand_src=True, block_size=4, **ok)
    assert decode_index_ok(seqlen=4, is_cand_src=False, block_size=8, **ok)
    assert not decode_index_ok(seqlen=9, is_cand_src=False, block_size=8, **ok)
    assert not decode_index_ok(seqlen=1, is_cand_src=False, block_size=8, **{**ok, "n": 0})
    assert not decode_index_ok(seqlen=1, is_cand_src=False, block_size=8, **{**ok, "gpu": False})
    assert fused_decode_ok(1, 8, 4, 512, True, 8, True) and not fused_decode_ok(1, 8, 0, 512, True, 8, True)
    assert not fused_decode_ok(1, 1, 4, 512, True, 3, True) and not fused_decode_ok(2, 1, 4, 512, True, 8, True)
    assert pooled_idx_ok(True, True, True, False, False, 10, 100) and pooled_idx_ok(True, True, False, True, True, 10, 100)
    assert not pooled_idx_ok(True, True, False, True, False, 10, 100) and not pooled_idx_ok(True, True, True, False, True, 101, 100)
