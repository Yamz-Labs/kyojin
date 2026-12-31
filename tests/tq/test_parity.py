"""Parity of any backend (tests/tq/backends.py) against the numpy reference kyojin_core/kv/tq_format.py. Tolerances: tq_format.TOL_*.
Tiny shapes only (safe next to a busy GPU). Run:  KYOJIN_MLX_PATH=<dir with kyojin_mlx/> pytest tests/tq -q   (KYOJIN_TQ_PARITY=numpy,mlx,cuda)"""
import numpy as np
import pytest

from kyojin_core.kv import tq_format as f
from tests.tq import backends

rng = np.random.default_rng(11)


@pytest.fixture(params=backends.selected(), scope="module")
def be(request):
    return backends.REGISTRY[request.param]()


CASES = [(d, b) for d in f.SUPPORTED_DIMS for b in f.SUPPORTED_BITS]


@pytest.mark.parametrize("d,b", CASES)
def test_write(be, d, b):
    y = f.rotate(rng.standard_normal((40, d)).astype(np.float32))
    w, s = be.write(y, b)
    rw, rs = f.tq_write(y, b)
    assert w.dtype == np.uint32 and w.shape == rw.shape and s.shape == rs.shape and s.dtype == np.float16
    cg, cr = f.tq_codes(w, b, d), f.tq_codes(rw, b, d)
    assert (cg != cr).mean() <= f.TOL_WRITE_CODE_MISMATCH and np.abs(cg - cr).max() <= 1
    same = (cg == cr).all(-1)
    assert np.array_equal(s[same].view(np.uint16), rs[same].view(np.uint16)) or np.abs(s[same].astype(np.float32) - rs[same].astype(np.float32)).max() <= 2 ** -10 * np.abs(rs[same]).max()


@pytest.mark.parametrize("d,b", CASES)
def test_dequant_bit_exact(be, d, b):
    n = 70
    words = rng.integers(0, 2 ** 32, (n, d // 32 * b), dtype=np.uint64).astype(np.uint32)       # any bit pattern is a valid pool
    scale = (rng.random(n) * 2 + 0.01).astype(np.float16)
    got = be.dequant(words, scale, b, d)
    want = f.tq_dequant(words, scale, b, d)
    assert got.dtype == np.float16 and got.shape == (n, d)
    assert np.array_equal(got.view(np.uint16), want.view(np.uint16)), np.abs(got.astype(np.float32) - want.astype(np.float32)).max()


def _run(be, *, T, L, D=128, Hk=2, rep=4, B=1, kb=6, vb=6, S=4, W=64):
    k = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    v = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    q = rng.standard_normal((B, Hk * rep, T, D)).astype(np.float16)
    kp, vp, sink, ring = f.make_cache(k, v, kbits=kb, vbits=vb, sink_n=S, window=W)
    kw = dict(length=L, scale=D ** -0.5, window=W, sink_n=S, kbits=kb, vbits=vb)
    got = be.attn(q, kp, vp, sink, ring, **kw).astype(np.float32)
    want = f.attn_tq_decode_ref(q, kp, vp, sink, ring, **kw).astype(np.float32)
    assert got.shape == want.shape
    err = np.abs(got - want).max() / np.abs(want).max()
    cos = (got * want).sum(-1) / np.linalg.norm(got, axis=-1) / np.linalg.norm(want, axis=-1)
    assert err <= f.TOL_ATTN_REL and cos.min() >= f.TOL_ATTN_COS, (err, cos.min())


@pytest.mark.parametrize("L", [3, 20, 140, 400])          # shorter than sink + window, inside the ring, pool > 0, pool >> window
@pytest.mark.parametrize("T", [1, 2, 4, 8])
def test_attn_decode_verify(be, T, L):
    if L < T:
        pytest.skip("length < rows")
    _run(be, T=T, L=L)


@pytest.mark.parametrize("d,b", [(64, 6), (128, 5), (256, 6), (128, 4), (128, 3), (64, 2)])
def test_attn_dims_bits(be, d, b):
    _run(be, T=1, L=300, D=d, kb=b, vb=b)
    _run(be, T=3, L=300, D=d, kb=b, vb=b)


def test_attn_mixed_kv_bits(be):
    _run(be, T=2, L=250, kb=6, vb=5)


def test_attn_long_pool_nax_range(be):
    """pool >= 2048 keys: the Mac matrix-unit verify path and multi-split decode."""
    _run(be, T=1, L=2700)
    _run(be, T=4, L=2700)


def test_attn_window0_sink_only(be):
    """window = 0: only the sink is fp16, no ring. T = 1 only (the Mac verify kernel assumes window >= 1; documented in TQ_COMMON.md)."""
    _run(be, T=1, L=300, W=0)
