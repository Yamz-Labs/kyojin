"""Numpy-only checks of the TurboQuant format itself (layout, rotation, codebooks, partial order). No device."""
import numpy as np
import pytest

from kyojin_core.kv import tq_format as f

rng = np.random.default_rng(7)
CASES = [(d, b) for d in f.SUPPORTED_DIMS for b in f.SUPPORTED_BITS]


@pytest.mark.parametrize("d", f.SUPPORTED_DIMS)
def test_rotation_orthonormal_and_signs(d):
    m = f.rotation(d)
    assert np.abs(m @ m.T - np.eye(d)).max() < 1e-5
    assert np.allclose(np.abs(m), 1 / np.sqrt(d), atol=1e-7)
    assert np.array_equal(np.sign(m[0]), f.signs(d))           # row 0 of H is all ones: row 0 of R = signs / sqrt(D)
    assert f.signs(64).tolist() == f.signs(256)[:64].tolist()  # prefix shared by all dims


@pytest.mark.parametrize("d,b", CASES)
def test_codebook_sorted_symmetric(d, b):
    cb = f.codebook(d, b)
    assert len(cb) == 1 << b and (np.diff(cb) > 0).all()
    assert np.abs(cb + cb[::-1]).max() < 1e-5


@pytest.mark.parametrize("b", f.SUPPORTED_BITS)
def test_planes_and_word_layout(b):
    ps = f.planes(b)
    assert sum(w for w, _ in ps) == b and [s for _, s in ps][-1] == 0
    codes = rng.integers(0, 1 << b, (5, 32))
    w = f.pack(codes, b)
    assert w.shape == (5, b) and w.dtype == np.uint32
    assert np.array_equal(f.unpack(w, b), codes)
    # exact positions: first plane word 0 holds in-group values 0..32/w-1 at offsets j*w
    w0, s0 = ps[0]
    for j in range(32 // w0):
        assert (int(w[0, 0]) >> (j * w0)) & ((1 << w0) - 1) == (codes[0, j] >> s0) & ((1 << w0) - 1)


@pytest.mark.parametrize("d,b", CASES)
def test_write_dequant_roundtrip(d, b):
    x = rng.standard_normal((9, d)).astype(np.float32)
    y = f.rotate(x)
    w, s = f.tq_write(y, b)
    assert w.shape == (9, d // 32 * b) and w.dtype == np.uint32 and s.dtype == np.float16
    yd = f.tq_dequant(w, s, b, d).astype(np.float32)
    cos = (y * yd).sum(-1) / np.linalg.norm(y, axis=-1) / np.linalg.norm(yd, axis=-1)
    assert cos.min() > {2: 0.90, 3: 0.94, 4: 0.98, 5: 0.995, 6: 0.998}[b]
    assert abs(np.linalg.norm(yd, axis=-1) / np.linalg.norm(y, axis=-1) - 1).max() < 2e-3        # norm correction
    assert np.abs(f.unrotate(yd) - x).max() < {2: 2.5, 3: 1.5}.get(b, 0.5)


def _case(B=1, Hk=2, rep=2, L=200, T=1, D=128, kb=6, vb=6, S=4, W=32):
    k = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    v = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    q = rng.standard_normal((B, Hk * rep, T, D)).astype(np.float16)
    kp, vp, sink, ring = f.make_cache(k, v, kbits=kb, vbits=vb, sink_n=S, window=W)
    return q, kp, vp, sink, ring, dict(length=L, scale=D ** -0.5, window=W, sink_n=S, kbits=kb, vbits=vb)


@pytest.mark.parametrize("T", [1, 3, 8])
@pytest.mark.parametrize("L", [8, 40, 200])
def test_partials_order_split_invariant(T, L):
    q, kp, vp, sink, ring, kw = _case(L=L, T=T)
    ref = f.attn_tq_decode_ref(q, kp, vp, sink, ring, nsplit=1, **kw)
    for ns in (2, 5):
        got = f.attn_tq_decode_ref(q, kp, vp, sink, ring, nsplit=ns, **kw)
        assert np.abs(got.astype(np.float32) - ref.astype(np.float32)).max() < 2e-3
    parts = f.attn_tq_decode_ref(q, kp, vp, sink, ring, nsplit=2, return_partials=True, **kw)
    assert 1 <= len(parts) <= 3 and all(o.shape == q.shape[:3] + (128,) for o, _, _ in parts)


def test_matches_full_precision_attention():
    """pool + overlay attention vs plain fp32 attention on the raw k, v: the TurboQuant error only."""
    rng = np.random.default_rng(11)
    B, Hk, rep, L, T, D = 1, 2, 2, 300, 1, 128
    k = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    v = rng.standard_normal((B, Hk, L, D)).astype(np.float32)
    q = rng.standard_normal((B, Hk * rep, T, D)).astype(np.float16)
    kp, vp, sink, ring = f.make_cache(k, v, kbits=6, vbits=6, sink_n=4, window=64)
    got = f.attn_tq_decode_ref(q, kp, vp, sink, ring, length=L, scale=D ** -0.5, window=64, sink_n=4, kbits=6, vbits=6).astype(np.float64)
    s = np.einsum("bhtd,bhld->bhtl", q.astype(np.float64), np.repeat(k, rep, 1)) * D ** -0.5
    p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
    want = np.einsum("bhtl,bhld->bhtd", p, np.repeat(v, rep, 1))
    assert np.abs(got - want).max() / np.abs(want).max() < 0.03
