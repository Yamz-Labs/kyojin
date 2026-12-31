"""weights/joined_stack: FP8 / MXFP4 experts kept as one stack of joined rows hold the values of the reference decoders; what fp16 scales cannot hold is declined"""
import numpy as np
import pytest

from kyojin_core.ext.mlx import foreign_pack as FP
from kyojin_core.weights import ggml_dequant as G, joined_stack as J
from kyojin_core.weights.formats import dequant_mxfp4
from kyojin_core.weights.fq_formats import joined_row

E, N, K = 3, 512, 640


def _fp8(r, scale, blocks=False, e=0):
    q = r.integers(0, 127, (N, K), dtype=np.uint8) | (r.integers(0, 2, (N, K), dtype=np.uint8) << 7)
    if not blocks:
        s = (r.integers(128, 256, N) / 256 * scale * 2.0 ** -e).astype(np.float32)               # the 8 bits of a bf16 scale
        return FP.Pack("fp8", N, K, q, None, s), G.F8_E4M3_TAB[q] * s[:, None]
    m, gs = np.exp2(r.integers(-6, 7, (N, K // 32))).astype(np.float16), np.float32(scale * 2.0 ** -6)
    return FP.Pack("fp8b", N, K, q, m, gs), G.F8_E4M3_TAB[q] * np.repeat(m.astype(np.float32) * gs, 32, 1)


@pytest.mark.parametrize("blocks", [False, True])
def test_fp8_experts_with_scales_of_their_own(blocks):
    r = np.random.default_rng(0)
    ps = [_fp8(r, 2.0 ** -8, blocks, e) for e in range(E)]
    st = J.of_packs("w", E, lambda e: ps[e][0])
    b = st.view()
    stride, at = joined_row(st.fmt, K)
    assert b.shape == (E, N, stride) and b.nbytes == st.nbytes and stride % 16 == 0
    for e in range(E):
        assert np.array_equal(st.dense(e), ps[e][1].astype(np.float32))
        assert np.array_equal(b[e, :, :at], ps[e][0].qs)
        assert np.array_equal(b[e, :, at:at + (2 if not blocks else K // 16)], st.expert(e)[1].view(np.uint8).reshape(N, -1))


def test_scales_fp16_cannot_hold_are_declined():
    r = np.random.default_rng(1)
    for bad in (1 + 2.0 ** -20, 2.0 ** 6, 2.0 ** -30):                                            # too many bits, too large, too small
        p, _ = _fp8(r, 2.0 ** -8)
        p.gscale = p.gscale.copy()
        p.gscale[7] = np.float32(2.0 ** -8 * bad) if bad < 2 else np.float32(bad)
        ok = _fp8(r, 2.0 ** -8)[0]
        assert J.of_packs("w", 2, lambda e: (ok, p)[e]) is None, bad
    assert J.of_packs("w", 2, lambda e: (ok, _fp8(r, 2.0 ** -8, True)[0])[e]) is None              # two formats
    q = np.zeros((N, 320), np.uint8)
    assert J.of_packs("w", 1, lambda e: FP.Pack("mxfp4", N, 640, q, np.full((N, 20), 134, np.uint8))) is None


def test_ggml_mxfp4_blocks_become_joined_rows():
    r = np.random.default_rng(2)
    raw = r.integers(0, 256, (E, N, K // 32, 17), dtype=np.uint8)
    raw[..., 0] = r.integers(100, 134, raw.shape[:-1])

    class T:
        name, shape, fmt = "w", (E, N, K), "mxfp4"
        def view(self): return raw.reshape(-1)
    st = J.of_ggml(T())
    b, (stride, at) = st.view(), joined_row("mxfp4", K)
    for e in range(E):
        want = G.dequant("MXFP4", raw[e].reshape(N, -1), K)
        assert np.array_equal(st.dense(e), want)
        assert np.array_equal(dequant_mxfp4(b[e, :, :at], b[e, :, at:at + K // 32]), want)
    raw[1, 5, 3, 0] = 134
    assert J.of_ggml(T()) is None
