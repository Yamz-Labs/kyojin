"""Old EXL3 packs (format 0.0.1: `<p>.trellis / .suh / .svh`, no `.mcg` / `.mul1` marker) are 3inst, as weights/source.py and the CUDA path
read them. The MLX binding used to fall back to mul1 -> garbage on such packs (qwen3-30b-a3b exl3 3.0bpw). Real Metal kernels vs an oracle
dequant on a tiny old-format layer, for the decode / verify / prefill row counts. The oracle is a numpy transcription (integer K) of
ref/exl3.dequant (torch is not installed next to mlx)."""
import numpy as np
import pytest

from kyojin_core.weights.pack_descriptor import cb_of

CB_PLAIN, CB_MUL1 = 0, 2


def test_cb_of_follows_the_marker_and_defaults_to_3inst():
    import types
    from kyojin_core.weights.source import _exl3_meta
    assert cb_of({"trellis": 0, "suh": 0, "svh": 0}) == "3inst"
    assert cb_of({"trellis": 0, "mcg": 0}) == "mcg"
    assert cb_of({"trellis": 0, "mul1": 0}) == "mul1"
    for parts, cb in (({}, "3inst"), ({"mcg": 1}, "mcg"), ({"mul1": 1}, "mul1")):
        p = {"trellis": types.SimpleNamespace(shape=(2, 2, 48)), **parts}
        assert _exl3_meta("x", 48, p)["codebook"] == cb_of(p) == cb   # the served loader's meta and the backend agree


def _perm():
    perm = [0] * 256
    for t in range(32):
        r0, c0 = (t % 4) * 2, t // 4
        perm[t * 8:t * 8 + 8] = [r0 * 16 + c0, (r0 + 1) * 16 + c0, (r0 + 8) * 16 + c0, (r0 + 9) * 16 + c0,
                                 r0 * 16 + c0 + 8, (r0 + 1) * 16 + c0 + 8, (r0 + 8) * 16 + c0 + 8, (r0 + 9) * 16 + c0 + 8]
    return np.argsort(np.array(perm))


def _f16(u):
    return (np.asarray(u) & 0xFFFF).astype(np.uint16).view(np.float16).astype(np.float32)


def oracle_dequant(trellis, suh, svh, cb):
    """[kt, nt, 16K] int16 -> W [in, out] f32 (y = x @ W), integer K"""
    kt, nt, bpb = trellis.shape
    K = bpb // 16
    L = 16 * bpb
    t = trellis.view(np.uint16).astype(np.int64)
    words = t[..., 0::2] + (t[..., 1::2] << 16)                                  # [kt, nt, bpb/2] little-endian u32
    j = np.arange(L)
    bits = (words[..., j >> 5] >> (31 - (j & 31))) & 1                          # MSB first in each word
    bits = np.concatenate([bits, bits[..., :16]], axis=-1)
    starts = ((np.arange(256) // 16) * bpb + np.tile(K * np.arange(1, 17), 16) - 16) % L
    win = (bits[..., starts[:, None] + np.arange(16)] * (1 << np.arange(15, -1, -1))).sum(-1)   # [kt, nt, 256]
    x = win & 0xFFFF
    if cb == CB_PLAIN:
        x = (x * 89226354 + 64248484) & 0xFFFFFFFF
        x = 0x3B603B60 ^ (x & 0x8FFF8FFF)
        v = (_f16(x) + _f16(x >> 16)).astype(np.float16)
    else:
        x = (x * 0x83DCD12D) & 0xFFFFFFFF
        s = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF) + 0x6400
        v = (_f16(s) * _f16(0x1EEE) + _f16(0xC931)).astype(np.float16)
    rm = v[..., _perm()].astype(np.float32)                                       # ring -> row-major in the tile
    raw = rm.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(16 * kt, 16 * nt)
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    H = (h / np.sqrt(128)).astype(np.float32)
    k, n = raw.shape
    w = raw.reshape(k // 128, 128, n // 128, 128) @ H
    w = np.einsum("ij,bjcl->bicl", H, w).reshape(k, n)
    return w * suh.astype(np.float32)[:, None] * svh.astype(np.float32)[None, :]


def _old_layer(rs, kin, nout, K):
    return {"trellis": rs.randint(-2 ** 15, 2 ** 15, (kin // 16, nout // 16, 16 * K)).astype(np.int16),
            "suh": ((rs.rand(kin) + 0.5) * np.sign(rs.randn(kin))).astype(np.float16),
            "svh": ((rs.rand(nout) + 0.5) * np.sign(rs.randn(nout))).astype(np.float16)}


def _run(p, x, extra=None):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_exl3 import Exl3MlxLinear
    kin, nout = 16 * p["trellis"].shape[0], 16 * p["trellis"].shape[1]
    lin = Exl3MlxLinear({**{k: mx.array(v) for k, v in p.items()}, **(extra or {})}, nout, kin)
    return lin.cb, np.array(lin(mx.array(x, dtype=mx.float16)).astype(mx.float32))


def _rel(y, ref):
    return float(np.abs(y - ref).max() / np.abs(ref).max())


@pytest.mark.parametrize("K", [3, 6])
@pytest.mark.parametrize("rows", [1, 4, 32, 80])
def test_old_format_linear_matches_the_3inst_oracle(K, rows):
    rs = np.random.RandomState(K * 100 + rows)
    p = _old_layer(rs, 256, 512, K)
    x = rs.randn(rows, 256).astype(np.float16).astype(np.float32)
    cb, y = _run(p, x)
    assert cb == "3inst"
    assert _rel(y, x @ oracle_dequant(p["trellis"], p["suh"], p["svh"], CB_PLAIN)) < 5e-3     # fp16 input / accumulation rounding only
    assert _rel(y, x @ oracle_dequant(p["trellis"], p["suh"], p["svh"], CB_MUL1)) > 0.3       # the old mul1 fallback: another matrix


@pytest.mark.parametrize("cb", [CB_PLAIN, CB_MUL1])
def test_numpy_oracle_equals_ref_exl3(cb):
    """the numpy oracle == ref/exl3.dequant (torch, CPU) on the decoded matrix (runs where torch is installed)"""
    torch = pytest.importorskip("torch")
    from kyojin_core.ref.exl3 import dequant
    rs = np.random.RandomState(11 + cb)
    for K in (3, 6):
        p = _old_layer(rs, 256, 384, K)
        ref = dequant(torch.from_numpy(p["trellis"]), torch.from_numpy(p["suh"]), torch.from_numpy(p["svh"]), cb, torch.float32).numpy()
        np.testing.assert_allclose(oracle_dequant(p["trellis"], p["suh"], p["svh"], cb), ref, rtol=1e-5, atol=1e-6)


def test_oracle_mul1_matches_the_mul1_kernel():
    """the numpy oracle itself, against the kernel path proven on every mul1 pack (ds41, ernie55): a marked layer"""
    mx = pytest.importorskip("mlx.core")
    rs = np.random.RandomState(9)
    p = _old_layer(rs, 256, 512, 4)
    x = rs.randn(4, 256).astype(np.float16).astype(np.float32)
    cb, y = _run(p, x, {"mul1": mx.array([1], dtype=mx.int32)})
    assert cb == "mul1"
    assert _rel(y, x @ oracle_dequant(p["trellis"], p["suh"], p["svh"], CB_MUL1)) < 5e-3
