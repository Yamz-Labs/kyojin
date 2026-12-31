# SPDX-License-Identifier: MIT
"""Rotated int8 product (ext/csrc/rot8_gemm.cu, backends/rot8_gemm.py). CPU: the arithmetic of the kernels written in NumPy, the scratch bound, the route.
On a card: the product against the fp64 one."""
import pathlib
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import kyojin_core
from kyojin_core.backends import linear_route as lr
from kyojin_core.backends import rot8_gemm as r8
from kyojin_core.graph.stored_matrix import StoredMatrix

SRC = (pathlib.Path(kyojin_core.__file__).parent / "ext/csrc/rot8_gemm.cu").read_text()
FLIP = [int(x, 16) for x in re.findall(r"0x[0-9a-f]{8}", re.search(r"FLIP\[8\] = \{(.*?)\}", SRC).group(1))]
SIGNS = np.array([-1.0 if FLIP[i >> 5] >> (i & 31) & 1 else 1.0 for i in range(256)])


def rotate(x):
    """the kernel's stages on [..., 256]: 8 values a lane, then lane exchanges"""
    v = (x * SIGNS).reshape(*x.shape[:-1], 32, 8)
    for axis, size in ((-1, 8), (-2, 32)):
        d = 1
        while d < size:
            i = np.arange(size)
            other = np.take(v, i ^ d, axis)
            up = ((i & d) != 0).reshape((-1, 1) if axis == -2 else (-1,))
            v = np.where(up, other - v, v + other)
            d *= 2
    return v.reshape(x.shape)


def codes(x):
    r = rotate(x.reshape(len(x), -1, 256)).reshape(x.shape)
    top = np.abs(r).max(1)
    return np.rint(r * (127 / top)[:, None]).astype(np.int64), top / 127


def int8_product(x, w):
    (a, sa), (b, sb) = codes(x), codes(w)
    return (a @ b.T) * sa[:, None] * sb / 256


def operands(k=2048, m=24, n=40):
    r = np.random.default_rng(3)
    x, w = r.standard_normal((m, k)), r.standard_normal((n, k)) * 0.02
    x[:, r.choice(k, 4, replace=False)] *= 60                       # a few massive channels, as a prompt has
    return x, w


def test_the_rotation_keeps_products():
    H = np.array([[1.0]])
    while len(H) < 256:
        H = np.block([[H, H], [H, -H]])
    R = rotate(np.eye(256)).T
    assert np.array_equal(R, H * SIGNS) and np.array_equal(R @ R.T, 256 * np.eye(256))
    assert 96 < (SIGNS > 0).sum() < 160


def test_int8_error_with_and_without_the_rotation():
    x, w = operands()
    y = x @ w.T
    err = lambda p: np.linalg.norm(p - y) / np.linalg.norm(y)
    q = lambda v: np.rint(v / (s := np.abs(v).max(1, keepdims=True) / 127)) * s
    assert err(int8_product(x, w)) < 0.025 < 0.05 < err(q(x) @ q(w).T)


def test_int32_sums_do_not_overflow():
    assert r8.K_MAX * 127 ** 2 < 2 ** 31 <= (r8.K_MAX + 1) * 127 ** 2


@pytest.mark.parametrize("M,n,k", [(4096, 19968, 6656), (4096, 6656, 19968), (4096, 4096, 6656), (2048, 39936, 6656), (8192, 6656, 19968), (4096, 100, 256)])
def test_scratch_is_bounded(M, n, k):
    for sides in (1, 2):
        t = r8.tile_columns(M, n, k, sides)
        assert t > 0 and t % r8.TILE_ALIGN == 0 and M * k + t * k * sides <= r8.SCRATCH_BYTES
        ranges = lr.tile_ranges(n, t)
        assert ranges[0][0] == 0 and ranges[-1][1] == n and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))


def test_on_by_default_for_mlp_and_0_restores_exact(monkeypatch):
    m = StoredMatrix.of("nvfp4", 4096, 512, qs=torch.zeros(4096, 256, dtype=torch.uint8), meta=torch.zeros(4096, 32, dtype=torch.uint8), gs=1.0)
    monkeypatch.setattr(r8, "lib", lambda: True)
    monkeypatch.setattr(r8._caps, "on_accel", lambda dev: True)
    monkeypatch.setattr(r8.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(m, "qs", m.qs if not m.qs.data_ptr() & 15 else torch.zeros(4096, 272, dtype=torch.uint8)[:, 16:], raising=False)
    monkeypatch.setattr(r8._w4, "unit", lambda: lr.TENSOR_CORE)
    monkeypatch.setattr(r8.settings, "PACK_DEFAULTS", {})
    for off in ("0", "1"):                                   # exact MLP read / int8 for the sub-8-bit route only
        monkeypatch.setenv("KYOJIN_PF_INT8", off)
        with lr.mlp_scope():
            assert not r8.serves(m, 4096, None)
    monkeypatch.delenv("KYOJIN_PF_INT8", raising=False)
    assert not r8.serves(m, 4096, None)                     # outside an MLP block
    with lr.mlp_scope():
        assert r8.serves(m, 4096, None) and not r8.serves(m, 512, None)
        monkeypatch.setattr(m, "n", 4097)
        assert not r8.serves(m, 4096, None)                 # columns are stored in pairs
        monkeypatch.setattr(m, "n", 4096)
    m.gs = torch.ones(1)
    assert not r8.serves(m, 4096, None)


@pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs a CUDA card")
@pytest.mark.parametrize("M,n,k", [(17, 132, 512), (301, 1000, 2304), (130, 450, 6656), (5, 258, 19968), (1, 2, 66048)])      # both block widths, every hold of the row kernel
def test_product_on_the_card(M, n, k):
    r = np.random.default_rng(5)
    q, s = r.integers(0, 256, (n, k // 2)).astype(np.uint8), r.integers(0x30, 0x40, (n, k // 16)).astype(np.uint8)
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
    scale = (1 + (s & 7) / 8) * 2.0 ** ((s >> 3).astype(float) - 7)
    w = np.stack([lut[q & 15], lut[q >> 4]], -1).reshape(n, k) * np.repeat(scale, 16, 1) * 0.0137
    x = operands(k, M)[0].astype(np.float16)
    m = StoredMatrix.of("nvfp4", n, k, gs=0.0137, qs=torch.from_numpy(q).cuda(), meta=torch.from_numpy(s).cuda())
    y = r8.product(m, torch.from_numpy(x).cuda()).double().cpu().numpy()
    want = int8_product(x.astype(np.float64), w)
    assert np.abs(y - want).max() <= 2e-3 * np.abs(want).max()                    # the same codes, up to a rounding tie
    exact = x.astype(np.float64) @ w.T
    assert np.linalg.norm(y - exact) < 0.03 * np.linalg.norm(exact)


@pytest.mark.skipif(not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)), reason="needs a CUDA card")
@pytest.mark.parametrize("M,n,k", [(17, 132, 512), (301, 2000, 2304), (40, 64, 9216), (9, 260, 21504)])      # the three row kernels; 2 and more tiles
def test_glu_has_the_bits_of_two_products_and_the_activation(M, n, k):
    from kyojin_core.ext import portable_glue
    r = np.random.default_rng(7)

    def matrix():
        q, s = r.integers(0, 256, (n, k // 2)).astype(np.uint8), r.integers(0x30, 0x50, (n, k // 16)).astype(np.uint8)
        return StoredMatrix.of("nvfp4", n, k, gs=0.0137, qs=torch.from_numpy(q).cuda(), meta=torch.from_numpy(s).cuda())

    gate, up = matrix(), matrix()
    x = torch.from_numpy((operands(k, M)[0] * 4).astype(np.float16)).cuda()
    want = portable_glue.try_portable_swiglu(r8.product(gate, x), r8.product(up, x))
    got = r8.glu(gate, up, x)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_only_the_mlp_block_takes_it():
    """attention and head products never reach the int8 route: `serves` needs the scope that the device MLP block opens"""
    from types import SimpleNamespace as NS
    from kyojin_core.graph.device_policy import DeviceBlocks
    seen = []

    class Probe(DeviceBlocks):
        DEVICE = NS(row_ops=("mlp",))
        xp = NS(is_tensor=lambda w: False)

        def __init__(self):
            pass

        def kern_shared(self, name):
            return NS(_all_exl3=lambda *w: False)

        def linear(self, v, *, weight):
            seen.append(lr.in_mlp())
            return v

        def _ref_call(self, name, x, **kw):
            seen.append(lr.in_mlp())
            return x

    x = torch.zeros(1, 2, 4, dtype=torch.float16)
    Probe().dense_mlp(x, act="swiglu", gate=None, up="u", down="d")
    Probe().linear(x, weight="q")
    assert seen == [True, False]


def test_the_route_starts_where_it_was_measured_to_win():
    wins = lambda rows, cols=6656: lr.rot8_wins(lr.NVFP4_FMT, lr.TENSOR_CORE, rows, cols)
    assert [wins(r) for r in (512, 767, 768, 2048)] == [False, False, True, True] and not wins(2048, 512)
