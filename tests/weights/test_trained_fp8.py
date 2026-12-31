# SPDX-License-Identifier: MIT
"""One-byte weights of 16-bit matrices that ship their FP8 scale, and of FP8 packs on the torch backends: codec, scales, the choice by scale name and shape."""
from types import SimpleNamespace

import numpy as np
import pytest

from kyojin_core.weights.formats import e4m3_lut
from kyojin_core.weights.fp8_block import StoredFp8, block_scales, e4m3_codes, fp16_scales
from kyojin_core.weights.pack_descriptor import trained_scale
from kyojin_core.weights.fp8_pack import trained_fp8_pack

LUT = np.asarray(e4m3_lut(), np.float32)
FINITE = np.array([i for i in range(256) if i & 127 != 127], np.uint8)


def test_codes_are_the_nearest_values():
    assert np.array_equal(e4m3_codes(LUT[FINITE]), FINITE)
    r = np.random.default_rng(0)
    x = (r.standard_normal(20000) * np.exp2(r.uniform(-12, 9, 20000))).astype(np.float32)
    grid, a = LUT[FINITE[FINITE < 128]], np.minimum(np.abs(x), 448)
    got = LUT[e4m3_codes(x)]
    assert np.array_equal(np.abs(np.abs(got) - a), np.abs(a[:, None] - grid).min(1)) and np.array_equal(np.signbit(got), np.signbit(x))
    assert np.array_equal(LUT[e4m3_codes(np.float32([1e9, -1e9, 0]))], [448, -448, 0])


@pytest.mark.parametrize("block", [32, 64])
def test_pack_is_the_matrix_rounded_by_its_scale(block):
    r = np.random.default_rng(1)
    w = (r.standard_normal((40, 256)) * np.exp2(r.integers(-9, -2, (40, 1)))).astype(np.float32)
    s = block_scales(w, block)
    top = np.abs(w.reshape(40, -1, block)).max(-1) / s
    assert top.min() > 224 and top.max() <= 448
    pk = trained_fp8_pack(w, s)
    full = np.repeat(s, block, 1)
    want = LUT[e4m3_codes(w / full)] * full
    got = LUT[pk.qs] * np.repeat(pk.meta.astype(np.float32), 32, 1) * pk.gscale
    assert np.array_equal(got, want) and pk.nbytes == 40 * 256 * 34 // 32


def test_pack_equals_the_public_quantiser():
    """the rule of the public server of this format, written apart: scale 2^ceil(log2(max / 448)) over 32 inputs of one output row, value / scale to the nearest
    float8_e4m3fn (torch's own cast), clamped; a row near zero (a dead unit) beside live ones reads as zero within 2^-30 of the largest scale"""
    torch = pytest.importorskip("torch")
    r = np.random.default_rng(3)
    w = (r.standard_normal((64, 256)) * np.exp2(r.uniform(-9, 0, (64, 1)))).astype(np.float32)
    w = torch.from_numpy(w).to(torch.bfloat16).to(torch.float32)                                       # what a pack stores
    w[7] *= 1e-19
    top = w.reshape(64, 8, 32).abs().amax(-1)
    s = torch.exp2(torch.ceil(torch.log2(top / 448.0)))
    full = s.repeat_interleave(32, 1)
    want = ((w / full).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float32) * full).numpy()
    assert np.array_equal(block_scales(w.numpy()), s.numpy())
    pk = trained_fp8_pack(w.numpy(), s.numpy())
    got = LUT[pk.qs] * np.repeat(pk.meta.astype(np.float32), 32, 1) * pk.gscale
    live = np.arange(64) != 7
    assert np.array_equal(got[live], want[live]) and np.abs(got[7] - want[7]).max() < float(s.max()) * 2.0 ** -30


def test_pack_refuses_what_the_units_cannot_hold():
    w = np.ones((2, 64), np.float32)
    assert trained_fp8_pack(w, np.ones((2, 4), np.float32)) is None                                     # 16 columns a block
    assert trained_fp8_pack(w, np.zeros((2, 2), np.float32)) is None and trained_fp8_pack(w, np.full((2, 2), np.inf, np.float32)) is None


def test_a_block_near_zero_keeps_the_matrix():
    """scales fp16 cannot hold beside the largest one are raised: the other blocks do not move, these ones by less than 2^-30 of the largest scale"""
    w, s = np.random.default_rng(2).standard_normal((3, 96)).astype(np.float32), None
    w[:, 32:64] *= np.float32(1e-19)
    w[1, 64:] *= np.float32(2.0 ** -21)
    s = block_scales(w)
    pk = trained_fp8_pack(w, s)
    got, want = LUT[pk.qs] * np.repeat(pk.meta.astype(np.float32), 32, 1) * pk.gscale, LUT[e4m3_codes(w / np.repeat(s, 32, 1))] * np.repeat(s, 32, 1)
    assert np.array_equal(got[:, :32], want[:, :32]) and np.abs(got - w)[:, 32:64].max() < s.max() * 2.0 ** -30
    assert np.abs(got - want)[1, 64:].max() <= s.max() * 2.0 ** -30


def test_scale_is_found_by_name_and_shape():
    def t(fmt, shape, native="a.weight"):
        return SimpleNamespace(fmt=fmt, shape=shape, native=native)
    for shape, ok in (((8, 2), True), ((8, 1), True), ((8, 4), False), ((4, 2), False), ((8,), False)):
        ws = {"a.qscale_weight": t("f32", shape)}
        assert (trained_scale(ws, t("bf16", (8, 64))) == "a.qscale_weight") == ok, shape
    assert trained_scale({}, t("bf16", (8, 64))) is None and trained_scale(ws, t("u8", (8, 64))) is None


def test_stored_handle_keeps_only_exact_scales():
    pack = lambda gs, meta=None: SimpleNamespace(fmt="fp8", n=2, k=512, qs=np.zeros((2, 512), np.uint8), meta=meta, gscale=gs)      # noqa: E731
    h = StoredFp8.of_pack(pack(np.float32([0.5, 0.001953125])), lambda a: a)
    s = h.parts["weight"][:, 512:514].copy().view(np.float16).astype(np.float32)                       # joined rows: 512 bytes, then the scale
    assert h.parts["scale"] is None and h.parts["weight"].shape == (2, 544) and np.array_equal(s * h.gs, np.float32([[0.5], [0.001953125]])) and 64 <= s.max() < 128
    assert StoredFp8.of_pack(pack(np.float32(0.1)), lambda a: a).gs == np.float32(0.1)                   # one scale: the global factor, any value
    assert StoredFp8.of_pack(pack(np.float32([0.1, 0.3])), lambda a: a) is None and fp16_scales([1.0, 2.0 ** -40]) is None
