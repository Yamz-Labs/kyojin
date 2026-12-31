# SPDX-License-Identifier: MIT
"""Block-128 fp8 FORMAT (weights/formats.FP8_B128), the format side, no torch needed: toy ERNIE-5.5 pack, checked against the safetensors
file read here byte by byte (not through the source code under test).
- the lazy tensor's bytes are the stored ones, its scale part is the stored grid;
- the MLX dequant (fp8_b128_dense_bytes, what MlxPackWeights binds) equals the eager derive of before the format: bf16 RNE of the
  block dequant, computed here from the raw file bytes with an independent e4m3 decoder;
- the MLX binder binds those bits (when mlx is installed)."""
import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.weights.formats import FP8_B128, fp8_b128_dense_bytes, fp8_b128_f32
from kyojin_core.weights.source import open_weights
from tests.ernie55.hf_pack import write_pack


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ernie_fp8_fmt"))
    write_pack(d)
    return d


def _stored(d):
    """{name: (dtype, shape, bytes)} straight from model.safetensors"""
    with open(os.path.join(d, "model.safetensors"), "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        head = json.loads(fh.read(n))
        body = fh.read()
    return {k: (v["dtype"], tuple(v["shape"]), body[v["data_offsets"][0]:v["data_offsets"][1]]) for k, v in head.items() if k != "__metadata__"}


def _e4m3(b: np.ndarray) -> np.ndarray:
    """independent e4m3fn decoder (sign, 4-bit exponent bias 7, 3-bit mantissa, subnormals), float64"""
    b = b.astype(np.int64)
    s = np.where(b & 0x80, -1.0, 1.0)
    e = (b >> 3) & 0xF
    m = b & 0x7
    return s * np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))


def _bf16_rne_bits(a: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def _fp8_tensors(ws):
    out = [n for n in ws.names() if ws.get(n).fmt == FP8_B128]
    assert any(n.endswith("attn.o_a.weight") for n in out) and any(n.endswith("attn.kv_a.weight") for n in out)
    return out


def test_lazy_bytes_and_grid_are_the_stored_ones(pack):
    st = _stored(pack)
    ws = open_weights(pack, family="ernie5_5_moe")
    for n in _fp8_tensors(ws):
        t = ws.get(n)
        wname, sname = t.native.split("+")
        dt, shp, raw = st[wname]
        assert tuple(t.shape) == shp and t.nbytes == len(raw)
        assert np.ascontiguousarray(t.view()).tobytes() == raw, n
        sdt, sshp, sraw = st[sname]
        assert sdt == "F32" and tuple(t.parts["scale_inv"].shape) == sshp
        assert np.ascontiguousarray(t.parts["scale_inv"].view()).tobytes() == sraw, n


def test_mlx_dequant_equals_the_eager_derive_bits(pack):
    st = _stored(pack)
    ws = open_weights(pack, family="ernie5_5_moe")
    for n in _fp8_tensors(ws):
        t = ws.get(n)
        wname, sname = t.native.split("+")
        _, shp, raw = st[wname]
        q = np.frombuffer(raw, np.uint8).reshape(shp)
        g = np.frombuffer(st[sname][2], np.float32).reshape(st[sname][1])
        ref = (_e4m3(q) * np.repeat(np.repeat(g, 128, 0), 128, 1)[: shp[0], : shp[1]].astype(np.float64)).astype(np.float32)
        assert np.array_equal(fp8_b128_f32(t), ref), n
        got = fp8_b128_dense_bytes(t).reshape(-1).view(np.uint16).reshape(shp)
        assert t.meta["dense"] == "bf16" and np.array_equal(got, _bf16_rne_bits(ref)), n


def test_mlx_binder_binds_the_dequant_bits(pack):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    ws = open_weights(pack, family="ernie5_5_moe")
    names = _fp8_tensors(ws)
    w = MlxPackWeights(pack, family="ernie5_5_moe")
    for n in names:
        a = w(n)
        assert a.dtype == mx.bfloat16 and w.bound[n] == "fp8-b128-bf16", (n, w.bound.get(n))
        bits = np.array(a.view(mx.uint16))
        assert np.array_equal(bits.reshape(-1), fp8_b128_dense_bytes(ws.get(n)).reshape(-1).view(np.uint16)), n
