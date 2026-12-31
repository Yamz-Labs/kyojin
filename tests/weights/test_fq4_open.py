# SPDX-License-Identifier: MIT
"""fractional_q4 triples of a safetensors pack open as q4_k matrices with the values of the reference dequant."""
import numpy as np
import pytest

st = pytest.importorskip("safetensors.numpy")

from kyojin_core.weights import pack_ops
from kyojin_core.weights.source import open_weights


def decode_q4k(rows):
    """q4_k rows [n, G * 144] whose sub-scales and sub-mins are 1 -> fp32 [n, G * 256]"""
    b = rows.reshape(rows.shape[0], -1, 144)
    head = b[..., :4].copy().view(np.float16).astype(np.float32)
    c = b[..., 16:].reshape(*b.shape[:2], 4, 1, 32)
    codes = np.concatenate([c & 15, c >> 4], 3).reshape(*b.shape[:2], 256).astype(np.float32)
    return (head[..., :1] * codes - head[..., 1:]).reshape(rows.shape[0], -1)


def test_fq4_triple_opens_as_q4k(tmp_path):
    r = np.random.default_rng(0)
    n, G = 5, 3
    packed = r.integers(0, 256, (n, G * 128)).astype(np.uint8)
    scale = r.uniform(1e-3, 3e-3, (n, G)).astype(np.float16)
    offset = np.full((n, G), -8, np.float16)                      # offset * scale is exact in fp16
    st.save_file({"a.weight_packed": packed, "a.weight_scale": scale, "a.weight_offset": offset}, str(tmp_path / "model.safetensors"))
    ws = open_weights(str(tmp_path))
    t = ws.get("a.weight")
    assert (t.fmt, tuple(t.shape)) == ("q4_k", (n, G * 256))
    codes = np.stack([packed & 15, packed >> 4], -1).reshape(n, G, 256).astype(np.float32)
    ref = ((codes + offset[..., None].astype(np.float32)) * scale[..., None].astype(np.float32)).reshape(n, -1)
    np.testing.assert_allclose(decode_q4k(t.view()), ref, rtol=0, atol=4e-6)
