"""Pins the shared per-format maths of ext/mlx/foreign_pack.py (mq_arrays + dequant) on random packs: output digests must not move."""
import hashlib

import numpy as np
import pytest

from kyojin_core.ext.mlx import foreign_pack as FP
from tests import pack_ref

N, K = 4, 512
GOLDEN = {"q4_0": ("8d9529a1c3317ba3", "a4eacc30c5691073"), "q4_k": ("9e3f80916453d830", "3b4c39c47e3e9f86"),
          "q5_k": ("d7001a687b126ba1", "e8fd1f3b6510e42f"), "nvfp4": ("83102d574fe10f0a", "adb175bd315ae117"),
          "mxfp4": ("d9e564f93893ecfd", "8c65815fb9a845e0")}      # recorded before the dedupe of the per-format unpack code


def _rng():
    return np.random.default_rng(7)


def _k_meta(r, nsb, words):
    m = r.integers(0, 2**32, (N, nsb, words), dtype=np.uint32)
    hd = r.standard_normal((N, nsb, 2)).astype(np.float16)
    m[..., 3] = hd.view(np.uint32).reshape(N, nsb)
    return m.reshape(N, nsb * words)


def _pack(fmt):
    r = _rng()
    nsb, nu = K // 256, K // 32
    qs = lambda w: r.integers(0, 256, (N, w), dtype=np.uint8)
    if fmt == "q4_0":
        return FP.Pack(fmt, N, K, qs(K // 2), r.standard_normal((N, nu)).astype(np.float16))
    if fmt == "q4_k":
        return FP.Pack(fmt, N, K, qs(K // 2), _k_meta(r, nsb, 4))
    if fmt == "q5_k":
        return FP.Pack(fmt, N, K, qs(nu * 16), _k_meta(r, nsb, 4), extra={"hi": r.integers(0, 2**32, (N, nu), dtype=np.uint32)})
    if fmt == "nvfp4":
        return FP.Pack(fmt, N, K, qs(K // 2), r.integers(0, 120, (N, K // 16), dtype=np.uint8), 0.37)
    return FP.Pack(fmt, N, K, qs(K // 2), r.integers(100, 140, (N, K // 32), dtype=np.uint8))


def _dig(*arrs):
    h = hashlib.sha256()
    for a in arrs:
        if a is not None and not isinstance(a, (str, int)):
            h.update(np.ascontiguousarray(np.asarray(a)).tobytes())
        else:
            h.update(repr(a).encode())
    return h.hexdigest()[:16]


@pytest.mark.parametrize("fmt", ["q4_0", "q4_k", "q5_k", "nvfp4", "mxfp4"])
def test_mq_arrays_and_dequant_digests(fmt):
    p = _pack(fmt)
    assert _dig(*FP.mq_arrays(p)) == GOLDEN[fmt][0]
    assert _dig(pack_ref.dequant(p)) == GOLDEN[fmt][1]


def test_unknown_format_has_no_mq_form():
    assert FP.mq_arrays(FP.Pack("q8_0", N, K, np.zeros((N, K), np.uint8), np.zeros((N, K // 32), np.float16))) is None
