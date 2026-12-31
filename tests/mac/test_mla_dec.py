"""Parity of the absorbed-MLA decode kernels vs the fp32 reference: matrix-unit split-K (mla_dec_nax) and the split-K vec kernel (kinds 0 / 1 / 2). Runs without pytest: python tests/mac/test_mla_dec.py"""
import pytest

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
pytest.importorskip("mlx")
import mlx.core as mx

pytest.importorskip("mlx")
from kyojin_core.ext.mlx import mla_dec_nax as MN
pytest.importorskip("mlx")
from kyojin_core.ext.mlx import mla_decode_vec as MV
from tests.mlx.attn_oracles import mla_decode  # noqa: E402

SC = 576 ** -0.5


def mk(nh, T, C, off, dt, seed=0):
    k = mx.random.split(mx.random.key(seed), 5)
    buf = mx.random.normal((1, 1, C, 576), key=k[0]).astype(dt)
    qa = mx.random.normal((1, nh, T, 512), key=k[1]).astype(dt)
    qp = mx.random.normal((1, nh, T, 64), key=k[2]).astype(dt)
    sk = mx.random.normal((nh,), key=k[3])
    return qa, qp, buf, mx.array([off], dtype=mx.int32), sk


def err(a, b):
    return float(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max())


def test_nax():
    if not MN.nax_ok():
        print("nax: no NAX hardware, skipped")
        return
    for (nh, T, C, off, dt, win, sink) in itertools.product([64, 128], [1, 3, 8], [4096], [5, 700, 4000], [mx.float16, mx.bfloat16], [0, 128], [False, True]):
        off = min(off, C - T)
        qa, qp, buf, o, sk = mk(nh, T, C, off, dt)
        got = MN.attend(qa, qp, buf, o, sk if sink else None, SC, win)
        ref = mla_decode(qa, qp, buf, o, 0, None, sk if sink else None, SC, win)
        e = err(got, ref)
        assert e < 3e-2, (nh, T, off, dt, win, sink, e)
    print("nax ok")


def test_vec_split():
    nh, C = 64, 4096
    for (T, off, split) in itertools.product([1, 4], [9, 2000, 4000], [1, 4, 16]):
        off = min(off, C - T)
        MV.SPLIT = split
        qa, qp, buf, o, sk = mk(nh, T, C, off, mx.float16)
        keep = mx.random.uniform(shape=(1, 1, T, C), key=mx.random.key(5)) < 0.5
        ar = mx.arange(300, dtype=mx.int32) * max(1, (off + 1) // 300)
        ids = mx.where(ar <= off, ar, -1)[None, None, :] + mx.zeros((1, T, 1), dtype=mx.int32)
        for kind, extra, win in [(0, None, 0), (0, None, 128), (1, keep, 0), (2, ids, 0)]:
            got = MV.attend(qa, qp, buf, o, kind, extra, sk, SC, win)
            ref = mla_decode(qa, qp, buf, o, kind, extra, sk, SC, win)
            assert err(got, ref) < 3e-2, (T, off, split, kind, win, err(got, ref))
    MV.SPLIT = -1
    print("vec split ok")


def test_vec_nope():
    """NoPE latent (glm5_next, rope_dim 0): q_pe [1, nh, T, 0], buf [1, 1, C, 512]; every kind vs the fp32 reference, the kernel never reads the rope part."""
    nh, C = 64, 4096
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)                              # another test module may leave the CPU as the default device
    try:
        _vec_nope(nh, C)
    finally:
        mx.set_default_device(prev)
        MV.SPLIT = -1
    print("vec nope ok")


def _vec_nope(nh, C):
    for (T, off, split, dt) in itertools.product([1, 4], [9, 2000, 4000], [1, 8], [mx.float16, mx.float32]):
        off = min(off, C - T)
        MV.SPLIT = split
        k = mx.random.split(mx.random.key(7), 4)
        buf = mx.random.normal((1, 1, C, 512), key=k[0]).astype(dt)
        qa = mx.random.normal((1, nh, T, 512), key=k[1]).astype(dt)
        qp = mx.zeros((1, nh, T, 0), dtype=dt)
        sk = mx.random.normal((nh,), key=k[2])
        o = mx.array([off], dtype=mx.int32)
        keep = mx.random.uniform(shape=(1, 1, T, C), key=mx.random.key(5)) < 0.5
        ar = mx.arange(300, dtype=mx.int32) * max(1, (off + 1) // 300)
        ids = mx.where(ar <= off, ar, -1)[None, None, :] + mx.zeros((1, T, 1), dtype=mx.int32)
        for kind, extra, win, sink in [(0, None, 0, None), (0, None, 128, sk), (1, keep, 0, sk), (2, ids, 0, None)]:
            got = MV.attend(qa, qp, buf, o, kind, extra, sink, 512 ** -0.5, win)
            ref = mla_decode(qa, qp, buf, o, kind, extra, sink, 512 ** -0.5, win)
            assert err(got, ref) < (3e-2 if dt == mx.float16 else 2e-3), (T, off, split, dt, kind, win, err(got, ref))


if __name__ == "__main__":
    test_nax()
    test_vec_split()
    test_vec_nope()
