# SPDX-License-Identifier: MIT
"""The absorbed-MLA Metal kernels at latent widths other than 512 (and ropes other than 64 where the kernel takes them) against fp32 references."""
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx import mla_dec_nax as MN  # noqa: E402
from kyojin_core.ext.mlx import mla_decode_vec as MV  # noqa: E402
from kyojin_core.ext.mlx import mla_flash_pf as F  # noqa: E402
from kyojin_core.ext.mlx import metal_nax  # noqa: E402
from kyojin_core.ext.mlx import sparse_attn as SA  # noqa: E402
from tests.mlx.attn_oracles import mla_decode  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="no Metal GPU")
nax = pytest.mark.skipif(not metal_nax.nax_available(), reason="no matrix units")


@pytest.fixture(autouse=True)
def on_gpu():
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(prev)


def rows(nh, T, C, R, P, dt=mx.float16, seed=0):
    k = mx.random.split(mx.random.key(seed + R + P), 4)
    n = lambda s, i: (mx.random.normal(s, key=k[i]) * 0.7).astype(dt)                              # noqa: E731
    return n((1, nh, T, R), 0), n((1, nh, T, P), 1), n((1, 1, C, R + P), 2), mx.random.normal((nh,), key=k[3])


def err(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float(mx.linalg.norm(a - b) / mx.linalg.norm(b))


@pytest.mark.parametrize("R,P", [(512, 64), (256, 64), (128, 0), (384, 64), (64, 64), (320, 0)])
def test_vector_decode(R, P):
    assert MV.takes(R, P)
    qa, qp, buf, sk = rows(32, 3, 2048, R, P)
    off = mx.array([1500], dtype=mx.int32)
    ids = mx.broadcast_to(mx.arange(0, 1500, 5, dtype=mx.int32), (1, 3, 300))
    for kind, extra, win in ((0, None, 0), (0, None, 128), (2, ids, 0)):
        a = (qa, qp, buf, off, kind, extra, sk, (R + P) ** -0.5, win)
        assert err(MV.attend(*a), mla_decode(*a)) < 2e-3, (kind, win)


@nax
@pytest.mark.parametrize("R,P", [(512, 64), (256, 64), (128, 64), (384, 128), (256, 128), (512, 0), (256, 0)])
def test_matrix_decode(R, P):
    qa, qp, buf, sk = rows(32, 3, 4096, R, P)
    off = mx.array([3000], dtype=mx.int32)
    assert MN.supported(qa, qp, buf)
    for win in (0, 128):
        assert err(MN.attend(qa, qp, buf, off, sk, (R + P) ** -0.5, win), mla_decode(qa, qp, buf, off, 0, None, sk, (R + P) ** -0.5, win)) < 2e-3


@nax
@pytest.mark.parametrize("R,P", [(512, 64), (256, 64), (128, 32), (384, 16)])
def test_prompt_rows_over_key_lists(R, P):
    T, N, W = 40, 600, 200
    qa, qp, buf, sk = rows(32, T, N, R, P)
    ids = mx.sort(mx.random.randint(0, N, (1, T, W), key=mx.random.key(3)), axis=-1).astype(mx.int32)
    assert F.supported(qa, qp, buf, ids, sk)
    for sinks in (None, sk):
        assert err(F.attend(qa, qp, buf, ids, (R + P) ** -0.5, sinks), F.reference(qa, qp, buf, ids, (R + P) ** -0.5, sinks)) < 3e-3
    got = SA.latent_attention(qa, buf[..., :R], ids, R ** -0.5)
    assert err(got, F.reference(qa, qp * 0, buf, ids, R ** -0.5)) < 3e-3


@pytest.mark.parametrize("R,P", [(256, 64), (384, 64), (256, 0)])
def test_session_launch(R, P):
    """one launch over several sessions == one launch per session, bit by bit"""
    N, T, C, sc = 3, 2, 1536, (R + P) ** -0.5
    qa, qp, buf, sk = rows(32, N * T, C, R, P)
    bufs = [buf, buf * 0.5, buf * 2]
    at = [3, 1400, 700]
    pos = mx.array([p + i for p in at for i in range(T)], dtype=mx.int32)
    forms = [(MV.attend_sessions, MV.attend, (0, None))] if MV.takes(R, P) else []
    if MN.nax_ok() and MN.supported(qa[:, :, :T], qp[:, :, :T], buf):
        forms.append((MN.attend_sessions, MN.attend, ()))
    assert forms
    for many, one, mid in forms:
        got = many(qa, qp, bufs, pos, *mid, sk, sc, 0)
        for i in range(N):
            s = slice(i * T, (i + 1) * T)
            want = one(mx.contiguous(qa[:, :, s]), mx.contiguous(qp[:, :, s]), bufs[i], pos[i * T:i * T + 1], *mid, sk, sc, 0)
            assert mx.array_equal(got[:, :, s], want), (one.__module__, i)


def test_the_limits_are_the_lanes_and_the_accumulators():
    assert not MV.takes(1024, 64) and not MV.takes(480, 64) and not MV.takes(512, 32)
    assert not SA.takes(1024) and not SA.takes(320)


@pytest.mark.parametrize("H,T,R,P,window,at", [(64, 6, 512, 64, 0, 9000), (64, 3, 512, 64, 128, 8300), (40, 8, 256, 64, 0, 37), (64, 5, 384, 0, 0, 9100)])
def test_block_kernel_equals_the_head_split_body(monkeypatch, H, T, R, P, window, at):
    """the block kernel == the head-split body at fp16 rounding: sink, window, partial row groups, empty key ranges; and a session among others keeps its bits"""
    if not MN.nax_ok():
        pytest.skip("needs the matrix units")
    C, sc = 9216 if H * T > 256 else 16384, (R + P) ** -0.5
    qa, qp, buf, sk = rows(H, 2 * T, C, R, P)
    one = lambda i: (mx.contiguous(qa[:, :, i * T:(i + 1) * T]), mx.contiguous(qp[:, :, i * T:(i + 1) * T]), buf, mx.array([at], dtype=mx.int32), sk, sc, window)
    assert MN._blk_takes(H * T, C)
    got = [MN.attend(*one(i)) for i in range(2)]
    pos = mx.array([at + i for _ in range(2) for i in range(T)], dtype=mx.int32)
    both = MN.attend_sessions(qa, qp, [buf, buf], pos, sk, sc, window)
    assert mx.array_equal(both, mx.concatenate(got, 2))
    monkeypatch.setattr(MN, "BLOCKS", False)
    want = MN.attend(*one(0)).astype(mx.float32)
    assert float(mx.abs(got[0].astype(mx.float32) - want).max()) <= 4e-3 * float(mx.abs(want).max())


def test_shapes_of_the_block_kernel():
    assert all(MN._blk_takes(64 * g, 16384) for g in (3, 5, 6, 8)) and MN._blk_takes(320, 8192) and not MN._blk_takes(192, 8192) and not any(MN._blk_takes(64 * g, 131072) for g in (1, 2, 4)) and not MN._blk_takes(512, 4096)
