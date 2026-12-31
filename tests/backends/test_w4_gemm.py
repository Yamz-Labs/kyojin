# SPDX-License-Identifier: MIT
"""Prompt GEMM on packed 4-bit weights (ext/csrc/w4_gemm.cu, backends/w4_gemm.py): the route rule and the one-scale check on the CPU; on a card, the weights
the kernel decodes (identity rows) bit-equal to a NumPy decode, both routes against the fp64 product."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import linear_route as lr
from kyojin_core.backends import w4_gemm as wg
from kyojin_core.graph.stored_matrix import StoredMatrix

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm card")


def q4k(n, k, one_scale, seed=0):
    """random Q4_K blocks [n, k / 256, 144] and their fp32 values, rounded to fp16 (scale * code - min, as the dequant kernels do)"""
    r = np.random.default_rng(seed)
    B = k // 256
    d, dm = (r.uniform(lo, hi, (n, B)).astype(np.float16) for lo, hi in ((1e-3, 3e-3), (2e-4, 6e-4)))
    sc, mn = ((np.repeat(r.integers(1, hi, (n, B, 1)), 8, 2) if one_scale else r.integers(0, 64, (n, B, 8))) for hi in (2, 64))
    codes = r.integers(0, 16, (n, B, 256))
    head = np.concatenate([sc[..., :4] | (sc[..., 4:] >> 4) << 6, mn[..., :4] | (mn[..., 4:] >> 4) << 6, (sc[..., 4:] & 15) | (mn[..., 4:] & 15) << 4], -1)
    c = codes.reshape(n, B, 4, 2, 32)
    blocks = np.concatenate([d[..., None].view(np.uint8), dm[..., None].view(np.uint8), head.astype(np.uint8),
                             (c[..., 0, :] | c[..., 1, :] << 4).astype(np.uint8).reshape(n, B, 128)], -1)
    s, m = (np.repeat((a.astype(np.float32)[..., None] * b.astype(np.float32)).astype(np.float32), 32, 2) for a, b in ((d, sc), (dm, mn)))
    return blocks, (s * codes.astype(np.float32) - m).astype(np.float16).reshape(n, k)


def nvfp4(n, k, gs, seed=0):
    r = np.random.default_rng(seed)
    codes, sb = r.integers(0, 16, (n, k)), r.integers(0, 0x7f, (n, k // 16)).astype(np.uint8)
    e, f = sb >> 3, (sb & 7).astype(np.float64)
    scale = np.where(e == 0, f / 8 * 2.0 ** -6, (1 + f / 8) * 2.0 ** (e.astype(np.float64) - 7))
    lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0.0, -.5, -1, -1.5, -2, -3, -4, -6])
    w = ((lut[codes] * np.repeat(scale, 16, 1)).astype(np.float32) * np.float32(gs)).astype(np.float16)
    return (codes[:, ::2] | codes[:, 1::2] << 4).astype(np.uint8), sb, w


def matrix(fmt, n, k, gs=1.0, **parts):
    return StoredMatrix.of(fmt, n, k, gs=gs, **{a: torch.from_numpy(v).cuda() for a, v in parts.items()})


def test_prompt_route():
    T, W = lr.TENSOR_CORE, lr.WMMA
    for unit in (T, W):
        assert lr.prompt_route("q4_k", unit, 2048, 4096, False) == lr.PACKED_GEMM
        assert lr.prompt_route("q4_k", unit, 512, 256, False) == lr.DEQUANT_GEMM           # one or two column blocks: the card idles
        assert lr.prompt_route("q4_k", unit, 512, 256, True) == lr.DEQUANT_GEMM
        assert lr.prompt_route("nvfp4", unit, 2048, 19968, False) == lr.DEQUANT_GEMM
        assert lr.prompt_route("q8_0", unit, 512, 19968, False) == lr.DEQUANT_GEMM
        assert lr.prompt_route("q4_k", unit, 2048, 4096, True) == lr.PACKED_GEMM_INT8
    assert [lr.prompt_route("nvfp4", u, rows, 4096, False) for u, rows in ((T, 128), (T, 512), (T, 513), (W, 512))] == [lr.DEQUANT_GEMM, lr.PACKED_GEMM, lr.DEQUANT_GEMM, lr.PACKED_GEMM]


def test_int8_is_opt_in(monkeypatch):
    k = 512
    one, many = (torch.from_numpy(q4k(4096, k, o)[0].reshape(4096, -1)) for o in (True, False))
    monkeypatch.setattr(wg, "lib", lambda: True)
    monkeypatch.setattr(wg._caps, "on_accel", lambda dev: True)
    monkeypatch.setattr(wg._caps, "fed", lambda dev: False)
    monkeypatch.setattr(wg, "unit", lambda: lr.WMMA)
    routes = lambda: [wg.route(StoredMatrix.of("q4_k", 4096, k, qs=q), 256, None) for q in (wg.one_scale_rows(one, k), many)]
    monkeypatch.delenv("KYOJIN_PF_INT8", raising=False)
    assert routes() == [lr.PACKED_GEMM] * 2
    monkeypatch.setenv("KYOJIN_PF_INT8", "1")
    assert routes() == [lr.PACKED_GEMM_INT8, lr.PACKED_GEMM]


def decode_one_scale(rows, k):
    n, nb = rows.shape[0], k // 256
    c = rows[:, :128 * nb].reshape(n, nb, 4, 1, 32)
    codes = np.concatenate([c & 15, c >> 4], 3).reshape(n, nb, 256).astype(np.float32)
    h = rows[:, 128 * nb:132 * nb].copy().view(np.float16).reshape(n, nb, 2).astype(np.float32)
    m = h[..., 1] * rows[:, 132 * nb:133 * nb].astype(np.float32)
    return (h[..., :1] * codes - m[..., None]).astype(np.float16).reshape(n, k)


def test_one_scale_rows(monkeypatch):
    n, k = 5, 1024
    blocks, w = q4k(n, k, True)
    monkeypatch.setattr(wg, "PACK_BLOCKS", 8)              # two rows at a time
    rows = wg.one_scale_rows(torch.from_numpy(blocks.reshape(n, -1)), k)
    assert rows.shape == (n, 544) and np.array_equal(decode_one_scale(rows.numpy(), k), w)
    assert wg.one_scale_rows(torch.from_numpy(blocks[:, :1].reshape(n, -1)), 256) is None          # as wide as a block: the width could not tell the form
    for byte in range(4, 16):                              # one differing sub-block multiplier anywhere: the blocks stay
        c = blocks.copy()
        c[3, 1, byte] ^= 1
        assert wg.one_scale_rows(torch.from_numpy(c.reshape(n, -1)), k) is None, byte


@gpu
@pytest.mark.parametrize("n,k", [(130, 512), (37, 1024), (256, 256)])
def test_decoded_weights_bit_equal(n, k):
    eye = torch.eye(k, dtype=torch.float16, device="cuda")
    for one in (True, False):
        blocks, w = q4k(n, k, one)
        m = matrix("q4_k", n, k, qs=blocks.reshape(n, -1))
        assert np.array_equal(wg.product(m, eye).T.cpu().numpy(), w), one
        if one and k > 256:
            m.qs = wg.one_scale_rows(m.qs, k)
            assert wg.is_one_scale(m) and np.array_equal(wg.product(m, eye).T.cpu().numpy(), w)
    qs, sb, w = nvfp4(n, k, 0.0137)
    assert np.array_equal(wg.product(matrix("nvfp4", n, k, 0.0137, qs=qs, meta=sb), eye).T.cpu().numpy(), w)


@gpu
@pytest.mark.parametrize("rows", [1, 17, 130, 517])
def test_product_error(rows):
    n, k = 250, 2048
    x = torch.randn((rows, k), generator=torch.Generator().manual_seed(1)).half().cuda()
    blocks, w = q4k(n, k, True)
    m, ref = matrix("q4_k", n, k, qs=wg.one_scale_rows(torch.from_numpy(blocks.reshape(n, -1)), k).numpy()), x.double() @ torch.from_numpy(w).cuda().double().T
    err = lambda y: float((y.double() - ref).norm() / ref.norm())
    assert err(wg.product(m, x)) < 4e-4
    q, s = wg.int8_rows(x)
    a = x.view(rows, -1, 256).float()
    assert int((q.view(rows, -1, 256).float() - (a * (127 / a.abs().amax(-1, keepdim=True))).round()).abs().max()) <= 1
    assert torch.allclose(s[..., 1], s[..., 0] * q.view(rows, -1, 256).float().sum(-1))
    assert err(wg.product(m, x, (q, s))) < 1.2e-2            # int8 rounding of Gaussian rows: 0.7 %


@gpu
@pytest.mark.parametrize("n,k", [(37, 512), (250, 6656), (64, 9216)])
def test_one_scale_rows_every_launch_bit_equal(n, k):
    """1..16 rows (each GEMV kernel) and the dequant: the one-scale form gives the bits of the 144-byte blocks"""
    from kyojin_core.backends import foreign_quant_kernels as fq
    ext, dev = fq._ext(), torch.device("cuda", 0)
    if not hasattr(ext, "FQ_Q4_ONE_SCALE"):
        pytest.skip("extension built before the one-scale rows")
    blocks = torch.from_numpy(q4k(n, k, True)[0].reshape(n, -1)).cuda()
    rows = wg.one_scale_rows(blocks, k)
    a, b = (torch.empty((n, k), dtype=torch.float16, device=dev) for _ in range(2))
    ext.fq_dequant_q4_k(blocks, a), ext.fq_dequant_q4_k(rows, b)
    assert torch.equal(a, b)
    for M in range(1, 17):
        x, ys = torch.randn((M, k), device=dev).half(), []
        for qs in (blocks, rows):
            for wmma in (False, True):
                y = torch.zeros((M, n), device=dev)
                if not wmma:
                    fq._gemv(ext, "q4_k", x, qs, None, 1.0, y, M, k, dev)
                elif not fq._caps.of(dev).nn_prefill_gemm or not fq._kq_wmma("q4_k", x, qs, y, M, k, dev):
                    continue
                ys.append(y)
        h = len(ys) // 2
        assert all(torch.equal(ys[i], ys[h + i]) for i in range(h)), M


@gpu
def test_int8_rows_edge_values():
    x = torch.zeros((3, 512), dtype=torch.float16, device="cuda")
    x[1, 3], x[2, 7] = float("inf"), -65504.0
    q, s = wg.int8_rows(x)
    assert torch.isfinite(s).all() and (int(q[1, 3]), int(q[2, 7]), int(q.ne(0).sum())) == (127, -127, 2)


@gpu
@pytest.mark.parametrize("rows", [1, 75, 130])
def test_slabs_of_k(rows):
    """w4_gemm with the K walk cut in slabs: every count keeps the error of one walk against fp64, and the same bits from run to run"""
    n, k = 251, 6656
    x = torch.randn((rows, k), generator=torch.Generator().manual_seed(2)).half().cuda()
    for fmt, gs in (("q4_k", 0.0), ("nvfp4", 0.0137)):
        if fmt == "q4_k":
            blocks, w = q4k(n, k, False)
            m = matrix(fmt, n, k, qs=blocks.reshape(n, -1))
        else:
            qs, sb, w = nvfp4(n, k, gs)
            m = matrix(fmt, n, k, gs, qs=qs, meta=sb)
        ref = x.double() @ torch.from_numpy(w).cuda().double().T
        pitch = n + 1

        def run(s):
            y = torch.empty((rows, pitch), dtype=torch.float16, device="cuda")
            part = torch.empty((s, rows, pitch), dtype=torch.float32, device="cuda")
            wg.launch(wg.lib().w4_gemm_f16, wg.FMT_ID[fmt], x, m.qs, m.meta, float(m.gs), y, rows, n, k, k, pitch, part, s)
            return y[:, :n]

        one = float((run(1).double() - ref).norm() / ref.norm())
        for s in (2, 3, 7):
            y = run(s)
            assert float((y.double() - ref).norm() / ref.norm()) < 1.05 * one + 1e-5, (fmt, s)
            assert torch.equal(y, run(s)), (fmt, s)


@gpu
@pytest.mark.parametrize("fmt", ["one_scale", "blocks", "nvfp4"])
def test_slabs_give_the_same_bits_every_run(fmt):
    """many blocks in flight, repeated: a race in the slab kernel shows here and not in two runs (a format with no slabs takes its one walk)"""
    n, k, rows = 250, 2048, 2048
    x = torch.randn((rows, k), generator=torch.Generator().manual_seed(3)).half().cuda()
    if fmt == "nvfp4":
        qs, sb, _ = nvfp4(n, k, 0.0137)
        m, fid = matrix("nvfp4", n, k, 0.0137, qs=qs, meta=sb), wg.FMT_ID["nvfp4"]
    else:
        raw = torch.from_numpy(q4k(n, k, True)[0].reshape(n, -1))
        m = matrix("q4_k", n, k, qs=(wg.one_scale_rows(raw, k) if fmt == "one_scale" else raw).numpy())
        fid = wg.ONE_SCALE_ID if fmt == "one_scale" else wg.FMT_ID["q4_k"]
    y, part = torch.empty((rows, n), dtype=torch.float16, device="cuda"), torch.empty((2, rows, n), dtype=torch.float32, device="cuda")
    first = None
    for i in range(100):
        wg.launch(wg.lib().w4_gemm_f16, fid, x, m.qs, m.meta, float(m.gs), y, rows, n, k, k, n, part, 2)
        first = y.clone() if first is None else first
        assert torch.equal(y, first), i


@gpu
def test_slab_count():
    """slabs only where the blocks do not cover the card, the K walk is long enough and the shape is no 8-bit route"""
    so = wg.lib()
    assert so.w4_gemm_splits(wg.FMT_ID["nvfp4"], 128, 1 << 20, 6656) == 1       # many blocks
    assert so.w4_gemm_splits(wg.FMT_ID["nvfp4"], 128, 6144, 1024) == 1         # a short walk
    assert 1 <= so.w4_gemm_splits(wg.FMT_ID["nvfp4"], 128, 6144, 19968) <= 8
