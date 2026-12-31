"""ext/csrc/fp4_rows.cu on every weight format it reads: the decoded matrix is the reference dequantized one bit for bit in fp16, the few-row product equals that
matrix's fp32 product for any N and both output types, and a row does not depend on how many rows run with it."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from kyojin_core.backends import foreign_quant_kernels as FQ, fp4_rows as F  # noqa: E402
from kyojin_core.backends.rocm.kernels import launch  # noqa: E402
from kyojin_core.ext.build import ROWS_READERS  # noqa: E402
from kyojin_core.weights import ggml_dequant as G  # noqa: E402
from kyojin_core.weights.fq_formats import ROWS_ONLY_FMTS  # noqa: E402

if F.lib() is None:
    pytest.skip("no matrix unit kernel for this GPU", allow_module_level=True)

CODES = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
D_AT = {"q2_k": (80, 82), "q3_k": (108,), "q6_k": (208,), "q4_k": (0, 2), "q5_k": (0, 2), "q4_1": (0, 2), "q5_1": (0, 2), "iq1_m": ()}      # fp16 fields of a block, else (0,)


def weights(fmt, n, k, seed=0):
    """(stored bytes, scales or None, the fp32 matrix without the global scale, global scale, exponent base)"""
    r = np.random.default_rng(seed)
    if fmt == "q4_one":                                         # Q4_K blocks of one scale, repacked (ext/csrc/q4_rows.cuh)
        from kyojin_core.backends.w4_gemm import one_scale_rows
        from tests.backends.test_w4_gemm import q4k
        blocks, w = q4k(n, k, True, seed)
        return one_scale_rows(torch.from_numpy(blocks.reshape(n, -1)), k).numpy(), None, w.astype(np.float32), 1.0, 0
    if fmt in ("fp8", "fp8b"):                                  # every finite e4m3 byte; the scales the loader makes: fp16 normals, the largest below 128
        q = r.integers(0, 127, (n, k), dtype=np.uint8) | (r.integers(0, 2, (n, k), dtype=np.uint8) << 7)
        s = np.exp2(r.uniform(-8, 6.9, (n, 1 if fmt == "fp8" else k // 32))).astype(np.float16)
        e, m = (q >> 3) & 15, (q & 7).astype(np.float32)
        v = np.where(e > 0, (1 + m / 8) * np.exp2(e.astype(np.float32) - 7), m * 2.0 ** -9) * np.where(q > 127, -1, 1)
        return q, s, (v * np.repeat(s.astype(np.float32), k // s.shape[1], 1)).astype(np.float32), 2.0 ** -12, 0
    if fmt not in ("nvfp4", "mxfp4"):
        _, be, bb = G.TYPES_BY_NAME[fmt.upper()]
        b = r.integers(0, 256, (n, k // be, bb), dtype=np.uint8)
        for at in D_AT.get(fmt, (0,)):
            b[..., at:at + 2] = (r.uniform(1e-5, 0.03, (n, k // be)) * r.choice([-1, 1], (n, k // be))).astype("<f2")[..., None].view(np.uint8)
        if fmt == "iq1_m":
            b[..., 55] = (b[..., 55] & 0x0f) | 0x20                     # the exponent bits of d: 2^-7 and below
        b = b.reshape(n, -1)
        return b, None, G.dequant(fmt.upper(), b, k), 1.0, 0
    q = r.integers(0, 256, (n, k // 2), dtype=np.uint8)
    w = np.stack([CODES[q & 15], CODES[q >> 4]], -1).reshape(n, k)
    if fmt == "nvfp4":                                          # every finite e4m3 byte, subnormal and negative ones too
        s = r.integers(0, 127, (n, k // 16), dtype=np.uint8) | (r.integers(0, 2, (n, k // 16), dtype=np.uint8) << 7)
        e, m = (s >> 3) & 15, (s & 7).astype(np.float32)
        v = np.where(e > 0, (1 + m / 8) * np.exp2(e.astype(np.float32) - 7), m * 2.0 ** -9) * np.where(s > 127, -1, 1)
        return q, s, (w * np.repeat(v, 16, 1)).astype(np.float32), 0.003, 0
    s = r.integers(112, 126, (n, k // 32), dtype=np.uint8)
    return q, s, w * np.repeat(np.exp2(s.astype(np.float32) - 120), 32, 1), 2.0 ** -7, 120


def handle(fmt, n, k, q, s, gs):
    """the weight object the loader hands to a linear"""
    if fmt in ("fp8", "fp8b", "mxfp4"):                         # codes and scales apart: the parts handle (mxfp4 rows are never joined here)
        from kyojin_core.weights.fp8_block import StoredFp8, join_rows
        j = None if fmt == "mxfp4" else join_rows(q, s)
        return StoredFp8(fmt, (n, k), *((_dev(q), _dev(s)) if j is None else (_dev(j), None)), gs)
    return SimpleNamespace(fmt=fmt, shape=(n, k), nbytes=q.nbytes, view=lambda: q, name="w")


def _dev(a):
    return None if a is None else torch.from_numpy(a).cuda()


@pytest.mark.parametrize("fmt", ROWS_READERS)
def test_decodes_the_reference_matrix(fmt):
    for n, k, seed in ((37, 1536, 5), (1024, 5120, 0), (1024, 5120, 1), (1024, 5120, 2)):      # millions of values: fp32 values halfway between two fp16 are rare
        q, s, w, _, base = weights(fmt, n, k, seed)
        got = F.decode(fmt, _dev(q), _dev(s), n, k, base).cpu().numpy()
        bad = got != w.astype(np.float16)
        assert not bad.any(), (fmt, int(bad.sum()), np.argwhere(bad)[:4].tolist(), got[bad][:4], w[bad][:4])


@pytest.mark.parametrize("fmt", ROWS_READERS)
@pytest.mark.parametrize("k,n", [(512, 1), (2048, 70), (5120, 1024), (1280, 131), (768, 12301), (768, 8200), (512, 6145)])      # 12301: a block of weight rows for every compute unit; 8200: the 12..16 row tile starts below that
def test_equals_dequantized(fmt, k, n):
    q, s, w, gs, base = weights(fmt, n, k)
    qs, meta, W = _dev(q), _dev(s), _dev(w.astype(np.float16)).double() * gs
    x = (torch.randn(64, k, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()
    want, size = (x.double() @ W.T).float(), float((x.double().abs() @ W.abs().T).max())
    row0 = None
    for m in (1, 5, 8, 9, 12, 16, 17, 31, 33, 64):
        for dt in (torch.float32, torch.float16):
            y = torch.full((m + 1, n + 3), 7.0, dtype=dt, device="cuda")
            launch(F.lib(fmt).fp4_rows_launch, x, qs, meta, gs, base, y, int(dt == torch.float32), m, n, k, k, n + 3)
            ulps = 1.5e-6 if fmt == "fp8b" else 6e-7 if fmt == "fp8" else 7e-7 if fmt == "nvfp4" else 5e-7               # nvfp4: 6.3e-7 over three draws of x, whatever the order of the sum; fp8b: blocks 2^15 apart, a few of them carry the sum (measured 9.7e-7)
            tol = ulps * size if dt == torch.float32 else 6e-4 * float(want.abs().max())       # fp32 sums: a few ulps of the sum of magnitudes
            assert float((y[:m, :n].float() - want[:m]).abs().max()) <= tol, (m, dt)
            assert bool((y[m] == 7).all()) and bool((y[:, n:] == 7).all())                       # nothing written outside [m, n]
            if dt == torch.float32:
                row0 = y[0, :n].clone() if row0 is None else row0
                assert torch.equal(y[0, :n], row0)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "q4_k", "q6_k", "q8_0"])
def test_a_row_keeps_its_bits_in_every_block_of_17_to_64_rows(fmt):
    """past 16 rows the block (row tiles, weight tiles, parts of K) follows the row count, the matrix rows per compute unit and the width: every choice gives
    the bits of the one-row launch, and writes nothing past [m, n]"""
    units = torch.cuda.get_device_properties(0).multi_processor_count
    for per_unit, k in ((50, 1024), (81, 1024), (106, 1024), (100, 16384), (210, 1024)):       # blocks of 5 | 4, 6, 7, long rows, 7 tiles in two waves
        n = per_unit * units + 3
        q, s, _, gs, base = weights(fmt, n, k)
        x = (torch.randn(64, k, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()
        qs, meta = _dev(q), _dev(s)

        def run(m):
            y = torch.full((m + 1, n + 3), 7.0, device="cuda")
            launch(F.lib(fmt).fp4_rows_launch, x, qs, meta, gs, base, y, 1, m, n, k, k, n + 3)
            assert bool((y[m] == 7).all()) and bool((y[:, n:] == 7).all()), (m, n, k)
            return y[:m, :n]

        one = run(1)
        for m in (17, 24, 25, 32, 40, 41, 48, 56, 63, 64):
            y = run(m)
            assert torch.equal(y[:1], one) and torch.equal(y[:16], run(16)), (m, n, k)
            if m == 64:
                full = y
        for m in (17, 24, 25, 32, 40, 41, 48, 56, 63):
            assert torch.equal(run(m), full[:m]), (m, n, k)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4"])
@pytest.mark.parametrize("windows", [4, 9])                     # of the kernel: a warp has one, or 3 | 2
def test_block_scaled_past_6144_rows(fmt, windows):
    """gfx11 takes other blocks there up to 16 rows: the same products, and a row keeps its bits at 17 rows and more"""
    test_equals_dequantized(fmt, windows * F.lib(fmt).fp4_rows_window(), 6200)


@pytest.mark.parametrize("fmt", sorted(ROWS_ONLY_FMTS))
def test_served_linear_of_a_format_only_this_kernel_reads(fmt, monkeypatch):
    """1..64 rows on the stored weights, more through its decode + GEMM, one entry (FQ.linear)"""
    n, k = 300, 1024
    q, s, w, gs, _ = weights(fmt, n, k, 3)
    h = handle(fmt, n, k, q, s, gs)
    owner, W = SimpleNamespace(), _dev(w.astype(np.float16)).double() * gs
    x = (torch.randn(200, k, generator=torch.Generator().manual_seed(2)) * 0.05).half().cuda()
    assert F.loadable((fmt, "q4_k"), {fmt}, "cuda") == ("q4_k",)                                       # opt-in
    monkeypatch.setenv("KYOJIN_STORED_ROWS", "1")
    assert FQ.can_handle_dense(x, h) and F.loadable((fmt,), {fmt}, "cuda") == (fmt,) and F.loadable((fmt,), set(), "cuda") == ()
    want = (x.double() @ W.T).float()
    for m in (1, 9, 64, 65, 200):
        y = FQ.linear(owner, x[:m], h).float()
        assert y.shape == (m, n) and float((y - want[:m]).abs().max()) <= 2e-3 * float(want.abs().max()), m


@pytest.mark.parametrize("fmt", sorted(ROWS_ONLY_FMTS))
def test_the_loader_keeps_these_formats_stored(fmt, monkeypatch):
    """a linear weight of a GGUF pack stays in its stored bytes and is served from them (KYOJIN_STORED_ROWS)"""
    monkeypatch.setenv("KYOJIN_STORED_ROWS", "1")
    from kyojin_core.backends import torch_weights_backend as TW
    n, k = 300, 1024
    q, s, _, gs, _ = weights(fmt, n, k, 3)
    t = handle(fmt, n, k, q, s, gs)
    kept = TW.KIT.weights({"w": t}, "cuda", (), (), {"w"}, F.loadable(FQ.ForeignQuantMixin.raw_dense_fmts, {fmt}, "cuda"))._unserved("w", t)
    assert kept is t and FQ.can_handle_dense(torch.zeros(1, k, device="cuda").half(), kept)


@pytest.mark.parametrize("fmt", ["fp8", "fp8b"])
def test_joined_fp8_rows_give_the_same_bits(fmt):
    """the scales behind each row or in their own array: one matrix"""
    from kyojin_core.weights.fp8_block import join_rows
    for n, k in ((70, 2048), (1024, 4096), (131, 1280)):
        q, s, _, gs, _ = weights(fmt, n, k)
        joined, qs, meta = _dev(join_rows(q, s)), _dev(q), _dev(s)
        assert torch.equal(F.decode(fmt, joined, None, n, k), F.decode(fmt, qs, meta, n, k))
        x = (torch.randn(64, k, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()
        for m in (1, 8, 64):
            a, b = (torch.zeros((m, n), device="cuda") for _ in range(2))
            launch(F.lib(fmt).fp4_rows_launch, x, joined, None, gs, 0, a, 1, m, n, k, k, n)
            launch(F.lib(fmt).fp4_rows_launch, x, qs, meta, gs, 0, b, 1, m, n, k, k, n)
            assert torch.equal(a, b), (n, k, m)


def test_refuses_what_it_cannot_read():
    q, s, _, gs, _ = weights("nvfp4", 16, 512)
    qs, meta, x, y = torch.from_numpy(q).cuda(), torch.from_numpy(s).cuda(), torch.zeros(65, 512, device="cuda").half(), torch.zeros(65, 16, device="cuda")
    for m, k in ((65, 512), (0, 512), (4, 480), (4, 128)):
        with pytest.raises(RuntimeError):
            launch(F.lib().fp4_rows_launch, x, qs, meta, gs, 0, y, 1, m, 16, k, 512, 16)


@pytest.mark.parametrize("one_scale", [True, False])
def test_both_stored_forms_of_q4_k(one_scale):
    """a Q4_K matrix uploaded in the one-scale form has shorter rows than this kernel reads: every row count still gives the product of its weights"""
    from tests.backends.test_w4_gemm import q4k
    n, k = 512, 2048
    blocks, dense = q4k(n, k, one_scale)[:2]
    raw = np.ascontiguousarray(blocks).reshape(-1).view(np.uint8)
    w, owner = SimpleNamespace(fmt="q4_k", shape=(n, k), view=lambda: raw), SimpleNamespace()
    ent = FQ._upload_dense(owner, w, torch.device("cuda", 0))
    assert FQ._w4_gemm.is_one_scale(ent) == (one_scale and hasattr(FQ._get_ext(), "FQ_Q4_ONE_SCALE"))
    d = torch.from_numpy(np.asarray(dense, np.float32)).cuda().reshape(n, k)
    x = torch.randn(48, k, generator=torch.Generator().manual_seed(3)).half().cuda()
    for M in (1, 2, 8, 17, 24, 32, 48):
        got, exact = FQ.linear(owner, x[:M], w).float(), x[:M].float() @ d.T
        assert ((got - exact).norm(dim=1) / exact.norm(dim=1)).max().item() < 2e-2, M


def test_the_first_row_count_depends_on_the_width():
    """one-scale Q4_K leaves the int8 rows from 9, 2, then 4 rows as its matrices get wider; NVFP4 on the int8 matrix instruction keeps them on the widest"""
    from kyojin_core.backends.linear_route import TENSOR_CORE, WMMA, few_range
    assert [few_range("q4_one", TENSOR_CORE, k)[0] for k in (2048, 4096, 6656, 8192, 19968)] == [9, 2, 2, 4, 4]
    assert few_range("q4_one", WMMA, 6656) == few_range("q4_one", WMMA, 19968) == (17, 48)
    assert few_range("nvfp4", WMMA, 6656) == (4, 64) and few_range("nvfp4", WMMA, 8192) == (17, 64)
    assert few_range("q4_k", TENSOR_CORE, 19968) == few_range("q4_k", TENSOR_CORE) == (2, 64) and few_range("none", TENSOR_CORE, 512) == ()


@pytest.mark.parametrize("fmt", ["q4_k", "q6_k"])
def test_fp16_rows_never_take_the_int8_kernels(fmt):
    """a matrix marked fp16_rows: this kernel from the first row, the bits its rows have inside a wider call; Q4_K keeps the form this kernel reads"""
    from tests.backends.test_w4_gemm import q4k
    n, k = 512, 2048
    raw = np.ascontiguousarray(q4k(n, k, True)[0] if fmt == "q4_k" else weights(fmt, n, k)[0]).reshape(-1).view(np.uint8)
    w, owner = SimpleNamespace(fmt=fmt, shape=(n, k), view=lambda: raw, fp16_rows=True), SimpleNamespace()
    ent = FQ._upload_dense(owner, w, torch.device("cuda", 0))
    assert F.span(ent, "cuda")[0] == 1 and ent.span(0, 256).fp16_rows and not FQ._w4_gemm.is_one_scale(ent)
    x = torch.randn(32, k, generator=torch.Generator().manual_seed(3)).half().cuda()
    wide = F.product(ent, x, torch.float16)
    for M in (1, 8, 16):
        assert torch.equal(FQ.linear(owner, x[:M], w), wide[:M]), M
    w.in_perm = torch.from_numpy(np.roll(np.arange(k), 37)).cuda()      # stored columns in another order: W x = W_stored x[..., perm]
    assert torch.equal(FQ.linear(owner, x[:, torch.argsort(w.in_perm)], w), wide)


def test_a_wide_q8_0_projection_of_a_fused_span_reads_its_stored_bytes():
    """from linear_route.STORED_SEGMENT_K the segment is the matrix every other route reads (no split copy) and goes through this kernel: its bits, at any row count,
    within the fp16 rounding of the weight (3e-4) of the exact product; a narrower one keeps the split planes"""
    from kyojin_core.backends import torch_patterns as TP
    from kyojin_core.backends.linear_route import STORED_SEGMENT_K as K
    from kyojin_core.backends.rocm.kernels import fused_proj as FP
    if not F.serves_from_one("q8_0", K, "cuda"):
        pytest.skip("Q8_0 rows stay on the segmented launch here")
    dev = torch.device("cuda", 0)
    be = SimpleNamespace(K=SimpleNamespace(_kern=lambda name: FP, segmented=lambda k, T=1: True), DEVICE=SimpleNamespace(linear_steps=()))
    q, _, dense, _, _ = weights("q8_0", 512, K)
    w = handle("q8_0", 512, K, q, None, 1.0)
    pl = TP.planes(be, "wide", w, dev)
    ent = FQ._upload_dense(be, w, dev)
    assert pl[0] is ent.qs and pl[1] is None and TP.planes(be, "wide", w, dev) is pl
    nq = weights("q8_0", 512, K // 2)[0]
    assert TP.planes(be, "narrow", handle("q8_0", 512, K // 2, nq, None, 1.0), dev)[2] == FP.F_Q8
    seg = FP.Seg(pl[0], pl[1], pl[4], pl[5], 0, pl[2], pl[3], "o")
    x = torch.randn(8, K, generator=torch.Generator().manual_seed(4)).half().cuda()
    want = x.double() @ torch.from_numpy(dense).cuda().double().T
    wide = F.product(ent, x, torch.float32)
    for M in (1, 2, 4, 8):
        for rows in (x[:M], x[:M].float()):
            TP.launch(be, [seg], [rows, None, None], M)
            assert seg.out.dtype == torch.float32 and torch.equal(seg.out, wide[:M]), M
    assert ((wide.double() - want).norm() / want.norm()).item() < 3e-4
