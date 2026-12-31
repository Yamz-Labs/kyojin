"""K-quant / IQ4_XS q8_1 GEMV: the multi-token form (2..8 rows, one block per output row for all tokens, weights read once) is
bit-identical to one launch per row, and matches the fp16 dequant oracle."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.foreign_quant_kernels import KQ_BLOCK_BYTES

# fp16 scale fields per 256-block (byte offsets): d / dmin of Q4_K / Q5_K, d of Q6_K / Q3_K / IQ4_XS
_SCALE_OFFS = {"q4_k": (0, 2), "q5_k": (0, 2), "q6_k": (208,), "q3_k": (108,), "iq4_xs": (0,)}


def _gpu():
    return torch.cuda.is_available()


def _ext():
    from kyojin_core.ext import load_ext
    return load_ext()


def _packed(fmt, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    bb = KQ_BLOCK_BYTES[fmt]
    raw = torch.randint(0, 256, (n, k // 256, bb), generator=g, dtype=torch.uint8)
    for off in _SCALE_OFFS[fmt]:                                      # finite, model-sized block scales
        d = (torch.rand(n, k // 256, generator=g) * 2e-3 + 1e-3).half().view(torch.uint8).view(n, k // 256, 2)
        raw[:, :, off:off + 2] = d
    return raw.reshape(n, (k // 256) * bb).contiguous().cuda()


def _mma_used(fmt, M, k):
    """mirror of the tensor-core (mma) route in fq_gemv_kq_launch: sm_80+, 4..16 rows; it sums in another order than the dp4a kernels, so it equals
    them to fp32 accumulation noise, not bit for bit"""
    if torch.cuda.get_device_properties(0).major < 8 or not 4 <= M <= 16:
        return False
    return fmt in ("q5_k", "q3_k") or (fmt == "q4_k" and (M >= 5 or k <= 8192)) or (fmt in ("q6_k", "iq4_xs") and M >= 9)


def _assert_rows_equal(a, b, exact, msg):
    if exact:
        assert torch.equal(a, b), msg
    else:
        err = (a.float() - b.float()).norm(dim=1) / b.float().norm(dim=1)
        assert err.max().item() < 2e-3, (msg, err)


def _run(ext, fmt, x, packed, out_dtype=torch.float16):
    M, K = x.shape
    qb = ext.fq_q8_scratch(x.device.index or 0, M, K)
    ext.fq_quant_q8_1_rows(x, qb)
    out = torch.empty((M, packed.shape[0]), dtype=out_dtype, device=x.device)
    getattr(ext, "fq_gemv_%s_q8" % fmt)(qb, packed, out)
    return out


@pytest.mark.skipif(not _gpu(), reason="GPU only")
@pytest.mark.parametrize("fmt", ["q4_k", "q5_k", "q6_k", "q3_k", "iq4_xs"])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.float32])
def test_kq_mt_bitwise(fmt, out_dtype):
    ext = _ext()
    if not hasattr(ext, "fq_gemv_%s_q8" % fmt):
        pytest.skip("no %s kernel in this extension" % fmt)
    n, k = 387, 2048                                                 # 387: tail blocks for 2 and 4 output rows per block
    packed = _packed(fmt, n, k, seed=sum(map(ord, fmt)))
    g = torch.Generator().manual_seed(7)
    for M in range(2, 9):
        x = torch.randn(M, k, generator=g).half().cuda()
        mt = _run(ext, fmt, x, packed, out_dtype).clone()
        rows = torch.cat([_run(ext, fmt, x[r:r + 1], packed, out_dtype).clone() for r in range(M)])
        assert torch.isfinite(mt).all(), (fmt, M)
        _assert_rows_equal(mt, rows, not _mma_used(fmt, M, k), (fmt, M))

@pytest.mark.parametrize("unit,launches", [("tensor_core", [12]), ("wmma", [6, 6])])
def test_kq_rows16_one_launch_on_tensor_cores(monkeypatch, unit, launches):
    """9..16 rows are one launch where the kernel multiplies 16 rows by one read of the weights, two elsewhere"""
    from types import SimpleNamespace
    from kyojin_core.backends import foreign_quant_kernels as FQ
    monkeypatch.setattr(FQ._caps, "of", lambda dev: SimpleNamespace(matrix_unit=unit))
    ext, w = _FakeKqExt(), _KqW(128, 512, 0)
    raw = torch.zeros(w.raw.size + 16, dtype=torch.uint8)
    packed = raw[-raw.data_ptr() % 16:][:w.raw.size].reshape(128, -1)
    x, y = torch.randn(12, 512), torch.empty(12, 128)
    FQ._gemv(ext, "q4_k", x, packed, None, 1.0, y, 12, 512, torch.device("cpu"))
    assert ext.gemv_rows == launches
    assert torch.allclose(y[:, 0], x.sum(1), atol=1e-4)


@pytest.mark.skipif(not _gpu(), reason="GPU only")
@pytest.mark.parametrize("fmt", ["q4_k", "q6_k", "q3_k"])
def test_kq_mt_matches_dequant_oracle(fmt):
    ext = _ext()
    n, k, M = 256, 1024, 5
    packed = _packed(fmt, n, k, seed=11)
    w = torch.empty((n, k), dtype=torch.float16, device="cuda")
    getattr(ext, "fq_dequant_%s" % fmt)(packed, w)
    x = torch.randn(M, k, generator=torch.Generator().manual_seed(3)).half().cuda()
    ref = x.float() @ w.float().T
    got = _run(ext, fmt, x, packed, torch.float32)
    err = (got - ref).norm(dim=1) / ref.norm(dim=1)
    assert err.max().item() < 2e-2, err                              # q8_1 activation quantization


class _KqW:
    fmt = "q4_k"

    def __init__(self, n, k, seed):
        import numpy as np
        self.shape = (n, k)
        self.raw = np.random.default_rng(seed).integers(0, 255, size=n * (k // 256) * KQ_BLOCK_BYTES["q4_k"], dtype=np.uint8)

    def view(self):
        return self.raw


class _FakeKqExt:
    """records the q8_1 GEMV row counts; row r of the output = r-th input row sum (a function of that row alone)"""
    def __init__(self):
        self.gemv_rows, self.dequant = [], 0

    def fq_q8_scratch(self, dev, M, K):
        return torch.zeros((M, K // 32 * 36), dtype=torch.uint8)

    def fq_quant_q8_1_rows(self, x, qb):
        self._x = x
        qb[:, 0] = torch.arange(qb.shape[0], dtype=torch.uint8)          # row id, read back by the GEMV

    def fq_gemv_q4_k_q8(self, qb, packed, out):
        self.gemv_rows.append(int(qb.shape[0]))
        ids = qb[:, 0].long()
        out.copy_(self._x.float()[ids].sum(1, keepdim=True).expand(-1, out.shape[1]).to(out.dtype))

    def fq_dequant_q4_k(self, sub, w16):
        self.dequant += 1
        w16.zero_()


@pytest.mark.parametrize("M", [9, 12, 16])
def test_kq_rows16_two_mt_launches(monkeypatch, M):
    """CPU, fake ext: 9..16 K-quant rows run as two q8_1 GEMV launches over the row halves (no fp16 dequant), every output row its own;
    17 rows never take it (dequant + GEMM)"""
    from types import SimpleNamespace
    from kyojin_core.backends import foreign_quant_kernels as FQ
    ext = _FakeKqExt()
    monkeypatch.setattr(FQ, "_ext", lambda: ext)
    w = _KqW(128, 512, 0)
    x = torch.randn(M, 512)
    y = FQ.linear(SimpleNamespace(), x, w)
    assert ext.gemv_rows == [(M + 1) // 2, M // 2] and ext.dequant == 0
    assert torch.allclose(y[:, 0], x.sum(1), atol=1e-4)
    ext.gemv_rows.clear()
    FQ.linear(SimpleNamespace(), torch.randn(17, 512), w)
    assert ext.gemv_rows == [] and ext.dequant == 1


@pytest.mark.skipif(not _gpu(), reason="GPU only")
@pytest.mark.parametrize("fmt", ["q4_k", "q6_k", "q3_k"])
def test_kq_linear_rows16_bitwise_vs_rows(monkeypatch, fmt):
    """FQ.linear at 9..16 rows against the exact product of the dequantized weights: the one-read product where linear_route gives it the rows
    (FEW_ROWS), else two multi-token launches, equal to one FQ.linear per row"""
    from types import SimpleNamespace
    from kyojin_core.backends import foreign_quant_kernels as FQ
    if not hasattr(_ext(), "fq_gemv_%s_q8" % fmt):
        pytest.skip("no %s kernel in this extension" % fmt)
    n, k = 512, 2048
    w = _KqW(n, k, 0)
    w.fmt = fmt
    w.raw = _packed(fmt, n, k, seed=21).cpu().numpy().reshape(-1)
    owner = SimpleNamespace()
    from kyojin_core.backends.torch_weights_backend import dequant
    dq = dequant(torch.from_numpy(w.raw.copy()).cuda(), fmt, (n, k)).float()
    g = torch.Generator().manual_seed(4)
    for M in (9, 12, 16):
        x = torch.randn(M, k, generator=g).half().cuda()
        got = FQ.linear(owner, x, w).clone()
        exact = x.float() @ dq.T
        few = FQ._fp4_rows.span(FQ._upload_dense(owner, w, x.device), x.device)
        if few and few[0] <= M <= few[1]:                              # fp16 rows x decoded weights: only the output rounding is left
            _assert_rows_equal(got, exact, False, (fmt, M))
            continue
        rows = torch.cat([FQ.linear(owner, x[r:r + 1], w).clone() for r in range(M)])
        wmma = bool(torch.version.hip) and FQ._kqw_lib() is not None                # gfx11: 2..16 rows take the integer WMMA (another sum order)
        _assert_rows_equal(got, rows, not (wmma or _mma_used(fmt, M // 2, k)), (fmt, M))   # CUDA: two launches over the row halves
        err = (got.float() - exact).norm(dim=1) / exact.norm(dim=1)
        assert err.max().item() < 2e-2, (fmt, M, err)