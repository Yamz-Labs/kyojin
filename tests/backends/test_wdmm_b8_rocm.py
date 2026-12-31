"""The rows of a batched step (9..64) on the 8.25-bit planes of graph/block_exp in one launch (rocm/kernels/wd_mm.hip, wdtype_mm.b8_rows): the fp32 product of the
codes and steps, against FP64 and against the decode kernel, both layouts; a row's bits do not depend on the row count; the dispatch beside the decode rows."""
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

if not (torch.cuda.is_available() and getattr(torch.version, "hip", None)):
    pytest.skip("needs a ROCm GPU", allow_module_level=True)
pytest.importorskip("triton")
from kyojin_core.backend import get_backend  # noqa: E402
from kyojin_core.backends import block_exp_triton as B  # noqa: E402
from kyojin_core.backends import torch_tables  # noqa: E402
from kyojin_core.spec.state_iface import verify_pass  # noqa: E402
from kyojin_core.backends import wdtype_mm as W  # noqa: E402

if not W.b8_ready():
    pytest.skip("this card has no wd_mm launch", allow_module_level=True)

ROWS = (9, 12, 15, 16, 20, 24, 32, 33, 40, 48, 64)
# (N, K, by input): N off the 128 grid; K off the 128 grid; cut over K (few outputs); rows of codes on one memory channel (4096 bytes apart: 4 starts)
SHAPES = [(5000, 3072, False), (330, 1088, False), (200, 8192, False), (1300, 4096, False),
          (2112, 4096, True), (640, 4096, True), (2048, 8192, True)]
DTYPES = [torch.float16, torch.bfloat16, torch.float32]


def _rand(N, K, seed=0, scale=1.0):
    return torch.randn(N, K, generator=torch.Generator().manual_seed(seed)) * scale


@pytest.fixture(scope="module")
def packs():
    made = {}

    def get(N, K, cols):
        if (N, K, cols) not in made:
            w = _rand(N, K, scale=0.02)
            w[1] *= 1e-3
            w[2, :64] = 0
            planes = B.pack(w.to(torch.bfloat16).cuda(), 8, cols=cols)
            q, s, base = planes[:3]
            if cols:
                q, s = q.t(), s.t()
            step = ((s.to(torch.int32) + base) << 19).view(torch.float32).double()
            made[N, K, cols] = planes, (q.double().reshape(N, -1, 32) * step[..., None]).reshape(N, K)
        return made[N, K, cols]
    return get


def _x(K, dt, T=64, saturated=False):
    x = _rand(T, K, 1)
    if saturated:
        x = torch.where(x > 0, 65280.0, -65280.0)                  # finite in the three dtypes
    return x.to(dt).cuda()


def _errors(y, x, back):
    ref = x.double() @ back.T
    bound = (x.double().abs() @ back.abs().T).max()
    return float((y.double() - ref).norm() / ref.norm()), float((y.double() - ref).abs().max() / bound)


@pytest.mark.parametrize("saturated", [False, True])
@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("N,K,cols", SHAPES)
def test_parity(packs, N, K, cols, dt, saturated):
    planes, back = packs(N, K, cols)
    x = _x(K, dt, saturated=saturated)
    worst = [0.0, 0.0, 0.0]
    for T in ROWS:
        y = W.b8_rows(x[:T], planes, out_dtype=torch.float32)
        assert y is not None and y.shape == (T, N)
        rel, mx = _errors(y, x[:T], back)
        dec = torch.cat([B.gemv(x[i:min(i + 8, T)], planes, out_dtype=torch.float32) for i in range(0, T, 8)])
        vs = float((y - dec).double().norm() / dec.double().norm())
        worst = [max(a, b) for a, b in zip(worst, (rel, mx, vs))]
        assert rel < 3e-6 and mx <= 2e-6 and vs < 6e-6, (T, rel, mx, vs)
    print(f"PARITY N={N} K={K} cols={cols} {str(dt)[6:]} sat={saturated} rel={worst[0]:.2e} max={worst[1]:.2e} vs_decode={worst[2]:.2e}")


@pytest.mark.parametrize("tile", [(32, 1), (64, 1), (128, 1), (32, 4), (64, 4)])
@pytest.mark.parametrize("N,K,cols", [(1300, 4096, False), (2112, 4096, True)])
def test_every_tile(packs, N, K, cols, tile):
    planes, back = packs(N, K, cols)
    for dt in DTYPES:
        for T in (17, 49):
            x = _x(K, dt, T)
            y = W.b8_rows(x, planes, out_dtype=torch.float32, tile=tile)
            if y is None:                                         # LDS: three x pieces times four starts, or times two row tiles of 128 columns
                assert dt == torch.float32 and (tile == (64, 4) or T > 32 and tile in ((128, 1), (32, 4)))
                continue
            rel, mx = _errors(y, x, back)
            assert rel < 3e-6 and mx <= 2e-6, (dt, T, rel, mx)


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("N,K,cols", SHAPES)
def test_one_and_two_row_tiles_agree(packs, N, K, cols, dt):
    """a row of a pass of 33..64 rows (two row tiles) has the bits it has among 32 rows or fewer (one tile)"""
    planes, _ = packs(N, K, cols)
    x = _x(K, dt)
    full = W.b8_rows(x, planes, out_dtype=torch.float32)
    for a in (0, 20, 32):
        assert torch.equal(W.b8_rows(x[a:a + 32], planes, out_dtype=torch.float32), full[a:a + 32]), a


@pytest.mark.parametrize("dt", DTYPES)
@pytest.mark.parametrize("N,K,cols", SHAPES)
def test_row_bits(packs, N, K, cols, dt):
    planes, _ = packs(N, K, cols)
    x = _x(K, dt)
    full = W.b8_rows(x, planes, out_dtype=torch.float32)
    for T in ROWS:
        for shift in (0, 1, T - 1, 17):                           # every row of x at another place of the tile
            order = (torch.arange(T, device="cuda") + shift) % 64
            assert torch.equal(W.b8_rows(x[order], planes, out_dtype=torch.float32), full[order]), (T, shift)


@pytest.mark.parametrize("cols,N,K", [(False, 5000, 3072), (False, 200, 8192), (True, 2112, 4096)])
def test_roundings_of_the_decode_kernel(packs, cols, N, K):
    """the dtypes of block_exp_triton.gemv: x rounded to xround, the sum through it or not, stored as asked"""
    planes, back = packs(N, K, cols)
    half = (torch.float16, torch.bfloat16)
    for dt in DTYPES:
        for xround in (None, *half):
            for out in (None, *DTYPES):
                for through in (True, False):
                    x = _x(K, dt, 8)
                    y = W.b8_rows(x.repeat(2, 1), planes, xround, out, through)
                    dec = B.gemv(x, planes, xround, out, through)
                    assert y.dtype == dec.dtype and torch.equal(y[:8], y[8:])
                    tol = 6e-6 if y.dtype == torch.float32 and not (through and xround) else 1e-2       # a sum rounded to 16 bits
                    assert float((y[:8] - dec).double().norm() / dec.double().norm()) < tol, (dt, xround, out, through)
                    if xround is not None and out == torch.float32 and not through:
                        assert torch.equal(y, W.b8_rows(x.repeat(2, 1).to(xround), planes, out_dtype=out))


def _forbid(*a, **k):
    raise AssertionError("not this route")


def test_dispatch(monkeypatch):
    monkeypatch.delenv("KYOJIN_DENSE_BITS", raising=False)
    be = get_backend("rocm")
    assert be.DEVICE.block_exp_wide == (9, 64) and be.DEVICE.block_exp[0] == 8 and torch_tables.CUDA.block_exp_wide == (0, 0)
    N, K = 4096, 2304
    w = _rand(N, K, scale=0.02).to(torch.bfloat16).cuda()
    x = _x(K, torch.float16, 65)
    planes = B.pack(w, 8, cols=False)
    decode = be.linear_cast(x[:8], weight=w, out_dtype=torch.float32)
    assert torch.equal(decode, B.gemv(x[:8], planes, out_dtype=torch.float32))
    held = len(be._w12)
    with monkeypatch.context() as m:
        m.setattr(B, "gemv", _forbid)
        for T in ROWS:
            for rows in (x[:T], x[-T:]):                          # a batched step, and the tail of a prompt (a view inside its buffer)
                with verify_pass(T > 32):                         # past 32 rows: a verify pass only
                    y = be.linear_cast(rows, weight=w, out_dtype=torch.float32)
                assert torch.equal(y, W.b8_rows(rows, planes, out_dtype=torch.float32)), T
    assert len(be._w12) == held                                   # the decode rows' copy, no other
    w2 = _rand(N, K, 3, 0.02).to(torch.bfloat16).cuda()
    ys = be.linear_multi(x[:12], [w, w2])
    assert ys is None                                           # both weights take their 8.25-bit copy: linear() per weight
    with monkeypatch.context() as m:
        m.setattr(W, "b8_rows", _forbid)
        for T in (1, 4, 8, 33, 64, 65):                           # 33 and 64: a prompt's slice
            assert be.linear_cast(x[:T], weight=w, out_dtype=torch.float32).shape == (T, N)
        for bits in ("12", "16"):
            m.setenv("KYOJIN_DENSE_BITS", bits)
            assert be.linear_cast(x[:16], weight=w, out_dtype=torch.float32).shape == (16, N)
