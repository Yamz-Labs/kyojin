"""trellis_reader.cuh through the few-row kernel: every bitrate and codebook of EXL3 decodes to the bits of ext.reconstruct, and 1..64 rows equal the product with
that matrix; a row does not depend on the rows that run with it."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm card", allow_module_level=True)

from kyojin_core.backends import fp4_rows as F  # noqa: E402
from kyojin_core.backends.rocm.kernels import launch  # noqa: E402
from kyojin_core.ext import load_ext  # noqa: E402
from kyojin_core.ext.build import TRELLIS_ROWS  # noqa: E402

if F.lib("exl3_8_mul1") is None:
    pytest.skip("no matrix unit the few-row kernel runs on", allow_module_level=True)


def trellis(k, n, k2, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).integers(-32768, 32767, (k // 16, n // 16, 8 * k2), dtype=np.int16)).cuda()


def reference(tr, name):
    """[k, n] fp16"""
    _, k2, book = name.split("_")
    w = torch.empty((tr.shape[0] * 16, tr.shape[1] * 16), dtype=torch.float16, device="cuda")
    load_ext().reconstruct(w, tr, int(k2) / 2, book == "mcg", book == "mul1")
    return w


@pytest.mark.parametrize("name", TRELLIS_ROWS)
def test_decodes_the_reference_matrix(name):
    tr = trellis(1280, 384, int(name.split("_")[1]))
    assert torch.equal(F.decode(name, tr, None, 384, 1280), reference(tr, name).T)


@pytest.mark.parametrize("name", [n for n in TRELLIS_ROWS if n.endswith("mul1")] + ["exl3_8_3inst", "exl3_10_mcg"])
@pytest.mark.parametrize("k,n", [(512, 128), (1280, 1152), (768, 12288)])
def test_equals_the_dequantized_product(name, k, n):
    tr = trellis(k, n, int(name.split("_")[1]), 1)
    W = reference(tr, name).double()
    x = (torch.randn(64, k, generator=torch.Generator().manual_seed(1)) * 0.05).half().cuda()
    want, size, row0 = x.double() @ W, float((x.double().abs() @ W.abs()).max()), None
    for m in (1, 5, 8, 9, 17, 33, 64):
        y = torch.full((m + 1, n), 7.0, device="cuda")
        launch(F.lib(name).fp4_rows_launch, x, tr, None, 1.0, 0, y, 1, m, n, k, k, n)
        assert float((y[:m].double() - want[:m]).abs().max()) <= 5e-7 * size and bool((y[m] == 7).all()), m
        row0 = y[0].clone() if row0 is None else row0
        assert torch.equal(y[0], row0), m


@pytest.mark.parametrize("name", ["exl3_4_mul1", "exl3_5_mul1", "exl3_8_mcg", "exl3_8_3inst", "exl3_12_mul1"])
def test_the_served_linear(name):
    """LinearEXL3 on every route of its table equals the rotated product with the reference matrix"""
    from kyojin_core.ext.exl3_linear import LinearEXL3
    k, n, book, dev = 1024, 1152, name.split("_")[2], torch.device("cuda")
    tr, r = trellis(k, n, int(name.split("_")[1]), 2), torch.Generator().manual_seed(3)
    su, sv = ((torch.randn(d, generator=r) * s).half().cuda() for d, s in ((k, 1.0), (n, 0.01)))
    lin = LinearEXL3(None, k, n, suh=su, svh=sv, trellis=tr, **({} if book == "3inst" else {book: torch.zeros(1, dtype=torch.int32, device=dev)}))
    had = torch.ones(1, 1, dtype=torch.float64, device=dev)
    for _ in range(7):
        had = torch.cat((torch.cat((had, had), 1), torch.cat((had, -had), 1)), 0) / 2 ** 0.5
    x = torch.randn(200, k, generator=r).half().cuda()
    turn = lambda t: (t.view(len(t), -1, 128) @ had).view(t.shape)  # noqa: E731
    want = turn(turn(x.double() * su.double()) @ reference(tr, name).double()) * sv.double()
    first, last = min(lin._few()), max(lin._few())
    assert lin.route(first, None, dev) == lin.route(last, None, dev) == "few" != lin.route(last + 1, None, dev)
    for m in (first, 33, last, 200):
        for dt in (torch.float16, torch.float32):
            y = lin.forward(x[:m], out_dtype=dt)
            assert y.dtype == dt and float((y.double() - want[:m]).abs().max()) <= 4e-3 * float(want.abs().max()), (m, dt)
