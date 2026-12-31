import pytest
pytest.importorskip("torch")
import numpy as np, torch
from kyojin_core.weights import ggml_dequant as FG
from kyojin_core.backends.torch_weights_backend import _dev_dequant


def _case(fmt, bb, dim):
    rng = np.random.default_rng(0)
    n = 5
    raw = rng.integers(0, 256, (n, dim // 32 * bb), dtype=np.uint8)
    d = rng.standard_normal((n, dim // 32)).astype(np.float16)
    raw = raw.reshape(n, -1, bb).copy()
    raw[..., 0:2] = d.view(np.uint8).reshape(n, -1, 2)
    raw = raw.reshape(n, -1)
    ref = FG.dequant(fmt.upper(), raw, dim)
    got = _dev_dequant(torch.from_numpy(raw), fmt, dim).numpy()
    assert np.array_equal(ref.reshape(n, dim), got)


def test_q4_0():
    _case("q4_0", 18, 128)


def test_q8_0():
    _case("q8_0", 34, 128)


def test_iq4_nl():
    _case("iq4_nl", 18, 128)


def test_iq4_nl_on_device():
    if not torch.cuda.is_available():
        import pytest
        pytest.skip("GPU")
    rng = np.random.default_rng(1)
    n, dim = 300, 128
    raw = rng.integers(0, 256, (n, dim // 32, 18), dtype=np.uint8)
    raw[..., 0:2] = rng.standard_normal((n, dim // 32)).astype(np.float16).view(np.uint8).reshape(n, -1, 2)
    raw = raw.reshape(n, -1)
    got = _dev_dequant(torch.from_numpy(raw).cuda(), "iq4_nl", dim).cpu().numpy()
    assert np.array_equal(FG.dequant("IQ4_NL", raw, dim).reshape(n, dim), got)
