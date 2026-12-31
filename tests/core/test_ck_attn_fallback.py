"""CPU tests: the CK attention prefill path never changes behaviour unless a HIP GPU is present, the library loads, and the shape is covered."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import attn_kernels as AK
from kyojin_core.backends import ck_mla


def _args(T=2048, H=64, nope=192, P=64, R=512, vd=256):
    q = torch.zeros(T, H, nope + P, dtype=torch.float16)
    ck = torch.zeros(T, R + P, dtype=torch.float16)
    return q, ck, torch.zeros(H, R, nope, dtype=torch.float16), torch.zeros(H, vd, R, dtype=torch.float16)


def test_cpu_tensor_returns_none():
    q, ck, kb, vb = _args()
    assert AK._mla_ck_prefill(q, ck, kb, vb, None, None, 0, 512, 64, 0) is None


def test_missing_library_is_a_clean_none(monkeypatch, tmp_path):
    monkeypatch.setenv("EXL3_CKMLA_SO", str(tmp_path / "nope.so"))
    ck_mla._fn, ck_mla._tried = None, False
    assert ck_mla.available() is False
    q = torch.zeros(4, 2, 256, dtype=torch.float16)
    assert ck_mla.fmha(q, q, q, 0.1) is None
    ck_mla._tried = False


def test_uncovered_shapes_decline():
    ck_mla._fn, ck_mla._tried = (lambda *a: 0.0), True            # pretend loaded: shape checks must still decline before any launch
    try:
        q = torch.zeros(8, 2, 96, dtype=torch.float16)
        assert ck_mla.fmha(q, q, q, 0.1) is None                  # hd 96: not covered (64/128/256 are, when built)
        q32 = torch.zeros(8, 2, 256)
        assert ck_mla.fmha(q32, q32, q32, 0.1) is None            # fp32
    finally:
        ck_mla._fn, ck_mla._tried = None, False
