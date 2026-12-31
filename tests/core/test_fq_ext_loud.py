"""foreign_quant_kernels._get_ext(): an unavailable kyojin_ext is loud on a GPU host (warned once, reason recorded), refused under
KYOJIN_NATIVE_ONLY=1 when an FQ-format weight reaches a CUDA tensor. CPU only: has_native_ext /
load_ext, torch.cuda.is_available and Tensor.is_cuda are monkeypatched."""
import sys
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import kyojin_core.ext as EXT  # noqa: E402
from kyojin_core import identity  # noqa: E402
from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class _W:
    """a raw GGUF weight (weights.Tensor-like): fmt + shape + view()"""

    def __init__(self, fmt, shape):
        self.fmt, self.shape = fmt, shape

    def view(self):
        return b""


class _CudaX:
    """an activation on a CUDA / HIP device, without a GPU"""
    is_cuda = True
    device = "cuda:0"


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(FQ, "_EXT_CACHE", None)
    monkeypatch.setattr(FQ, "_EXT_REASON", None)
    monkeypatch.setattr(FQ, "_EXT_WARNED", False)
    monkeypatch.delenv("KYOJIN_NATIVE_ONLY", raising=False)
    monkeypatch.setattr(FQ, "_gpu_host", lambda: True)
    monkeypatch.setattr(EXT, "has_native_ext", lambda: False)
    return monkeypatch


def test_no_build_warns_once_with_the_reason(fresh):
    with pytest.warns(FQ.FqExtUnavailable, match="no in-tree kyojin_ext build"):
        assert FQ._get_ext() is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")                           # a second call does not warn again
        assert FQ._get_ext() is None and not FQ.fq_available()
    assert FQ.ext_status() == {"available": False, "reason": "no in-tree kyojin_ext build (kyojin_core/ext: has_native_ext() is False)"}


def test_load_exception_and_missing_symbols_are_the_reason(fresh):
    fresh.setattr(EXT, "has_native_ext", lambda: True)

    def boom():
        raise OSError("libamdhip64.so.6: cannot open shared object file")
    fresh.setattr(EXT, "load_ext", boom)
    with pytest.warns(FQ.FqExtUnavailable, match="OSError: libamdhip64"):
        FQ._get_ext()
    assert "load_ext() raised OSError" in FQ.ext_status()["reason"]
    fresh.setattr(FQ, "_EXT_CACHE", None)
    fresh.setattr(EXT, "load_ext", lambda: type("M", (), {"fq_quant_q8_1_rows": 1})())
    assert FQ._get_ext() is None and FQ.ext_status()["reason"] == "kyojin_ext lacks the FQ symbols ['fq_gemv_q4_k_q8']"


def test_no_warning_without_a_gpu(fresh):
    fresh.setattr(FQ, "_gpu_host", lambda: False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert FQ._get_ext() is None
    assert FQ.ext_status()["reason"].startswith("no in-tree")   # still recorded


def test_native_only_refuses_an_fq_weight_on_a_cuda_tensor(fresh):
    fresh.setenv("KYOJIN_NATIVE_ONLY", "1")
    with warnings.catch_warnings():                            # the filter never leaks out of this test
        warnings.simplefilter("ignore", FQ.FqExtUnavailable)
        with pytest.raises(identity.NativeOnlyError, match="q4_k dense weight"):
            FQ.can_handle_dense(_CudaX(), _W("q4_k", (512, 512)))
        st = _W("q4_k", (8, 512, 512))
        with pytest.raises(identity.NativeOnlyError, match="MoE expert stack"):
            FQ.can_handle_moe_kq(_CudaX(), "swiglu", st, st, st)
        assert FQ.can_handle_dense(_CudaX(), torch.zeros(2, 2)) is False        # a torch tensor is not an FQ weight: no error
        assert FQ.can_handle_dense(_CudaX(), _W("bf16", (512, 512))) is False   # not an FQ format


def test_without_native_only_it_falls_back(fresh):
    with warnings.catch_warnings():                            # the filter never leaks out of this test
        warnings.simplefilter("ignore", FQ.FqExtUnavailable)
        assert FQ.can_handle_dense(_CudaX(), _W("q4_k", (512, 512))) is False
        st = _W("q4_k", (8, 512, 512))
        assert FQ.can_handle_moe_kq(_CudaX(), "swiglu", st, st, st) is False


def test_cpu_tensor_is_never_refused(fresh):
    fresh.setenv("KYOJIN_NATIVE_ONLY", "1")
    with warnings.catch_warnings():                            # the filter never leaks out of this test
        warnings.simplefilter("ignore", FQ.FqExtUnavailable)
        x = torch.zeros(1, 512)
        st = _W("q4_k", (8, 512, 512))
        assert FQ.can_handle_dense(x, _W("q4_k", (512, 512))) is False and FQ.can_handle_moe_kq(x, "swiglu", st, st, st) is False


def test_mem_census_flag(fresh):
    sys.path.insert(0, str(ROOT / "tools"))
    import census_model as CM
    with warnings.catch_warnings():                            # the filter never leaks out of this test
        warnings.simplefilter("ignore", FQ.FqExtUnavailable)
        (f,) = CM.fq_flags()
        assert f["flag"] == "fq_ext_unavailable" and f["reason"].startswith("no in-tree") and f["bytes"] == 0
        fresh.setattr(FQ, "_gpu_host", lambda: False)
        assert CM.fq_flags() == []


def test_the_loaded_path_never_probes_the_gpu(fresh):
    """_gpu_host() (torch.cuda.is_available: initialises the driver) runs only when the ext is missing, never on the loaded path"""
    def no_probe():
        raise AssertionError("_gpu_host called on the loaded path")
    fresh.setattr(FQ, "_gpu_host", no_probe)
    fresh.setattr(EXT, "has_native_ext", lambda: True)
    m = type("M", (), {n: 1 for n in FQ._FQ_SYMBOLS})()
    fresh.setattr(EXT, "load_ext", lambda: m)
    assert FQ._get_ext() is m and FQ._get_ext() is m and FQ.ext_status() == {"available": True, "reason": None}
    sys.path.insert(0, str(ROOT / "tools"))
    import census_model as CM
    assert CM.fq_flags() == []
