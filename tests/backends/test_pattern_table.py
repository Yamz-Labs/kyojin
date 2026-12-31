"""One pattern table for the torch backends: cuda and rocm register the same names with the same block sequences."""
import pytest

pytest.importorskip("torch")

from kyojin_core.graph import pattern_plan as T  # noqa: E402
from kyojin_core.backends.cuda.backend import CudaBackend  # noqa: E402
from kyojin_core.backends.torch_rocm import TorchRocmBackend  # noqa: E402


def test_cuda_and_rocm_share_the_table():
    cuda = {n: tuple(b) for n, b, _ in CudaBackend("cpu").fused_patterns()}
    rocm = {n: tuple(b) for n, b, _ in TorchRocmBackend("cpu").fused_patterns()}
    assert list(cuda.items()) == list(rocm.items()) == [*T.PATTERNS, T.MIX_PAIR, T.MOE_SHARED_GATED, T.MOE_SHARED]
