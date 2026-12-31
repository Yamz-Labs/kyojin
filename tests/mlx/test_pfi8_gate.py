# SPDX-License-Identifier: MIT
"""foreign_pfi8.why_not: which dense linears take the int8 NAX prefill GEMM (CPU, no kernel launch)."""
import pytest

pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import foreign_pfi8 as PI8  # noqa: E402


class _Dev:
    def __init__(self, fmt, n=8192, k=8192, E=None):
        self.fmt, self.n, self.k, self.E = fmt, n, k, E


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for v in ("KYOJIN_PF_GEMM_I8_MIN",):
        monkeypatch.delenv(v, raising=False)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "q4_0", "q4_k", "iq4_nl"])
def test_sub8bit_formats_take_it(fmt):
    assert PI8.why_not(_Dev(fmt), 8192) == ""


@pytest.mark.parametrize("fmt", ["fp8", "fp8b", "q8_0", "dense"])
def test_8bit_and_dense_keep_fp16(fmt):
    assert PI8.why_not(_Dev(fmt), 8192) == "fmt8"
