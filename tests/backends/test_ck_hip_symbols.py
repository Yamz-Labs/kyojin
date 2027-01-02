"""backends/ck_mla.ck_symbol: a library that names no HIP runtime of its own loads although torch opened the runtime without sharing its symbols."""
import ctypes
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("torch")
from kyojin_core.backends import ck_mla  # noqa: E402
from kyojin_core.ext import jit  # noqa: E402

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
pytestmark = pytest.mark.skipif(CC is None or sys.platform != "linux", reason="needs a C compiler on Linux")


def library(path, code):
    path.with_suffix(".c").write_text(code)
    subprocess.run([CC, "-shared", "-fPIC", "-o", str(path), str(path.with_suffix(".c"))], check=True)
    return path


@pytest.fixture
def ck_library(tmp_path, monkeypatch):
    def make(symbol):
        """a library that needs `symbol`, and a runtime with ckTestRuntime opened the way torch does: for itself only"""
        runtime = ctypes.CDLL(str(library(tmp_path / "libruntime.so", "float ckTestRuntime(void) { return 7.0f; }")), mode=ctypes.RTLD_LOCAL)
        monkeypatch.setattr(jit, "load_hip_runtime", lambda: runtime)
        monkeypatch.setattr(ck_mla, "LOADED", {})
        so = library(tmp_path / "libck.so", f"float {symbol}(void); float entry(void) {{ return {symbol}(); }}")
        monkeypatch.setenv("TEST_CK_SO", str(so))
        return ck_mla.ck_symbol("TEST_CK_SO", "libck.so", "entry", [])
    return make


def test_private_runtime_symbols_are_shared_and_the_library_loads(ck_library):
    f, why = ck_library("ckTestRuntime")
    assert why == "" and f() == 7.0
    assert list(ck_mla.LOADED) == ["libck.so"]


def test_a_symbol_the_runtime_lacks_is_still_reported(ck_library):
    f, why = ck_library("ckTestNowhere")
    assert f is None and "ckTestNowhere" in why
