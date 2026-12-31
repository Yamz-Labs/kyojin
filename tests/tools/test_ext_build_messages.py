"""what a first install sees while the GPU engine compiles, and when torch cannot see the card"""
import os
import sys
import time

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.ext import build as B


def test_a_build_without_a_visible_card_says_why(monkeypatch):
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setenv("PATH", os.environ["PATH"])
    monkeypatch.setattr(B, "find_ninja", lambda: "/usr/bin/ninja")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as e:
        B.torch_load(False, None)
    assert "LD_LIBRARY_PATH" in str(e.value)


def test_the_compile_reports_its_progress(tmp_path, capsys):
    (tmp_path / "old.o").write_bytes(b"")
    os.utime(tmp_path / "old.o", (1, 1))
    with B._progress(tmp_path, 84, every=0.05):
        (tmp_path / "a.o").write_bytes(b"")
        time.sleep(0.3)
    out = capsys.readouterr().out
    assert "1 files compiled, 84 at most" in out


def test_a_library_compiled_on_first_use_says_one_line_and_keeps_the_compiler_quiet(tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(B.jit, "cached", lambda path, make, force: make(path))
    src = tmp_path / "k.cu"
    src.write_text("")

    def compile_with(code):
        cmd = [sys.executable, "-c", f"import sys; print('warning: page of notes'); sys.exit({code})"]
        return B.build_cached(str(tmp_path), "libk.so", str(src), [], "sm_89", [], lambda tmp: (cmd, dict(os.environ)), compiler="nvcc")
    compile_with(0)
    out = capfd.readouterr().out
    assert "preparing libk for this card" in out and "page of notes" not in out
    with pytest.raises(OSError, match="(?s)nvcc failed building libk.so.*page of notes"):
        compile_with(3)
