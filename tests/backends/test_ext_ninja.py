"""ext/build.py find_ninja: the ninja next to this Python > PATH; nothing machine-specific; a clear error naming `pip install ninja`. CPU, fake bin dirs."""
import os
import stat
import sys

import pytest

from kyojin_core.ext import build as EB


def exe(path):
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    py, onpath, other = tmp_path / "venv" / "bin", tmp_path / "path", tmp_path / "other"
    for d in (py, onpath, other):
        d.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(py / "python"))
    monkeypatch.setenv("PATH", str(onpath))
    return py, onpath, other


def test_order(dirs, monkeypatch):
    py, onpath, other = dirs
    with pytest.raises(SystemExit, match=r"pip install ninja"):
        EB.find_ninja()
    p = exe(onpath / "ninja")
    assert EB.find_ninja() == p
    v = exe(py / "ninja")
    assert EB.find_ninja() == v                                       # the venv's ninja before PATH


def test_no_machine_specific_paths():
    src = open(EB.__file__).read()
    assert "~/" not in src and "expanduser" not in src
