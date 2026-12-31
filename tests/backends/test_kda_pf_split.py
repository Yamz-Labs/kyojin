"""EXL3_KDA_PF_SPLIT: the gfx11.5 KDA state + output kernel builds with V1's served (GLM) spill-free defines by default; explicit defs
(timing experiments) win, 0 / 1 select the plain / BRL+UNI builds. CPU only: the defines are resolved before any hipcc / launch."""
import importlib
import os
import sys
import types

import pytest

pytest.importorskip("torch")


@pytest.fixture
def mod(monkeypatch):
    import kyojin_core.ext as e
    if "triton" not in sys.modules:                         # ext.fla's __init__ needs Triton: load the hip loader under a bare package
        pkg = types.ModuleType("kyojin_core.ext.fla")
        pkg.__path__ = [os.path.join(os.path.dirname(e.__file__), "fla")]
        monkeypatch.setitem(sys.modules, "kyojin_core.ext.fla", pkg)
        for k in [k for k in sys.modules if k.startswith("kyojin_core.ext.fla.")]:
            monkeypatch.delitem(sys.modules, k)
    return importlib.import_module("kyojin_core.ext.fla.hip.kda_fused_h_hip")


def test_split_build_is_the_default(mod, monkeypatch):
    monkeypatch.delenv("EXL3_KDA_PF_SPLIT", raising=False)
    d = mod.split_defs()
    assert d.split() == "BRL=1 UNI=1 OPQ=15 OPV=11 SB=15 ADR=1 PH1=4 PF=1 -mllvm -disable-lsr".split()


def test_split_kill_and_variants(mod, monkeypatch):
    monkeypatch.setenv("EXL3_KDA_PF_SPLIT", "0")
    assert mod.split_defs() == ""
    monkeypatch.setenv("EXL3_KDA_PF_SPLIT", "1")
    assert mod.split_defs() == "BRL=1 UNI=1"
    monkeypatch.setenv("EXL3_KDA_PF_SPLIT", "2")
    assert mod.split_defs("ABL=4") == "ABL=4"                # explicit defines (experiments) are never rewritten
