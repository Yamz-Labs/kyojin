"""tools/logit_margin.py: a greedy flip is a near tie when either arm's top-2 gap is below the threshold."""
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
_p = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "logit_margin.py")
_s = importlib.util.spec_from_file_location("logit_margin", _p)
LM = importlib.util.module_from_spec(_s)
_s.loader.exec_module(LM)


def _lp(rows):
    return torch.log_softmax(torch.tensor(rows, dtype=torch.float32), -1)


def test_near_tie_flip_passes_and_real_flip_fails():
    ref = [_lp([[5.0, 0.0, 0.0], [2.000, 1.995, 0.0], [0.0, 4.0, 0.0]])]
    near = [_lp([[5.0, 0.0, 0.0], [1.995, 2.000, 0.0], [0.0, 4.0, 0.0]])]     # step 1 flips, 0.005 apart
    real = [_lp([[5.0, 0.0, 0.0], [2.000, 1.995, 0.0], [4.0, 0.0, 0.0]])]     # step 2 flips with a 4.0 margin
    r = LM.compare(ref, near, tie=0.05)
    assert [f[:2] for f in r["flips"]] == [(0, 1)] and r["all_near_tie"] and r["steps"] == 3
    r = LM.compare(ref, real, tie=0.05)
    assert [f[:2] for f in r["flips"]] == [(0, 2)] and not r["all_near_tie"]


def test_identical_dumps_have_no_flip():
    a = [_lp([[1.0, 2.0, 3.0]])]
    assert LM.compare(a, a)["flips"] == []


def test_first_diff():
    assert LM.first_diff("abc", "abc") == -1 and LM.first_diff("abcd", "abx") == 2 and LM.first_diff("ab", "abc") == 2


def test_gdp_scan_warps_flag(monkeypatch):
    pytest.importorskip("triton")
    from kyojin_core.backends import gdp_triton as G
    monkeypatch.delenv("KYOJIN_GDP_SCAN_WARPS", raising=False)
    assert G.scan_warps() == 4
    for v, w in (("1", 1), ("2", 2), ("4", 4), ("3", 4), ("x", 4)):
        monkeypatch.setenv("KYOJIN_GDP_SCAN_WARPS", v)
        assert G.scan_warps() == w
