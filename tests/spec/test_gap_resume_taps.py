"""The kept verified taps of a drafter reach back far enough for a prefix hit below the live end of the previous request (RTX q27 bench reps:
cached=1144 / 8135 while the drafter's live end was 1404 / 8436, TAP_TAIL = 256 had dropped row cached-1 -> 'no kept tap / mark' -> the whole request plain)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_gqa as M  # noqa: E402


def _dr(live_end: int):
    """a drafter that served: a cold prompt (taps rows live..), then a continuation prefill + 128 decode steps of one verified row each"""
    d = object.__new__(M.PackMTPDrafter)
    d._taps, d._marks, d.pend, d.mv = [], {}, [], 0
    d.ids = list(range(live_end))
    d._keep_taps(1088, torch.ones(64, 4))                       # cold prefill: the last 64 rows of its chunk (rows 1088..1151)
    d._keep_taps(1152, torch.ones(32, 4))                       # its 32 decode tokens
    d._keep_taps(1208, torch.ones(64, 4))                       # the next request's prefill tail (rows 1208..1271)
    for p in range(1272, live_end):                             # 1 verified row per step (references)
        d._keep_taps(p, torch.ones(1, 4))
    return d


def test_gap_resume_keeps_the_row():
    d = _dr(1420)
    ids = list(range(1500))
    assert d._h_at(ids, 1144) is not None
    assert M.tap_rows(256) == 4096 and M.tap_rows(512) == 4096
    assert M.tap_rows(8192) == 8192                             # never below the built-in window


def test_gap_resume_still_refuses_rows_that_were_never_tapped():
    d = _dr(1420)
    assert d._h_at(list(range(1500)), 1190) is None             # rows 1152..1207 decoded without taps (plain stretch): a real gap, not recoverable here
