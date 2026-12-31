"""a drafter keeps up to MARKS_KEEP prefix marks (was 4: a 4-user run evicted the 8K mark, so the 32K reps lost their prefix hit)"""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_gqa as MG  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter  # noqa: E402


def test_more_than_four_marks_survive():
    assert MG.MARKS_KEEP >= 16
    d = PackMTPDrafter.__new__(PackMTPDrafter)
    d.ids, d._marks, d._hold_at = list(range(500)), {}, None
    for pos in range(10, 110, 10):
        d.mark_prefix(pos, torch.zeros(1, 4))
    assert sorted(d._marks) == list(range(10, 110, 10))
