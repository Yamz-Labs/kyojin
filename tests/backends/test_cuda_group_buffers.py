"""SlicedLaunch buffers (backends/linear_merge.py): one output set for 1 row, one multi-row set of >= ROWS_CAP rows shared by every m <= its capacity
(views, same pointer table), a larger m builds a larger set once; one input scratch per device for all groups. CPU tensors stand in for the device."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends import linear_merge as LMC  # noqa: E402


def _group():
    plan = {"widths": [6, 4], "targets": [0, 0, 1], "offsets": [0, 3, 0], "num_src": 2, "kin": 8, "pays": {1: True, "rows": True}}
    LMC._SCRATCH.clear()
    return LMC.SlicedLaunch(plan, None, torch.device("cpu"))


def test_one_multi_row_set_for_every_verify_count():
    g = _group()
    assert set(g._bufs) == {1}
    o2, p2, h2 = g._buffers(2)
    assert set(g._bufs) == {1, LMC.ROWS_CAP} and o2[0].shape == (2, 6) and h2.shape == (2, 2, 8)
    for m in range(2, LMC.ROWS_CAP + 1):
        o, p, h = g._buffers(m)
        assert o[0].shape == (m, 6) and o[0].data_ptr() == o2[0].data_ptr() and p is p2 and h.shape == (2, m, 8)
    assert set(g._bufs) == {1, LMC.ROWS_CAP}
    o20, _, _ = g._buffers(20)
    assert set(g._bufs) == {1, LMC.ROWS_CAP, 20} and o20[1].shape == (20, 4)
    assert g._buffers(3)[0][0].data_ptr() == g._bufs[20][0][0].data_ptr()        # then the largest set serves every m
    assert g.ready(20) and not g.ready(21) and g.ready(1)


def test_input_scratch_shared_by_groups():
    g = _group()
    h = g._buffers(4)[2]
    g2 = LMC.SlicedLaunch(dict(g.plan), None, torch.device("cpu"))
    assert g2._buffers(4)[2].data_ptr() == h.data_ptr()
    assert len(LMC._SCRATCH["cpu"]) == 1 and LMC._SCRATCH["cpu"][0].numel() == 2 * LMC.MAX_ROWS * 8
