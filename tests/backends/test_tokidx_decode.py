import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.tokidx import append_keys


def test_append_keys_in_place_and_snapshot_safe():
    st = {"ik": torch.zeros(0, 4), "ipos": torch.zeros(0, dtype=torch.long)}
    rows = [torch.full((1, 4), float(i)) for i in range(6000)]
    snap = None
    for i, r in enumerate(rows):
        append_keys(get_ops("torch"), st, r, torch.tensor([i]))
        if i == 4500:
            snap = (st["ik"], st["ipos"])
    assert st["ik"].shape[0] == 6000 and st["ik"][5999, 0] == 5999 and st["ipos"][123] == 123
    assert st["ik"].data_ptr() == st["_ikbuf"].data_ptr()        # amortized: in place, not one cat per token
    st["ik"], st["ipos"] = snap[0][:4000], snap[1][:4000]        # rewind below the high-water mark: the next append must not clobber the snapshot
    append_keys(get_ops("torch"), st, torch.full((1, 4), -1.0), torch.tensor([4000]))
    assert snap[0][4000, 0] == 4000 and st["ik"][4000, 0] == -1 and st["ik"].shape[0] == 4001
