"""the address row of a slot is noted as written only once it is: a write that runs out of memory is done again by the next sync, never skipped (a slot
that kept the address of its last tenant would read and write another conversation's KV)"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import arena as A  # noqa: E402


class _Full:
    """the runtime, with the n-th small array of an address write refused"""
    def __init__(self, rt, fail_at):
        self.rt, self.left = rt, fail_at

    def __getattr__(self, k):
        return getattr(self.rt, k)

    def int_array(self, values, device=None):
        self.left -= 1
        if self.left == 0:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return self.rt.int_array(values, device)


def _arena(slots=2):
    ar = A.SlotArena.__new__(A.SlotArena)
    pad = torch.zeros((2, 16, 4))
    ar.keyed, ar.dummy = {}, slots
    ar.tabs, ar.ptabs = torch.zeros((slots + 1, 3), dtype=torch.int64), None
    ar.t = {"kv": {"pad": pad, "tab": ar.tabs, "_at": 0}}
    ar.stores = {"kv": {}}
    ar._address([("kv", ar.dummy, pad, pad, None)])
    return ar


def _ex(rows):
    return types.SimpleNamespace(state={"kv": {"kk": torch.zeros((2, rows, 4)), "vv": torch.zeros((2, rows, 4))}})


def _row(ar, ex):
    pad, st = ar.t["kv"]["pad"].data_ptr(), ex.state["kv"]
    return [(st["kk"].data_ptr() - pad) // 4, (st["vv"].data_ptr() - pad) // 4, st["kk"].shape[1]]


@pytest.mark.parametrize("fail_at", [1, 2])
def test_a_refused_write_is_done_again(monkeypatch, fail_at):
    ar, a, b = _arena(), _ex(32), _ex(48)
    ar.sync([a], [0])
    assert ar.tabs[0].tolist() == _row(ar, a)
    with monkeypatch.context() as m:
        full = _Full(A._rt(), fail_at)
        m.setattr(A, "_rt", lambda: full)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            ar.sync([b], [0])                       # b took the slot of a
    ar.sync([b], [0])
    assert ar.tabs[0].tolist() == _row(ar, b)


def test_the_last_tenant_is_forgotten_before_the_write(monkeypatch):
    """the write of b may have reached the table before the failure: a, back in the slot, must not pass for the one the row holds"""
    ar, a, b = _arena(), _ex(32), _ex(48)
    ar.sync([a], [0])
    rt, real = A._rt(), A._rt().int_array
    late = types.SimpleNamespace(int_array=real)

    class Tab:                                      # the table takes the rows, then the call fails
        device = ar.tabs.device

        def __setitem__(self, i, r):
            tab[i] = r
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    tab, ar.tabs = ar.tabs, Tab()
    monkeypatch.setattr(A, "_rt", lambda: late)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ar.sync([b], [0])
    ar.tabs = tab
    monkeypatch.setattr(A, "_rt", lambda: rt)
    ar.sync([a], [0])
    assert ar.tabs[0].tolist() == _row(ar, a)


def test_the_padding_row_is_written_again(monkeypatch):
    """the row of the padding slot fails when the state is allocated: the next sync writes it"""
    ar, a = _arena(), _ex(32)
    ar.stores["kv"].clear()
    ar.tabs[ar.dummy] = 7
    ar.sync([a], [0])
    assert ar.tabs[ar.dummy].tolist() == [0, 0, 16]
    assert ar.tabs[0].tolist() == _row(ar, a)
