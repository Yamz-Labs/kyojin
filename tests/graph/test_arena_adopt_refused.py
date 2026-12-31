"""an adoption that runs out of device memory leaves no view of the slot in the session: release() gives that slot to another session, and a session
that lives on (the retried admission, the next turn) would read and write that one's state"""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import arena as A  # noqa: E402


def test_a_refused_pool_leaves_no_state_bound_to_the_slot(monkeypatch):
    ar = A.SlotArena.__new__(A.SlotArena)
    ar.S, ar.rows, ar.dev, ar.version, ar.off_why = 2, 1, "cpu", 0, None
    ar.slot, ar.free, ar.views, ar.stores, ar.records = {}, [1, 0], {}, {}, {}
    ar.names, ar.fixed = {"a": "x", "b": "x"}, {"a": ("S", "pool"), "b": ("S", "pool")}
    ar.t = {n: {"S": torch.zeros((3, 4)), "pool": torch.zeros((3, 8, 4))} for n in ar.names}
    ex = type("Ex", (), {})()
    ex.state = {n: {"S": torch.ones(4), "pool": torch.ones((2, 4)), "ids": torch.arange(2)} for n in ar.names}
    monkeypatch.setattr(A, "block_pool", lambda st: ("pool", "ids", lambda row, per: row, 1))
    rt, left = A._rt(), [2]                                    # the pool of the second state is refused

    class Rt:
        def __getattr__(self, k):
            return getattr(rt, k)

        def zeros(self, *a, **kw):
            left[0] -= 1
            if left[0] == 0:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return rt.zeros(*a, **kw)
    monkeypatch.setattr(A, "_rt", Rt)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ar.adopt(7, ex)
    ar.release(7)
    held = {t.untyped_storage().data_ptr() for n in ar.t.values() for t in n.values()}
    assert not [(n, k) for n, st in ex.state.items() for k, x in st.items() if x.untyped_storage().data_ptr() in held]
    assert ar.adopt(7, ex) and torch.equal(ex.state["b"]["S"], torch.ones(4))
