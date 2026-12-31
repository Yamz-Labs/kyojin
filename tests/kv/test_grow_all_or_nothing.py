"""a store grows as one: when the second of its buffers cannot be allocated, none has moved, and the step that is run again grows them all. A store left
with a long `kk` and a short `vv` would be read and written past the end of `vv` (the kernels address both with the capacity of `kk`)"""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.kv import live  # noqa: E402


def _refuse(monkeypatch, mod, nth, name="regrown"):
    real, left = getattr(mod, name), [nth]

    def f(*a, **kw):
        left[0] -= 1
        if left[0] == 0:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(*a, **kw)
    monkeypatch.setattr(mod, name, f)


def _rows(rows, seed):
    return torch.randn((2, rows, 4), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize("nth", [1, 2, 3])
def test_ensure_rows(monkeypatch, nth):
    st = {"kk": _rows(256, 0), "vv": _rows(256, 1), "sk": _rows(256, 2), "_kvx": ("sk",)}
    was = dict(st)
    with monkeypatch.context() as m:
        _refuse(m, live, nth)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            live.ensure_rows(st, ("kk", "vv"), 300, 200)
    assert all(st[k] is was[k] for k in ("kk", "vv", "sk"))
    assert live.ensure_rows(st, ("kk", "vv"), 300, 200)
    assert len({st[k].shape[1] for k in ("kk", "vv", "sk")}) == 1 and st["vv"].shape[1] >= 300
    assert all(torch.equal(st[k][:, :200], was[k][:, :200]) for k in ("kk", "vv", "sk"))


def test_a_short_second_buffer_is_seen():
    """a pair that is already unequal is grown, whichever is short"""
    st = {"kk": _rows(512, 0), "vv": _rows(256, 1)}
    was = dict(st)
    assert live.ensure_rows(st, ("kk", "vv"), 300, 200)
    assert st["kk"].shape == st["vv"].shape and st["vv"].shape[1] >= 300
    assert all(torch.equal(st[k][:, :200], was[k][:, :200]) for k in ("kk", "vv"))


@pytest.mark.parametrize("key,ids", [("pk", "_gend"), ("blk_k", "_blk_ids")])
def test_block_rows_and_their_ids(monkeypatch, key, ids):
    from kyojin_core.engine import graph_decode_inputs as G
    owner = next(c for c in vars(G).values() if isinstance(c, type) and "grow_state" in vars(c))
    st = {key: torch.ones((4, 3)), ids: torch.arange(4), "gt_buf" if key == "pk" else "tail_k": torch.zeros((8, 3))}

    def ops(fail):
        def arange(n, dev=None):
            if fail:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return torch.arange(n)
        return type("Ops", (owner,), {"arange": staticmethod(arange)})
    monkeypatch.setattr(G, "set_window", lambda *a, **k: None, raising=False)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        ops(True).grow_state(st, 30, 100)
    ops(False).grow_state(st, 30, 100)
    assert len(st[ids]) == st[key].shape[0] >= 100 // 8 + 2


def test_compressed_store(monkeypatch):
    from kyojin_core.engine import tq_store as TQ
    from kyojin_core.graph.ops import get_ops
    k, o = types.SimpleNamespace(), get_ops("torch")
    monkeypatch.setattr(TQ, "_name", lambda k, n: n)
    st = {n: torch.ones((1, 2, 256, 4)) for n in ("kw", "vw", "ks", "vs")}
    with monkeypatch.context() as m:
        _refuse(m, TQ, 3)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            TQ.grow(o, k, st, 300, lambda n: n)
    assert {t.shape[2] for t in st.values()} == {256}
    TQ.grow(o, k, st, 300, lambda n: n)
    assert {t.shape[2] for t in st.values()} == {384}


def test_arena_rewind_records(monkeypatch):
    """the rewind records of a recurrent state fail at the allocation: the next adoption allocates the state again, records included"""
    from kyojin_core.graph import arena as A
    ar = A.SlotArena.__new__(A.SlotArena)
    ar.S, ar.rows, ar.dev, ar.version = 2, 4, "cpu", 0
    ar.fixed, ar.t, ar.records, ar.stores = {"rec": ("S",)}, {}, {}, {}
    st = {"S": torch.ones((1, 3)), "hist": torch.ones((4, 3))}
    monkeypatch.setattr(A, "block_pool", lambda st: None)
    monkeypatch.setattr(A, "verify_records", lambda st: {"hist": None})
    rt, left = A._rt(), [2]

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
        ar._alloc("rec", st)
    assert "rec" not in ar.t                                   # adopt() allocates what `t` does not hold
    assert ar._alloc("rec", st) and ar.records["rec"] == ("hist",) and "hist" in ar.t["rec"]
