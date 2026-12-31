"""CPU parity for the framework-neutral stepper blocks extracted from the mlx stepper."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.engine import stepper_ops as ops


class _A:
    def __init__(self, n): self.shape = (n,)


def test_state_map_roundtrip():
    st = {"a": {"x": 1}, "b": None, "c": [1, 2]}
    snap = ops.snapshot_state_map(st)
    st["a"]["x"] = 9; st["c"].append(3); st["b"] = 5
    ops.restore_state_map(st, snap)
    assert st == {"a": {"x": 1}, "b": None, "c": [1, 2]}


def test_row_tables():
    tb = NS(rows=lambda ids: ids)
    dev = NS(rows=lambda ids: ids, device_ok=lambda: True)
    nodes = [NS(block="embed", weights={"table": "a"}), NS(block="embed", weights={"table": "a"}), NS(block="embed", weights={"table": "d"})]
    W = {"a": tb, "d": dev}
    assert ops.row_tables(NS(g=NS(nodes=nodes), w=W.__getitem__)) == [tb]


def _toy(state):
    st = ops.Stepper.__new__(ops.Stepper)
    st.o, st.ex, st.n = NS(flush_lane=lambda s: None), NS(state=state), 0
    st.read = []

    def step(ids, rows="last", **kw):
        s = st.ex.state["s"]
        s["n"] = st.n = st.n + len(ids)
        if "toks" in s:
            s["toks"] = s["toks"] + list(ids)
        st.read.append(list(ids))
    st.step = step
    return st


def test_stepper_rewind_reads_its_own_snapshot():
    st = _toy({"s": {"toks": [], "n": 0}})                         # no kind: restore + replay
    st.step([1, 2, 3])
    st.verify_rows([4, 5, 6])
    st.rewind(4)
    assert st.n == 4 and st.ex.state["s"] == {"toks": [1, 2, 3, 4], "n": 4} and st.read[-1] == [4]
    st.verify_rows([7, 8])
    st.rewind(4)                                                   # nothing kept: the snapshot alone
    assert st.n == 4 and st.ex.state["s"]["toks"] == [1, 2, 3, 4] and st.read[-1] == [7, 8]


def test_stepper_rewind_in_place_and_its_bounds():
    kv = np.zeros((1, 16, 2))
    st = _toy({"s": {"kk": kv, "vv": kv, "n": 0}})                 # a static KV: its row counter moves, nothing is read again
    st.step([1, 2, 3])
    st.verify_rows([4, 5, 6])
    st.rewind(5)
    assert st.n == 5 and st.ex.state["s"]["n"] == 5 and st.ex.state["s"]["kk"] is kv and len(st.read) == 2
    with pytest.raises(ValueError):
        st.rewind(2)                                               # before the verified block
    st.step([9]); st.step([9])
    with pytest.raises(ValueError):
        st.rewind(5)                                               # rows were added since: the block is not the tail


def test_state_map_owns_writable_buffers_and_shares_value_arrays():
    """one whole-state copy for every backend: torch buffers written in place never reach the snapshot, nor a restored state the snapshot"""
    torch = pytest.importorskip("torch")
    host = np.arange(3)
    st = {"a": {"k": torch.ones(2, 2), "p": {0: 1}, "toks": host, "n": 2}}
    snap = ops.snapshot_state_map(st)
    st["a"]["k"].zero_(); st["a"]["p"][0] = 9
    back = {}
    ops.restore_state_map(back, snap)
    assert back["a"]["k"].sum() == 4 and back["a"]["p"] == {0: 1} and back["a"]["toks"] is host
    back["a"]["k"].zero_()
    ops.restore_state_map(st, snap)
    assert st["a"]["k"].sum() == 4


def test_state_map_shares_mlx_arrays():
    mx = pytest.importorskip("mlx.core")
    a = mx.ones((2,))
    snap = ops.snapshot_state_map({"a": {"k": a}})
    assert snap["a"][1]["k"] is a
