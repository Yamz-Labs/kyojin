"""CPU parity of the neutral graph-decode blocks (engine/graph_decode_ops.py): the CUDA module only hooks them in."""
import types

import pytest

pytest.importorskip("torch")

import torch

from kyojin_core.backends import torch_graph_decode_ops as T
from kyojin_core.engine import graph_decode_ops as G
from kyojin_core.engine.decode_plan import restore_state, snap_state


def test_fault_and_counters():
    G.INJECT[("X", G.INJECT_SEEN["X"] + 1)] = "head"
    try:
        assert G.next_fault("X") == "head" and G.next_fault("X") is None
    finally:
        G.INJECT.clear(); G.INJECT_SEEN.clear()
    c0 = G.CAPTURE_FALLBACKS["Y"]
    assert G.record_fallback("Y", ValueError("boom\nx")) == "Y: ValueError: boom"
    assert G.capture_fallbacks()["by_owner"]["Y"] == c0 + 1
    G.record_warmup("Y", 4.0)
    assert G.capture_warmups()["by_owner"]["Y"][0] >= 1


@pytest.mark.parametrize("msg", ["", "[unit] trace failed ({exc_type}: {exc_msg})"])
def test_a_failed_build_is_said_in_the_log(msg, capsys):
    def build():
        raise RuntimeError("use_count > 0")

    G.Programs({}, {}, set(), "Unit").call("k", run=None, build=build, eager=lambda warm: 0, msg=msg)
    out, err = capsys.readouterr()
    assert "graph capture failed, step runs eager: Unit: RuntimeError: use_count > 0" in err
    assert out == (msg.format(exc_type="RuntimeError", exc_msg="use_count > 0") + "\n" if msg else "")


def test_mix_scope():
    assert not G.in_mix_graph()
    with G.mix_graph_scope():
        assert G.in_mix_graph()
    assert not G.in_mix_graph()


def test_snap_restore_keeps_identity():
    inner = {"a": 1}
    d = {"i": inner, "t": (1, 2)}
    s = snap_state(d)                                            # the one rollback snapshot (capture and trace failures)
    inner["a"] = 9; d["new"] = 1
    assert restore_state(s) is d and d == {"i": {"a": 1}, "t": (1, 2)} and d["i"] is inner


def test_fix_state_n_and_window():
    st = {"k": torch.zeros(4, 2), "n": 1}
    ring = {"ring_buf": torch.zeros(2), "n": 0, "_ratio": 4, "np": 0}
    G.fix_state_n({"a": st, "b": ring, "c": 5}, 17)
    assert st["n"] == 17 and ring["n"] == 17 and ring["np"] == 4
    blk = {"blk_k": torch.zeros(20000, 2), "tail_k": torch.zeros(4, 2)}
    G.set_index_window(blk, 4 * 9000)
    assert blk["_qcap"] == 16384                                  # 9002 blocks -> next pow2 of 8192
    G.set_index_window(blk, 8)
    assert blk["_qcap"] == G.QSA_WINDOW_BLOCKS
    assert G.window_free(("a", ("pk", 1, 2), ("blk_k", 3, 4))) == ("a", ("pk", 1), ("blk_k", 3))
    assert G.window_free((("ikbuf", 8448, 7, True), ("kk", 9))) == G.window_free((("ikbuf", 8448, 7, False), ("kk", 9))) != G.window_free((("ikbuf", 8448, 8, True), ("kk", 9)))


def test_grow_state_plain_k_and_caps():
    st = {"k": torch.arange(8.0).reshape(4, 2), "n": 3}
    T.TorchDecodeOps.grow_state(st, 3, 10)
    assert st["k"].shape[0] >= 10 and torch.equal(st["k"][:3], torch.arange(6.0).reshape(3, 2)) and st["n"] == 3
    assert G.state_caps({"x": st, "y": 1})[0] == ("k", st["k"].shape[0])


def test_rope_delta_and_pick():
    rd = T.TorchDecodeOps.rope_delta(None, 2, "cpu")
    assert rd.feed(torch.zeros(2, dtype=torch.long)) == {}
    out = T.TorchDecodeOps.with_picked({"logits": torch.tensor([[0.0, 2.0], [3.0, 1.0]])}, lambda r: r.argmax(-1), 2, "cpu")
    assert out["tokens"].tolist() == [1, 0]


def _bg(N=3, M=2):
    ex = types.SimpleNamespace(rope_delta=7, state={})
    return types.SimpleNamespace(turn=lambda: None, seg=[M] * N, execs=[ex] * 2, tok=torch.zeros(N * M, dtype=torch.long), pos=torch.zeros(N * M, dtype=torch.long),
                                 _h=torch.zeros(2, N * M, dtype=torch.long), _rd=T.TorchDecodeOps.rope_delta(None, N * M, "cpu"))


def test_feed_batch_pads_rows():
    bg = _bg()
    poss = T.TorchDecodeOps.feed(bg, [5, 6, 7, 8], [10, 20])
    assert poss == [10, 20] and bg.pos.tolist() == [10, 11, 20, 21, 0, 1] and bg.tok.tolist() == [5, 6, 7, 8, 0, 0]


def test_feed_mix_segments_and_reserve():
    ex = types.SimpleNamespace(rope_delta=0, state={"s": {"k": torch.zeros(2, 1), "n": 0}})
    mg = types.SimpleNamespace(turn=lambda: None, seg=[1, 2], execs=[ex, ex], tok=torch.zeros(3, dtype=torch.long), pos=torch.zeros(3, dtype=torch.long),
                               _h=torch.zeros(2, 3, dtype=torch.long), _rd=T.TorchDecodeOps.rope_delta(None, 3, "cpu"))
    assert T.TorchDecodeOps.feed(mg, [1, 2, 3], flat=[4, 0, 1], reserve=[0, 50]) == [4, 0]
    assert mg.tok.tolist() == [1, 2, 3] and ex.state["s"]["k"].shape[0] >= 50


def test_failed_first_trace_is_counted_pinned_and_rolled_back():
    """the lazy-array backend's program shares the capture fallback: counter + reason (/health), pinned key, restored state"""
    st = {"n": 0}
    live = {"k": 1}
    p = G.Programs(live, {}, set(), "UnitTrace")

    def bad():
        st["n"] = 5
        raise ValueError("boom")

    def call():
        return p.call("new", run=None, build=bad, eager=lambda warm: ("eager", warm), no_key="no", states=lambda: [st], snap=snap_state,
                      siblings=lambda k, v: True, msg="{exc_type} {exc_msg}")
    c0 = G.CAPTURE_FALLBACKS["UnitTrace"]
    assert call() == (("eager", False), False)
    assert st == {"n": 0} and not live and G.CAPTURE_FALLBACKS["UnitTrace"] == c0 + 1 and "boom" in G.capture_fallbacks()["last_error"]
    assert call() == (("eager", False), False) and G.CAPTURE_FALLBACKS["UnitTrace"] == c0 + 1         # pinned: not built again
    assert p.admit("k", 3, no_key="no") == "pinned"
    assert [p.admit("x", 2), p.admit("x", 2), p.admit("x", 2)] == ["warm", "warm", "build"]


def test_program_warms_builds_once_then_runs_and_the_lru_is_bounded():
    p, built = G.Programs({}, {}, set(), "UnitTrace"), []

    def call(key):
        return p.call(key, run=lambda e: ("run", e), build=lambda: (built.append(key) or key, "first"), eager=lambda warm: ("eager", warm), after=1,
                      keep_max=2)
    assert [call("a") for _ in range(3)] == [(("eager", True), False), ("first", True), (("run", "a"), True)]
    for k in ("b", "c"):
        call(k), call(k)
    assert built == ["a", "b", "c"] and list(p.live) == ["b", "c"]


def test_the_shared_pool_forgets_the_graphs_of_a_failed_captures_pool(monkeypatch):
    """after a failed capture the next graphs get a new pool; when those are gone it is asked for anew, whatever still lives in the old one"""
    handles = iter(range(10))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: next(handles))
    monkeypatch.setattr(T.ScratchPool, "live", lambda self, pool: set())

    class Graph:
        pass
    shared, first, second = T.ScratchPool(), Graph(), Graph()
    used = []

    def into(body, pool):
        used.append(pool)
        return "out"
    shared.capture(first, None, into)
    assert shared.capture(Graph(), None, lambda body, pool: None) == (None, True)
    shared.capture(second, None, into)
    del second                                                   # torch releases its pool; `first` lives in the other one
    shared.capture(Graph(), None, into)
    assert used == [0, 1, 2]
