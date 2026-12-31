"""sessions._graph_ok(rows): one session runs the whole-step graph on the single-row verdict capture_safe(); several sessions need the multi-row
verdict capture_safe_multi() (Hy4: windowed MLA / engram / kpool value indexer refuse multi-row capture). The CUDA check is stubbed: the verdict logic only."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.graph import sessions as S  # noqa: E402


class Be:
    def __init__(self, single, multi):
        self.single, self.multi = single, multi

    def capture_safe(self):
        return self.single

    def capture_safe_multi(self):
        return self.multi


def pool(be):
    p = S.SessionPool.__new__(S.SessionPool)
    p.be, p.dev = be, types.SimpleNamespace(type="cuda")
    return p


@pytest.fixture(autouse=True)
def cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def test_one_row_uses_the_single_row_verdict():
    p = pool(Be(single=True, multi=False))                                  # Hy4-like
    assert p._graph_ok(1) is True
    assert p._graph_ok(2) is False and p._graph_ok() is False               # several rows / unknown count: the multi-row verdict


def test_single_verdict_false_keeps_one_row_eager():
    p = pool(Be(single=False, multi=False))
    assert p._graph_ok(1) is False and p._graph_ok(4) is False


def test_multi_capable_backend_unchanged():
    p = pool(Be(single=True, multi=True))
    assert p._graph_ok(1) is True and p._graph_ok(4) is True and p._graph_ok() is True


def test_decode_batch_and_batch_engine_pass_the_row_count():
    import inspect
    from kyojin_core.backends import lane_store_torch as LS                   # the torch pool's decode rows (engine.lane_ops decode_rows store)
    assert "self._graph_ok(len(sids))" in inspect.getsource(S.SessionPool.decode_batch)
    assert "pool._graph_ok(1)" in inspect.getsource(LS)


def test_one_row_refused_by_multi_takes_the_single_session_graph(monkeypatch):
    """_graph_ok(1) True but the multi verdict False: decode_batch for one session runs graph_decode.GraphDecode (host rows staged outside the
    capture), kept per session; a multi-capable backend keeps BatchGraphDecode"""
    from kyojin_core.backends.cuda import graph_decode as GD
    made = []

    class FakeGD:
        def __init__(self, ex):
            self.ex = ex
            made.append(self)

        def run(self, tok, p):
            return {"logits": torch.full((1, 4), float(tok * 10 + p))}

    class FakeBG:
        def __init__(self, execs):
            raise AssertionError("BatchGraphDecode used for a one-row Hy4-like step")

    monkeypatch.setattr(GD, "GraphDecode", FakeGD)
    monkeypatch.setattr(GD, "BatchGraphDecode", FakeBG)
    p = pool(Be(single=True, multi=False))
    p.max_ctx, p.spec_head, p._last_taps = 100, None, {}
    ex = object()
    p.sess = {7: {"ex": ex, "pos": 3, "logits": None}}
    out = p.decode_batch({7: 2})
    assert out[7].tolist() == [23.0] * 4 and p.sess[7]["pos"] == 4 and made[0].ex is ex
    p.decode_batch({7: 5})
    assert len(made) == 1 and p.sess[7]["pos"] == 5 and p._gd1[1] is made[0]    # the same graph object, kept in the pool slot
    p2 = pool(Be(single=True, multi=True))
    p2.max_ctx, p2.spec_head, p2._last_taps = 100, None, {}
    p2.sess = {1: {"ex": ex, "pos": 0, "logits": None}}
    with pytest.raises(AssertionError, match="BatchGraphDecode used"):
        p2.decode_batch({1: 2})


def test_one_row_graph_slot_is_bounded_and_released(monkeypatch):
    """P-mem: at most ONE one-row GraphDecode per pool: another session takes the slot (the old graph is dropped, then collected), close(sid) releases it"""
    import gc
    import weakref
    from kyojin_core.backends.cuda import graph_decode as GD

    class FakeGD:
        def __init__(self, ex):
            self.ex = ex

        def run(self, tok, p):
            return {"logits": torch.zeros(1, 4)}

    monkeypatch.setattr(GD, "GraphDecode", FakeGD)
    p = pool(Be(single=True, multi=False))
    p.max_ctx, p.spec_head, p._last_taps = 100, None, {}
    p.sess = {1: {"ex": object(), "pos": 0, "logits": None}, 2: {"ex": object(), "pos": 0, "logits": None}}
    p.decode_batch({1: 3})
    w1 = weakref.ref(p._gd1[1])
    p.decode_batch({2: 3})
    gc.collect()
    assert w1() is None and p._gd1[0] == 2                                     # session 2 took the slot, session 1's graph is gone
    p.close(1)
    assert p._gd1 is not None                                                   # closing another session keeps the live slot
    w2 = weakref.ref(p._gd1[1])
    p.close(2)
    gc.collect()
    assert p._gd1 is None and w2() is None
