"""ple_block.stage_round with staging buffers (one table read + one H2D copy for N sessions) == a call per session: same staged rows (bytes) over
several steps; DecodeInputs.stage_ple picks between them."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_graph_decode_ops import TorchDecodeOps  # noqa: E402
from kyojin_core.backends.torch_ref_ple import TorchPleOps  # noqa: E402
from kyojin_core.engine.ngram_hash import ple_advance  # noqa: E402
from kyojin_core.graph.ple_block import stage_round  # noqa: E402

KW = dict(ngram_size=3, heads_per_ngram=2, eos=7, mult=np.array([1, 1000003, 999983]), sizes=np.array([97, 89, 83, 79]), offs=np.array([0, 97, 186, 269]))


def _ids(toks, states):
    return [ple_advance(st, t, KW)[0] for t, st in zip(toks, states)]


class _SsdTable:
    """the SSD row table interface ple_stage reads: read(rows) -> {"weight": uint8 [rows, row_bytes]} in request order"""
    def __init__(self, n, row_bytes, seed):
        self.data = np.random.default_rng(seed).integers(0, 256, (n, row_bytes), dtype=np.uint8)
        self.calls = 0

    def read(self, rows):
        self.calls += 1
        return {"weight": self.data[np.asarray(rows).reshape(-1)]}


class _FloatTable:
    """a row table that decodes: rows(ids) -> f32 [n, W] on `dev`"""
    def __init__(self, n, w, seed, dev):
        self.data = torch.from_numpy(np.random.default_rng(seed).normal(size=(n, w)).astype(np.float32)).to(dev)
        self.calls = 0

    def rows(self, ids):
        self.calls += 1
        return self.data[torch.as_tensor(np.asarray(ids).reshape(-1), device=self.data.device)]


@pytest.mark.parametrize("kind", ["stored", "host_floats", "card_floats"])
@pytest.mark.parametrize("dev", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no card"))])
@pytest.mark.parametrize("n", [1, 3, 10])
def test_prepare_many_equals_per_session(n, dev, kind):
    tab = _SsdTable(348, 64, n) if kind == "stored" else _FloatTable(348, 64, n, "cpu" if kind == "host_floats" else dev)
    rng = np.random.default_rng(n)
    ref_st = [{} for _ in range(n)]
    many_st = [{} for _ in range(n)]
    cache = {}
    for step in range(5):
        toks = [[int(t)] for t in rng.integers(0, 50, n)]
        if step == 2:
            toks[0] = [KW["eos"]]                     # a segment break in one session
        for ids, st in zip(_ids(toks, ref_st), ref_st):
            stage_round(TorchPleOps(dev), [[(st, tab, ids)]])
        calls = tab.calls
        stage_round(TorchPleOps(dev), [[(st, tab, i)] for st, i in zip(many_st, _ids(toks, many_st))], cache)
        assert tab.calls == calls + 1                          # one read for all sessions
        for a, b in zip(ref_st, many_st):
            assert a["_packed"].dtype == b["_packed"].dtype and torch.equal(a["_packed"], b["_packed"]) and b["_packed_ready"] == 1
            assert np.array_equal(a["toks"], b["toks"]) and a["ntok"] == b["ntok"] == step + 1
    ptrs = [st["_packed"].data_ptr() for st in many_st]
    stage_round(TorchPleOps(dev), [[(st, tab, i)] for st, i in zip(many_st, _ids([[1]] * n, many_st))], cache)
    assert [st["_packed"].data_ptr() for st in many_st] == ptrs   # fixed addresses step after step (the captured graph reads them)


def test_a_session_between_lone_and_joint_rounds_keeps_the_buffers_its_graphs_read():
    """a captured graph reads the rows of its step at the address of its capture: a joint round must not move the buffer of the session's own graph
    (it replayed the rows of an older token, and the served text broke)"""
    tab, o, a, b, cache = _SsdTable(348, 64, 0), TorchPleOps("cpu"), {}, {}, {}
    lone = lambda t: stage_round(o, [[(a, tab, _ids([[t]], [a])[0])]])[id(a)]
    joint = lambda t: stage_round(o, [[(st, tab, i)] for st, i in zip((a, b), _ids([[t], [t + 1]], (a, b)))], cache)[id(a)]
    graph = lone(1)                                                # what the two captures hold
    both = joint(2)
    for t in (3, 4):
        now = lone(t)
        assert now.data_ptr() == graph.data_ptr() and torch.equal(graph, a["_packed"])
        now = joint(t + 10)
        assert now.data_ptr() == both.data_ptr() and torch.equal(both, a["_packed"])


def _stage(table):
    """a session stage over one PLE node: what DecodeInputs.stage_ple reads"""
    w = {"t": table, "m": KW["mult"], "s": KW["sizes"], "o": KW["offs"]}
    node = SimpleNamespace(block="ple_ngram", state="p", weights={"table": "t", "layer_multipliers": "m", "head_vocab_sizes": "s", "head_offsets": "o"},
                           params={"ngram_size": 3, "heads_per_ngram": 2, "eos_token_id": 7})
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[node]), w=w.get, state={"p": {}})
    return SimpleNamespace(ex=ex, tok=torch.zeros(1))


@pytest.mark.parametrize("case", ["shared", "two_tables", "no_cache", "two_rows"])
def test_a_round_stages_the_rows_of_every_session(monkeypatch, case):
    """one read for the sessions of one SSD row table, one token each; anything else a session at a time: the same bytes, each history moved once"""
    monkeypatch.setattr(TorchDecodeOps, "dev", "cpu")
    a, b = _SsdTable(348, 64, 0), _SsdTable(348, 64, 0)
    tables = [a, b] if case == "two_tables" else [a, a]
    stages, toks = [_stage(t) for t in tables], [[1, 4], [2, 5]] if case == "two_rows" else [[1], [2]]
    TorchDecodeOps.stage_ple(stages, toks, None if case == "no_cache" else {})()
    assert a.calls + b.calls == (1 if case == "shared" else 2)
    for st, t in zip(stages, toks):
        ref, got = {}, st.ex.state["p"]
        stage_round(TorchPleOps("cpu"), [[(ref, a, ple_advance(ref, t, KW)[0])]])
        rows = (lambda s: s["_packed"]) if len(t) == 1 else (lambda s: s["_packed_m"][2])
        assert torch.equal(rows(got), rows(ref)) and got["_packed_ready"] == len(t) and got["ntok"] == len(t)


@pytest.mark.parametrize("case", ["shared", "other_constants", "other_table", "uneven_rows", "two_rows"])
def test_a_round_is_hashed_at_once_when_the_sessions_share_the_node(monkeypatch, case):
    """hash_ple_round == hash_ple a session at a time (ids and token tails over several steps); one hash only for the same table, constants and row count"""
    from kyojin_core.engine import host_rows as HR
    a, b = _SsdTable(348, 64, 0), _SsdTable(348, 64, 0)

    def execs():
        exs = [_stage(t).ex for t in (a, a, b if case == "other_table" else a)]
        if case == "other_constants":
            own = {**{k: exs[2].w(k) for k in "tms"}, "o": KW["offs"] + 1}
            exs[2].w = own.get
        return exs
    one, ref, many = execs(), execs(), []
    real = HR.ple_advance_many
    monkeypatch.setattr(HR, "ple_advance_many", lambda *x: many.append(1) or real(*x))
    rng = np.random.default_rng(5)
    for step in range(6):
        toks = [rng.integers(5, 9, 2 if case == "two_rows" or (case == "uneven_rows" and i == 1) else 1).tolist() for i in range(3)]
        got, want = HR.hash_ple_round(one, toks), [HR.host_rows(ex).hash_ple(t) for ex, t in zip(ref, toks)]
        for g, w, x, y in zip(got, want, one, ref):
            assert g[0][0] is x.state["p"] and g[0][1] is w[0][1] and np.array_equal(g[0][2], w[0][2])
            assert np.array_equal(x.state["p"]["toks"], y.state["p"]["toks"]) and x.state["p"]["ntok"] == y.state["p"]["ntok"]
    assert len(many) == (6 if case in ("shared", "two_rows") else 0)
