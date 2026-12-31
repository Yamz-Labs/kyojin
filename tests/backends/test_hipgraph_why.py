"""TorchRocmBackend.plan_graph records WHY whole-step hipGraph capture is refused (_graph_why); KYOJIN_HIP_GRAPH=0 is the A/B kill switch."""
import types

import pytest

pytest.importorskip("torch")


def node(block, **params):
    return types.SimpleNamespace(block=block, state={"s": 1}, params=params, weights={})


class G:
    def __init__(self, *nodes):
        self.nodes = list(nodes)

    def required_blocks(self):
        return {n.block for n in self.nodes}


@pytest.fixture
def be():
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    b = TorchRocmBackend("cpu")
    b._mark_head_major = lambda g: None
    return b


def test_ok_graph_has_no_reason(be):
    assert be.plan_graph(G(node("attn_gqa", head_dim=128))) is True
    assert be._graph_ok is True and be._graph_why is None


def test_refused_node_is_named(be, monkeypatch):
    monkeypatch.setenv("KYOJIN_HIP_GRAPH_IDX", "0")                        # growing keys: token_indexer is not captured (static keys are)
    be.plan_graph(G(node("attn_gqa", head_dim=128), node("token_indexer")))
    assert be._graph_ok is False and be._graph_why == "node token_indexer"
    be.plan_graph(G(node("attn_gqa", head_dim=128, window=128)))            # window attn_gqa: a ring store
    assert be._graph_ok is True and be._graph_why is None
    be.plan_graph(G(node("attn_gqa", head_dim=96)))
    assert be._graph_why == "node attn_gqa"


def test_stateless_unsafe_block_is_named(be):
    be.plan_graph(G(node("engram_lookup")))
    assert be._graph_ok is False and be._graph_why == "block engram_lookup"


def test_kill_switch(be, monkeypatch):
    be.dev = types.SimpleNamespace(type="cuda")
    be._graph_ok = True
    monkeypatch.setattr("kyojin_core.backends.torch_tables.tq_off", lambda: True)
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    monkeypatch.delenv("KYOJIN_HIP_GRAPH", raising=False)
    assert be._capture_env_ok() is True
    monkeypatch.setenv("KYOJIN_HIP_GRAPH", "0")
    assert be._capture_env_ok() is False
