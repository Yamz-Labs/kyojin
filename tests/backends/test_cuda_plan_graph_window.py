"""CudaBackend.plan_graph on a windowed attn_gqa: its keys live in a ring of fixed size, so the step is capture-safe."""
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
    from kyojin_core.backends.cuda.backend import CudaBackend

    b = CudaBackend("cpu")
    b._mark_head_major = lambda g: None
    for attr in ("_fq_groups", "_merge_groups"):
        setattr(b, attr, [])
    return b


def test_window_attn_gqa_arms(be):
    be.plan_graph(G(node("attn_gqa", head_dim=128, window=128)))              # a ring store: one shape at every position
    assert be._graph_ok is True
    be.plan_graph(G(node("attn_gqa", head_dim=128)))                          # no window
    assert be._graph_ok is True
    be.plan_graph(G(node("attn_gqa", head_dim=96)))                           # unsupported head_dim refuses
    assert be._graph_ok is False
