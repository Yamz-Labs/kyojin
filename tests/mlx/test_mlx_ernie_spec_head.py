"""ERNIE DSpark head bound for MlxEngine (server/mlx_meta._bind_drafter) on the REAL build_block_draft graphs + MLXBackend, tiny shapes, mx.cpu, no pack:
the drafter MlxEngine gets proposes exactly what the shared catalogue's head (spec/heads/pack_heads.graph_block_head) proposes."""
import os

import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.spec.heads.context_drafter import FixedDepthDrafter  # noqa: E402
from kyojin_core.spec.heads.pack_heads import graph_block_head  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state  # noqa: E402
from kyojin_core.server import mlx_meta  # noqa: E402
from tests.mlx.test_mlx_block_head import BLOCK, cfg, head_weights, rand_taps, toy_dims  # noqa: E402,F401  (toy_dims: autouse)


class PackW:
    """head_weights as a pack resolver that stores a head"""

    def __init__(self, w):
        self.w = w

    def has_draft_head(self):
        return True

    def __call__(self, name):
        return self.w(name)


def test_bound_drafter_matches_the_served_path_head(monkeypatch):
    monkeypatch.delenv("KYOJIN_MAC_SPEC", raising=False)
    monkeypatch.setenv("KYOJIN_SPEC_DEPTH", "3")
    c = cfg()
    logs = []
    sp, _ = mlx_meta._bind_drafter("/absent", c, None, MLXBackend(), PackW(head_weights(c)), 64, log=logs.append, kinds=("dspark",))
    assert sp is not None and os.environ["KYOJIN_MAC_SPEC"] == "1" and sp.depth == 3, logs
    st = sp.arm(type("St", (), {})())
    ref = graph_block_head("mlx", c, MLXBackend(), head_weights(c), new_state).new()
    assert isinstance(st.drafter, FixedDepthDrafter)
    ids, taps = [1, 2, 3, 4, 5, 6, 7], rand_taps(c, 6, 4)                # features of positions 0..5: the anchor (pos 6) is next
    for d in (st.drafter, ref):
        d.reset(ids)
        d.feed(taps, 0)
    a, b = st.drafter.propose(sp.depth), ref.propose(sp.depth)
    assert a == b and len(a) == 3
    for d in (st.drafter, ref):                                         # one round on: accept 1 + the target token, feed their 2 rows
        d.push([a[0], 9])
        d.feed(rand_taps(c, 2, 5))
    assert st.drafter.propose(BLOCK) == ref.propose(BLOCK)
