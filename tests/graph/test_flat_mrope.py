# SPDX-License-Identifier: MIT
"""A verify pass with another number of drafts per session, on an mrope graph: every row is roped at its own position + its session's delta, by the
rope_heads nodes and by an attention that ropes its own keys (graph/mrope.KEY_ROPED), in the grid layout as in the flat one."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph import batch
from kyojin_core.graph.flat_rows import FlatRows, lane_positions, layout
from kyojin_core.graph.ops import get_ops
from kyojin_core.graph.sparse_mla import rope_positions
from kyojin_core.graph.spec import Graph, Node

D, BASE = 64, 1e4


def rope(x, pos):
    assert pos.ndim == 1 and pos.shape[0] == x.shape[0], tuple(pos.shape)
    return rope_positions(get_ops("torch"), x[:, None], pos, dims=D, mode="norm", base=BASE)[:, 0]


class Backend:
    def rope_heads(self, x, pos, **_):
        return rope(x, pos)

    def rope_heads_sessions(self, x, pos, *, sessions, rows, **_):
        pos.reshape(sessions, rows)
        return rope(x, pos)

    def attn_mla(self, *_a, **_k):
        raise AssertionError("the batch hook takes every session")

    def attn_mla_batch(self, q, kv, pos, *, states, rows, **_):
        assert kv.shape[0] == len(states) * rows
        return rope(kv, pos)                                      # the keys as its kernel ropes them, at the KV index


@pytest.mark.parametrize("contiguous", [False, True])             # True: a rope that takes one offset a session (MLX)
@pytest.mark.parametrize("deltas", [(0, 0, 0), (0, -5, 7), (-900, 0, 0), (-3, -3, -3)])
@pytest.mark.parametrize("ks", [(4, 1, 3), (0, 2, 5), (7, 0, 0)])
def test_rows_are_roped_at_their_sessions_delta(monkeypatch, contiguous, deltas, ks):
    monkeypatch.setattr(type(batch._hooks_for(torch.zeros(1))), "POS_CONTIGUOUS", contiguous)
    g = Graph("toy", {"rope_parameters": {"mrope_section": [12, 10, 10], "mrope_interleaved": True}}, ("tokens", "pos", "rope_pos"), ("q", "k"), [
        Node("rot", "rope_heads", ("tokens", "pos"), ("q",), {"dims": D, "base": BASE, "head_dim": D, "mode": "norm"}),
        Node("att", "attn_mla", ("tokens", "tokens", "pos"), ("k",), {"kv_lora": 0, "rope_dim": D, "rope_base": BASE, "n_head": 1}, state="s")], {"s": {}})
    M, S = max(ks) + 1, sum(ks) + len(ks) + 2                     # two spare rows of a captured total
    gi, fi, offs = layout(ks, M, S)
    gp = lane_positions([1000, 40, 7000], M)
    pos = torch.tensor([gp[i] for i in fi])
    x = torch.tensor(np.random.default_rng(3).standard_normal((S, D)).astype(np.float32))
    execs = [SimpleNamespace(g=g, be=Backend(), w={}, state={"s": {}}, rope_delta=d) for d in deltas]
    out = batch.run_batch(execs, rows=M, flat=FlatRows(M, torch.tensor(gi), torch.tensor(fi), torch.tensor(gp)), tokens=x, pos=pos)
    for d, a, b in zip(deltas, offs, offs[1:]):
        want = rope(x[a:b], pos[a:b] + d)
        assert torch.allclose(out["q"][a:b], want, atol=2e-3) and torch.allclose(out["k"][a:b], want, atol=2e-3)
