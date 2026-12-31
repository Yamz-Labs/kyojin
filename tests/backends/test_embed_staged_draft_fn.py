"""Rows a trunk step staged for its graph replay (graph_decode._prepare_embed, keyed by table and row count) are read by that step only: a GraphFn call
(a draft head's fill + chain, state_iface.draft_fn) embedding the same number of tokens from the same table gathers its own tokens."""
import types

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.state_iface import draft_fn, in_draft_fn  # noqa: E402

H = 4


def _table():
    full = torch.arange(10 * H, dtype=torch.float32).reshape(10, H)
    return types.SimpleNamespace(rows=lambda ids: full[torch.as_tensor(ids, dtype=torch.long)]), full


def test_draft_call_ignores_the_trunk_staged_rows():
    be = TorchRef()
    tbl, full = _table()
    staged = torch.full((1, H), -7.0)                                  # the trunk's step token row, staged before its replay
    be._embed_staged_map = {(id(tbl), 1): staged}
    be._embed_staged_ready = {(id(tbl), 1)}
    with draft_fn():
        assert in_draft_fn()
        y = be.embed(torch.tensor([3]), norm_eps=0.0, table=tbl)
    assert torch.equal(y.reshape(-1), full[3])                         # the draft token's own row
    assert (id(tbl), 1) in be._embed_staged_ready                      # the trunk's flag is left for the trunk
    y = be.embed(torch.tensor([3]), norm_eps=0.0, table=tbl)
    assert torch.equal(y.reshape(-1), staged.reshape(-1))              # outside a draft call: the trunk step reads its staged row
    assert not in_draft_fn()


def test_graph_fn_runs_its_function_as_a_draft_call():
    from kyojin_core.backends.cuda.graph_decode import GraphFn
    seen = []
    gf = GraphFn(lambda: seen.append(in_draft_fn()) or 0, warmups=2)
    gf.run(); gf.run()                                                 # the eager warm-ups (a capture needs a GPU)
    assert seen == [True, True] and not in_draft_fn()
