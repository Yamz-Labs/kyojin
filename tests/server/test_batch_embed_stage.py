# SPDX-License-Identifier: MIT
"""Batched graph decode, embed staging (CPU): a torch-family backend gathers a stored float embedding table on the HOST (TorchRef.embed's RowTable),
which a CUDA graph capture cannot do; BatchGraphDecode stages the step's rows of every session into a static device buffer before the replay
(_RowStage(embed=True)), and TorchRef.embed reads them. Device tables (no .rows) are never staged."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.cuda import graph_decode as gd  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402


class _Rows:
    """RowTable stand-in: rows gathered from a host matrix"""
    def __init__(self, m):
        self.m, self.calls = m, 0

    def rows(self, ids):
        self.calls += 1
        return self.m[torch.as_tensor(list(ids))]


def _ex(tables):
    stored = object()                                               # the weights.Tensor the graph names
    node = SimpleNamespace(block="embed", weights={"table": "tok_embd"})
    be = TorchRef("cpu")
    be._embed_tables = tables(stored)
    return SimpleNamespace(g=SimpleNamespace(nodes=[node]), w=lambda name: stored, be=be, state={}), stored


def test_host_row_table_is_staged_for_all_rows_and_read_by_embed():
    m = torch.randn(50, 16)
    rt = _Rows(m)
    ex, stored = _ex(lambda s: {id(s): rt})
    st = gd._RowStage(ex, 6, "cpu", embed=True)
    assert st.active and st.host_embed()
    ids = [7, 3, 3, 49, 0, 12]                                      # N * M rows of one batched step
    st._prepare_embed(ids)
    key = (id(rt), len(ids))
    assert torch.equal(ex.be._embed_staged_map[key], m[ids]) and key in ex.be._embed_staged_ready
    n0 = rt.calls
    out = ex.be.embed(torch.tensor(ids), norm_eps=1e-6, table=rt)
    assert torch.equal(out.float(), m[ids]) and rt.calls == n0       # served from the staged buffer, no host gather inside the step
    st._clear_staged_flags()
    assert not ex.be._embed_staged_ready


def test_device_table_is_never_staged():
    ex, stored = _ex(lambda s: {id(s): torch.randn(50, 16)})       # dequantised device table (no .rows)
    st = gd._RowStage(ex, 4, "cpu", embed=True)
    assert st.active and st.host_embed() is False
    assert st.host_embed() is False                                 # decided once


def test_undecided_until_the_backend_built_its_table():
    tabs = {}
    ex, stored = _ex(lambda s: tabs)
    st = gd._RowStage(ex, 2, "cpu", embed=True)
    assert st.host_embed() is False and "_host_dec" not in st.__dict__   # warm-up step not run yet: ask again
    tabs[id(stored)] = _Rows(torch.randn(8, 4))
    assert st.host_embed() is True


def test_graph_without_embed_has_no_embed_stage():
    ex = SimpleNamespace(g=SimpleNamespace(nodes=[SimpleNamespace(block="rmsnorm", weights={})]), w=lambda n: None, be=SimpleNamespace(), state={})
    assert not gd._RowStage(ex, 4, "cpu", embed=True).active
