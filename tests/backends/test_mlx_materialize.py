"""Lazily materialised weights (GGUF / safetensors expert stacks: resident DevPack at the first moe_experts call; device embeddings: stored copy at the
first embed) are built at load by MlxPackWeights.materialize, so the first user does not pay them."""
import inspect
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
sys.path.insert(0, os.path.dirname(__file__))

from kyojin_core.backends.mlx_pack_backend import MlxGgufRowTable, MlxGgufStack, MlxPackWeights  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu():
    mx.set_default_device(mx.cpu)


class Lazy:
    def __init__(self):
        self.built = 0

    def materialize(self):
        self.built += 1


class FakeRowTable(MlxGgufRowTable):
    def __init__(self):
        self.built = 0

    def materialize(self):
        self.built += 1


def test_materialize_builds_each_lazy_object_once_and_skips_non_embed_row_tables():
    a, emb, engram = Lazy(), FakeRowTable(), FakeRowTable()
    W = SimpleNamespace(cache={"x.gate": a, "x.gate.alias": a, "token_embd.weight": emb, "engram.table.weight": engram, "dense": mx.zeros((2,))})
    n, s = MlxPackWeights.materialize(W, {"token_embd.weight"})
    assert (n, a.built, emb.built, engram.built) == (2, 1, 1, 0)
    assert s >= 0.0


def _q8_stack(E, n, k, seed=0):
    rs = np.random.RandomState(seed)
    nb = E * n * k // 32
    blk = np.zeros((nb, 34), np.uint8)
    blk[:, :2] = rs.uniform(0.001, 0.02, nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    blk[:, 2:] = rs.randint(-127, 128, (nb, 32)).astype(np.int8).view(np.uint8)
    raw = blk.reshape(-1)
    return MlxGgufStack(SimpleNamespace(shape=(E, n, k), nbytes=raw.size, fmt="q8_0", loc=None, name="blk.0.ffn_up_exps.weight", view=lambda: raw))


def test_gguf_stack_materialize_builds_the_devpack_used_later():
    st = _q8_stack(2, 32, 64)
    assert st._dp is None
    st.materialize()
    dp = st._dp
    assert dp is not None and st._devpack() is dp                               # the first moe_experts call reuses it: nothing left to build


def test_row_table_materialize_is_a_no_op_without_the_device_path():
    from test_mlx_rowtable_compile import _q8_table
    tb = _q8_table(4, 256)
    tb.materialize()                                                            # CPU: device_ok False -> stays host-read
    assert tb._emb is None


def test_engine_materialises_before_release():
    from kyojin_core.backends import mlx_load
    src = inspect.getsource(mlx_load)
    i_m, i_r = src.find("        n_mat, s_mat = W.materialize("), src.find("W.release_source()")
    assert 0 < i_m < i_r
    assert '{n.weights.get("table") for n in g.nodes if n.block == "embed"}' in src
