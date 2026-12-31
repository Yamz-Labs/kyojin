"""Compiled decode with a row-table embedding (a quantised GGUF token_embd bound as weights.pack_bind.MlxGgufRowTable reads its rows on the host, which
mx.compile cannot trace): the Stepper reads the step's rows on the host and hands them to the compiled program as inputs; mlx_engine compiles such packs
(they decoded eager before: compile=False on every GGUF with a quantised embedding). Toy qwen3_5_moe graph on MLX CPU, fixed states."""
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.qwen3_5_moe")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph"))

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.backends.mlx_mla import new_state_fixed  # noqa: E402
from kyojin_core.backends.mlx_stepper import Stepper  # noqa: E402
from kyojin_core.graph import Executor  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")


@pytest.fixture(scope="module")
def weights():
    import test_router_fp32 as R
    mx.set_default_device(mx.cpu)
    return _weights(R)


def _weights(R):
    """the router test's toy weights (its fixture body), built once here"""
    from mlx.utils import tree_flatten
    import mlx_lm.models.qwen3_5_moe as mlm
    from kyojin_core.weights.names import load_table
    m = mlm.Model(mlm.ModelArgs.from_dict({"model_type": "qwen3_5_moe", "text_config": dict(R.TC, model_type="qwen3_5_moe_text")}))
    rs, tab, W = np.random.RandomState(5), load_table("qwen3_5_moe"), {}
    for k, v in tree_flatten(m.parameters()):
        a = rs.normal(0, 0.08, v.shape).astype(np.float32)
        if k.endswith("A_log"):
            a = np.log(rs.uniform(1, 8, v.shape)).astype(np.float32)
        if k.endswith("embed_tokens.weight"):
            a = rs.normal(0, 1.0, v.shape).astype(np.float32)
        k = k.replace("language_model.model.", "model.language_model.").replace("language_model.lm_head", "lm_head")
        if "conv1d.weight" in k:
            a = np.moveaxis(a, 2, 1)
        W[tab.map("hf", k)] = mx.array(a)
    return W, R.TC


class RowTable:
    """host-read rows (the MlxGgufRowTable contract: rows(list of ids) -> fp32 [n, dim]); records every call"""

    def __init__(self, a):
        self.a, self.calls = np.asarray(a, np.float32), []

    def rows(self, ids):
        ids = [int(i) for i in ids]
        self.calls.append(ids)
        return mx.array(self.a[ids])


def _decode(W, TC, compile, rt=None, n=6):
    names = set(W)
    emb = next(nm for nm in names if "embed" in nm)
    Wd = dict(W)
    if rt is not None:
        Wd[emb] = rt
    g = build(dict(TC), names)
    st = Stepper(Executor(g, MLXBackend(), lambda nm: Wd.get(nm), new_state_fixed(64)), chunk=8, compile=compile)
    prompt = [int(x) for x in np.random.RandomState(11).randint(0, 97, 11)]
    st.prefill(prompt[:-1])
    out, last = [], prompt[-1]
    for _ in range(n):
        last = st.step_argmax([last])
        out.append(last)
    return out, st


def test_compiled_steps_with_a_row_table_equal_eager_and_the_dense_table(weights):
    W, TC = weights
    emb = next(nm for nm in W if "embed" in nm)
    ref, _ = _decode(W, TC, compile=False)
    dense_c, st_d = _decode(W, TC, compile=True)
    rt = RowTable(W[emb])
    got, st = _decode(W, TC, compile=True, rt=rt)
    assert got == ref == dense_c
    assert st.stats["traced"] >= 1 and len(st._row_tables()) == 1                    # really the compiled path, with the row table as an input
    decode_calls = rt.calls[-6:]
    assert [c[0] for c in decode_calls[1:]] == got[:-1]                              # each compiled step read ITS ids on the host (not a traced constant)


def test_row_table_read_by_a_non_embed_block_still_blocks_the_compile(weights, monkeypatch):
    from kyojin_core.server.mlx_meta import _host_row_reads
    W, TC = weights
    emb = next(nm for nm in W if "embed" in nm)
    g = build(dict(TC), set(W))

    class Wc:
        def __init__(self, cache):
            self.cache = cache
    rt = RowTable(np.zeros((2, 2)))
    assert _host_row_reads(g, Wc({emb: rt})) is False
    assert _host_row_reads(g, Wc({emb: rt, "engram.table.weight": rt})) is True
    assert _host_row_reads(g, Wc({emb: W[emb]})) is False


def test_engine_compile_rule_uses_the_embed_aware_check():
    """the generic engine's compile decision goes through _host_row_reads (a full pack load is a GPU / real-pack check, not a CPU test)"""
    import inspect
    from kyojin_core.backends import mlx_load
    from kyojin_core.server import mlx_engine
    assert mlx_engine.generic_stepper_factory is mlx_load.generic_stepper_factory      # the decision the engine loads with
    src = inspect.getsource(mlx_load.generic_stepper_factory)
    assert "compile_ok = mlx_meta._all_states_fixed(g) and not mlx_meta._host_row_reads(g, W)" in src
    assert 'callable(getattr(v, "rows", None)) for v in W.cache.values())' not in src


# ---- device-side embedding (V1 StoredEmbedding): the rows are gathered inside the step, no host input (the base of a pipelined decode)

class DeviceTable(RowTable):
    """a row table whose rows can be gathered on the device (the MlxGgufRowTable.device_ok / take contract); host rows() must not be used"""

    def device_ok(self):
        return True

    def take(self, ids):
        self.takes = getattr(self, "takes", 0) + 1
        return mx.take(mx.array(self.a), ids.reshape(-1), axis=0).reshape(*ids.shape, self.a.shape[1]).astype(mx.float16)


def test_device_table_compiles_without_host_rows(weights):
    W, TC = weights
    emb = next(nm for nm in W if "embed" in nm)
    ref, _ = _decode(W, TC, compile=False, rt=RowTable(np.asarray(W[emb], np.float16)))      # host rows of the same fp16 rows
    dt = DeviceTable(np.asarray(W[emb], np.float16))
    got, st = _decode(W, TC, compile=True, rt=dt)
    assert got == ref
    assert st._row_tables() == [] and st.stats["traced"] >= 1                   # no host input: the gather is inside the compiled step
    assert dt.calls == [] and dt.takes >= 1                                     # host rows never read


def _q8_table(n, k, seed=0):
    """a synthetic GGUF Q8_0 table (34-byte blocks: fp16 scale + 32 int8) as an MlxGgufRowTable over an in-memory tensor"""
    from types import SimpleNamespace
    from kyojin_core.backends.mlx_pack_backend import MlxGgufRowTable
    rs = np.random.RandomState(seed)
    nb = n * k // 32
    blk = np.zeros((nb, 34), np.uint8)
    blk[:, :2] = rs.uniform(0.001, 0.02, nb).astype(np.float16).view(np.uint8).reshape(nb, 2)
    blk[:, 2:] = rs.randint(-127, 128, (nb, 32)).astype(np.int8).view(np.uint8)
    raw = blk.reshape(-1)
    t = SimpleNamespace(shape=(n, k), nbytes=raw.size, fmt="q8_0", loc=None, name="token_embd.weight", view=lambda: raw)
    return MlxGgufRowTable(t)


def test_device_ok_rule(monkeypatch):
    tb = _q8_table(4, 256)
    assert tb.device_ok() is False                                             # CPU default device: no Metal kernel -> host rows
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    from types import SimpleNamespace
    monkeypatch.setattr(mx, "default_device", lambda: SimpleNamespace(type=mx.DeviceType.gpu))   # the rule only, no device work
    assert tb.device_ok() is True                                              # Q8_0 (fp8stored default on), k % 32 == 0
    monkeypatch.setenv("KYOJIN_FP8STORED", "0")
    assert tb.device_ok() is False                                             # V1 rule: Q8_0 stored only with fp8stored
    monkeypatch.delenv("KYOJIN_FP8STORED")
    tb.fmt = "q4_1"
    assert tb.device_ok() is False                                             # no stored kernel for this type
    tb.fmt, tb.dim = "q4_k", 128
    assert tb.device_ok() is False                                             # K types: 256-row alignment
