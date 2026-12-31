# SPDX-License-Identifier: MIT
import numpy as np
import pytest

pytest.importorskip("mlx")

from kyojin_core.backends.mlx_pack_backend import MlxGgufRowTable, MlxGgufStack, MlxPackWeights, MlxRowTable
from kyojin_core.weights.source import WeightSource


class _FakeTensor:
    def __init__(self, name, fmt, shape, data: bytes, native=None, ssd=False, loc=None):
        self.name = name
        self.fmt = fmt
        self.shape = tuple(shape)
        self._data = data
        self.nbytes = len(data)
        self.native = native
        self.ssd = ssd
        self.loc = loc
        self.parts = {}
        self.meta = {}

    def view(self):
        return np.frombuffer(self._data, dtype=np.uint8)


def _make_ws(items, kind="gguf"):
    ws = WeightSource(kind, "test", {})
    for t in items:
        ws._add(t.name, t)
    return ws


def _install_fake_km(monkeypatch, *, with_make_linear=True):
    import mlx.core as mx
    from kyojin_core.backends import mlx as mlx_mod

    class _FakeGF:
        @staticmethod
        def to_pack(tn, raw, k):
            return ("pack", tn, raw.shape, k)

        @staticmethod
        def dequant(tn, raw, k):
            # Distinct per-row value = first byte of each row, repeated across k columns.
            return np.repeat(raw[:, :1].astype(np.float32), k, axis=1)

    class _Lin:
        def __init__(self, pk, bias=None, out_dtype=None):
            self.p = pk
            self.bias = bias
            self.out_dtype = out_dtype

        def __call__(self, x):
            return mx.zeros((*x.shape[:-1], self.p[2][0]), dtype=mx.float16)

    class _DevPack:
        def __init__(self, packs):
            self.packs = packs
            self.qs = mx.zeros((len(packs),), dtype=mx.uint32)
            self.meta = mx.zeros((len(packs),), dtype=mx.uint32)
            self.gs = None
            self.hi = mx.zeros((len(packs),), dtype=mx.uint32)

    class _Switch:
        def __init__(self, g, u, d, limit=None):
            self.g, self.u, self.d, self.limit = g, u, d, limit

    class _FakeFL:
        ForeignLinear = _Lin
        DevPack = _DevPack
        ForeignSwitchGLU = _Switch
        pmap = staticmethod(lambda fn, it: [fn(x) for x in it])

    if with_make_linear:
        _FakeFL.make_linear = staticmethod(lambda pk, bias, out_dtype: _Lin(pk, bias, out_dtype))

    monkeypatch.setattr(mlx_mod, "_km", lambda mod: _FakeGF if mod == "foreign_gguf" else _FakeFL)
    return _FakeFL


def test_mlx_pack_gguf_dispatch_and_edge_cases(monkeypatch, tmp_path):
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    _install_fake_km(monkeypatch, with_make_linear=True)

    emb_bytes = b"".join(bytes([r] * 34) for r in range(4))
    emb_file = tmp_path / "emb.bin"
    emb_file.write_bytes(emb_bytes)
    exp_file = tmp_path / "exp.bin"
    exp_file.write_bytes(bytes(4 * 8 * 110))

    ws = _make_ws([
        _FakeTensor("embed.weight", "q8_0", (4, 32), emb_bytes, native="token_embd.weight", loc=(str(emb_file), 0)),
        _FakeTensor("ssd_q8.weight", "q8_0", (4, 32), emb_bytes, ssd=True, loc=(str(emb_file), 0)),
        _FakeTensor("layers.0.attn.q.weight", "q4_k", (8, 256), bytes(8 * 144), native="blk.0.attn_q.weight"),
        _FakeTensor("layers.0.attn.k_b.weight", "q8_0", (2, 4, 32), bytes(2 * 4 * 34), native=None),
        _FakeTensor("layers.0.hc.attn.fn", "q8_0", (3, 32), b"".join(bytes([r] * 34) for r in range(3)), native="blk.0.hc_attn_fn.weight"),
        _FakeTensor("layers.0.moe.experts.gate.weight", "q3_k", (4, 8, 256), bytes(4 * 8 * 110), native="blk.0.ffn_gate_exps.weight", loc=(str(exp_file), 0)),
        _FakeTensor("layers.0.moe.experts.up.weight", "q3_k", (4, 8, 256), bytes(4 * 8 * 110), native="blk.0.ffn_up_exps.weight", loc=(str(exp_file), 0)),
        _FakeTensor("layers.0.moe.experts.down.weight", "q3_k", (4, 8, 256), bytes(4 * 8 * 110), native="blk.0.ffn_down_exps.weight", loc=(str(exp_file), 0)),
    ])
    closed = []
    orig_close = ws.close
    ws.close = lambda: (closed.append(True), orig_close())

    W = MlxPackWeights(ws)
    W._owns_ws = True

    emb = W("embed.weight")
    assert isinstance(emb, MlxGgufRowTable)
    rows = np.asarray(emb.rows([[2, 0], [2, 3]]))
    assert rows.shape == (2, 2, 32)
    assert rows[0, 0, 0] == 2.0 and rows[0, 1, 0] == 0.0 and rows[1, 0, 0] == 2.0 and rows[1, 1, 0] == 3.0
    assert tuple(emb.rows([]).shape) == (0, 32)
    assert tuple(emb.rows(1).shape) == (32,) and float(emb.rows(1)[0].item()) == 1.0
    with pytest.raises(IndexError):
        emb.rows([4])
    with pytest.raises(IndexError):
        emb.rows([-1])
    # Tied lm_head callable path
    logits = emb(mx.zeros((1, 32), dtype=mx.float16))
    assert tuple(logits.shape) == (1, 4)

    # SSD quantized table routes to MlxGgufRowTable, not MlxRowTable
    assert isinstance(W("ssd_q8.weight"), MlxGgufRowTable)

    lin = W("layers.0.attn.q.weight")
    assert lin.p == ("pack", "Q4_K", (8, 144), 256)
    from kyojin_core.backends.mlx_mla import Q8Mat
    kb = W("layers.0.attn.k_b.weight")
    assert isinstance(kb, Q8Mat) and tuple(kb.shape) == (2, 4, 32)
    fn = W("layers.0.hc.attn.fn")              # a 2-D quantized parameter that is no projection (no `.weight`): dense array, not a linear
    assert isinstance(fn, mx.array) and tuple(fn.shape) == (3, 32) and float(fn[2, 0].item()) == 2.0

    g, u, d = W("layers.0.moe.experts.gate.weight"), W("layers.0.moe.experts.up.weight"), W("layers.0.moe.experts.down.weight")
    assert isinstance(g, MlxGgufStack)
    # release_source keeps FDs open while lazy stacks are unmaterialized
    W.release_source()
    assert not closed
    sw = d.switch(g, u, clamp=10.0)
    assert sw.limit == 10.0 and len(sw.g.packs) == 4
    assert d.switch(g, u, clamp=10.0) is sw
    # Now all stacks are materialized -> release_source closes ws, and native-name lookup STILL hits cache!
    W.release_source()
    assert closed == [True]
    assert W("blk.0.attn_q.weight") is lin
    assert W("token_embd.weight") is emb
    assert "blk.0.attn_q.weight" in W
    # close() always closes cleanly
    W.close()


def test_mlx_pack_close_always_closes_with_unmaterialized_stack(monkeypatch):
    pytest.importorskip("mlx.core")
    _install_fake_km(monkeypatch)
    ws = _make_ws([
        _FakeTensor("layers.0.moe.experts.gate.weight", "q3_k", (2, 8, 256), bytes(2 * 8 * 110)),
    ])
    closed = []
    orig_close = ws.close
    ws.close = lambda: (closed.append(True), orig_close())
    W = MlxPackWeights(ws)
    W._owns_ws = True
    assert isinstance(W("layers.0.moe.experts.gate.weight"), MlxGgufStack)
    W.close()
    assert closed == [True]


def test_mlx_pack_safetensors_fp8_not_misrouted_to_gguf(monkeypatch):
    pytest.importorskip("mlx.core")
    _install_fake_km(monkeypatch)
    ws = _make_ws([_FakeTensor("layers.0.engram.kv.weight", "f8_e4m3", (8, 32), bytes(8 * 32))], kind="safetensors")
    W = MlxPackWeights(ws)
    with pytest.raises(NotImplementedError):
        W("layers.0.engram.kv.weight")
    W.close()


def test_rowtable_validation():
    bad = _FakeTensor("bad", "f16", (3, 4), bytes(10))
    with pytest.raises(ValueError):
        MlxRowTable(bad)
    with pytest.raises(ValueError):
        MlxGgufRowTable(bad)
    bad_stk = _FakeTensor("bad_stk", "q4_k", (2, 4, 32), bytes(15))
    with pytest.raises(ValueError):
        MlxGgufStack(bad_stk)
