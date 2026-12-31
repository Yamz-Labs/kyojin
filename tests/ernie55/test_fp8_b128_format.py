# SPDX-License-Identifier: MIT
"""Block-128 fp8 as a FORMAT (weights/formats.FP8_B128), torch side, CPU, toy ERNIE-5.5 pack:
- a derive rule made of fp8_block alone yields fmt "fp8_b128" (bytes + scale_inv part, meta dense), never an eager dequant;
- HIP K1 gate: for the weights a backend reads in place (TorchRocmBackend.fp8_native_blocks = group_linear -> o_a), dense_or_raw binds
  the SAME object as the old family loader on K1 (HcHybridExl3Weights linear="k1": float8_e4m3fn bytes + .fp8_scale grid), bit for bit;
- every other fp8_b128 tensor (kv_a) is dequantised to the same bf16 bits as the old loader's bf16 output;
- graph_engine.fp8_native_names picks the weights by block, for a backend that lists blocks only."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as gguf_common  # noqa: E402
from kyojin_core.weights.formats import FP8_B128, fp8_b128_f32  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.ernie55.hf_pack import write_pack  # noqa: E402


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("ernie_fp8"))
    return d, write_pack(d)


def _bits(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def test_fp8_block_alone_is_a_format(pack):
    d, c = pack
    ws = open_weights(d, family="ernie5_5_moe")
    fp8 = [n for n in ws.names() if n.endswith((".attn.o_a.weight", ".attn.kv_a.weight")) and ws.get(n).fmt == FP8_B128]
    assert {"layers.0.attn.o_a.weight"} <= set(fp8) and any(n.endswith("kv_a.weight") for n in fp8)
    for n in fp8:
        t = ws.get(n)
        assert t.fmt == FP8_B128 and t.meta["dense"] == "bf16" and set(t.parts) == {"scale_inv"}
        assert t.view().dtype == np.uint8 and t.nbytes == int(np.prod(t.shape))
        assert np.isfinite(fp8_b128_f32(t)).all()
    kb = [n for n in ws.names() if n.endswith(".attn.k_b")]
    assert kb and all(ws.get(n).fmt == "bf16" for n in kb)                   # fp8_block followed by other ops: still a computation


def test_k1_native_object_and_dequantised_bits_equal_the_old_loader(pack):
    d, c = pack
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights
    old = HcHybridExl3Weights(d, backend="torch_ref", linear="k1", device="cpu")
    assert old.keep_native
    ws = open_weights(d, family="ernie5_5_moe")
    oa = sorted(n for n in ws.names() if n.endswith(".attn.o_a.weight") and ws.get(n).fmt == FP8_B128)     # stored fp8 (a converter may store some bf16)
    kva = sorted(n for n in ws.names() if n.endswith(".attn.kv_a.weight") and ws.get(n).fmt == FP8_B128)
    assert oa and kva
    new = gguf_common.dense_or_raw(ws, "cpu", fp8_native=set(oa))
    for n in oa:
        o, g = old(n), new(n)
        assert g.dtype == o.dtype == torch.float8_e4m3fn and tuple(g.shape) == tuple(o.shape), n
        assert _bits(g) == _bits(o), n
        assert g.fp8_scale.dtype == o.fp8_scale.dtype == torch.float32 and torch.equal(g.fp8_scale, o.fp8_scale), n
    for n in kva:
        o, g = old(n), new(n)
        assert o.dtype == torch.bfloat16 and g.dtype in (torch.bfloat16, torch.float32), (n, o.dtype, g.dtype)
        assert _bits(g.to(torch.bfloat16)) == _bits(o) and torch.equal(g.float(), o.float()), n
        assert getattr(g, "fp8_scale", None) is None


def test_fp8_native_names_by_block():
    from types import SimpleNamespace as NS
    from kyojin_core.server.graph_engine import fp8_native_names
    g = NS(nodes=[NS(block="group_linear", weights={"weight": "layers.0.attn.o_a.weight"}),
                  NS(block="linear", weights={"weight": "layers.0.attn.kv_a.weight"})])
    assert fp8_native_names(g, NS(fp8_native_blocks=("group_linear",))) == {"layers.0.attn.o_a.weight"}
    assert fp8_native_names(g, NS()) == set()
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    assert "group_linear" in TorchRocmBackend.fp8_native_blocks


def test_reference_dequant_reads_the_format(pack):
    d, c = pack
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.weights.array_bind import tensor_f32
    ws = open_weights(d, family="ernie5_5_moe")
    t = ws.get("layers.0.attn.o_a.weight")
    got = tensor_f32(get_ops("torch"), t, "cpu")
    assert got.dtype == torch.float32 and torch.equal(got, torch.from_numpy(fp8_b128_f32(t)))
