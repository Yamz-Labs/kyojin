import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from kyojin_core.weights import open_weights
from kyojin_core.weights import nvfp4 as NV
from kyojin_core.backends import torch_weights_backend as GT
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_ops import nvfp4_composites
from kyojin_core.graph.ops import get_ops
from kyojin_core.weights.pack_ops import nvfp4_materialize
from kyojin_core.weights import vendor_input as VI
from .synth import write_st

N, K = 64, 256


def _pack(tmp_path):
    rs = np.random.RandomState(5)
    g = np.float32(0.0037)
    w = rs.randint(0, 256, (N, K // 2)).astype(np.uint8)
    s = rs.randint(0x28, 0x48, (N, K // 16)).astype(np.uint8)
    t = {
        "model.embed_tokens.weight": ("U8", (N, K // 2), w.tobytes()),
        "model.embed_tokens.weight_scale": ("F8_E4M3", (N, K // 16), s.tobytes()),
        "model.embed_tokens.weight_scale_2": ("F32", (1,), np.array([g], np.float32).tobytes()),
        "model.layers.0.mlp.up_proj.weight": ("U8", (N, K // 2), w.tobytes()),
        "model.layers.0.mlp.up_proj.weight_scale": ("F8_E4M3", (N, K // 16), s.tobytes()),
        "model.layers.0.mlp.up_proj.weight_scale_2": ("F32", (1,), np.array([g], np.float32).tobytes()),
    }
    write_st(str(tmp_path / "model.safetensors"), t)
    return str(tmp_path / "model.safetensors"), w, s, float(g)


def test_composite_matches_vendor_decode_and_provider_keeps_it_raw(tmp_path):
    path, w, s, g = _pack(tmp_path)
    ws = open_weights(path, family="glimmer")
    comp = NV.composite(ws, ws.get("layers.0.mlp.up.weight"))
    assert comp is not None and comp.fmt == "nvfp4" and comp.shape == (N, K) and sorted(comp.parts) == ["scale", "weight", "weight_scale_2"]
    got = torch.cat([torch.from_numpy(v) for _, v in NV.chunks(comp, 8)], 0).numpy()
    ref = VI.dequant_nvfp4(w, s, g)
    np.testing.assert_array_equal(got, ref)
    wf = GT.dense_or_raw(ws, "cpu")
    lin = wf("layers.0.mlp.up.weight")
    assert getattr(lin, "fmt", None) == "nvfp4" and lin.shape == (N, K)
    emb = GT.embed_table(NV.composite(ws, ws.get("embed.weight")), "cpu")
    assert emb.shape == (N, K) and emb.dtype == torch.bfloat16
    rows = emb[torch.arange(N)]                                        # packed on the device: indexed like a dense table
    np.testing.assert_array_equal(rows.float().numpy(), torch.from_numpy(ref).to(torch.bfloat16).float().numpy())


def test_materialize_torch_matches_composite_decode(tmp_path):
    path, w, s, g = _pack(tmp_path)
    raw = {
        "p.weight": torch.from_numpy(w.copy()),
        "p.weight_scale": torch.from_numpy(s.copy()),
        "p.weight_scale_2": torch.tensor(g, dtype=torch.float32),
        "keep": torch.ones(3),
    }
    out = nvfp4_materialize(get_ops("torch"), raw)
    assert "p.weight_scale" not in out and "p.weight_scale_2" not in out and out["p.weight"].dtype == torch.bfloat16
    ref = torch.from_numpy(VI.dequant_nvfp4(w, s, g)).to(torch.bfloat16)
    assert torch.equal(out["p.weight"], ref)
    assert out["keep"].shape == (3,)


def test_pack_torch_keeps_triples_packed_with_exact_bytes():
    """pack_torch: an NVFP4 triple becomes a composite handle (fmt nvfp4, parts weight / scale / weight_scale_2) whose stored bytes are the
    input bytes and whose decode equals materialize_torch; tables (embed_tokens / lm_head) and non-triple keys pass through unchanged"""
    rs = np.random.RandomState(7)
    w = rs.randint(0, 256, (N, K // 2)).astype(np.uint8)
    s = rs.randint(0x28, 0x48, (N, K // 16)).astype(np.uint8)
    g = 0.0037
    raw = {
        "fc.weight": torch.from_numpy(w.copy()),
        "fc.weight_scale": torch.from_numpy(s.copy()).view(torch.float8_e4m3fn),
        "fc.weight_scale_2": torch.tensor(g, dtype=torch.float32),
        "embed_tokens.weight": torch.from_numpy(w.copy()),
        "embed_tokens.weight_scale": torch.from_numpy(s.copy()).view(torch.float8_e4m3fn),
        "embed_tokens.weight_scale_2": torch.tensor(g, dtype=torch.float32),
        "norm.weight": torch.ones(K),
    }
    out = nvfp4_composites(get_ops("torch"), raw)
    comp = out["fc.weight"]
    assert getattr(comp, "fmt", None) == "nvfp4" and tuple(comp.shape) == (N, K) and sorted(comp.parts) == ["scale", "weight", "weight_scale_2"]
    assert "fc.weight_scale" not in out and "fc.weight_scale_2" not in out
    assert "embed_tokens.weight_scale" in out and torch.equal(out["embed_tokens.weight"], raw["embed_tokens.weight"])
    assert torch.equal(out["norm.weight"], raw["norm.weight"])
    np.testing.assert_array_equal(comp.parts["weight"].view(), w)
    np.testing.assert_array_equal(comp.parts["scale"].view(), s)
    np.testing.assert_array_equal(comp.parts["weight_scale_2"].view(), np.array([g], np.float32).view(np.uint8))
    got = torch.cat([torch.from_numpy(v) for _, v in NV.chunks(comp, 8)], 0).numpy()
    np.testing.assert_array_equal(got, VI.dequant_nvfp4(w, s, g))


def test_pack_torch_composite_served_by_fq_linear():
    """CUDA + native ext: a pack_torch composite goes through the shared foreign-quant linear (q8_1 activations x packed weights) and
    lands within the q8_1 activation noise of the exact dequantized bf16 matmul"""
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    from kyojin_core.backends import foreign_quant_kernels as FQ
    if not FQ.fq_available():
        pytest.skip("kyojin_ext without the foreign-quant kernels")
    rs = np.random.RandomState(9)
    nn, kk = 128, 256
    w = rs.randint(0, 256, (nn, kk // 2)).astype(np.uint8)
    s = rs.randint(0x20, 0x50, (nn, kk // 16)).astype(np.uint8)
    g = 0.0015
    comp = nvfp4_composites(get_ops("torch"), {"p.weight": torch.from_numpy(w.copy()), "p.weight_scale": torch.from_numpy(s.copy()).view(torch.float8_e4m3fn),
                          "p.weight_scale_2": torch.tensor(g, dtype=torch.float32)})["p.weight"]

    class Owner:
        pass
    x = (torch.randn(3, kk, generator=torch.Generator().manual_seed(4)) * 0.5).half().cuda()
    y = FQ.linear(Owner(), x, comp)
    ref = x.float() @ torch.from_numpy(VI.dequant_nvfp4(w, s, g)).to(torch.bfloat16).float().to("cuda").T
    assert y.dtype == torch.float16 and y.shape == (3, nn)
    assert ((y.float() - ref).norm() / ref.norm()).item() < 2e-2


def test_dense_tiles_keep_the_bits_of_the_plain_product():
    """the (scale byte, weight byte) table and the threaded tiles give (e2m1 * e4m3) * g of every element, tile by tile, in order"""
    import types

    import numpy as np

    from kyojin_core.weights import nvfp4
    from kyojin_core.weights.formats import E2M1_SIGNED, e4m3_lut, unpack_nibbles
    r = np.random.default_rng(3)
    w, s = r.integers(0, 256, (37, 64), dtype=np.uint8), r.integers(0, 256, (37, 8), dtype=np.uint8)
    for g in (0.0123, 1.0):
        want = (E2M1_SIGNED[unpack_nibbles(w)] * np.repeat(e4m3_lut()[s], 16, axis=1)).astype(np.float32)
        want = want * np.float32(g) if g != 1.0 else want
        t = types.SimpleNamespace(name="t", shape=(37, 128), meta={"global_scale": g}, parts={k: types.SimpleNamespace(view=lambda a=a: a) for k, a in (("weight", w), ("scale", s))})
        got = list(nvfp4.chunks(t, rows=4))
        assert [lo for lo, _ in got] == list(range(0, 37, 4))
        assert np.concatenate([v for _, v in got]).tobytes() == want.tobytes()
