"""the fast load path yields bit-identical tensors (CPU, tiny synthetic EXL3 pack); weights are the whole input of the logits."""
import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights, Exl3ExpertMat, PackSource  # noqa: E402
from kyojin_core.backends.torch_weights import TorchWeightBinding  # noqa: E402
from kyojin_core.weights import fastload as WX  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

D, NE = 32, 5
P = "model.layers.1."


def _parts(g):
    return {"trellis": torch.randint(-2 ** 15, 2 ** 15, (D // 16, D // 16, 32), generator=g, dtype=torch.int16),
            "suh": (torch.rand(D, generator=g) + 0.5).half(), "svh": (torch.rand(D, generator=g) + 0.5).half(), "mul1": torch.tensor([1], dtype=torch.int32)}


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    g = torch.Generator().manual_seed(0)
    d = tmp_path_factory.mktemp("pack")
    for sh, rng in (("a", range(0, 3)), ("b", range(3, NE))):          # experts spread over two shards
        T = {}
        for e in rng:
            for w in ("w1", "w2", "w3"):
                for k, v in _parts(g).items():
                    T[f"{P}block_sparse_moe.experts.{e}.{w}.{k}"] = v
        if sh == "a":
            T["model.norm.weight"] = torch.randn(D, generator=g).bfloat16()
            T["model.embed_tokens.weight"] = torch.randn(7, D, generator=g).bfloat16()
            T["model.f32w"] = torch.randn(D, generator=g)
            T["model.f16w"] = torch.randn(D, generator=g).half()
        save_file(T, str(d / f"model-{sh}.safetensors"))
    cfg = {"compress_ratios": [0, 0], "n_routed_experts": NE, "moe_intermediate_size": D}
    json.dump(cfg, open(d / "config.json", "w"))
    return str(d), cfg


def stub(parts, nout, kin, dt, stem=""):
    return {k: v.clone() for k, v in parts.items()}


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8) if a.dtype != torch.bool else a, b.view(torch.uint8) if b.dtype != torch.bool else b)


@pytest.mark.parametrize("dtype", ["f32", "bf16"])
@pytest.mark.parametrize("key", ["model.norm.weight", "model.embed_tokens.weight", "model.f32w", "model.f16w"])
def test_dense_tensor_identical(pack, monkeypatch, dtype, key):
    d, cfg = pack
    W = HcHybridExl3Weights(d, cfg=cfg, dtype=dtype, device="cpu")
    old = W._t(key)
    new = W._t_dev(key, "bf16")
    same(old, new)
    assert new.is_contiguous()


def test_parts_many_identical(pack):
    d, cfg = pack
    src = PackSource(d, TorchWeightBinding())
    stems = [f"{P}block_sparse_moe.experts.{e}.w1" for e in range(NE)]
    many = src.parts_many(stems, "cpu", workers=3)
    for s, m in zip(stems, many):
        one = src.parts(s, "cpu")
        assert list(one) == list(m)
        for k in one:
            same(one[k], m[k])


def test_expert_mat_preload_identical(pack, monkeypatch):
    d, cfg = pack
    W = HcHybridExl3Weights(d, cfg=cfg, dtype="f32", device="cpu", linear=stub)
    W.k1 = object()                                                     # the K1 wiring: per-expert bound objects, whole-layer preload
    m = Exl3ExpertMat(W, P, "w3", D)
    calls = []
    real = W.src.parts_many
    W.src.parts_many = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    out = [m.get(e) for e in range(NE)]
    assert calls and not m.pre
    for e, a in enumerate(out):
        ref = W.src.parts(f"{P}block_sparse_moe.experts.{e}.w3", "cpu")
        assert list(a) == list(ref)
        for k in a:
            same(a[k], ref[k])


def test_expert_mat_preload_on_first_touch_of_any_expert(pack, monkeypatch):
    """the whole-projection parallel read starts at the first expert touched, not only when that is expert 0 (the grouped prefill / routed order may start anywhere)"""
    d, cfg = pack
    W = HcHybridExl3Weights(d, cfg=cfg, dtype="f32", device="cpu", linear=stub)
    W.k1 = object()
    m = Exl3ExpertMat(W, P, "w3", D)
    calls = []
    real = W.src.parts_many
    W.src.parts_many = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    m.get(NE - 1)
    m.get(0)
    assert len(calls) == 1


def test_drop_cache_only_under_memory_pressure(tmp_path, monkeypatch):
    from kyojin_core.weights import fastload as F
    f = tmp_path / "s.bin"
    f.write_bytes(b"x" * 4096)
    calls = []
    monkeypatch.setattr(F.os, "posix_fadvise", lambda *a: calls.append(a), raising=False)
    monkeypatch.setattr(F.os, "POSIX_FADV_DONTNEED", 4, raising=False)                  # absent on macOS
    monkeypatch.setattr(F, "_mem_pressure", lambda: False)
    F.drop_cache(str(f))
    assert not calls                                                        # RAM free: the pack stays cached (read once)
    monkeypatch.setattr(F, "_mem_pressure", lambda: True)
    F.drop_cache(str(f))
    assert len(calls) == 1


def test_read_tensor_pread_equals_safe_open_for_every_dtype(tmp_path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from kyojin_core.weights import fastload as F
    ts = {"a": torch.randn(5, 7), "b": torch.randn(3, 4).to(torch.bfloat16), "c": torch.randint(0, 255, (9,), dtype=torch.uint8),
          "d": torch.randn(2, 3).to(torch.float8_e4m3fn), "e": torch.randint(-5, 5, (4,), dtype=torch.int16), "f": torch.zeros(0, 3)}
    p = str(tmp_path / "s.safetensors")
    save_file(ts, p)
    with safe_open(p, "pt") as h:
        for k in ts:
            got, want = WX.read_tensor(get_ops("torch"), p, k), h.get_tensor(k)
            assert got.dtype == want.dtype and got.shape == want.shape and torch.equal(got.view(torch.uint8) if got.numel() else got, want.view(torch.uint8) if want.numel() else want), k
    root = str(tmp_path)
    res = WX.read_tensor_groups(get_ops("torch"), root, {k: "s.safetensors" for k in ts}, [["a", "b"], ["c"], ["d", "e"]], "cpu", workers=3)
    assert torch.equal(res[0]["a"], ts["a"]) and torch.equal(res[1]["c"], ts["c"]) and torch.equal(res[2]["e"], ts["e"])
