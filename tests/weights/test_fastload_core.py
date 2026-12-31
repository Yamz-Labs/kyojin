"""Core fast-load helpers (kyojin_core.weights.fastload) shared by every family: a tiny dense Qwen-style pack and a tiny ERNIE-style EXL3 pack go through the
SAME helpers, and the tensors are bit-identical to the stored ones. CPU only."""
import json
import os

import pytest

torch = pytest.importorskip("torch")
from safetensors import safe_open  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from kyojin_core.weights import fastload as F  # noqa: E402
from kyojin_core.weights import fastload as WX  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.weights import open_weights  # noqa: E402

D = 16


def same(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.fixture(scope="module")
def qwen(tmp_path_factory):
    d = tmp_path_factory.mktemp("qwen")
    g = torch.Generator().manual_seed(1)
    A, B = {"model.embed_tokens.weight": torch.randn(9, D, generator=g).bfloat16(), "lm_head.weight": torch.randn(9, D, generator=g).bfloat16()}, {}
    for i in range(4):
        T = A if i < 2 else B
        for n in ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj"):
            T[f"model.layers.{i}.{n}.weight"] = torch.randn(D, D, generator=g).bfloat16()
        T[f"model.layers.{i}.input_layernorm.weight"] = torch.randn(D, generator=g)
        T[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.randn(D, generator=g).half()
    save_file(A, str(d / "model-00001-of-00002.safetensors"))
    save_file(B, str(d / "model-00002-of-00002.safetensors"))
    json.dump({"model_type": "qwen3"}, open(d / "config.json", "w"))
    return str(d), {**A, **B}


@pytest.fixture(scope="module")
def ernie(tmp_path_factory):
    d = tmp_path_factory.mktemp("ernie")
    g = torch.Generator().manual_seed(2)
    P = "model.layers.1.block_sparse_moe.experts."
    T = {}
    for e in range(6):
        for w in ("w1", "w2", "w3"):
            T[f"{P}{e}.{w}.trellis"] = torch.randint(-2 ** 15, 2 ** 15, (1, 1, 32), generator=g, dtype=torch.int16)
            T[f"{P}{e}.{w}.suh"] = (torch.rand(D, generator=g) + .5).half()
            T[f"{P}{e}.{w}.svh"] = (torch.rand(D, generator=g) + .5).half()
            T[f"{P}{e}.{w}.mul1"] = torch.tensor([1], dtype=torch.int32)
    T["model.norm.weight"] = torch.randn(D, generator=g).bfloat16()
    save_file(T, str(d / "model.safetensors"))
    json.dump({"compress_ratios": [0, 0], "n_routed_experts": 6, "moe_intermediate_size": D, "model_type": "ernie5_5_moe"}, open(d / "config.json", "w"))
    return str(d), T


def test_qwen_read_many_bitwise(qwen, monkeypatch):
    d, ref = qwen
    monkeypatch.setenv("KYOJIN_LOAD_THREADS", "4")

    def go():
        ws = open_weights(d)
        names = ws.names()
        out = dict(zip(names, WX.read_many(get_ops("torch"), [ws.get(n) for n in names], "cpu")))
        ws.close()
        return out
    fast = go()
    assert set(fast) == set(ref)
    for k in ref:
        same(fast[k], ref[k])


def test_qwen_read_groups_bitwise(qwen, monkeypatch):
    d, ref = qwen
    kmap = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            with safe_open(os.path.join(d, f), "pt") as h:
                kmap.update({k: f for k in h.keys()})
    groups = [[k for k in kmap if k.startswith(f"model.layers.{i}.")] for i in range(4)]
    fast = WX.read_tensor_groups(get_ops("torch"), d, kmap, groups, "cpu")
    for gs, a in zip(groups, fast):
        assert list(a) == gs
        for k in gs:
            same(a[k], ref[k])


@pytest.mark.parametrize("src", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("dst", [torch.bfloat16, torch.float32])
def test_widen_bitwise(src, dst):
    t = torch.randn(7, 5, generator=torch.Generator().manual_seed(3)).to(src)
    fast = WX.widen(get_ops("torch"), t, dst)
    same(fast, t.to(dst))
    assert fast.is_contiguous() and fast.dtype == dst


def test_cpu_result_never_aliases_mmap(qwen):
    d, _ = qwen
    ws = open_weights(d)
    t = ws.get("model.embed_tokens.weight")
    a = WX.read_weight(get_ops("torch"), t, "cpu")
    assert a.untyped_storage().data_ptr() != t.view().__array_interface__["data"][0]
    ws.close()


def test_read_many_uses_the_load_threads(qwen, monkeypatch):
    import concurrent.futures as cf
    seen = []

    class Rec(cf.ThreadPoolExecutor):
        def __init__(self, max_workers=None, *a, **k):
            seen.append(max_workers)
            super().__init__(max_workers, *a, **k)
    monkeypatch.setattr(cf, "ThreadPoolExecutor", Rec)
    monkeypatch.setenv("KYOJIN_LOAD_THREADS", "3")
    d, _ = qwen
    ws = open_weights(d)
    ts = [ws.get(n) for n in ws.names()]
    WX.read_many(get_ops("torch"), ts, "cpu")
    assert seen == [3]
    ws.close()


def test_qwen_torch_weights_preload_matches_lazy(qwen, monkeypatch):
    pytest.importorskip("kyojin_core.backends.cuda.backend")
    from kyojin_core.add.wire import torch_weights
    d, ref = qwen

    def go():
        ws = open_weights(d)
        w = torch_weights(ws, "cpu")
        w.preload(ws.names())
        r = {n: w(n) for n in ws.names()}
        ws.close()
        return r
    fast = go()
    for k, v in ref.items():
        same(fast[k], v.float())


def test_ernie_parts_many_and_dense_bitwise(ernie, monkeypatch):
    from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights, PackSource
    from kyojin_core.backends.torch_weights import TorchWeightBinding
    d, T = ernie
    cfg = json.load(open(os.path.join(d, "config.json")))
    stems = [f"model.layers.1.block_sparse_moe.experts.{e}.{w}" for e in range(6) for w in ("w1", "w2", "w3")]

    def go():
        src = PackSource(d, TorchWeightBinding())
        return src.parts_many(stems, "cpu")
    fast = go()
    for s, a in zip(stems, fast):
        assert set(a) == {"trellis", "suh", "svh", "mul1"}
        for p in a:
            same(a[p], T[f"{s}.{p}"])
    W = HcHybridExl3Weights(d, cfg=cfg, dtype="f32", device="cpu")
    fast = W._t_dev("model.norm.weight", "bf16")
    same(fast, T["model.norm.weight"].float())


def test_loaders_only_call_core_helpers():
    """the ERNIE loader owns no generic fast-load code: no thread pool, no env switch parsing, no TRITON_CACHE_DIR"""
    src = open(os.path.join(os.path.dirname(F.__file__), "hc_hybrid_exl3.py")).read()
    for bad in ("ThreadPoolExecutor", "KYOJIN_LOAD_THREADS", "TRITON_CACHE_DIR", "posix_fadvise"):
        assert bad not in src, bad
    ge = open(os.path.join(os.path.dirname(F.__file__), "..", "server", "graph_engine.py")).read()
    assert "ensure_triton_cache" in ge and "setdefault(\"TRITON_CACHE_DIR\"" not in ge


def test_triton_cache_default(monkeypatch, tmp_path):
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert F.ensure_triton_cache() == str(tmp_path / "kyojin" / "triton") == os.environ["TRITON_CACHE_DIR"]
    assert (tmp_path / "kyojin" / "triton").is_dir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "mine"))      # explicit wins
    assert F.ensure_triton_cache() == str(tmp_path / "mine")
