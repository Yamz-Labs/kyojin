"""EXL3 on the MLX backend, CPU only (mx.cpu, stub linear factory built from the core oracle dequant; no Metal kernel is launched).
Checks: binding by format (fmt == "exl3") on the served MLXBackend for linear / lm_head / dense_mlp (SiTU) / stacked experts, and the torch-free pack loader."""
import json
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402

from kyojin_core.ref.exl3 import dequant  # noqa: E402
from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts, Exl3MlxLinear  # noqa: E402
from kyojin_core.backends.fmt_kind import is_exl3  # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.weights.hc_hybrid_exl3 import HcHybridExl3Weights  # noqa: E402

mx.set_default_device(mx.cpu)
D = 128
BETA, LB = 8.0, 6.0


def rand_parts(g, bits=2):
    return {"trellis": torch.randint(-2 ** 15, 2 ** 15, (D // 16, D // 16, 16 * bits), generator=g, dtype=torch.int16),
            "suh": (torch.rand(D, generator=g) + 0.5).half(), "svh": (torch.rand(D, generator=g) + 0.5).half(), "mul1": torch.tensor([1], dtype=torch.int32)}


def dense_of(p):
    return dequant(p["trellis"], p["suh"], p["svh"], dtype_cb(), torch.float32).T.contiguous().numpy()    # [out, in]


def dtype_cb():
    from kyojin_core.ref.exl3 import CB_MUL1
    return CB_MUL1


def stub(t, u, v, cb):
    W = dequant(torch.from_numpy(np.array(t)), torch.from_numpy(np.array(u)), torch.from_numpy(np.array(v)), dtype_cb(), torch.float32).numpy()   # [in, out]
    Wm = mx.array(W)
    return lambda x: (x.astype(mx.float32) @ Wm)


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    g = torch.Generator().manual_seed(0)
    d = tmp_path_factory.mktemp("pack")
    T, stems = {}, ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.gate_proj", "model.layers.0.mlp.up_proj", "model.layers.0.mlp.down_proj", "lm_head"]
    parts = {}
    for s in stems + [f"model.layers.1.block_sparse_moe.experts.{e}.{w}" for e in range(4) for w in ("w1", "w3", "w2")]:
        parts[s] = rand_parts(g, bits=2 + (hash(s) % 2))                       # K may differ per expert
        for k, v in parts[s].items():
            T[f"{s}.{k}"] = v
    T["model.norm.weight"] = torch.randn(D, generator=g).bfloat16()
    save_file(T, str(d / "model.safetensors"))
    cfg = {"compress_ratios": [0, 0], "n_routed_experts": 4, "activation_situ_beta": BETA, "activation_situ_linear_beta": LB, "moe_intermediate_size": D}
    json.dump(cfg, open(d / "config.json", "w"))
    return str(d), parts, cfg


def test_loader_torch_free_and_bound_by_format(pack):
    d, parts, cfg = pack
    W = HcHybridExl3Weights(d, backend="mlx", cfg=cfg, linear=stub)
    q = W._lin("model.layers.0.self_attn.q_proj")
    assert q.fmt == "exl3" and is_exl3(q) and W.bound["model.layers.0.self_attn.q_proj"] == "exl3-mlx"
    x = np.random.RandomState(1).randn(3, D).astype(np.float32)
    ref = x @ dense_of(parts["model.layers.0.self_attn.q_proj"]).T
    y = np.array(q(mx.array(x)).astype(mx.float32))
    assert np.abs(y - ref).max() / np.abs(ref).max() < 3e-3          # fp16 input rounding only
    # non quantised tensor: read through the numpy source (bf16 -> f32 exact)
    from safetensors import safe_open
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as h:
        assert np.array_equal(W.src.raw("model.norm.weight").float().numpy(), h.get_tensor("model.norm.weight").float().numpy())
    assert not W.src.is_quant("model.norm")


def test_backend_linear_head_dense_mlp(pack):
    d, parts, cfg = pack
    W = HcHybridExl3Weights(d, backend="mlx", cfg=cfg, linear=stub)
    b = MLXBackend()
    ld = {n: W._lin(f"model.layers.0.mlp.{n}_proj") for n in ("gate", "up", "down")}
    ref = {n: dense_of(parts[f"model.layers.0.mlp.{n}_proj"]) for n in ld}
    x = np.random.RandomState(2).randn(5, D).astype(np.float32) * 0.5
    y = np.array(b.dense_mlp(mx.array(x), act="situ", gate=ld["gate"], up=ld["up"], down=ld["down"], beta=BETA, linear_beta=LB).astype(mx.float32))
    g, u = x @ ref["gate"].T, x @ ref["up"].T
    a = BETA * np.tanh(g / BETA) / (1 + np.exp(-g)) * (LB * np.tanh(u / LB))
    r = a @ ref["down"].T
    assert np.abs(y - r).max() / np.abs(r).max() < 5e-3
    h = W._lin("lm_head")
    lg = np.array(b.lm_head(mx.array(x), vocab=100, softcap=0.0, weight=h).astype(mx.float32))
    assert lg.shape == (5, 100)
    # a dense weight on the same entry point
    wd = mx.array(ref["gate"])
    assert np.allclose(np.array(b.linear(mx.array(x), weight=wd)), x @ ref["gate"].T, atol=1e-3)


def test_stacked_experts_bound_by_format(pack):
    d, parts, cfg = pack
    W = HcHybridExl3Weights(d, backend="mlx", cfg=cfg, linear=stub)
    P = "model.layers.1.block_sparse_moe.experts"

    def mm(proj, e, x):
        return x.astype(mx.float32) @ mx.array(dense_of(parts[f"{P}.{e}.{proj}"]).T)
    W.mlx_experts_mm = mm
    W.src.map.update({})                                             # layer 1 experts exist in the pack
    from kyojin_core.weights import hc_hybrid_exl3 as E
    E._lp = lambda L: "model.layers.%d." % L
    ex = W("layers.1.moe.w1")
    assert ex is W("layers.1.moe.w2") is W("layers.1.moe.w3") and ex.fmt == "exl3"
    x = np.random.RandomState(3).randn(2, D).astype(np.float32) * 0.5
    sel = np.array([[0, 3], [2, 1]]); w = np.array([[0.7, 0.3], [0.5, 0.5]], np.float32)
    y = np.array(MLXBackend().moe_experts(mx.array(x), mx.array(sel), mx.array(w), act="situ", n_expert=4, gate=ex, up=ex, down=ex, beta=BETA, linear_beta=LB).astype(mx.float32))
    ref = np.zeros_like(x)
    for r in range(2):
        for j in range(2):
            e = sel[r, j]
            g = x[r] @ dense_of(parts[f"{P}.{e}.w1"]).T; u = x[r] @ dense_of(parts[f"{P}.{e}.w3"]).T
            a = BETA * np.tanh(g / BETA) / (1 + np.exp(-g)) * (LB * np.tanh(u / LB))
            ref[r] += w[r, j] * (a @ dense_of(parts[f"{P}.{e}.w2"]).T)
    assert np.abs(y - ref).max() / np.abs(ref).max() < 1e-2
