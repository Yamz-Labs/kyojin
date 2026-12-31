"""backends/torch_vision/towers.VitTower against the transformers Qwen3-VL vision tower (independent oracle): random tiny tower with DeepStack taps, a
non-square grid (row/col orientation of the 2D rope and the pos-embed interpolation), the fused vs split qkv layouts, from_pack."""
import json
import types

import pytest

torch = pytest.importorskip("torch")

tr = pytest.importorskip("transformers")
from transformers.models.qwen3_vl import modeling_qwen3_vl as HF                      # noqa: E402
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig  # noqa: E402

from kyojin_core.backends.torch_vision import towers as V                                # noqa: E402
from kyojin_core.graph import vision_towers as G                                     # noqa: E402
from kyojin_core.vision.vit_config import VitConfig                                  # noqa: E402

VC = dict(depth=3, hidden_size=64, intermediate_size=96, num_heads=4, out_hidden_size=80, patch_size=4, temporal_patch_size=2,
          spatial_merge_size=2, num_position_embeddings=16, deepstack_visual_indexes=[0, 2], in_channels=3,
          hidden_act="gelu_pytorch_tanh", model_type="qwen3_vl")


def hf_tower(vc=VC, seed=0):
    torch.manual_seed(seed)
    m = HF.Qwen3VLVisionModel(Qwen3VLVisionConfig(**{k: v for k, v in vc.items() if k != "model_type"})).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():                      # norms / biases off their init values too
            p.copy_(torch.randn_like(p) * (0.5 if p.dim() == 1 else 0.08) + (1.0 if n.endswith("norm1.weight") or n.endswith("norm2.weight") or n.endswith("norm.weight") else 0.0))
    return m


def table(m):
    return {f"model.visual.{k}": v.detach().clone() for k, v in m.state_dict().items()}


def run_hf(m, x, grid):
    with torch.no_grad():
        o = m(x, grid_thw=torch.tensor([list(grid)]))
    return o.pooler_output.float(), [d.float() for d in o.deepstack_features]


def cos_rows(a, b):
    return torch.nn.functional.cosine_similarity(a.double(), b.double(), dim=-1)


@pytest.mark.parametrize("grid", [(1, 4, 6), (1, 6, 4), (2, 4, 4)])
def test_matches_transformers_tower(grid):
    m = hf_tower()
    t, h, w = grid
    torch.manual_seed(1)
    x = torch.randn(t * h * w, 3 * 2 * 4 * 4)
    ref, ref_ds = run_hf(m, x, grid)
    tower = V.VitTower(VitConfig.from_hf(VC), table(m), "cpu")
    out, ds = tower.encode(x, grid)
    assert out.shape == ref.shape == (t * h * w // 4, 80)
    assert len(ds) == len(ref_ds) == 2
    assert cos_rows(out, ref).min() > 0.99999 and (out - ref).abs().max() < 1e-3
    for a, b in zip(ds, ref_ds):
        assert cos_rows(a, b).min() > 0.99999


def test_split_qkv_layout_equals_fused():
    m = hf_tower()
    tbl = table(m)
    split = dict(tbl)
    for i in range(VC["depth"]):
        k = f"model.visual.blocks.{i}.attn.qkv"
        W, B = split.pop(f"{k}.weight"), split.pop(f"{k}.bias")
        for j, n in enumerate(("q_proj", "k_proj", "v_proj")):
            split[f"model.visual.blocks.{i}.attn.{n}.weight"] = W[j * 64:(j + 1) * 64]
            split[f"model.visual.blocks.{i}.attn.{n}.bias"] = B[j * 64:(j + 1) * 64]
    x = torch.randn(24, 96)
    a, _ = V.VitTower(VitConfig.from_hf(VC), tbl, "cpu").encode(x, (1, 4, 6))
    b, _ = V.VitTower(VitConfig.from_hf(VC), split, "cpu").encode(x, (1, 4, 6))
    assert torch.equal(a, b)


def test_no_deepstack_and_weight_bytes():
    vc = dict(VC, deepstack_visual_indexes=[])
    m = hf_tower(vc)
    tower = V.VitTower(VitConfig.from_hf(vc), table(m), "cpu")
    out, ds = tower.encode(torch.randn(24, 96), (1, 4, 6))
    assert ds == [] and out.shape == (6, 80)
    n = sum(v.numel() for k, v in m.state_dict().items() if "norm" not in k and not k.endswith("bias")) * 4    # fp32 on CPU
    assert n <= tower.weight_bytes() <= n * 1.2


def test_exl3_groups_route_to_the_served_op(monkeypatch):
    """a group with trellis/suh/svh becomes an Exl3Op (served kernels, dense oracle fallback); the bias stays the tower's"""
    import kyojin_core.backends.exl3_kernels as K
    seen = []

    class FakeOp:
        def __init__(self, parts, nout, kin, key, dev):
            seen.append((key, nout, kin, sorted(parts)))
            self.parts, self.w = parts, torch.randn(nout, kin)

        def __call__(self, x, st):
            st["kernel"] += 1
            return x.float() @ self.w.T

    monkeypatch.setattr(K, "Exl3Op", FakeOp)
    tbl = {"p.trellis": torch.zeros(4, 6, 96, dtype=torch.int16), "p.suh": torch.ones(64), "p.svh": torch.ones(96),
           "p.mul1": torch.tensor(0, dtype=torch.int32), "p.bias": torch.arange(96.)}
    leaf = V.TorchLeaf()
    leaf.dev = torch.device("cpu")
    lin = G.Lin(leaf, tbl, "p", "float32")
    y = lin(torch.zeros(3, 64))
    assert seen == [("p", 96, 64, ["mul1", "suh", "svh", "trellis"])] and torch.equal(y[0], torch.arange(96.)) and lin.fallback == 0


def test_from_pack(tmp_path):
    from safetensors.torch import save_file
    m = hf_tower()
    save_file({k: v.contiguous() for k, v in table(m).items()} | {"model.language_model.x": torch.zeros(2)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"vision_config": VC}))
    cfg = VitConfig.from_hf(VC)
    tower = V.VitTower(cfg, V.VitTower.table(str(tmp_path), cfg.prefix), "cpu")
    x = torch.randn(24, 96)
    ref, _ = run_hf(m, x, (1, 4, 6))
    assert cos_rows(tower.encode(x, (1, 4, 6))[0], ref).min() > 0.99999
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    assert V.TorchVitTower.from_pack(str(tmp_path), "cpu") is None                          # no vision_config: text-only pack



def test_the_matmul_dtype_is_asked_once_the_device_is_set():
    """on an accelerator the tower's products run in half precision: vit_dtype reads the device the tower was given, not the class default"""
    class Tower(G.VisionLeaf, G.VitTower):
        pos = cls = None
        device = staticmethod(lambda name: name)
        vit_dtype = lambda self, cfg: "float16" if self.dev == "cuda" else "float32"      # noqa: E731
        build = lambda self, cfg, tbl: None                                                # noqa: E731
        all_lins = lambda self: []                                                         # noqa: E731
    cfg = types.SimpleNamespace(compute="f16")
    assert Tower(cfg, {}, "cuda").cd == "float16" and Tower(cfg, {}, "cpu").cd == "float32"
