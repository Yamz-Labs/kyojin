"""Builders of the HF-family hybrids on the REAL checkpoints (logical weight names dumped by tools/dump_hf_fixture.py, no tensors): the graph builds, every block is in the
catalog, and every weight the graph reads is bound to a tensor of the checkpoint (after the B3b name table and the EXL3 / expert-stack collapse)."""
import json, os
import pytest
from kyojin_core.graph import build
from kyojin_core.graph.spec import CATALOG
from kyojin_core.graph.bind import logical_names, unbound

HERE = os.path.dirname(__file__)


def _load(fam):
    names = set(open(os.path.join(HERE, fam + "_logical.txt")).read().split("\n"))
    cp = os.path.join(HERE, fam + "_config.json")
    return (json.load(open(cp)) if os.path.exists(cp) else {}), names


def test_qwen3_5_27b():
    c, names = _load("qwen3_5")
    g = build(c | {"model_type": "qwen3_5"}, names)
    b = g.summary()["blocks"]
    assert b["gdn"] == 48 and b["attn_gqa"] == 16 and b["dense_mlp"] == 64 and b["sigmoid_gate"] == 16
    assert not unbound(g, names), unbound(g, names)[:10]
    assert g.required_blocks() <= set(CATALOG)


def test_glm5_next():
    c, names = _load("glm5_next")
    g = build(c | {"model_type": "glm5_next"}, names)
    b = g.summary()["blocks"]
    assert b["kda"] == 34 and b["attn_mla"] == 11 and b["kpool_indexer"] == 11 and b["hc_gates"] == 90 and b["hc_collapse"] == 90 and b["mean_streams"] == 1 and b["row_select"] == 1 and b["dense_mlp"] >= 3   # mHC like DS4.1
    assert b["moe_experts"] == 42
    assert not unbound(g, names), unbound(g, names)[:10]


def test_glm5_next_collapse_uses_the_pre_of_the_same_streams():
    """mHC (old engine hc_mix_norm): a site's input = sum(pre(x) * x) with pre computed FROM those streams; gates and collapse of one site read the same tensor."""
    c, names = _load("glm5_next")
    g = build(c | {"model_type": "glm5_next"}, names)
    nodes = {n.id: n for n in g.nodes}
    for i in (0, 1, 5, 20):
        for site, src in (("attn", f"l{i}.gattn"), ("ffn", f"l{i}.gffn")):
            gate, col = nodes[src], nodes[f"l{i}.c{site}"]
            assert list(col.ins)[0] == list(gate.ins)[0], (i, site)
            assert list(col.ins)[1] == list(gate.outs)[0], (i, site)


def test_deepseek_v41():
    c, names = _load("ds41")
    g = build({"model_type": "deepseek_v41"} | c, names)
    b = g.summary()["blocks"]
    assert b["attn_mla_dsa"] == 40 and b["engram_qk"] == 2 and b["moe_experts"] == 40 and b["hc_gates"] == 80 and b["hc_collapse"] == 81 and b["row_select"] == 2       # the head rows of the streams and of their collapse weights
    assert not unbound(g, names), unbound(g, names)[:10]


def test_logical_names_collapse_exl3_groups_and_experts():
    n = ["model.language_model.layers.3.self_attn.o_proj.trellis", "model.language_model.layers.3.self_attn.o_proj.suh", "model.language_model.layers.3.self_attn.o_proj.svh",
         "model.language_model.layers.3.self_attn.o_proj.mul1"]
    assert logical_names(n, "glm") == {"layers.3.attn.o.weight"}


@pytest.mark.parametrize("fam,mt", [("qwen3_5", "qwen3_5"), ("glm5_next", "glm5_next"), ("ds41", "deepseek_v41")])
def test_every_trunk_tensor_is_read(fam, mt):
    """reverse coverage: nothing of the trunk is left unread (only the vision tower, the MTP stages and `.scale` companions of quantised weights)"""
    c, names = _load(fam)
    g = build({"model_type": mt} | c, names)
    left = [n for n in names - g.weight_names(optional=True)
            if not n.startswith(("visual", "vision", "mtp", "aligner")) and not n.endswith((".scale", ".bias_vl"))]
    mtp_layer = int(c.get("num_hidden_layers", 0)) if fam == "glm5_next" else None      # GLM-5.3 stores its MTP stage as the extra layer N
    left = [n for n in left if not (mtp_layer is not None and n.startswith(f"layers.{mtp_layer}."))]
    assert not left, left[:10]


def test_qwen_graph_runs_on_torch_ref_blocks_after_split_gate():
    """every block of the Qwen3.5 graph is implemented by the torch_ref family (so a ROCm torch build can run it on TorchRocmBackend without the CUDA served blocks)"""
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    from kyojin_core.backends.torch_ref import TorchRef
    c, names = _load("qwen3_5")
    g = build(c | {"model_type": "qwen3_5"}, names)
    missing = {b for b in g.required_blocks() if getattr(TorchRef, b, None) is getattr(__import__("kyojin_core.backend", fromlist=["Backend"]).Backend, b, None)}
    assert not missing, missing


def test_glm5_next_mtp_layer_graph_is_default_on_and_complete(monkeypatch):
    """the pack's MTP layer (layers.45: no hc streams; DSA attention + MoE + shared expert, shared_head_norm) as a registered MTP graph for the MLX
    graph drafter: default ON; every weight it reads and every mtp_input name is in the pack; the trunk graph is unchanged"""
    from kyojin_core.graph.builders import build_mtp
    c, names = _load("glm5_next")
    cfg = c | {"model_type": "glm5_next"}
    g = build_mtp(cfg, names)
    g.validate()
    assert g.inputs == ("x", "pos") and g.outputs == ("hidden",)
    assert all(w.startswith("layers.45.") for w in g.weight_names(optional=True)), sorted(g.weight_names(optional=True))[:5]
    assert g.weight_names(optional=True) <= set(names)
    mi = g.config["mtp_input"]
    assert {mi[k] for k in ("embed", "enorm", "hnorm", "fc", "head")} <= set(names) and mi["weight_offset"] == 0.0 and mi["tap"] == "hn"
    assert {"attn_mla", "kpool_indexer", "moe_route", "moe_experts", "dense_mlp"} <= g.required_blocks()
    assert {s["kind"] for s in g.states.values()} == {"kv", "kpool"}
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.graph.exec import missing_blocks
    assert not missing_blocks(g, MLXBackend())
