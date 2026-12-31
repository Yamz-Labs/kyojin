"""Model-agnostic bit planner: config adapter + end-to-end plan on an ERNIE-like, a Qwen3-MoE, a Mixtral-like and a dense config (CPU, synthetic sens)."""
import json, os, sys
import numpy as np
import pytest
import model_catalog as MC, plan_bits as PB, plan_from_config as PFC, unit_sizes as US

CFG = os.path.join(os.path.dirname(__file__), "configs")
NAMES = ("qwen3_moe_tiny", "mixtral_tiny", "ernie_moe_like", "qwen3_dense")


def cfg(n): return json.load(open(os.path.join(CFG, n + ".json")))


def test_layout_is_config_driven():
    q = MC.catalog_from_config(cfg("qwen3_moe_tiny"))["model"]
    assert q["moe_layers"] == list(range(1, 8)) and q["dense_layers"] == [0] and q["n_experts"] == 16     # mlp_only_layers
    m = MC.catalog_from_config(cfg("mixtral_tiny"))["model"]
    assert m["moe_layers"] == list(range(8)) and m["inter"] == 3584 and m["moe_inter"] == 3584            # no moe_intermediate_size -> intermediate_size
    e = MC.catalog_from_config(cfg("ernie_moe_like"))["model"]
    assert e["dense_layers"] == [0] and e["moe_layers"] == list(range(1, 8)) and e["shared"] == 2          # moe_layer_start_index, shared experts
    d = MC.catalog_from_config(cfg("qwen3_dense"))
    assert d["model"]["moe_layers"] == [] and set(d["choice_classes"]) == {"dense"} and not any(u["cls"] == "exp" for u in d["units"].values())
    c = dict(cfg("qwen3_moe_tiny"), mlp_only_layers=[], decoder_sparse_step=2)                              # every 2nd layer
    assert MC.catalog_from_config(c)["model"]["moe_layers"] == [1, 3, 5, 7]
    c = dict(cfg("ernie_moe_like"), moe_layer_end_index=4)
    assert MC.catalog_from_config(c)["model"]["moe_layers"] == [1, 2, 3, 4]
    assert MC.catalog_from_config({"text_config": cfg("mixtral_tiny")})["model"]["num_layers"] == 8      # nested text_config
    with pytest.raises(SystemExit): MC.catalog_from_config(dict(cfg("qwen3_dense"), kv_lora_rank=512))


def test_unit_sizes_by_hand():
    c = MC.catalog_from_config(cfg("qwen3_moe_tiny")); h, mi, E = 2048, 768, 16
    u = c["units"]["L3.exp"]
    assert u["params"] == E * 3 * mi * h and u["expert_params"] == 3 * mi * h and u["n_experts"] == E and u["ntensors"] == 3 * E
    assert u["const"] == E * (2 * (mi + h) * 2 + (h + mi) * 2)
    assert c["units"]["L0.dense"]["params"] == 3 * 6144 * h and "L0.exp" not in c["units"]
    assert c["units"]["L2.attn"]["params"] == h * 2048 + 2 * h * 512 + 2048 * h
    e = MC.catalog_from_config(cfg("ernie_moe_like"))["units"]
    assert e["L2.shared"]["params"] == 3 * (1024 * 2) * 2048                                                # shared experts = n_shared * moe_inter wide


def write_tiny(d, names, L=8, E=16, h=64, mi=32, inter=96, dense_layers=(), shared=0):
    from safetensors.numpy import save_file
    t = {}
    z = lambda *s: np.zeros(s, dtype=np.float16)
    t["model.embed_tokens.weight"] = z(100, h); t["lm_head.weight"] = z(100, h)
    for l in range(L):
        p = f"model.layers.{l}."
        t[p + "self_attn.q_proj.weight"] = z(64, h); t[p + "self_attn.k_proj.weight"] = z(32, h); t[p + "self_attn.v_proj.weight"] = z(32, h); t[p + "self_attn.o_proj.weight"] = z(h, 64)
        t[p + "input_layernorm.weight"] = z(h)
        if l in dense_layers or E == 0:
            for n in ("gate_proj", "up_proj", "down_proj"): t[p + f"mlp.{n}.weight"] = z(inter, h) if n != "down_proj" else z(h, inter)
            continue
        if names == "mixtral":
            t[p + "block_sparse_moe.gate.weight"] = z(E, h)
            for e in range(E):
                t[p + f"block_sparse_moe.experts.{e}.w1.weight"] = z(mi, h); t[p + f"block_sparse_moe.experts.{e}.w3.weight"] = z(mi, h); t[p + f"block_sparse_moe.experts.{e}.w2.weight"] = z(h, mi)
        else:
            t[p + "mlp.gate.weight"] = z(E, h)
            for e in range(E):
                t[p + f"mlp.experts.{e}.gate_proj.weight"] = z(mi, h); t[p + f"mlp.experts.{e}.up_proj.weight"] = z(mi, h); t[p + f"mlp.experts.{e}.down_proj.weight"] = z(h, mi)
    os.makedirs(d, exist_ok=True); save_file(t, os.path.join(d, "model.safetensors"))


def tiny_cfg(**kw):
    c = {"num_hidden_layers": 8, "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "moe_intermediate_size": 32,
         "num_experts": 16, "vocab_size": 100, "tie_word_embeddings": False}
    c.update(kw); return c


def test_adapter_matches_real_tiny_checkpoints(tmp_path):
    """tiny random checkpoints (8 layers, 16 experts) with Qwen3-MoE-style names, Mixtral-style names and a dense stack: adapter params == header params."""
    write_tiny(str(tmp_path / "q"), "qwen", dense_layers=(0,)); c = tiny_cfg(mlp_only_layers=[0])
    assert MC.check_against_shapes(MC.catalog_from_config(c), str(tmp_path / "q")) == []
    write_tiny(str(tmp_path / "m"), "mixtral"); c = tiny_cfg(num_local_experts=16, intermediate_size=32); c.pop("num_experts"); c.pop("moe_intermediate_size")
    assert MC.check_against_shapes(MC.catalog_from_config(c), str(tmp_path / "m")) == []
    write_tiny(str(tmp_path / "d"), "qwen", E=0); c = tiny_cfg(); c.pop("num_experts"); c.pop("moe_intermediate_size")
    cat = MC.catalog_from_config(c); assert MC.check_against_shapes(cat, str(tmp_path / "d")) == [] and set(cat["choice_classes"]) == {"dense"}
    c = tiny_cfg(mlp_only_layers=[])                                   # a wrong config is caught
    assert MC.check_against_shapes(MC.catalog_from_config(c), str(tmp_path / "q"))


@pytest.mark.parametrize("name", NAMES)
def test_full_plan_budget_and_equal_size(tmp_path, name):
    s, cat, sj, comp = PFC.run(cfg(name), str(tmp_path / name))
    assert s["respects_budget"] and s["per_layer"]["total_gb"] <= s["budget_gb"] + 1e-9
    assert s["per_layer"]["kl_sum"] <= s["baseline_kl_sum"] + 1e-12                                         # never worse than the shipped bits at the same budget
    assert os.path.exists(str(tmp_path / name) + ".md")
    if cat["model"]["moe_layers"]:
        pe, pl = s["per_expert"], s["per_layer"]
        assert abs(pe["total_gb"] - pl["total_gb"]) < 1e-6 or pe["total_gb"] < pl["total_gb"]                # equal (or smaller) bytes
        assert pe["total_gb"] <= s["budget_gb"] + 1e-9
        assert pe["kl_sum"] < pl["kl_sum"]                                                                  # skewed routing: per-expert wins at equal size
        assert comp["expert_bits"], "no expert off its layer mode"
        assert all(l in cat["model"]["moe_layers"] for l in map(int, comp["expert_bits"]))                  # dense layers never get per-expert bits
    else:
        assert s["per_expert"] is None and not any("exp" in u for u in sj["sens"])                         # dense path: per-layer only


def test_tight_and_loose_budgets():
    c = MC.catalog_from_config(cfg("qwen3_moe_tiny")); lo = MC.total_gb(c, {k: 2 for k in c["baseline_bits"]}); base = MC.total_gb(c, c["baseline_bits"])
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for gb in (lo + 0.02, (lo + base) / 2, base, base + 0.3):
            s, *_ = PFC.run(cfg("qwen3_moe_tiny"), os.path.join(d, f"b{gb:.3f}"), budget_gb=gb)
            assert s["per_layer"]["total_gb"] <= gb + 1e-9 and s["per_expert"]["total_gb"] <= gb + 1e-9


def test_hot_experts_get_more_bits(tmp_path):
    s, cat, sj, comp = PFC.run(cfg("mixtral_tiny"), str(tmp_path / "m"))
    shares = PB.load_mass(str(tmp_path / "m.mass"), "gate", 0.1); hot_wins = tot = 0
    for l, off in comp["expert_bits"].items():
        mode = comp["strategy"][f"L{l}.exp"]; ks = [off.get(str(e), mode) for e in range(16)]; order = sorted(range(16), key=lambda e: -shares[int(l)][e])
        tot += 1; hot_wins += sum(ks[e] for e in order[:4]) >= sum(ks[e] for e in order[-4:])
    assert tot and hot_wins == tot


def test_cli_outputs(tmp_path):
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(MC.__file__), "plan_from_config.py"), os.path.join(CFG, "mixtral_tiny.json"), "-o", str(tmp_path / "o")], capture_output=True, text=True)
    assert r.returncode == 0 and "respected: True" in r.stdout, r.stderr[-500:]
