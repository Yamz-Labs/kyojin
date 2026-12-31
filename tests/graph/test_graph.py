import json, os
import pytest
from kyojin_core.graph import CATALOG, Executor, GraphError, BlockUnsupported, build, from_gguf_meta, known, missing_blocks

HERE = os.path.dirname(__file__)
META = json.load(open(os.path.join(HERE, "inkling2_mini_meta.json")))
TENSORS = set(open(os.path.join(HERE, "inkling2_mini_tensors.txt")).read().split("\n"))


def ink():
    return build(from_gguf_meta(META), TENSORS)


def test_inkling_graph_shape():
    g = ink()
    s = g.summary()
    b = s["blocks"]
    assert s["states"] == 96                                      # kv + conv per application (48)
    assert b["attn_gqa_bias_sink"] == 48 and b["moe_experts"] == 48 and b["moe_route"] == 48
    assert b["embed"] == 1 and b["lm_head"] == 1
    assert b["short_conv"] == 4 * 48                      # post attn + post ffn + k + v per application
    assert b["pos_scale"] == 2 * sum(1 for x in META["inkling2.attention.sliding_window_pattern"] if not x)
    # looped core: passes 1.. mix the previous pass (2 depth_mix) and gate q/k/v/mlp inputs (4 loop_control)
    n_loops, cs, ce = META["inkling2.num_loops"], META["inkling2.loop.core_start"], META["inkling2.loop.core_end"]
    passes = (n_loops - 1) * (ce - cs)
    assert b["loop_control"] == 4 * passes
    assert s["weights"] > 400


def test_inkling_weights_exist_in_the_gguf():
    g = ink()
    missing = sorted(w for w in g.weight_names() if w not in TENSORS)
    assert not missing, missing[:10]


def test_loop_reuses_physical_weights():
    g = ink()
    a = {n.id: n for n in g.nodes}
    first = a["a6.attn"]; again = a["a18.attn"]                    # application 6 and 18 = physical layer 6 (looped core)
    assert a["a6.q"].weights == a["a18.q"].weights
    assert first.state != again.state                              # but separate KV state per application


def test_executor_runs_every_node_with_a_recording_backend():
    g = ink()
    calls = []

    class Fake:
        name = "fake"
    for b in g.required_blocks():
        def mk(b):
            def f(*ins, **kw):
                calls.append(b)
                n_out = {"moe_route": 2}.get(b, 1)
                if b == "depth_mix":
                    n_out = kw["n_query"]
                v = ("x",) * n_out
                return v if n_out > 1 else v[0]
            return f
        setattr(Fake, b, staticmethod(mk(b)))
    ex = Executor(g, Fake(), lambda name: object(), new_state=lambda s, spec: {})
    out = ex.run(tokens=[1, 2], pos=[0, 1])
    assert set(out) == {"logits"} and len(calls) == len(g.nodes)


def test_executor_reports_missing_blocks():
    class Half:
        name = "half"
        def rmsnorm(self, *a, **k): pass
    with pytest.raises(BlockUnsupported) as e:
        Executor(ink(), Half(), lambda n: object())
    assert "attn_gqa_bias_sink" in str(e.value)
    assert "rmsnorm" not in str(e.value)


def test_validate_catches_bad_graphs():
    g = ink()
    g.nodes[3].ins = ("nope",)
    with pytest.raises(GraphError):
        g.validate()


QWEN = {"model_type": "qwen3moe", "block_count": 2, "embedding_length": 64, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": 4,
        "attention.head_count_kv": 2, "attention.key_length": 16, "expert_count": 8, "expert_used_count": 2, "vocab_size": 100}
DS = {"model_type": "deepseek2", "block_count": 3, "embedding_length": 64, "attention.layer_norm_rms_epsilon": 1e-6, "attention.head_count": 4,
      "attention.kv_lora_rank": 32, "rope.dimension_count": 8, "leading_dense_block_count": 1, "expert_count": 8, "expert_used_count": 2, "expert_gating_func": 2, "vocab_size": 100}


def test_other_model_builders():
    q = build(QWEN)
    assert q.summary()["blocks"]["attn_gqa"] == 2 and q.summary()["blocks"]["moe_experts"] == 2
    d = build(DS)
    b = d.summary()["blocks"]
    assert b["attn_mla"] == 3 and b["moe_experts"] == 2 and b["dense_mlp"] == 3      # layer 0 dense + 2 shared experts
    assert {"qwen3moe", "deepseek2", "inkling2"} <= set(known())
    with pytest.raises(GraphError):
        build({"model_type": "unknown"})


def test_every_block_used_is_in_the_catalog():
    for g in (ink(), build(QWEN), build(DS)):
        assert g.required_blocks() <= set(CATALOG)


HY_META = json.load(open(os.path.join(HERE, "hy4_flash_meta.json")))
HY_TENSORS = set(open(os.path.join(HERE, "hy4_flash_tensors.txt")).read().split("\n"))


def test_hy4_graph_from_the_real_header():
    g = build(from_gguf_meta(HY_META), HY_TENSORS)
    b = g.summary()["blocks"]
    n = HY_META["hy_v4_flash.block_count"] - HY_META["hy_v4_flash.nextn_predict_layers"]       # the MTP block is not in the trunk graph
    assert n == 42
    assert b["attn_mla"] == n and b["hyper_connection"] == 2 * n and b["hc_residual"] == 2 * n and b["hyper_head"] == 1
    assert b["engram"] == len(HY_META["hy_v4_flash.ple.layers"]) == 4
    assert b["dense_mlp"] == 1 + (n - 1)                       # layer 0 dense + one shared expert per MoE layer
    assert b["moe_experts"] == n - 1 and b["linear"] > n
    idx_layers = sum(1 for i in range(n) if f"blk.{i}.indexer.attn_k.weight" in HY_TENSORS and HY_META["hy_v4_flash.attention.indexer.types"][i]
                     and not HY_META["hy_v4_flash.attention.sliding_window_pattern"][i])
    assert b.get("kpool_indexer", 0) == idx_layers > 0
    missing = sorted(w for w in g.weight_names() if w not in HY_TENSORS)
    assert not missing, missing[:10]
    assert g.required_blocks() <= set(CATALOG)


def test_hy4_runs_through_the_executor_with_a_recording_backend():
    g = build(from_gguf_meta(HY_META), HY_TENSORS)

    class Fake:
        name = "fake"
    two = {"moe_route", "hyper_connection"}
    for blk in g.required_blocks():
        setattr(Fake, blk, staticmethod((lambda blk: lambda *a, **k: ("x", "y") if blk in two else "x")(blk)))
    out = Executor(g, Fake(), lambda name: object(), new_state=lambda s, spec: {}).run(tokens=[1], pos=[0])
    assert list(out) == ["logits"]
