"""Spec v2 consistency: one catalog, one backend method set, one canonical weight naming, one config schema, one Runner,
one EngineAPI. Runs without GPU, torch or mlx."""
import glob
import json
import os
import re

import pytest

from kyojin_core import blocks as B
from kyojin_core.add.catalog import check_blocks, default_catalog
from kyojin_core.add.errors import MissingBlockError
from kyojin_core.backend import METHOD_BLOCK, Backend, BlockUnsupported, shape_class
from kyojin_core.config import ModelConfig
from kyojin_core.runner import Runner, as_check_runner
from kyojin_core.server.api import EngineAPI

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# key subsets of the real HF configs
LLAMA3_8B = {"model_type": "llama", "num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32, "num_key_value_heads": 8,
             "intermediate_size": 14336, "vocab_size": 128256, "rope_theta": 500000.0, "rms_norm_eps": 1e-5,
             "rope_scaling": {"rope_type": "llama3", "factor": 8.0}, "max_position_embeddings": 131072}
QWEN3_MOE = {"model_type": "qwen3_moe", "num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 32, "num_key_value_heads": 4,
             "head_dim": 128, "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768, "decoder_sparse_step": 1,
             "mlp_only_layers": [], "norm_topk_prob": True, "vocab_size": 151936, "rope_theta": 1e6}
DEEPSEEK_V3 = {"model_type": "deepseek_v3", "num_hidden_layers": 61, "hidden_size": 7168, "num_attention_heads": 128, "num_key_value_heads": 128,
               "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
               "n_routed_experts": 256, "n_shared_experts": 1, "num_experts_per_tok": 8, "first_k_dense_replace": 3, "moe_layer_freq": 1,
               "n_group": 8, "topk_group": 4, "scoring_func": "sigmoid", "routed_scaling_factor": 2.5, "num_nextn_predict_layers": 1,
               "moe_intermediate_size": 2048, "intermediate_size": 18432, "vocab_size": 129280,
               "rope_scaling": {"type": "yarn", "factor": 40}}
DEEPSEEK_V32 = dict(DEEPSEEK_V3, model_type="deepseek_v32", index_topk=2048)
QWEN3_NEXT = {"model_type": "qwen3_next", "num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2,
              "head_dim": 256, "full_attention_interval": 4, "linear_num_value_heads": 32, "linear_value_head_dim": 128,
              "linear_conv_kernel_dim": 4, "num_experts": 512, "num_experts_per_tok": 10, "decoder_sparse_step": 1,
              "shared_expert_intermediate_size": 512, "moe_intermediate_size": 512, "partial_rotary_factor": 0.25, "vocab_size": 151936}
KIMI_LINEAR = {"model_type": "kimi_linear", "num_hidden_layers": 4, "hidden_size": 2304, "num_attention_heads": 32, "kv_lora_rank": 512,
               "qk_rope_head_dim": 64, "qk_nope_head_dim": 128, "v_head_dim": 128, "n_routed_experts": 256, "num_experts_per_tok": 8,
               "linear_attn_config": {"full_attn_layers": [4], "kda_layers": [1, 2, 3], "num_heads": 32, "head_dim": 128,
                                      "short_conv_kernel_size": 4}, "vocab_size": 163840}
GPT_OSS = {"model_type": "gpt_oss", "num_hidden_layers": 4, "hidden_size": 2880, "num_attention_heads": 64, "num_key_value_heads": 8,
           "head_dim": 64, "sliding_window": 128, "layer_types": ["sliding_attention", "full_attention"] * 2, "num_local_experts": 32,
           "num_experts_per_tok": 4, "vocab_size": 201088}
QWEN25_VL = {"model_type": "qwen2_5_vl", "vision_config": {"depth": 32}, "text_config": {"num_hidden_layers": 2, "hidden_size": 1024,
             "num_attention_heads": 8, "num_key_value_heads": 2, "intermediate_size": 4096, "vocab_size": 151936,
             "rope_scaling": {"type": "mrope", "mrope_section": [16, 24, 24]}}}
ALL = [LLAMA3_8B, QWEN3_MOE, DEEPSEEK_V3, DEEPSEEK_V32, QWEN3_NEXT, KIMI_LINEAR, GPT_OSS, QWEN25_VL]


# ---- THE catalog (graph.spec, B1) <-> Backend methods <-> features ----
HELPERS = {"kv_tq_write", "kv_tq_read", "attn_tq_decode", "rope", "attn_mla_absorbed",
           # C3b MLX-first blocks (spec v2 style signatures, no B1 catalog entry yet)
           "attn_sdpa", "attn_sparse_dsa_decode", "attn_sparse_dsa_rows", "attn_mla_prefill",
           "attn_sparse_prefill", "linear_attn_gdn_pre", "linear_attn_gdn_step", "linear_attn_kda", "hc_mixes", "hc_partials", "hc_pre",
           "hc_expand", "linear_grouped", "kv_cache", "rope_tables"}   # C3 kernels B1 has not graphed yet


def test_every_catalog_block_is_a_backend_method():
    from kyojin_core.graph.spec import CATALOG
    assert set(CATALOG) <= set(METHOD_BLOCK), set(CATALOG) - set(METHOD_BLOCK)
    for m in METHOD_BLOCK:
        assert callable(getattr(Backend, m)), m
    assert set(METHOD_BLOCK.values()) <= B.feature_ids()


def test_features_point_at_catalog_blocks():
    from kyojin_core.graph.spec import CATALOG
    for s in B.FEATURES.values():
        assert set(s.methods) <= set(CATALOG) | HELPERS, (s.id, set(s.methods) - set(CATALOG) - HELPERS)
        assert re.fullmatch(r"[a-z0-9_]+(\.[a-z0-9_]+)+", s.id), s.id


def _arg_names(a):
    return ([x.arg for x in a.posonlyargs + a.args] + (["*" + a.vararg.arg] if a.vararg else []) + [x.arg for x in a.kwonlyargs]
            + (["**" + a.kwarg.arg] if a.kwarg else []))[1:]


def signature_drift():
    """(file, class, method) of device wrappers whose argument names / order differ from the spec v2 Backend method."""
    import ast
    import inspect
    out = set()
    for f in ["kyojin_core/backends/mlx.py", "kyojin_core/backends/cuda/backend.py", "kyojin_core/backends/torch_rocm.py",
              "kyojin_core/backends/torch_ref.py"]:
        for c in [n for n in ast.parse(open(os.path.join(ROOT, f)).read()).body if isinstance(n, ast.ClassDef)]:
            for m in c.body:
                if not isinstance(m, ast.FunctionDef) or m.name.startswith("_") or not callable(getattr(Backend, m.name, None)):
                    continue
                if m.args.vararg and m.args.vararg.arg == "a" and m.args.kwarg:            # (*a, **k) stub = not implemented
                    continue
                want = [{p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
                        for p in inspect.signature(getattr(Backend, m.name)).parameters.values()][1:]
                if _arg_names(m.args) != want:
                    out.add((f.split("backends/")[1], m.name))
    return out


# C1 / C2 / C3 wrappers still on the pre-v2 (C3) argument layout. Each WP moves to the spec signature, then deletes its line.
KNOWN_DRIFT = {
               # CudaBackend forwarders (x, **kw) -> self.fast.<block>(...) (the shared TorchRef / Triton body): they accept the spec arguments as keywords
               ("cuda/backend.py", "attn_gqa"), ("cuda/backend.py", "gdn"), ("cuda/backend.py", "ple_ngram"), ("cuda/backend.py", "qsa_indexer"), ("cuda/backend.py", "rope_heads"), ("cuda/backend.py", "moe_latent")}


def test_signature_drift_only_shrinks():
    d = signature_drift()
    assert d <= KNOWN_DRIFT, sorted(d - KNOWN_DRIFT)
    assert not any(f == "torch_ref.py" for f, _ in d)          # the oracle IS the spec


def test_missing_blocks_counts_only_overrides():
    from kyojin_core.graph.exec import missing_blocks

    class OnlyNorm(Backend):
        def rmsnorm(self, x, *, eps, weight=None, split=None):
            return x

    class G:
        def required_blocks(self):
            return {"rmsnorm", "attn_gqa"}

    assert missing_blocks(G(), OnlyNorm()) == {"attn_gqa"}


def test_strix_catalog_ids_kept():
    doc = open(os.path.join(ROOT, "docs/catalog/inkling_strix.md")).read()
    ids = re.findall(r"^\| \d+ \| `([^`]+)`", doc, re.M)
    assert len(ids) >= 10
    missing = set(ids) - B.block_ids() - {"moe.sigmoid_topk.grouped"}
    assert not missing, missing


def test_chief_entries_present():
    for b in ("residual.hyper_connections", "memory.engram", "attention.index.kpool", "moe.latent", "attention.sparse.dsa",
              "attention.linear.gdn", "attention.linear.kda", "attention.mla", "attention.gqa.window", "mtp.head", "vision.tower"):
        assert b in B.CATALOG, b


@pytest.mark.parametrize("mod", ["kyojin_core.backends.mlx", "kyojin_core.backends.cuda.backend", "kyojin_core.backends.torch_rocm"])   # get_backend()'s lazy modules
def test_device_backends_use_spec_method_names(mod):
    import importlib
    if mod == "kyojin_core.backends.mlx":
        pytest.importorskip("mlx.core")                                # the MLX backend needs MLX (Mac venvs); torch-only boxes skip it
    else:
        pytest.importorskip("torch")
    m = importlib.import_module(mod)
    classes = [v for v in vars(m).values() if isinstance(v, type) and issubclass(v, Backend) and v is not Backend]
    if not classes and hasattr(m, "backend"):
        classes = [v for v in vars(m.backend).values() if isinstance(v, type) and issubclass(v, Backend) and v is not Backend]
    assert classes
    from kyojin_core import backend as KB
    assert mod in KB._LAZY.values() and any(KB._LAZY.get(n) == mod for n in KB._REGISTRY)      # importing it registers the backend
    for c in classes:
        inv = c.blocks(c.__new__(c))
        assert set(inv) <= set(METHOD_BLOCK), set(inv) - set(METHOD_BLOCK)


def test_base_backend_unsupported_and_kv_identity():
    b = Backend()
    with pytest.raises(BlockUnsupported):
        b.attn_gqa(1, 2, 3, 4, n_head=1, n_kv=1, head_dim=1, window=0, state=None)
    assert b.kv_write([1.0], fmt="bf16") == [1.0]
    assert b.kv_read([1.0], fmt="fp16", dim=1) == [1.0]
    with pytest.raises(BlockUnsupported):
        b.kv_write([1.0], fmt="tq4")
    assert (shape_class(4, 1), shape_class(2, 4), shape_class(1, 512)) == ("decode", "verify", "prefill")


# ---- canonical weight names (B3 tables) <-> catalog ----
def _canon_names():
    for f in sorted(glob.glob(os.path.join(ROOT, "kyojin_core/weights/tables/*.json"))):
        t = json.load(open(f))
        for kind in ("gguf", "hf"):
            for rule in t.get(kind, []):                 # [native, canonical] or [native, canonical, {"if" / "unless": native}] (weights/names.py)
                canon = rule[1]
                yield os.path.basename(f), re.sub(r"\{[LE]([+-]\d+)?\}", "0", canon)
        for rule in t.get("derive", []):                 # derived tensors are canonical names too (weights/derive.py)
            yield os.path.basename(f), re.sub(r"\{[LE]([+-]\d+)?\}", "0", rule["name"])


def test_every_canonical_weight_has_an_owner_block():
    orphans = sorted({(f, n) for f, n in _canon_names() if B.owner_of(n) is None})
    assert not orphans, orphans[:20]


def test_owner_examples():
    assert B.owner_of("layers.3.attn.q_a.weight") == "attention.mla"
    assert B.owner_of("layers.3.moe.experts.7.up.weight") == "moe.experts"
    assert B.owner_of("layers.3.attn_norm.weight") == "norm.rms"
    assert B.owner_of("layers.2.attn.rel_bias.weight") == "attention.gqa.relbias.window"


# ---- config schema ----
@pytest.mark.parametrize("cfg", ALL, ids=lambda c: c["model_type"])
def test_config_blocks_in_catalog(cfg):
    mc = ModelConfig.from_hf(cfg)
    assert not B.check_known(mc.blocks()), B.check_known(mc.blocks())
    assert ModelConfig.from_dict(json.loads(json.dumps(mc.to_dict()))) == mc


def test_config_families():
    ds = ModelConfig.from_hf(DEEPSEEK_V3)
    assert ds.layers[0].ffn.kind == "dense" and ds.layers[3].ffn.kind == "moe"
    assert {"attention.mla", "moe.sigmoid_topk.grouped", "moe.shared", "mtp.head", "rope.yarn"} <= ds.blocks()
    assert "attention.sparse.dsa" in ModelConfig.from_hf(DEEPSEEK_V32).blocks()
    qn = ModelConfig.from_hf(QWEN3_NEXT)
    assert [ly.attn.kind for ly in qn.layers[:4]] == ["linear_gdn"] * 3 + ["gqa"]
    assert {"attention.linear.gdn", "attention.gqa", "moe.softmax_topk", "moe.shared", "rope.partial"} <= qn.blocks()
    kl = ModelConfig.from_hf(KIMI_LINEAR)
    assert [ly.attn.kind for ly in kl.layers] == ["linear_kda"] * 3 + ["mla"]
    go = ModelConfig.from_hf(GPT_OSS)
    assert go.layers[0].attn.window == 128 and go.layers[1].attn.window == 0 and go.layers[0].attn.sinks
    assert {"attention.gqa.window", "attention.gqa", "moe.softmax_topk"} <= go.blocks()
    vl = ModelConfig.from_hf(QWEN25_VL)
    assert {"vision.tower", "rope.mrope"} <= vl.blocks()
    assert "rope.llama3" in ModelConfig.from_hf(LLAMA3_8B).blocks()


def test_kv_layout():
    assert ModelConfig.from_hf(LLAMA3_8B).kv_bytes_per_token("bf16") == 32 * 2 * 8 * 128 * 2
    ds = ModelConfig.from_hf(DEEPSEEK_V3).kv_layout("bf16")
    assert ds["mla"].bytes_per_token == 61 * (512 + 64) * 2
    qn = ModelConfig.from_hf(QWEN3_NEXT).kv_layout("bf16")
    assert not qn["linear"].grows and qn["linear"].state_bytes > 0 and qn["global"].n_layers == 12
    go = ModelConfig.from_hf(GPT_OSS).kv_layout("bf16")
    assert not go["window"].grows and go["window"].ring == 128


def test_default_catalog_drives_kyojin_add():
    cat = default_catalog()
    assert "attention.mla" in check_blocks(cat, DEEPSEEK_V3)
    with pytest.raises(MissingBlockError):
        check_blocks(default_catalog(device="cuda"), DEEPSEEK_V3)     # no MLA kernel on cuda yet: stops, names the gap


# ---- Runner / EngineAPI ----
def test_runner_contract(monkeypatch):
    from kyojin_core import device as DEV
    from tests.engine.fakes import Fake, NpDevice
    monkeypatch.setattr(DEV, "_dev", NpDevice())                     # undone after the test: a later MLX test in this process needs its own device
    f = Fake()
    assert isinstance(f, Runner)
    out = as_check_runner(f).generate([1, 2, 3], 4)
    assert len(out) == 4 and all(isinstance(t, int) for t in out)


def test_interfaces_import():
    import kyojin_core.interfaces as I
    for n in ("Backend", "CATALOG", "ModelConfig", "Runner", "EngineAPI", "Device", "SpecTarget", "NameTable"):
        assert hasattr(I, n)
