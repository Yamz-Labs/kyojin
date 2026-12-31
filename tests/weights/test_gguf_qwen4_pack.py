"""Qwen4-35B-A3B (ggml-org GGUF, arch `qwen4exp`) on the common qwen4_exp blocks: configuration only.

Synthetic: Arch.unfuse cuts (rows / columns of a stored tensor, bytes untouched). Real files (skipped when ~/models/qwen4-35b-a3b is absent): the config the GGUF metadata
derives == the HF config.json text_config, every tensor of the main file and of the draft-head file is served under the canonical name of the qwen4_exp table, fused tensors
come out with the unfused shapes, the GGUF tokenizer == the HF tokenizer on a corpus."""
import json
import os

import numpy as np
import pytest

from kyojin_core.weights import gguf_foreign as GX
from kyojin_core.weights.tensor import Tensor

ROOT = os.path.expanduser(os.environ.get("KYOJIN_QWEN4_DIR", "~/models/qwen4-35b-a3b"))
MAIN = os.path.join(ROOT, "gguf", "Qwen4-35B-A3B-Q8_0.gguf")       # the rocm-apu pair (Q4_K_M was deleted 12-11)
MTP = os.path.join(ROOT, "gguf", "mtp-Qwen4-35B-A3B-Q8_0.gguf")
HF = os.path.join(ROOT, "hf")
real = pytest.mark.skipif(not os.path.isfile(MAIN) or not os.path.isfile(MTP), reason="Qwen4 files not present")


def _t(rows, rb, name="blk.0.x.weight", cols=None):
    a = (np.arange(rows * rb) % 251).astype(np.uint8).reshape(rows, rb)
    return Tensor(name, name, "q4_k", (rows, cols or rb), rows * rb, lambda a=a: a, loc=("f", 1000)), a


KV = {"qwen4exp.ssm.inner_size": 6, "qwen4exp.ssm.time_step_rank": 2, "qwen4exp.hyper_connection.low_rank": 5, "qwen4exp.embedding_length": 256}


def test_unfuse_rows_and_rest():
    t, a = _t(14, 8, "blk.3.hc_attn_down_inject.weight")
    kv = dict(KV)
    out = GX.unfuse("qwen4exp", kv, t.native, t)
    assert [n for n, _ in out] == ["blk.3.hc_attn_down.weight", "blk.3.hc_attn_inject.weight"]
    assert [p.shape for _, p in out] == [(5, 8), (9, 8)] and [p.nbytes for _, p in out] == [40, 72]
    assert np.array_equal(out[0][1]._view(), a[:5]) and np.array_equal(out[1][1]._view(), a[5:])
    assert out[1][1].loc == ("f", 1000 + 5 * 8)


def test_unfuse_two_sized_parts_and_passthrough():
    t, a = _t(4, 8, "blk.0.ssm_beta_alpha.weight")
    out = GX.unfuse("qwen4exp", KV, t.native, t)
    assert [p.shape for _, p in out] == [(2, 8), (2, 8)] and np.array_equal(out[1][1]._view(), a[2:])
    u, _ = _t(3, 8, "blk.0.attn_q.weight")
    assert GX.unfuse("qwen4exp", KV, u.native, u) == [(u.native, u)]
    assert GX.unfuse("llama", KV, t.native, t) == [(t.native, t)]


def test_unfuse_columns_on_block_boundary():
    t, a = _t(3, 288, "blk.40.nextn.eh_proj.weight", cols=512)                  # 512 columns of 144 B per 256: row = 288 B
    out = GX.unfuse("qwen4exp", KV, t.native, t)
    assert [n for n, _ in out] == ["blk.40.nextn.eh_embedding.weight", "blk.40.nextn.eh_hidden.weight"]
    assert [p.shape for _, p in out] == [(3, 256), (3, 256)]
    assert np.array_equal(out[0][1]._view(), a[:, :144]) and np.array_equal(out[1][1]._view(), a[:, 144:]) and out[0][1].loc is None
    bad, _ = _t(3, 288, "blk.40.nextn.eh_proj.weight", cols=512)
    with pytest.raises(ValueError):
        GX.unfuse("qwen4exp", {**KV, "qwen4exp.embedding_length": 100}, bad.native, bad)


@real
def test_config_matches_hf():
    from kyojin_core.ext.mlx import foreign_gguf as GF
    from kyojin_core.weights.ids import gguf_arch as A
    g = GF.GgufFile(MAIN, header_only=True)
    cfg = A.gguf_config(g)
    hf = json.load(open(os.path.join(HF, "config.json")))["text_config"]
    skip = {"model_type", "rms_norm_eps", "mtp_num_hidden_layers"}
    for k, v in cfg.items():
        if k not in skip and k in hf:
            assert hf[k] == v, k
    assert abs(cfg["rms_norm_eps"] - hf["rms_norm_eps"]) < 1e-12
    assert cfg["model_type"] == "qwen4_exp_text" and hf["model_type"] == "qwen4_moe_text"


def test_builder_knows_the_hf_model_types():
    from kyojin_core.graph.builders import _BUILDERS
    import kyojin_core.graph.builders.hf_hybrid  # noqa: F401
    assert _BUILDERS["qwen4_moe"] is _BUILDERS["qwen4_moe_text"] is _BUILDERS["qwen4_exp"]


@real
@pytest.mark.parametrize("path,n_min", [(MAIN, 1000), (MTP, 30)])
def test_every_tensor_is_served_and_fused_parts_have_unfused_shapes(path, n_min):
    from kyojin_core.weights.source import open_weights
    ws = open_weights(path, header_only=True)
    assert len(ws._t) >= n_min
    left = [n for n in ws.unmapped() if not (n.endswith(("_exps.weight", "indexer.k_proj.weight", "indexer.q_proj.weight")) or n == "per_layer_token_embd.weight")]
    assert left == []
    if path == MAIN:
        sh = lambda n: tuple(ws.get(n).shape)
        assert sh("layers.0.gdn.qkv.weight") == (8192, 2048) and sh("layers.0.gdn.z.weight") == (4096, 2048)
        assert sh("layers.0.gdn.b.weight") == sh("layers.0.gdn.a.weight") == (32, 2048)
        assert sh("layers.0.hc.attn.down.weight") == (256, 8192) and sh("layers.39.hc.ffn.inject.weight") == (4, 8192)
        assert sh("layers.3.attn.indexer.qk.weight") == (640, 2048)
    else:
        assert tuple(ws.get("mtp.fc_embedding.weight").shape) == tuple(ws.get("mtp.fc_hidden.weight").shape) == (2048, 2048)
        assert tuple(ws.get("mtp.pre_fc_norm_hidden.weight").shape) == (8192,)
        assert tuple(ws.get("mtp.layers.0.attn.indexer.qk.weight").shape) == (640, 2048)


@real
def test_gguf_tokenizer_equals_hf_tokenizer(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from kyojin_core.ext.mlx import foreign_gguf as GF
    from kyojin_core.weights.ids import gguf_arch as A
    ref = os.path.join(HF, "tokenizer-compat", "tokenizer.json")
    if not os.path.isfile(ref):
        pytest.skip("no HF tokenizer.json")
    g = GF.GgufFile(MTP, header_only=True)
    A.write_gguf_tokenizer(g.kv, str(tmp_path))
    a = tokenizers.Tokenizer.from_file(str(tmp_path / "tokenizer.json"))
    b = tokenizers.Tokenizer.from_file(ref)
    assert a.get_vocab_size() == 248320
    corpus = ["Hello, world!", "def f(x):\n    return x**2  # square\n", "naïve café – 你好，世界 😀", "  leading spaces\t\ttabs\n\n\nnewlines", "1234567890 3.14159 0xFF",
              "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", "https://example.com/a?b=c&d=e", "The quick brown fox " * 30, "ß ǅ ﬁ Å", "\u0000\u200b\ufeff"]
    for s in corpus:
        assert a.encode(s).ids == b.encode(s).ids, s
