"""The real MLX rnn head constructor (mtp.safetensors load, vocab products, compile) over a toy pack, then one observe + draft."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from kyojin_core.spec.heads.rnn_head_cfg import mtp_file  # noqa: E402

H, L, NH, NKV, HD, FF, RANK, V, BLOCK, TAPS = 64, 2, 4, 2, 16, 96, 64, 80, 4, 2


def _r(g, *shape, one=False):
    return mx.array(((1.0 if one else 0.0) + g.normal(size=shape) * (0.05 if one else 0.2)).astype(np.float32))


def _pack(d):
    g = np.random.default_rng(0)
    raw = {"fuse_weight": _r(g, L + 1, TAPS), "mask_embed": _r(g, H), "norm.weight": _r(g, H, one=True),
           "markov_head.dflare_norm.weight": _r(g, H, one=True), "markov_head.markov_w1.weight": _r(g, V, RANK),
           "markov_head.rnn_proj.weight": _r(g, 3 * RANK, 2 * RANK + 2 * H), "markov_head.rnn_proj.bias": _r(g, 3 * RANK),
           "markov_head.hidden_out.weight": _r(g, H, RANK), "markov_head.hidden_out.bias": _r(g, H)}
    for l in range(L):
        p, a = f"layers.{l}.", f"layers.{l}.self_attn."
        raw.update({p + "dflare_norm.weight": _r(g, H, one=True), p + "input_layernorm.weight": _r(g, H, one=True),
                    p + "post_attention_layernorm.weight": _r(g, H, one=True), a + "q_norm.weight": _r(g, HD, one=True),
                    a + "k_norm.weight": _r(g, HD, one=True), a + "k_norm_ctx.weight": _r(g, HD, one=True),
                    a + "q_proj.weight": _r(g, NH * HD, H), a + "k_proj.weight": _r(g, NKV * HD, H), a + "v_proj.weight": _r(g, NKV * HD, H),
                    a + "k_proj_ctx.weight": _r(g, NKV * HD, H), a + "v_proj_ctx.weight": _r(g, NKV * HD, H),
                    a + "o_proj.weight": _r(g, H, NH * HD), p + "mlp.gate_proj.weight": _r(g, FF, H), p + "mlp.up_proj.weight": _r(g, FF, H),
                    p + "mlp.down_proj.weight": _r(g, H, FF)})
    mx.save_safetensors(str(d / "mtp.safetensors"), raw)
    w = {"embed.weight": _r(g, V, H), "embed_norm.weight": _r(g, H, one=True), "head.weight": _r(g, V, H)}
    cfg = {"vocab_size": V, "mtp_config": {"markov_head_type": "rnn_hidden", "block_size": BLOCK, "hidden_size": H, "num_hidden_layers": L,
                                           "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "intermediate_size": FF,
                                           "local_layer_ids": [0], "sliding_window_size": 8, "markov_rank": RANK,
                                           "target_layer_ids": list(range(TAPS))}}
    return cfg, w.__getitem__


def test_constructor_observe_and_draft(tmp_path):
    cfg, W = _pack(tmp_path)
    head = DsparkRnnHead("mlx", cfg, None, W, mtp_file(str(tmp_path)), cap=64)
    assert (head.L, head.block) == (L, BLOCK)
    d = ContextDrafter(head)
    head.warm(TAPS, BLOCK)
    d.reset([1, 2, 3, 4])                                      # 3 context rows + the anchor
    d.feed(mx.array(np.random.default_rng(1).normal(size=(3, TAPS * H)).astype(np.float32)), 0)
    first = d.propose(BLOCK - 1)
    assert len(first) == BLOCK - 1 and all(0 <= t < V for t in first) and d.propose(BLOCK - 1) == first
    d.reset([1])
    assert d.state.n_ctx == 0


def test_gguf_file_equals_the_safetensors_head(tmp_path):
    """the same head published as one .gguf file beside a .gguf model: found by the model, same description, same drafts"""
    from kyojin_core.spec import block_draft as BD
    from kyojin_core.spec.heads.pack_heads import Target, external_head
    from tests.weights.foreign_synth import write_gguf
    cfg, W = _pack(tmp_path)
    m, a = cfg["mtp_config"], "dflash."
    raw = {k: np.array(v) for k, v in mx.load(str(tmp_path / "mtp.safetensors")).items()}
    stems = {**BD._GGUF_NAMES, **{f"blk.{i}.{k}": f"layers.{i}.{v}" for i in range(L) for k, v in BD._GGUF_LAYER.items()}}
    files = list(BD._GGUF_BARE) + [f"{s}.{k}" for s in stems for k in ("weight", "bias")]
    ts = [(n, raw[BD.gguf_name(n)].shape[::-1], "F32", raw.pop(BD.gguf_name(n))) for n in files if BD.gguf_name(n) in raw]
    assert not raw
    kv = {"general.architecture": "dflash", a + "block_count": L, a + "embedding_length": H, a + "vocab_size": V, a + "feed_forward_length": FF,
          a + "attention.head_count": NH, a + "attention.head_count_kv": NKV, a + "attention.key_length": HD, a + "attention.layer_norm_rms_epsilon": 1e-6,
          a + "rope.freq_base": 1e6, a + "block_size": BLOCK, a + "target_layers": m["target_layer_ids"], a + "dspark.markov_rank": RANK,
          a + "attention.sliding_window": 8, a + "attention.sliding_window_pattern": [1, 0]}
    draft, model = tmp_path / "draft.gguf", tmp_path / "model.gguf"
    write_gguf(draft, kv, ts)
    write_gguf(model, {"general.architecture": "toy", "toy.embedding_length": H, "toy.block_count": 2},
               [("token_embd.weight", (H, V), "F32", np.zeros((V, H), np.float32))])
    found = BD.sibling_drafters(str(model))
    assert found == [str(draft.resolve())]
    got = BD.load_config(found[0])["mtp_config"]
    assert {k: got[k] for k in m} == m
    from types import SimpleNamespace as NS
    g = NS(config={"block_count": 2, "vocab_size": V}, inputs=("emb",), nodes=[NS(outs=("a0.out",)), NS(outs=("a1.out", "hidden"))])
    b = external_head(Target("mlx", g, None, W, cap=64), found)
    assert b.taps == ("emb", "a0.out")
    feed = mx.array(np.random.default_rng(1).normal(size=(3, TAPS * H)).astype(np.float32))
    out = []
    for head in (b.head, DsparkRnnHead("mlx", cfg, None, W, mtp_file(str(tmp_path)), cap=64)):
        d = ContextDrafter(head)
        head.warm(TAPS, BLOCK)
        d.reset([1, 2, 3, 4])
        d.feed(feed, 0)
        out.append(d.propose(BLOCK - 1))
    assert out[0] == out[1]
