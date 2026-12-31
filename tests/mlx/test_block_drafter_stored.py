"""A block drafter whose matrices are stored at 4 bits (nvfp4 triples, or a GGUF block format): MLX serves them as stored, and the block's logits, hidden rows and
drafts are those of the same weights expanded."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.graph.ops import get_ops  # noqa: E402
from kyojin_core.spec import block_draft as BD  # noqa: E402
from kyojin_core.spec.heads.block_drafter import BlockDraftHead, load_draft_dir, materialize_draft_weights  # noqa: E402
from kyojin_core.weights.tensor import Tensor  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernel")
D, V, B = 256, 300, 6
SHAPES = {"self_attn.q_proj": (128, D), "self_attn.k_proj": (64, D), "self_attn.v_proj": (64, D), "self_attn.o_proj": (D, 128), "mlp.gate_proj": (512, D),
          "mlp.up_proj": (512, D), "mlp.down_proj": (D, 512)}


@pytest.fixture(autouse=True)
def _gpu():
    old = mx.default_device()
    mx.set_default_device(mx.gpu)
    yield
    mx.set_default_device(old)


def _triple(rs, n, k):
    return {"weight": mx.array(rs.integers(0, 256, (n, k // 2), dtype=np.uint8)), "weight_scale": mx.array(rs.integers(40, 60, (n, k // 16), dtype=np.uint8)),
            "weight_scale_2": mx.array(np.float32(0.004 if k == D else 0.003))}


def _nvfp4(rs):
    r = lambda *s: mx.array(rs.standard_normal(s).astype(np.float32) * 0.1).astype(mx.bfloat16)
    raw = {"hidden_norm.weight": 1 + r(D), "norm.weight": 1 + r(D), "embed_tokens.weight": r(V, D), "lm_head.weight": r(V, D),
           **{"fc." + k: v for k, v in _triple(rs, D, 2 * D).items()}}
    for i in range(2):
        p = f"layers.{i}."
        raw |= {p + "input_layernorm.weight": 1 + r(D), p + "post_attention_layernorm.weight": 1 + r(D), p + "self_attn.q_norm.weight": 1 + r(32), p + "self_attn.k_norm.weight": 1 + r(32)}
        for m, (n, k) in SHAPES.items():
            raw |= {f"{p}{m}.{part}": v for part, v in _triple(rs, n, k).items()}
    return raw


CFG = {"hidden_size": D, "intermediate_size": 512, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "rms_norm_eps": 1e-5,
       "rope_theta": 10000.0, "vocab_size": V, "layer_types": ["sliding_attention", "full_attention"], "sliding_window": 12, "is_causal": False, "block_size": B,
       "num_target_layers": 4, "model_type": "qwen3", "architectures": ["DFlash2DraftModel"],
       "dflash_config": {"block_size": B, "mask_token_id": V - 1, "target_layer_ids": [1, 3]}}


def _head(tmp_path, raw):
    from types import SimpleNamespace
    g = SimpleNamespace(nodes=[])
    return BlockDraftHead("mlx", str(tmp_path), g, None, lambda n: n, cap=64, log=lambda *a: None, loaded=(CFG, raw), taps=("a", "b"))


def test_stored_matrices_draft_like_the_expanded_ones(tmp_path):
    o = get_ops("mlx")
    assert o.draft_packed(None)
    raw = lambda packed: materialize_draft_weights(dict(_nvfp4(np.random.default_rng(0))), o, packed=packed, **({} if packed else {"dtype": "float32"}))
    stored = raw(True)
    assert isinstance(stored["fc.weight"], Tensor) and isinstance(stored["layers.0.mlp.down_proj.weight"], Tensor)
    a, b = _head(tmp_path, stored), _head(tmp_path, raw(False))
    assert callable(a.layers[0].wd) and a.dt == mx.bfloat16
    sa, sb, n = a.new_state(), b.new_state(), 0
    rs = np.random.default_rng(1)
    for T, anchor in ((9, 4), (1, 7), (20, 2)):
        ctx = mx.array(rs.standard_normal((T, 2 * D)).astype(np.float32)).astype(mx.bfloat16)
        a.observe(sa, ctx, n)
        b.observe(sb, ctx, n)
        n += T
        la, lb = (np.array(h.block_logits(s, anchor, n)[0].astype(mx.float32)) for h, s in ((a, sa), (b, sb)))
        assert np.isfinite(la).all() and np.abs(la - lb).max() <= 0.05 * np.abs(lb).max()
        assert a.draft(sa, anchor, n, a.max_draft) == [int(t) for t in la.argmax(-1)[:a.max_draft]]


@pytest.mark.parametrize("fmt", ["q4_k", "q8_0", "q6_k"])
def test_a_block_format_matrix_is_served_from_its_bytes(fmt):
    from kyojin_core.weights.ggml_dequant import dequant
    from tests.weights.foreign_synth import random_blocks
    raw = random_blocks(fmt.upper(), 64, 512, np.random.default_rng(0))
    b = np.asarray(raw).view(np.uint8).reshape(64, -1)
    lin = get_ops("mlx").stored_weight(Tensor("w", "w", fmt, (64, 512), b.nbytes, lambda: b), mx.bfloat16)
    x = np.random.default_rng(1).standard_normal((B, 512)).astype(np.float32) * 0.01
    want = x.astype(np.float16).astype(np.float32) @ dequant(fmt.upper(), b, 512).reshape(64, 512).T
    y = lin(mx.array(x).astype(mx.float16))
    assert y.dtype == mx.bfloat16 and np.abs(np.array(y.astype(mx.float32)) - want).max() <= 0.02 * np.abs(want).max()


def test_a_table_read_by_rows_is_expanded():
    o, t = get_ops("mlx"), _triple(np.random.default_rng(0), 64, D)
    raw = materialize_draft_weights({f"{b}.{k}": v for b in ("lm_head", "layers.0.mlp.up_proj") for k, v in t.items()}, o, packed=True)
    assert set(raw) == {"lm_head.weight", "layers.0.mlp.up_proj.weight"} and isinstance(raw["layers.0.mlp.up_proj.weight"], Tensor)
    assert o.is_tensor(raw["lm_head.weight"]) and raw["lm_head.weight"].shape == (64, D)
