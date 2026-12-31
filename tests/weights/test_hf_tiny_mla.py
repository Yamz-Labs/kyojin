"""A tiny random GLM-4.7-Flash written by transformers gives the same logits here: fused MLA keys / values, sigmoid router, pairwise rope per head."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
tf = pytest.importorskip("transformers")
pytest.importorskip("transformers.models.glm4_moe_lite")

from kyojin_core.add import wire  # noqa: E402
from kyojin_core.backends import torch_ref as T  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.exec import Executor  # noqa: E402
from kyojin_core.weights.pack_descriptor import PackDescriptor  # noqa: E402


@pytest.mark.parametrize("split", [None, 25])
def test_logits_match_transformers(tmp_path, split):
    torch.manual_seed(0)
    c = tf.AutoConfig.for_model("glm4_moe_lite", vocab_size=96, hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=4,
                                kv_lora_rank=16, q_lora_rank=24, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16, n_routed_experts=8, num_experts_per_tok=2,
                                moe_intermediate_size=32, max_position_embeddings=512, pad_token_id=0, tie_word_embeddings=False)
    m = tf.AutoModelForCausalLM.from_config(c, dtype=torch.float32).eval()
    ids = torch.randint(3, 96, (40,))
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(0, 0.3)
        want = m(input_ids=ids[None], use_cache=False).logits[0].numpy()
    tf.utils.logging.disable_progress_bar()                  # its lock starts a helper process
    m.save_pretrained(tmp_path)
    desc = PackDescriptor.from_path(str(tmp_path))
    ws = wire.open_ws(str(tmp_path), desc.config)
    ex = Executor(build(desc.graph_cfg(), wire.graph_names(ws, desc.config)), T.TorchRef(), wire.torch_weights(ws, "cpu"), T.new_state)
    parts = [(0, 40)] if split is None else [(0, split)] + [(i, i + 1) for i in range(split, 40)]
    got = np.concatenate([ex.run(tokens=ids[a:b], pos=torch.arange(a, b), head_rows="all")["logits"].float().numpy() for a, b in parts])
    np.testing.assert_allclose(got, want, atol=2e-5 * float(np.abs(want).max()))
