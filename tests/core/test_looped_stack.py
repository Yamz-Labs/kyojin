# SPDX-License-Identifier: MIT
"""A plain GQA stack run several times with shared weights (config num_loops), against transformers' Llama fed its own normed output."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from kyojin_core.add import wire
from kyojin_core.backends.torch_ref import TorchRef, new_state
from kyojin_core.engine.ctx_plan import config_per_token
from kyojin_core.graph import builders
from kyojin_core.graph.exec import Executor
from kyojin_core.weights.names import load_table

CFG = dict(hidden_size=64, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=101,
           rms_norm_eps=1e-5, rope_theta=120000000.0, tie_word_embeddings=False, attention_bias=False, max_position_embeddings=512)


@pytest.fixture(scope="module")
def ref():
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(transformers.LlamaConfig(**CFG)).eval().float()


def _ours(ref, **cfg):
    c = dict(CFG, model_type="nanbeige", **cfg)
    table = load_table(wire.family_for(c["model_type"]))
    w = {table.map("hf", n): t for n, t in ref.state_dict().items()}
    g = builders.build(c, set(w))
    return g, lambda: Executor(g, TorchRef("cpu"), w.__getitem__, new_state)


@pytest.mark.parametrize("loops", [1, 2, 3])
def test_looped_stack_matches_the_reference_whole_and_in_chunks(ref, loops):
    ids = torch.randint(0, 101, (23,), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        h = ref.model.embed_tokens(ids[None])
        for _ in range(loops):
            h = ref.model(inputs_embeds=h, use_cache=False).last_hidden_state       # layers, then the final norm
        want = ref.lm_head(h)[0]
    g, new = _ours(ref, num_loops=loops)
    assert set(g.states) == {f"kv{i}" for i in range(3 * loops)}
    ex = new()
    whole = ex.run(tokens=ids, pos=torch.arange(23))["logits"]
    assert torch.allclose(whole, want, atol=1e-4)
    ex = new()
    parts = [ex.run(tokens=ids[a:b], pos=torch.arange(a, b))["logits"] for a, b in ((0, 9), (9, 10), (10, 23))]
    assert torch.allclose(torch.cat(parts), want, atol=1e-4)


def test_every_pass_costs_its_own_kv():
    assert config_per_token(dict(CFG, model_type="nanbeige", num_loops=2)) == 2 * config_per_token(dict(CFG, model_type="nanbeige")) > 0
