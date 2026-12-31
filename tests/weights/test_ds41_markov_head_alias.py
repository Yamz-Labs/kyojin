"""DS4.1 1214 packs name the DSpark Markov head `markov_head.markov_w1.weight` / `markov_w2.weight`
(embedding rows / vocabulary rows, same [V, rank] layout as `embed.weight` / `head.weight`): the table
maps them onto the canonical names the mHC DSpark head binds."""
from kyojin_core.weights.names import load_table


def test_ds41_markov_head_alias():
    t = load_table("ds41")
    assert t.map("hf", "mtp.2.markov_head.markov_w1.weight") == "mtp.2.markov_head.embed.weight"
    assert t.map("hf", "mtp.2.markov_head.markov_w2.weight") == "mtp.2.markov_head.head.weight"
    assert t.map("hf", "mtp.2.markov_head.embed.weight") == "mtp.2.markov_head.embed.weight"
    assert t.map("hf", "mtp.2.markov_head.head.weight") == "mtp.2.markov_head.head.weight"
