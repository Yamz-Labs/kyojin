"""Graph-stage block head: a name-table binder shows it by its table names alone (dspark.*), a pack resolver says whether it stores one."""
from kyojin_core.spec.heads.pack_heads import Target


class Resolver:
    def __init__(self, stored):
        self.stored = stored

    def has_draft_head(self):
        return self.stored


def test_pack_head_is_seen_under_table_names_alone():
    has = lambda W: Target("mlx", None, None, W).has("dspark.markov_w1")  # noqa: E731
    assert has({"dspark.markov_w1", "mtp.0.attn.kv.weight"})
    assert not has({"mtp.0.attn.kv.weight", "layers.0.attn.kv.weight"})
    assert has(Resolver(True)) and not has(Resolver(False)) and has(object())
