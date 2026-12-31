"""A layer the config names in engram_layer_ids must have its table in the pack: without it the model would load and answer worse."""
import pytest

from kyojin_core.graph.builders import build
from kyojin_core.graph.spec import GraphError
from tests.graph.test_mla_moe_family import DS41, DS41_NAMES

CFG = dict(DS41, model_type="deepseek_v41")


def tables(layers):
    return {f"layers.{i}.engram.table.weight" for i in layers}


def engram_nodes(g):
    return [n.id for n in g.nodes if n.block == "engram_qk"]


def test_a_full_pack_builds_both_engram_layers():
    assert tables(CFG["engram_layer_ids"]) <= DS41_NAMES
    assert engram_nodes(build(CFG, DS41_NAMES)) == ["l1.engram", "l14.engram"]


@pytest.mark.parametrize("gone", [(1,), (14,), (1, 14)])
def test_a_missing_table_is_refused_by_name(gone):
    with pytest.raises(GraphError, match=rf"layers\.{gone[0]}\.engram\.table\.weight.*engram_layer_ids"):
        build(CFG, DS41_NAMES - tables(gone))


def test_unknown_tensor_names_are_not_judged():
    assert build(CFG).nodes


def test_a_config_without_engram_needs_no_table():
    cfg = {k: v for k, v in CFG.items() if k != "engram_layer_ids"}
    assert engram_nodes(build(cfg, DS41_NAMES - tables((1, 14)))) == []
