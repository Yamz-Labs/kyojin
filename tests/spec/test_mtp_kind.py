"""pack_mtp_kind: the MTP head class is decided by the head's own tensors, never by the model_type."""
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402

GQA = {"mtp.fc.weight", "mtp.layers.0.attn.q.weight"}
HC = {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight"}
MLA = {"layers.4.mtp.eh_proj.weight", "layers.4.attn.kv_a.weight"}


def graph(model_type, n_layers=4, text=False):
    cfg = {"num_hidden_layers": n_layers}
    return SimpleNamespace(model_type=model_type, config={"text_config": cfg} if text else cfg)


def W(names):
    return lambda n: 1 if n in names else None


@pytest.mark.parametrize("mt", ["", "x", "qwen3_5", "qwen4_exp", "glm5_next"])
@pytest.mark.parametrize("names,want", [(GQA, ("gqa", None)), (HC, ("hc_qsa_moe", None)), (MLA, ("mla_moe", 4)), (set(), None)])
def test_kind_from_tensors_whatever_the_model_type(mt, names, want):
    assert QM.pack_mtp_kind(graph(mt), W(names)) == want


def test_first_match_order_and_partial_heads():
    assert QM.pack_mtp_kind(graph(""), W(GQA | HC | MLA)) == ("gqa", None)
    assert QM.pack_mtp_kind(graph(""), W(HC | MLA)) == ("hc_qsa_moe", None)
    assert QM.pack_mtp_kind(graph(""), W({"mtp.fc.weight"})) is None                     # no GQA block at mtp.layers.0
    assert QM.pack_mtp_kind(graph(""), W({"layers.4.mtp.eh_proj.weight"})) is None      # nextn layer without an MLA kv_a
    assert QM.pack_mtp_kind(graph("", n_layers=3), W(MLA)) is None                     # the nextn layer sits at num_hidden_layers
    assert QM.pack_mtp_kind(graph("", text=True), W(MLA)) == ("mla_moe", 4)            # text_config of a VLM pack


def test_tap_per_kind():
    assert (QM.mtp_tap("gqa"), QM.mtp_tap("hc_qsa_moe"), QM.mtp_tap("mla_moe")) == (QM.TAP, "xr", QM.TAP)
