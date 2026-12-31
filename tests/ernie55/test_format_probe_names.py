"""The fastpath format probe (weights/hc_hybrid_exl3.HcHybridFormatProbe) answers for the builder's generic names (DSpark stages mtp.{i}, experts
moe.experts.*) the same as for the family names (D1: the builder speaks the table's names, the family resolver translates)."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")

from kyojin_core.weights.hc_hybrid_exl3 import HcHybridFormatProbe  # noqa: E402
from tests.ernie55.hf_pack import write_pack  # noqa: E402


def test_probe_reads_generic_names_like_family_names(tmp_path):
    d = str(tmp_path)
    c = write_pack(d)
    p = HcHybridFormatProbe(d)
    nl = int(c["num_hidden_layers"])
    assert p.fmt_of("layers.1.moe.experts.gate.weight") == p.fmt_of("layers.1.moe.w1") == "exl3"
    assert p.fmt_of("mtp.0.moe.experts.down.weight") == p.fmt_of(f"layers.{nl}.moe.w2") == "exl3"
    assert p.fmt_of("layers.0.attn.q_a.weight") == "exl3" and p.fmt_of("mtp.0.attn.q_a.weight") == p.fmt_of(f"layers.{nl}.attn.q_a.weight") == "bf16"
