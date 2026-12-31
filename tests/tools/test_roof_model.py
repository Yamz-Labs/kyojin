import os
import sys
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import roof_model as R  # noqa: E402


def node(id, block, weights, **params):
    return NS(id=id, block=block, weights=weights, params=params)


def graph():
    return NS(nodes=[
        node("embed", "embed", {"table": "embed.weight"}),
        node("l0.q", "linear", {"weight": "layers.0.q.weight"}),
        node("l0.route", "moe_route", {"router": "layers.0.router.weight"}, top_k=2),
        node("l0.experts", "moe_experts", {"gate_up": "layers.0.experts.gate_up.weight"}),
        node("l0b.q", "linear", {"weight": "layers.0.q.weight"}),      # looped layer: second pass re-reads the same weight
        node("head", "lm_head", {"weight": "head.weight"}),
    ])


TENSORS = {
    "embed.weight": (1000 * 64 * 2, (1000, 64), "bf16", "embed"),
    "layers.0.q.weight": (64 * 64 * 2, (64, 64), "bf16", "q"),
    "layers.0.router.weight": (8 * 64 * 2, (8, 64), "bf16", "router"),
    "layers.0.experts.gate_up.weight": (8 * 128 * 32, (8, 128, 64), "u8", "gate_up.weight_packed"),
    "head.weight": (1000 * 64 * 2, (1000, 64), "bf16", "head"),
}


def test_plain_bytes_count_every_read_once_per_node():
    a = R.account(graph(), TENSORS, rows=1)
    want = 64 * 2 + 2 * 64 * 64 * 2 + 8 * 64 * 2 + 8 * 128 * 32 * 2 / 8 + 1000 * 64 * 2
    assert abs(a["weight_bytes"] - want) < 1e-6
    assert abs(a["expert_bytes"] - 8 * 128 * 32 / 4) < 1e-6
    assert a["missing"] == [] and a["flop_unknown_pack"] == []


def test_spec_round_reads_the_expert_union():
    a1 = R.account(graph(), TENSORS, rows=1)
    a4 = R.account(graph(), TENSORS, rows=4)
    union = 1 - (1 - 2 / 8) ** 4
    assert abs((a4["weight_bytes_round"] - a1["weight_bytes_round"]) - 8 * 128 * 32 * (union - 2 / 8)) < 1e-6


def test_flops_use_logical_elements_and_skip_embedding():
    a = R.account(graph(), TENSORS)
    want = 2 * (2 * 64 * 64 + 8 * 64 + 2 * 8 * 128 * 64 * 2 / 8 + 1000 * 64)
    assert abs(a["flop_weights"] - want) < 1e-6


def test_unknown_packing_is_flagged_not_guessed():
    t = dict(TENSORS)
    t["layers.0.experts.gate_up.weight"] = (8 * 128 * 8 * 4, (8, 128, 8), "u32", "gate_up.qweight")
    assert R.account(graph(), t)["flop_unknown_pack"] == ["layers.0.experts.gate_up.weight"]


def test_missing_weight_is_reported():
    t = dict(TENSORS)
    del t["head.weight"]
    t["head.weight"] = None
    assert R.account(graph(), t)["missing"] == ["head.weight"]


def test_pct_reports_above_100_as_is():
    assert R.pct(None, 10) is None and R.pct(5, 10) == 50.0 and R.pct(12, 10) == 120.0


def test_qc_kv_formats_match_the_packed_store():
    assert R.kv_elem_bytes("qc4") == R.kv_elem_bytes("tq4") == 0.5625
    assert R.kv_elem_bytes("qc8") == R.kv_elem_bytes("q8") == 1.0625
    assert R.kv_elem_bytes("bf16") == 2.0
