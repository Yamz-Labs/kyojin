# SPDX-License-Identifier: MIT
"""tools/dspark_draft_bench.py smoke: a tiny mtp_config on CPU, every op row present with its bytes and floor"""
import json

import pytest

pytest.importorskip("torch")


def test_bench_rows(tmp_path):
    from tools import dspark_draft_bench as DB
    cfg = {"vocab_size": 512, "mtp_config": {"hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4, "num_key_value_heads": 2,
                                             "head_dim": 8, "intermediate_size": 48, "markov_rank": 8, "block_size": 6, "sliding_window_size": 16,
                                             "local_layer_ids": [0, 2], "target_layer_ids": [1, 2]}}
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    out = DB.main(["--config", str(p), "--ctx", "8,40", "--depth", "3", "--reps", "2", "--device", "cpu", "--bw", "100", "--json", str(tmp_path / "o.json")])
    ops = {(r["op"], r["ctx"]) for r in out["rows"]}
    assert {(o, c) for o in ("block", "head_rows", "M_gemv", "rnn_gemv", "chain_step", "draft") for c in (8, 40)} <= ops
    assert all(r["ms"] > 0 and r["mb"] >= 0 and r["floor_ms"] >= 0 for r in out["rows"])
    assert json.loads((tmp_path / "o.json").read_text())["depth"] == 3
