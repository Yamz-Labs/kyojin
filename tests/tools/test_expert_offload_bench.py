# SPDX-License-Identifier: MIT
"""tools/expert_offload_bench.py: replay hit-rate curve is monotone in the budget; full budget = only cold misses; ssd runs on a temp dir."""
import importlib.util
import os

spec = importlib.util.spec_from_file_location("eob", os.path.join(os.path.dirname(__file__), "..", "..", "tools", "expert_offload_bench.py"))
eob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eob)


def test_replay_monotone_and_full_budget():
    ids = eob.synthetic(3, 200, 4, 32, 1.1)
    rows = eob.replay(ids, 32, [0.25, 0.5, 0.9, 1.0])
    hr = [r["hit_rate"] for r in rows]
    assert hr == sorted(hr) and hr[0] < hr[-1]
    assert rows[-1]["misses_per_token_layer"] <= 32 / 200 + 1e-9            # at most one cold miss per expert per layer


def test_ssd_bench(tmp_path):
    res = eob.ssd(str(tmp_path), 0.0625, 64, [1, 2])
    assert [r["threads"] for r in res] == [1, 2] and all(r["gb_per_s"] > 0 for r in res)
    assert not (tmp_path / "ssd_bench.bin").exists()
