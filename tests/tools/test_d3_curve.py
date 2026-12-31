"""d3_curve against the matrix_bench in-process mock (prefix cache, SSE): ladder, per-chunk prefill, adaptive reps, roofline, golden slot."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import d3_curve as d3  # noqa: E402
import test_matrix_bench as tm  # noqa: E402

mock, simulated_time = tm.mock, tm.simulated_time  # fixtures


def run_args(m, tmp_path, *extra):
    return ["run", "--base-url", m.url, "--model", "mock", "--out", str(tmp_path), "--max-ctx", "20000", "--ctxs", "2K,8K,max", "--chunk", "4096",
            "--decode-tokens", "16", "--passkey-tokens", "64", *extra]


def test_ladder_chunks_and_passkey(mock, tmp_path):
    assert d3.main(run_args(mock, tmp_path)) == 0
    rep = json.load(open(tmp_path / "d3_curve.json"))
    assert rep["schema"] == d3.SCHEMA and rep["rungs"][:2] == ["2K", "8K"] and len(rep["rungs"]) == 3
    top = rep["cells"][rep["rungs"][-1]]
    assert top["passkey"]["correct"] and top["decode"]["value"] and top["decode"]["reps"] >= 2
    ch = rep["prefill_chunks"]
    assert all(c["new_tokens"] and c["tok_s"] for c in ch) and not any("flag" in c for c in ch)       # delta prefill: only new tokens each time
    assert max(c["new_tokens"] for c in ch) <= 4096 + 400                                                # no chunk bigger than --chunk (+ unit rounding)
    assert sum(c["new_tokens"] for c in ch) < 1.15 * rep["cells"][rep["rungs"][-1]]["prompt_tokens"]    # the total prefill work is the max ctx once


def test_several_users_at_every_rung_read_nothing_again(mock, tmp_path):
    assert d3.main(run_args(mock, tmp_path, "--users", "3")) == 0
    rep = json.load(open(tmp_path / "d3_curve.json"))
    for lb in rep["rungs"]:
        c = rep["cells"][lb]
        assert c["users"]["users_ok"] == 3 and c["users"]["agg_wall_tok_s"] > 0 and min(c["users"]["cached_tokens"]) >= 0.9 * c["prompt_tokens"]
    assert "3u " in d3.render(rep)


def test_no_cache_server_flags_every_chunk(tmp_path):
    m = tm.Mock(cache=False)
    try:
        assert d3.main(run_args(m, tmp_path)) == 0
        assert any("flag" in c for c in json.load(open(tmp_path / "d3_curve.json"))["prefill_chunks"])
    finally:
        m.stop()


def test_adaptive_reps_stop_early_and_flag_unstable():
    xs = iter([100.0, 100.5, 99.8, 100.2])
    r = d3.adaptive_median(lambda: next(xs), 0.02)
    assert r["stable"] and r["reps"] == 2
    ys = iter([100, 150, 60, 140, 70, 160, 50, 120])
    r = d3.adaptive_median(lambda: next(ys), 0.02, max_reps=8)
    assert not r["stable"] and r["reps"] == 8
    calls = [0]
    def always_none():
        calls[0] += 1
        return None
    r = d3.adaptive_median(always_none, 0.02, max_reps=8)
    assert r["value"] is None and r["reps"] == 0 and not r["stable"] and calls[0] == 2


def test_roofline_ceiling_per_ctx(mock, tmp_path):
    assert d3.main(run_args(mock, tmp_path, "--ceiling-gbps", "200", "--weights-gb", "2", "--kv-bytes-per-token", "10000")) == 0
    rep = json.load(open(tmp_path / "d3_curve.json"))
    c2k = rep["cells"]["2K"]["decode"]
    assert c2k["ceiling_tok_s"] == round(200e9 / (2e9 + 10000 * c2k["ctx"]), 2) and c2k["pct_of_ceiling"] > 0
    assert rep["cells"]["2K"]["decode"]["ceiling_tok_s"] > rep["cells"][rep["rungs"][-1]]["decode"]["ceiling_tok_s"]    # KV grows: the ceiling falls


def test_golden_save_then_restore_skips_prefill(mock, tmp_path, monkeypatch):
    files = {}

    class FakeSlots:
        def __init__(self, c):
            pass

        def call(self, action, filename=""):
            if action == "save":
                files[filename] = 1
                return {"n_saved": 99, "n_written": 5, "timings": {"save_ms": 1.0}}
            if filename not in files:
                raise RuntimeError("slot restore HTTP 400: no slot file")
            return {"n_restored": 99}

    monkeypatch.setattr(d3, "Slots", FakeSlots)
    meta = tmp_path / "meta"
    assert d3.main(run_args(mock, tmp_path / "a", "--golden-dir", "x", "--golden-meta", str(meta))) == 0
    a = json.load(open(tmp_path / "a" / "d3_curve.json"))
    assert a["golden_saved"]["filename"].startswith("golden_") and len(list(meta.iterdir())) == 1
    n_req = len(mock.requests)
    assert d3.main(run_args(mock, tmp_path / "b", "--use-golden", "--golden-meta", str(meta))) == 0
    b = json.load(open(tmp_path / "b" / "d3_curve.json"))
    assert b["golden_restored"] and b["prefill_chunks"] == [] and list(b["cells"]) == [a["rungs"][-1]]
    assert b["cells"][a["rungs"][-1]]["passkey"]["correct"]
    assert len(mock.requests) - n_req < 40                                                              # no ladder re-run
    for f in list(meta.iterdir()):                                                                       # another max ctx = another key = not used
        m = json.loads(f.read_text())
        m["max_ctx"] = 1
        f.write_text(json.dumps(m))
    assert d3.main(run_args(mock, tmp_path / "c", "--use-golden", "--golden-meta", str(meta))) == 0
    assert json.load(open(tmp_path / "c" / "d3_curve.json"))["golden_restored"] is None


def test_family_port_refused(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        d3.main(["run", "--base-url", "http://127.0.0.1:8200/v1", "--model", "m", "--out", str(tmp_path), "--max-ctx", "9000"])
