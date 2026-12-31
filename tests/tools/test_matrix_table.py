"""F21 tools/matrix_table.py + tools/bench.sh: the V1 targets Markdown is read row by row (context lists, ranges, value parentheticals,
short model names, '@8K' contexts, 'spec depth N decode' = served decode, context-free spec kinds), irregular rows are listed and never
guessed, the target is the max over the sources; a matrix_bench report becomes rows with V2, V1, ratio, gate and SHA (GREEN only at
>= 1.00 with a valid cell, INVALID without the engine identity, RED on a wrong passkey); bench.sh prints the V1-style Markdown block."""
import json
import os
import subprocess
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import bench as B                                                       # noqa: E402
import matrix_table as MT                                               # noqa: E402

TARGETS = """# targets
## Strix Halo (gfx1151, 128 GB)
| Model | Cell | V1 public | Source | V2 now | Ratio |
|---|---|---|---|---|---|
| Alpha-9B EXL3 | prefill 8K / 32K | 600 / 500 | bench l.1 | ? | ? |
| Alpha | decode 8K / 32K | 30.0 / 28.5 | bench l.2 | ? | ? |
| Alpha | spec prose / code | 27.4 / 36.8 | bench l.3 | ? | ? |
| Alpha | spec decode 4K / 16K (1.9.1) | 23.3 / 24.2 (tau 2.7) | readme | ? | ? |
| Alpha | users / sampling | 1 request at a time | readme | ? | ? |
| Beta (beta_exp) | decode @8K / @128K | 62 / 48-49 | mac l.9 | ? | ? |
| beta_exp | prefill 8K | ~7000 | mac l.10 | ? | ? |
| Alpha | decode 8K | 31.5 | same-harness V1 | ? | ? |
| Alpha | decode 32K | 27.0 | old best | ? | ? |
## Mac Studio
| Model | Cell | V1 public | Source | V2 now | Ratio |
|---|---|---|---|---|---|
| Alpha-9B EXL3 | spec depth 3 decode 8K | 61.3 | mac | ? | ? |
| Alpha | prefill 8K / decode 8K (no draft) | 1600 / 41 | mac | ? | ? |
"""


def report(**over):
    rep = {"schema": "matrix_bench/1", "model": "alpha", "model_label": "Alpha-9B EXL3", "machine": "Strix", "engine": "core",
           "identity": {"engine": "kyojin_core", "engine_sha": "abcd1234", "engine_backend": "TorchRocm"}, "date": "2026-11-30T15:00:00",
           "tag": "t1", "max_ctx": 32768, "cache": "prefix",
           "bands": {"1K": {"decode": {"tok_s": 40.0}, "prefill": {"tok_s": 300.0}},
                     "8K": {"decode": {"tok_s": 33.0}, "prefill": {"tok_s": 450.0}, "users": {"users": 4, "agg_wall_tok_s": 90.0}},
                     "32K": {"decode": {"tok_s": 20.0}, "prefill": {"tok_s": 510.0}, "passkey": {"correct": True}}},
           "prefill_cold_8K": {"tok_s": 660.0}, "spec_cell": {"prose": {"8K": {"tok_s": 26.5}}, "code": {"8K": {"tok_s": 40.0}}}}
    rep.update(over)
    return rep


def test_parse_targets():
    t, unparsed = MT.parse_targets(TARGETS)
    S, M = "Strix Halo (gfx1151, 128 GB)", "Mac Studio"
    assert t[(S, "Alpha-9B EXL3", "prefill", "8K")] == (600.0, "bench l.1")
    assert t[(S, "Alpha-9B EXL3", "decode", "8K")][0] == 31.5                       # max over the sources (public 30.0, same-harness 31.5)
    assert t[(S, "Alpha-9B EXL3", "decode", "32K")] == (28.5, "bench l.2")          # a later, lower source does not lower the target
    assert t[(S, "Alpha-9B EXL3", "spec prose", None)][0] == 27.4 and t[(S, "Alpha-9B EXL3", "spec code", None)][0] == 36.8
    assert t[(S, "Alpha-9B EXL3", "decode", "16K")][0] == 24.2                       # 'spec decode' = served decode; '(tau ..)' dropped
    assert t[(S, "Beta (beta_exp)", "decode", "128K")][0] == 49.0                    # '@128K', range -> upper end
    assert t[(S, "Beta (beta_exp)", "prefill", "8K")][0] == 7000.0                   # short name in parentheses, '~7000'
    assert t[(M, "Alpha-9B EXL3", "decode", "8K")][0] == 61.3                         # 'spec depth 3 decode'
    assert {(m, c) for _, m, c in unparsed} == {("Alpha-9B EXL3", "users / sampling"), ("Alpha-9B EXL3", "prefill 8K / decode 8K (no draft)")}


def rows_by(rows):
    return {(r["metric"], r["ctx"]): r for r in rows}


def test_rows_ratio_gate_sha():
    t, _ = MT.parse_targets(TARGETS)
    r = rows_by(MT.rows_for(report(), t))
    assert r[("decode", "8K")]["v1"] == 31.5 and r[("decode", "8K")]["ratio"] == round(33.0 / 31.5, 3) and r[("decode", "8K")]["gate"] == "GREEN"
    assert r[("decode", "32K")]["gate"] == "RED" and r[("decode", "32K")]["ratio"] == round(20.0 / 28.5, 3)
    assert r[("prefill", "8K")]["v2"] == 660.0 and r[("prefill", "8K")]["gate"] == "GREEN"          # the cold 8K, not the warm band
    assert r[("prefill", "32K")]["ratio"] == round(510 / 500, 3)
    assert r[("spec prose", "8K")]["v1"] == 27.4 and r[("spec code", "8K")]["gate"] == "GREEN"
    assert r[("spec prose", "8K")]["ratio"] == round(26.5 / 27.4, 3) and r[("spec prose", "8K")]["gate"] == "RED"     # 0.97 is not green
    assert r[("decode", "1K")]["gate"] == "?" and r[("users wall 4u", "8K")]["gate"] == "?"
    assert all(x["sha"] == "abcd1234" for x in r.values())
    md = MT.markdown(list(r.values()))
    assert "| Alpha-9B EXL3 | Strix | decode | served | 8K | 33.00 | 31.50 | 1.05 | **GREEN** | abcd1234 |" in md


def test_machine_and_model_must_match():
    t, _ = MT.parse_targets(TARGETS)
    assert all(r["v1"] is None for r in MT.rows_for(report(machine="Mac Studio"), t) if r["metric"] == "prefill")
    other = MT.rows_for(report(model_label="Alpha"), t)
    assert all(r["v1"] is None for r in other)                                       # no fuzzy match
    forced = rows_by(MT.rows_for(report(model_label="alpha-run"), t, want_model="Alpha-9B EXL3", want_machine="Strix Halo"))
    assert forced[("decode", "8K")]["v1"] == 31.5


def test_invalid_identity_and_wrong_passkey():
    t, _ = MT.parse_targets(TARGETS)
    bad = MT.rows_for(report(identity={"engine": "kyojin_core", "engine_sha": "?", "engine_backend": "x"}), t)
    assert {r["gate"] for r in bad} == {"INVALID"} and "engine_sha" in bad[0]["why"]
    rep = report()
    rep["bands"]["32K"]["passkey"]["correct"] = False
    assert rows_by(MT.rows_for(rep, t))[("decode", "8K")]["gate"] == "RED"
    rep = report()
    rep["bands"]["32K"]["passkey"] = {"api": "chat", "correct": False, "answer": "", "completion_tokens": None, "tok_s": None, "status": "ABORTED"}
    row = rows_by(MT.rows_for(rep, t))[("decode", "8K")]
    assert row["gate"] == "INVALID" and "passkey aborted" in row["why"]
    rep = report()
    rep["bands"]["32K"]["passkey"] = {"api": "raw", "correct": False, "answer": "", "error": "transport error: [Errno 61] Connection refused", "tok_s": None}
    row = rows_by(MT.rows_for(rep, t))[("decode", "8K")]
    assert row["gate"] == "INVALID" and "passkey aborted" in row["why"]
    rep = report()
    rep["bands"]["8K"]["decode"] = {"tok_s": None, "invalid": "buffered stream"}
    assert rows_by(MT.rows_for(rep, t))[("decode", "8K")]["gate"] == "INVALID"


def test_cli_and_targets_json(tmp_path, capsys):
    (tmp_path / "t.md").write_text(TARGETS)
    (tmp_path / "r.json").write_text(json.dumps(report()))
    (tmp_path / "x.json").write_text(json.dumps([{"model": "Alpha-9B EXL3", "machine": "Strix Halo (gfx1151, 128 GB)", "metric": "decode", "ctx": "1K", "v1": 50}]))
    assert MT.main([str(tmp_path / "r.json"), "--targets", str(tmp_path / "t.md"), "--targets-json", str(tmp_path / "x.json"),
                    "--json", str(tmp_path / "rows.json"), "--unparsed"]) == 0
    out = capsys.readouterr().out
    assert "| decode | served | 1K | 40.00 | 50.00 | 0.80 | RED |" in out and "users / sampling" in out
    assert len(json.load(open(tmp_path / "rows.json"))) == 9


def test_bench_block_from_a_report(tmp_path, capsys, monkeypatch):
    (tmp_path / "t.md").write_text(TARGETS)
    (tmp_path / "r.json").write_text(json.dumps(report()))
    monkeypatch.setattr(B, "get_json", lambda url, timeout=30: {"native": True} if url.endswith("/health") else {})
    assert B.main(["--report", str(tmp_path / "r.json"), "--targets", str(tmp_path / "t.md"), "--json"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("### Kyojin benchmark") and "kyojin_core abcd1234 backend=TorchRocm native=True" in out
    assert "**GREEN**" in out and "```json" in out and json.loads(out.split("```json")[1].split("```")[0])["identity"]["engine_sha"] == "abcd1234"
    import socket
    assert socket.gethostname() not in out                                           # a public report never carries the host name


def test_bench_runs_matrix_bench_with_the_v1_flags(tmp_path, monkeypatch, capsys):
    seen = {}

    real = subprocess.run

    def fake_run(cmd, *a, **kw):
        if "run" not in cmd or not any(str(x).endswith("matrix_bench.py") for x in cmd):
            return real(cmd, *a, **kw)
        seen["cmd"] = cmd
        out = cmd[cmd.index("--out") + 1]
        json.dump(report(), open(os.path.join(out, "matrix_bench.json"), "w"))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(B.subprocess, "run", fake_run)
    monkeypatch.setattr(B, "get_json", lambda url, timeout=30: {"data": [{"id": "alpha"}]} if url.endswith("/models") else {})
    assert B.main(["--base", "http://127.0.0.1:9/v1", "--reps", "2", "--max-ctx", "16384", "--out", str(tmp_path)]) == 0
    c = seen["cmd"]
    assert c[c.index("--model") + 1] == "alpha" and c[c.index("--reps") + 1] == "2" and c[c.index("--max-ctx") + 1] == "16384"
    assert c[c.index("--base-url") + 1] == "http://127.0.0.1:9/v1"
    with pytest.raises(SystemExit, match="--corpus-dir"):
        B.main(["--corpus", "x.txt"])


def test_bench_sh_is_the_v1_entry_point():
    sh = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "bench.sh")
    assert subprocess.run(["bash", "-n", sh]).returncode == 0
    assert os.access(sh, os.X_OK) and 'bench.py" "$@"' in open(sh).read()


MODES = """## Strix Halo
| Model | Cell | V1 public | Source |
|---|---|---|---|
| Alpha | decode 8K / 32K | 30.0 / 28.5 | served |
| Alpha | plain decode 8K | 25.0 | plain row |
| Alpha | decode 32K (no draft) | 22.0 | plain note |
| Gamma | plain decode 8K | 10.0 | plain only |
"""


def test_mode_column_matches_spec_with_served_and_plain_with_spec_off():
    t, unparsed = MT.parse_targets(MODES)
    S = "Strix Halo"
    assert not unparsed
    assert t[(S, "Alpha", "decode", "8K")][0] == 30.0 and t[(S, "Alpha", "plain decode", "8K")][0] == 25.0
    assert t[(S, "Alpha", "plain decode", "32K")][0] == 22.0 and t[(S, "Alpha", "decode", "32K")][0] == 28.5   # the note does not lower the served target
    rep = report(model_label="Alpha", arms={"base": {}, "spec_off": {"8K": {"tok_s_mean": 26.0, "reps": 3}, "flags": {"KYOJIN_SPEC": "0"}}})
    rep["bands"]["32K"]["decode"]["spec"] = {"draft_n": 0}
    rows = {(r["metric"], r["mode"], r["ctx"]): r for r in MT.rows_for(rep, t)}
    assert rows[("decode", "served", "8K")]["v1"] == 30.0 and rows[("decode", "served", "8K")]["gate"] == "GREEN"       # 33 vs the served 30, never the plain 25
    assert rows[("decode", "plain", "8K")]["v2"] == 26.0 and rows[("decode", "plain", "8K")]["v1"] == 25.0               # the spec_off arm vs the plain row
    assert rows[("decode", "plain", "32K")]["v2"] == 20.0 and rows[("decode", "plain", "32K")]["v1"] == 22.0             # zero drafts reported = plain
    assert rows[("decode", "served", "32K")]["v1"] == 28.5
    assert ("decode", "plain", "flags") not in rows
    md = MT.markdown(MT.rows_for(rep, t))
    assert "| Metric | Mode |" in md and "| decode | plain | 8K | 26.00 | 25.00 |" in md


def test_a_target_in_the_other_mode_is_unmatched_not_compared():
    t, _ = MT.parse_targets(MODES)
    rows = MT.rows_for(report(model_label="Gamma"), t)
    d8 = {(r["metric"], r["mode"], r["ctx"]): r for r in rows}[("decode", "served", "8K")]
    assert d8["v1"] is None and d8["gate"] == "?" and "the V1 target is plain" in d8["why"]
