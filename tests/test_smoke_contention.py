import json, os, subprocess, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMOKE = os.path.join(REPO, "tools", "smoke_matrix.sh")


def _extract_verdict_py() -> str:
    txt = open(SMOKE).read()
    start = txt.index("<<'PYEOF'\n") + len("<<'PYEOF'\n")
    end = txt.index("\nPYEOF", start)
    return txt[start:end]


def _run_verdict(tmp_path, pf_val, cont_text=None):
    mdir = tmp_path / "fn" / "mb"
    mdir.mkdir(parents=True)
    (mdir / "matrix_bench.json").write_text(json.dumps({
        "prefill_cold_8K": {"tok_s": pf_val, "spread": 0.0, "samples": [pf_val, pf_val]},
        "bands": {"8K": {"decode": {"tok_s": 32.0, "spread": 0.0}, "passkey": {"correct": True}}},
    }))
    (tmp_path / "fn" / "health.json").write_text(json.dumps({"row_tables": []}))
    if cont_text is not None:
        (tmp_path / "fn" / "contention.log").write_text(cont_text)
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"models": {"fn": {"prefill_8K": 1266.9, "decode_8K": 31.7}}}))
    env = dict(os.environ, REPO_ROOT=REPO)
    return subprocess.run(
        [sys.executable, "-c", _extract_verdict_py(), str(tmp_path), "rocm-apu", "deadbeef", str(base), "", "0.02"],
        env=env, capture_output=True, text=True,
    )


def test_contention_marks_invalid_even_on_pass(tmp_path):
    r = _run_verdict(tmp_path, 1265.0, cont_text="CONTENTION rocm-apu/fn: rtx busy\n")
    assert r.returncode == 2
    assert "GATE INVALID" in r.stdout
    assert "fn.contention" in r.stdout


def test_contention_marks_invalid_on_dip(tmp_path):
    r = _run_verdict(tmp_path, 1035.5, cont_text="CONTENTION rocm-apu/fn: rtx busy\n")
    assert r.returncode == 2
    assert "GATE INVALID" in r.stdout
    assert "GATE REJECT" not in r.stdout


def test_clean_run_passes(tmp_path):
    r = _run_verdict(tmp_path, 1263.5, cont_text=None)
    assert r.returncode == 0
    assert "GATE PASS" in r.stdout


def test_run_entry_clears_stale_contention_log_without_lock(tmp_path):
    """mac gates run smoke_matrix --no-lock (USE_LOCK=0) under the gate's own lock: a contention.log left by a previous
    attempt in a reused OUT_DIR must be cleared before the new attempt (12-13 08:55: clean run stayed INVALID)."""
    import subprocess
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "tools" / "smoke_matrix.sh").read_text()
    fn = src[src.index("run_entry() {"):]
    fn = fn[:fn.index("\n}\n") + 3]
    (tmp_path / "hy4").mkdir()
    stale = tmp_path / "hy4" / "contention.log"
    stale.write_text("[smoke] CONTENTION mac/hy4 during run (try 1): 7004 pytest\n")
    script = fn + 'run_one_model() { :; }\nUSE_LOCK=0 MACHINE=mac OUT_DIR="$1" run_entry hy4 /models/x 0\n'
    subprocess.run(["bash", "-c", script, "x", str(tmp_path)], check=True)
    assert not stale.exists()
