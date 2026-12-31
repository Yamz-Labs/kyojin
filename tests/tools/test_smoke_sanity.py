import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "tools"))
SMOKE = os.path.join(REPO, "tools", "smoke_matrix.sh")

from smoke_sanity import crash_kind, sanity_verdict  # noqa: E402


def _verdict_py() -> str:
    txt = open(SMOKE).read()
    start = txt.index("<<'PYEOF'\n") + len("<<'PYEOF'\n")
    return txt[start:txt.index("\nPYEOF", start)]


def _run(tmp_path, pf=1265.0, dec=32.0, passkey=True, sanity_text="13, 14, 15, 16,", srv_log=None):
    mdir = tmp_path / "ds41"
    (mdir / "mb").mkdir(parents=True)
    b8 = {"decode": {"tok_s": dec, "spread": 0.0}}
    if passkey is not None:
        b8["passkey"] = {"correct": passkey}
    if srv_log is None:
        (mdir / "mb" / "matrix_bench.json").write_text(json.dumps({
            "prefill_cold_8K": {"tok_s": pf, "spread": 0.0, "samples": [pf, pf]},
            "bands": {"8K": b8},
        }))
    else:
        (mdir / "srv_died.json").write_text(json.dumps({"srv_died": True, "srv_rc": 1, "phase": "bench"}))
        (mdir / "srv.log").write_text(srv_log)
    (mdir / "health.json").write_text(json.dumps({"row_tables": []}))
    if sanity_text is not None:
        (mdir / "sanity.json").write_text(json.dumps({"choices": [{"text": sanity_text}]}))
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"models": {"ds41": {"prefill_8K": 1266.9, "decode_8K": 31.7}}}))
    return subprocess.run(
        [sys.executable, "-c", _verdict_py(), str(tmp_path), "mac", "deadbeef", str(base), "", "0.02"],
        env=dict(os.environ, REPO_ROOT=REPO), capture_output=True, text=True,
    )


def test_sanity_verdict_unit():
    assert sanity_verdict(" 13, 14, 15, 16, 17")["ok"] is True
    assert sanity_verdict("\n13\n14\n15")["ok"] is True
    assert sanity_verdict(" the the the the")["ok"] is False
    assert sanity_verdict("")["ok"] is False
    assert sanity_verdict(" 13, 17, 99")["ok"] is False
    assert sanity_verdict(None, "timeout")["ok"] is None


def test_crash_kind_unit():
    neg = ["Traceback (most recent call last):", "ValueError: 'list' argument must have no negative elements"]
    assert crash_kind(neg) == "engine"
    assert crash_kind(["Killed", "ValueError: x"]) == "infra"
    assert crash_kind(["server stopped"]) == "unknown"


def test_clean_run_passes(tmp_path):
    r = _run(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE PASS" in r.stdout


def test_garbage_output_rejects_even_when_faster(tmp_path):
    # q35dec 23:10 signature: +54 % prefill, +27 % decode, garbage text.
    r = _run(tmp_path, pf=1951.0, dec=40.3, sanity_text=" ,,,, ;; the the")
    assert r.returncode == 1, r.stdout
    assert "ds41.sanity=FAIL" in r.stdout
    assert "SUSPECT" in r.stdout


def test_big_gain_with_sane_output_is_only_a_warning(tmp_path):
    r = _run(tmp_path, pf=1700.0)
    assert r.returncode == 0, r.stdout
    assert "SUSPECT" in r.stdout and "GATE PASS" in r.stdout


def test_engine_crash_rejects(tmp_path):
    log = ("Traceback (most recent call last):\n  File \"moe_prefill.py\", in _plan\n"
           "ValueError: 'list' argument must have no negative elements\n")
    r = _run(tmp_path, sanity_text=None, srv_log=log)
    assert r.returncode == 1, r.stdout
    assert "ds41.server_crashed" in r.stdout


def test_infra_death_stays_infra(tmp_path):
    r = _run(tmp_path, sanity_text=None, srv_log="Killed\n")
    assert r.returncode == 3, r.stdout
    assert "GATE REJECT" not in r.stdout


def test_missing_passkey_rejects(tmp_path):
    r = _run(tmp_path, passkey=None)
    assert r.returncode == 1, r.stdout
    assert "ds41.passkey=MISSING" in r.stdout


def test_garbage_in_pre_bench_probe_rejects(tmp_path):
    r = _run(tmp_path)
    (tmp_path / "ds41" / "sanity_pre.json").write_text(json.dumps({"choices": [{"text": " ,,,,"}]}))
    r = subprocess.run(r.args, env=dict(os.environ, REPO_ROOT=REPO), capture_output=True, text=True)
    assert r.returncode == 1, r.stdout
    assert "ds41.sanity=FAIL" in r.stdout


def test_probe_failing_on_baseline_too_is_infra_not_reject(tmp_path):
    r = _run(tmp_path, sanity_text=" Thirteen, fourteen")
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"models": {"ds41": {"prefill_8K": 1266.9, "decode_8K": 31.7,
                                                    "sanity": {"ok": False}}}}))
    r = subprocess.run(r.args, env=dict(os.environ, REPO_ROOT=REPO), capture_output=True, text=True)
    assert r.returncode == 3, r.stdout
    assert "sanity_probe_unsuitable" in r.stdout and "GATE REJECT" not in r.stdout
