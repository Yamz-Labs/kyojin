"""Tests for gate speed-up rules without lowering the bar:
(1) INVALID by spread re-runs ONLY the spread-failed model leg (max 2x, taking the passing run), never full-machine -AR.
(2) Diff-scoped gating: single-backend diffs gate only that backend; common/graph/server/tools still gate all.
(3) Decode legs default to 5 reps, dropping max+min and checking spread on the remaining 3 (same 3% rule).
"""
import json
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GQ = REPO / "tools" / "gate_queue.sh"
SM = REPO / "tools" / "smoke_matrix.sh"


def _extract_fn(src: str, name: str) -> str:
    m = re.search(rf"^{name}\(\) \{{.*?^\}}", src, re.S | re.M)
    assert m, f"function {name} not found"
    return m.group(0)


def test_spread_invalid_models_parser():
    fn = _extract_fn(GQ.read_text(), "spread_invalid_models")

    def parse(rep: str) -> str:
        script = f'set -uo pipefail\n{fn}\nspread_invalid_models "$REP"\n'
        return subprocess.run(
            ["bash", "-c", script],
            env=dict(os.environ, REP=rep),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    assert parse("GATE INVALID: q35.decode_8K_spread=13.5%>3.0%") == "q35"
    assert parse("foo\nGATE INVALID: q35.prefill_8K_spread=10.4%>3.0%; q35.decode_8K_spread=13.5%>3.0%\n") == "q35"
    assert parse("GATE INVALID: q35.decode_8K_spread=5.1%>3.0%; hy4.prefill_8K_spread=4.2%>3.0%") == "q35,hy4"
    # Non-spread or baseline invalid must NOT be classified as candidate spread-only
    assert parse("GATE INVALID: baseline:hy4.prefill_8K_spread=30.8%>3.0%") == ""
    assert parse("GATE INVALID: q35.decode_8K_spread=5.1%>3.0%; q35.contention") == ""
    assert parse("GATE INVALID: fn.nv_throttle=hw_thermal(hits=3)") == ""
    assert parse("GATE INVALID: hy4.prefill_8K 2193.6->1455.3 (-33.7%, mac_pageins=2521)") == ""
    assert parse("GATE PASS") == ""


def test_gate_queue_spread_retry_only_failed_model_max_2x_no_full_ar(tmp_path):
    """INVALID by spread re-runs ONLY that model (max 2x), takes the passing run, and never queues full-machine -AR."""
    src = GQ.read_text()
    fns = "\n".join([
        _extract_fn(src, n)
        for n in ("say", "cells", "spread_invalid_models", "retry_once", "machines_for_sha", "machine_in_scope", "process")
    ])

    def _run_case(name: str, outcomes: list[tuple[int, str]]):
        q = tmp_path / name / "q"
        (q / "mac").mkdir(parents=True)
        log = tmp_path / name / "LOG.md"
        log.write_text("")
        bl = q / "baseline" / "mac_11111111_fast.json"
        bl.parent.mkdir(parents=True, exist_ok=True)
        bl.write_text("{}")
        f = q / "mac" / "1000_t24_abcdef12"
        f.write_text("")
        calls_file = tmp_path / name / "calls.log"
        idx_file = tmp_path / name / "idx.txt"
        idx_file.write_text("0")
        outcomes_json = tmp_path / name / "outcomes.json"
        outcomes_json.write_text(json.dumps(outcomes))
        script = f"""
set -uo pipefail
Q={str(q)!r}
LOG={str(log)!r}
TRUNK=origin/feat/v2-core
HERE={str(REPO)!r}
GATE_SCOPE=0
on() {{ bash -c "$2"; }}
out_of() {{ echo "$Q/$2"; }}
dpm_set() {{ :; }}
generic_guard() {{ return 0; }}
prepare() {{ return 0; }}
reuse_base() {{ echo "11111111"; }}
git() {{
  case "$*" in
    *rev-parse*--short=8*) echo "11111111" ;;
    *merge-base*) echo "1111111111111111" ;;
    *) return 0 ;;
  esac
}}
smoke() {{
  echo "models=${{GATE_MODELS:-ALL}} attempt=${{SMOKE_ATTEMPT:-1}} args=$3" >> {str(calls_file)!r}
  python3 - {str(idx_file)!r} {str(outcomes_json)!r} <<'PY'
import json, sys
i = int(open(sys.argv[1]).read().strip())
outs = json.load(open(sys.argv[2]))
rc, msg = outs[min(i, len(outs) - 1)]
open(sys.argv[1], "w").write(str(i + 1))
print(msg)
sys.exit(rc)
PY
}}
{fns}
process mac {str(f)!r}
"""
        subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True)
        calls = calls_file.read_text().splitlines()
        log_txt = log.read_text()
        ar_files = [p.name for p in (q / "mac").iterdir() if p.is_file()]
        return calls, log_txt, ar_files

    # Case 1: q35 spread invalid on initial pass -> retry 1 runs ONLY q35 and passes -> PASS, no -AR
    calls, log_txt, ar = _run_case("pass_on_try1", [
        (2, "GATE INVALID: q35.decode_8K_spread=13.5%>3.0%"),
        (0, "ds41 3000 3000 +0.0% -2.0% | 50.0 50.0 +0.0% -2.0% | OK | PASS\nq35 5400 5400 +0.0% -2.0% | 84.5 84.0 +0.6% -2.0% | OK | PASS\nGATE PASS"),
    ])
    assert len(calls) == 2, calls
    assert calls[0].startswith("models=ALL ")
    assert calls[1].startswith("models=q35 attempt=2 ")
    assert "PASS vs trunk" in log_txt and "auto-retry" not in log_txt
    assert ar == []

    # Case 2: q35 fails spread on all tries -> stops after max 2x retries on ONLY q35, NEVER queues full-machine -AR
    calls, log_txt, ar = _run_case("still_invalid_max2", [
        (2, "GATE INVALID: q35.decode_8K_spread=13.5%>3.0%"),
        (2, "GATE INVALID: q35.decode_8K_spread=9.1%>3.0%"),
        (2, "GATE INVALID: q35.decode_8K_spread=7.4%>3.0%"),
    ])
    assert len(calls) == 3, calls
    assert calls[0].startswith("models=ALL ")
    assert calls[1].startswith("models=q35 attempt=2 ")
    assert calls[2].startswith("models=q35 attempt=3 ")
    assert "INVALID vs trunk" in log_txt and "auto-retry" not in log_txt
    assert ar == []

    # Case 3: non-spread INVALID (contention) still queues -AR as before
    calls, log_txt, ar = _run_case("contention_ar", [
        (2, "GATE INVALID: q35.contention"),
    ])
    assert len(calls) == 1, calls
    assert "auto-retry queued" in log_txt and len(ar) == 1 and "-AR_" in ar[0]


def test_machines_for_sha_single_backend_vs_common_tools(tmp_path):
    """Single-backend diffs gate only that backend; common/graph/server/tools gate all."""
    repo = tmp_path / "repo"
    repo.mkdir()
    g = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()
    g("init", "-q")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    base = g("rev-parse", "HEAD")

    src = GQ.read_text()
    fns = _extract_fn(src, "machines_for_sha") + "\n" + _extract_fn(src, "machine_in_scope")

    def scope_for(paths: list[str]) -> str:
        g("checkout", "-q", "--detach", base)
        for rel in paths:
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x\n")
            g("add", rel)
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
        sha = g("rev-parse", "HEAD")
        script = f'set -uo pipefail\nHERE={str(repo)!r}\nTRUNK={base!r}\n{fns}\nmachines_for_sha {sha!r}\n'
        return subprocess.run(["bash", "-c", script], check=True, capture_output=True, text=True).stdout.strip()

    _rocm_b = "strix" + "b"
    assert scope_for(["kyojin_core/ext/mlx/exl3_linear.py"]) == "mac"
    assert scope_for(["kyojin_core/backends/cuda/backend.py"]) == "rtx"
    assert scope_for(["kyojin_core/backends/rocm/backend.py", "kyojin_core/ext/csrc/hip/foo.hip"]) == _rocm_b
    assert scope_for(["kyojin_core/ext/csrc/exl3_dec.cu"]) == f"rtx {_rocm_b}"
    assert scope_for(["kyojin_core/backends/torch_serve.py"]) == f"rtx {_rocm_b}"
    assert scope_for(["tools/gate_queue.sh"]) == f"mac rtx {_rocm_b}"
    assert scope_for(["kyojin_core/graph/ir.py"]) == f"mac rtx {_rocm_b}"
    assert scope_for(["kyojin_core/server/mlx_server.py"]) == f"mac rtx {_rocm_b}"
    assert scope_for(["kyojin_core/spec/policy.py"]) == f"mac rtx {_rocm_b}"
    assert scope_for(["docs/README.md", "tests/test_foo.py"]) == ""


def test_smoke_matrix_5_decode_reps_trimmed_spread_in_pychk_and_pyeof(tmp_path):
    """5 decode reps drop max+min and check spread <= 3% on the remaining 3 in BOTH PYCHK and PYEOF."""
    sm = SM.read_text()
    assert 'dec_reps="${SMOKE_DECODE_REPS:-5}"' in sm
    assert '--decode-reps "$dec_reps"' in sm
    py_chk = sm.split("<<'PYCHK'\n", 1)[1].split("\nPYCHK", 1)[0]
    py_eof = sm.split("<<'PYEOF'\n", 1)[1].rsplit("\nPYEOF", 1)[0]

    def _run_both(tag: str, samples: list[float], raw_spread: float, abab_only: bool = False):
        out = tmp_path / tag
        m = out / "q35"
        (m / "mb").mkdir(parents=True)
        (m / "mb" / "matrix_bench.json").write_text(json.dumps({
            "prefill_cold_8K": {"tok_s": 5400.0, "spread": 0.005, "samples": [5380.0, 5420.0]},
            "bands": {"8K": {"decode": {"tok_s": 84.8, "spread": raw_spread, "samples": samples}, "passkey": {"correct": True}}},
        }))
        bp = tmp_path / f"{tag}_base.json"
        base_entry = {"prefill_8K": 5400.0, "prefill_8K_spread": 0.005, "decode_8K": 84.5, "decode_8K_spread": 0.008}
        if abab_only:
            base_entry["abab_only"] = True
        bp.write_text(json.dumps({"models": {"q35": base_entry}}))
        env = dict(os.environ, REPO_ROOT=str(REPO), MACHINE="mac", SMOKE_MAX_SPREAD="0.03")
        chk = subprocess.run(["python3", "-c", py_chk, str(out), str(bp), "0.02"], env=env, capture_output=True, text=True, check=True).stdout.strip()
        eof = subprocess.run(["python3", "-c", py_eof, str(out), "mac", "deadbeef", str(bp), "", "0.02"], env=env, capture_output=True, text=True)
        return chk, eof

    # 1 outlier in 5 reps: remaining 3 = [84.33, 84.80, 84.90] -> spread 0.67% <= 3% -> PASS & no retry!
    chk, eof = _run_both("one_outlier", [84.33, 62.62, 85.41, 84.80, 84.90], raw_spread=0.135)
    assert chk == "", chk
    assert eof.returncode == 0, eof.stdout + eof.stderr

    # 2 bad reps in 5 reps: remaining 3 = [65.10, 84.33, 84.80] -> spread 23.4% > 3% -> retry + INVALID!
    chk, eof = _run_both("two_outliers", [84.33, 62.62, 65.10, 84.80, 85.41], raw_spread=0.135)
    assert chk == "q35:0", chk
    assert eof.returncode == 2 and "q35.decode_8K_spread=" in eof.stdout

    # abab_only baseline with candidate spread > 8%: PYCHK must NOT skip retrying q35!
    chk, eof = _run_both("abab_noisy", [84.33, 62.62, 65.10, 84.80, 85.41], raw_spread=0.135, abab_only=True)
    assert chk == "q35:0", chk
    assert eof.returncode == 2
