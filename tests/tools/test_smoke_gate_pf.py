import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from smoke_gate_pf import gate_pf, match_reps  # noqa: E402


def test_row_tables_gate_on_the_warm_median_against_the_baseline_warm_median():
    base = {"prefill_8K": 2400.0, "prefill_8K_samples": [2300.0, 2000.0, 2200.0]}
    cur, bv, warm = gate_pf(1500.0, [1500.0, 2100.0, 2300.0], [{"name": "x.table.weight", "mode": "ssd"}], base)
    assert warm and cur == 2200.0 and bv == 2100.0


def test_row_tables_baseline_without_samples_falls_back_to_prefill_8K():
    cur, bv, warm = gate_pf(1500.0, [1500.0, 2100.0], [{"mode": "ssd"}], {"prefill_8K": 2400.0})
    assert warm and cur == 2100.0 and bv == 2400.0


def test_no_row_tables_or_a_single_sample_keep_the_cold_figure():
    base = {"prefill_8K": 2400.0, "prefill_8K_samples": [2400.0, 2300.0]}
    assert gate_pf(2300.0, [2300.0, 2200.0], [], base) == (2300.0, 2400.0, False)
    assert gate_pf(2300.0, [2300.0], [{"mode": "ssd"}], base) == (2300.0, 2400.0, False)


def _run(tmp_path, rt, samples, base_samples, spread=0.01):
    d = tmp_path / "out" / "m"
    (d / "mb").mkdir(parents=True)
    json.dump({"prefill_cold_8K": {"tok_s": samples[0], "ttft_s": 6.0, "samples": samples, "spread": spread},
               "bands": {"8K": {"decode": {"tok_s": 50.0}, "passkey": {"correct": True}}}}, open(d / "mb" / "matrix_bench.json", "w"))
    json.dump({"row_tables": [{"mode": "ssd"}] if rt else []}, open(d / "health.json", "w"))
    base = tmp_path / "base.json"
    json.dump({"models": {"m": {"prefill_8K": base_samples[0], "prefill_8K_samples": base_samples, "decode_8K": 50.0}}}, open(base, "w"))
    src = open(os.path.join(ROOT, "tools", "smoke_matrix.sh")).read()
    start = src.index("<<'PYEOF'\n", src.index('"$PY" - "$OUT_DIR" "$MACHINE"')) + len("<<'PYEOF'\n")
    py = src[start:src.index("\nPYEOF", start)]
    r = subprocess.run([sys.executable, "-", str(tmp_path / "out"), "x", "sha", str(base), "", "0.02"], input=py, capture_output=True, text=True,
                       env={**os.environ, "REPO_ROOT": ROOT})
    return r.stdout + r.stderr


def test_matrix_gate_ignores_a_cold_first_sample_only_with_row_tables(tmp_path):
    out = _run(tmp_path, True, [1200.0, 2290.0, 2300.0], [2300.0, 2290.0, 2300.0])
    assert "PASS" in out and "REJECT" not in out
    out = _run(tmp_path / "b", False, [1200.0, 2290.0, 2300.0], [2300.0, 2290.0, 2300.0]) if (tmp_path / "b").mkdir() is None else ""
    assert "REJECT" in out


_HY4_BASE = {"prefill_8K": 732.0, "prefill_8K_samples": [405.6, 728.0, 732.0, 732.0, 736.0, 740.0]}   # refined n=6, cold first sample


def test_unequal_sample_counts_compare_the_same_warm_basis_not_candidate_cold_vs_baseline_warm():
    # hy4 prefill_8K: n=2 candidate median(608.6 cold, 682.8 warm) = 645.7 was compared with the n=6 baseline median 732 (its cold sample is the outlier)
    cur, bv, warm = gate_pf(645.7, [608.6, 682.8], [], _HY4_BASE)
    assert warm and cur == 682.8 and bv == 732.0
    assert gate_pf(645.7, [608.6, 682.8], [], _HY4_BASE)[0] != 645.7


def test_equal_sample_counts_keep_the_full_medians_and_match_reps_follows_a_refined_baseline():
    base3 = {"prefill_8K": 2400.0, "prefill_8K_samples": [2300.0, 2400.0, 2500.0]}
    assert gate_pf(2350.0, [2300.0, 2350.0, 2400.0], [], base3) == (2350.0, 2400.0, False)
    assert match_reps(_HY4_BASE) == 6 and match_reps(base3) is None and match_reps(None) is None


def test_matrix_gate_does_not_reject_the_hy4_n2_candidate_on_a_cold_vs_warm_basis(tmp_path):
    ok = _run(tmp_path, False, [608.6, 725.0], [405.6, 728.0, 732.0, 732.0, 736.0, 740.0])
    assert "REJECT" not in ok and "PASS" in ok


# hy4 12-13 train13-ext rocm-apu: candidate [533.5 cold, 746.9 warm] vs baseline [740.4, 745.1]: spread 16.7 % INVALID, warm +0.2 %
def test_pf_spread_reads_the_warm_samples_after_a_cold_dip_without_hiding_a_noisy_warm_set():
    from smoke_gate_pf import cold_dip, pf_spread, warm_reps
    assert cold_dip([533.5, 746.9]) and not cold_dip([746.9, 533.5]) and not cold_dip([746.9])
    assert pf_spread([533.5, 746.9], 0.167) == 0.167                       # n=2: one warm sample has no spread, the bench value stands (INVALID -> retry)
    assert warm_reps([533.5, 746.9]) == 4 and warm_reps([533.5, 746.9, 745.0]) is None and warm_reps([533.5, 746.9], [{"mode": "ssd"}]) is None
    assert pf_spread([533.5, 746.9, 745.0, 748.0], 0.28) < 0.01            # 1 cold + 3 quiet warm: valid
    assert pf_spread([533.5, 746.9, 700.0, 748.0], 0.28) > 0.06            # a real warm spread still trips the 3 % check
    assert pf_spread([746.9, 533.5, 745.0], 0.28) == 0.28                  # the dip is not the first sample: unchanged
    assert pf_spread([533.5, 746.9, 745.0], 0.28, [{"mode": "ssd"}]) == 0.28   # row-table models keep their own handling


def test_matrix_invalid_on_n2_cold_dip_then_valid_with_warm_reps_and_no_reject(tmp_path):
    base = [740.4, 745.1]
    inv = _run(tmp_path, False, [533.5, 746.9], base, 0.167)
    assert "INVALID" in inv and "prefill_8K_spread" in inv
    (tmp_path / "w").mkdir()
    ok = _run(tmp_path / "w", False, [533.5, 746.9, 745.0, 748.0], base, 0.287)
    assert "INVALID" not in ok and "REJECT" not in ok and "PASS" in ok
    (tmp_path / "n").mkdir()
    bad = _run(tmp_path / "n", False, [533.5, 746.9, 700.0, 748.0], base, 0.287)
    assert "INVALID" in bad


def test_warmreps_subcommand_reads_the_previous_attempt(tmp_path):
    d = tmp_path / "m"
    (d / "mb").mkdir(parents=True)
    json.dump({"prefill_cold_8K": {"samples": [533.5, 746.9]}}, open(d / "mb" / "matrix_bench.json", "w"))
    run = lambda: subprocess.run([sys.executable, os.path.join(ROOT, "tools", "smoke_gate_pf.py"), "warmreps", str(d)], capture_output=True, text=True).stdout.strip()
    assert run() == "4"
    json.dump({"row_tables": [{"mode": "ssd"}]}, open(d / "health.json", "w"))
    assert run() == ""
