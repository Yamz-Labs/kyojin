import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from smoke_decide import baseline_freshness, cell_stats, decide, needs_rerun, verdict_line, warm_samples  # noqa: E402


def test_first_rep_dropped_from_three():
    assert warm_samples([50.0, 100.0, 101.0]) == [100.0, 101.0]
    assert warm_samples([50.0, 100.0]) == [50.0, 100.0]
    assert cell_stats([50.0, 100.0, 102.0, 101.0])["median"] == 101.0


def test_cold_first_rep_does_not_fail_cell():
    # cold rep 60 would drag the full median down; warm reps equal the baseline
    v = decide([60.0, 100.0, 100.5, 99.8], None, [70.0, 100.0, 100.2, 99.9], None)
    assert v["verdict"] == "PASS" and v["decisive"]


def test_decisive_fail_even_when_noisy():
    v = decide([90, 80.0, 90.0, 85.0], None, [100, 100.0, 100.0, 100.0], None)
    assert v["verdict"] == "FAIL" and v["decisive"]
    assert not needs_rerun(v)


def test_noisy_straddling_is_rerun():
    v = decide([100, 90.0, 105.0, 99.0], None, [100, 100.0, 100.0, 100.0], None)
    assert v["verdict"] == "NOISY" and needs_rerun(v)


def test_low_spread_median_decides():
    # one warm sample a hair under the threshold, tight spread: median decides, no rerun
    v = decide([100, 97.9, 99.0, 99.2], None, [100, 100.0, 100.0, 100.0], None)
    assert v["verdict"] == "PASS" and not v["decisive"] and not needs_rerun(v)


def test_noisy_baseline_also_triggers_rerun():
    v = decide([100, 97.0, 99.5, 99.0], None, [100, 92.0, 100.0, 108.0], None)
    assert v["verdict"] == "NOISY"


def test_no_baseline_and_no_data():
    assert decide([1, 2, 3], None, None, None)["verdict"] == "NOBASE"
    assert decide(None, None, [1, 2, 3], None)["verdict"] == "NODATA"


def test_value_only_falls_back_to_median_rule():
    v = decide(None, 99.0, None, 100.0)
    assert v["verdict"] == "PASS" and not v["decisive"]
    assert decide(None, 97.0, None, 100.0)["verdict"] == "FAIL"


def test_verdict_line_format():
    v = decide([100, 101.0, 101.0, 101.0], None, [100, 100.0, 100.0, 100.0], None)
    line = verdict_line("q35", "decode_8K", v)
    assert line.startswith("CELL q35.decode_8K PASS +1.0% (n=3") and "decisive" in line


def _git(repo, *a):
    subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True)


def _sha(repo, ref="HEAD"):
    return subprocess.run(["git", "-C", repo, "rev-parse", ref], check=True, capture_output=True, text=True).stdout.strip()


def _repo(tmp_path):
    r = str(tmp_path)
    _git(r, "init", "-q", "-b", "trunk")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "base")
    return r


def _merge(r, i):
    _git(r, "checkout", "-q", "-b", f"f{i}")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", f"f{i}")
    _git(r, "checkout", "-q", "trunk")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "merge", "-q", "--no-ff", "-m", f"m{i}", f"f{i}")


def test_freshness_same_machine_recent(tmp_path):
    r = _repo(tmp_path)
    base = _sha(r)
    _merge(r, 1)
    ok, why = baseline_freshness({"machine": "mac", "sha": base[:8]}, "mac", _sha(r)[:8], r, max_merges=3)
    assert ok, why


def test_freshness_too_many_merges(tmp_path):
    r = _repo(tmp_path)
    base = _sha(r)
    for i in range(4):
        _merge(r, i)
    ok, why = baseline_freshness({"machine": "mac", "sha": base}, "mac", _sha(r), r, max_merges=3)
    assert not ok and "4 merges" in why


def test_freshness_wrong_machine_or_not_ancestor(tmp_path):
    r = _repo(tmp_path)
    base = _sha(r)
    assert not baseline_freshness({"machine": "rtx", "sha": base}, "mac", base, r)[0]
    _git(r, "checkout", "-q", "-b", "side")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "side")
    side = _sha(r)
    _git(r, "checkout", "-q", "trunk")
    _merge(r, 9)
    ok, why = baseline_freshness({"machine": "mac", "sha": side}, "mac", _sha(r), r)
    assert not ok and "not an ancestor" in why
    assert not baseline_freshness({"machine": "mac", "sha": "deadbeef"}, "mac", _sha(r), r)[0]
    assert not baseline_freshness({"machine": "mac"}, "mac", _sha(r), r)[0]
