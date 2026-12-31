"""tools/smoke_host.py: per-rep host pressure from the 1 Hz host samples + the reps' wall windows (pure Python, no GPU)."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import smoke_host as SH  # noqa: E402


def _write_samples(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(" ".join(str(x) for x in r) + "\n")


def _row(t, swi=0, swo=0, mf=0, sk=0, sd=0, st=0, busy=0, tot=0, pr=1):
    return (f"{t:.2f}", swi, swo, mf, sk, sd, st, busy, tot, pr)


def _mb(p, samples, windows):
    reps = [{"rep": i + 1, "sha256": "x", "prompt_tokens": 1, "t0": a, "t1": b} for i, (a, b) in enumerate(windows)]
    json.dump({"bands": {"8K": {"decode": {"samples": samples, "reps_request": reps}}}}, open(p, "w"))


def test_window_rates_and_cpu(tmp_path):
    # 1 Hz samples t = 100..110; swap and faults only between t = 104 and 106; CPU 50 % busy there, 10 % elsewhere
    rows, busy, tot = [], 0, 0
    for i in range(11):
        t = 100 + i
        if 104 < t <= 106:
            busy, tot = busy + 50, tot + 100
        else:
            busy, tot = busy + 10, tot + 100
        sw = 0 if t <= 104 else (300 if t == 105 else 600)
        rows.append(_row(t, swi=sw, swo=sw, mf=(0 if t <= 104 else 100 * (t - 104) if t <= 106 else 200), busy=busy, tot=tot,
                         pr=(9 if t == 105 else 2)))
    sp = tmp_path / "host_samples.txt"
    _write_samples(sp, rows)
    r = SH.read_samples(str(sp))
    assert len(r) == 11
    w = SH.window(r, 104.3, 105.8)          # bracketing samples 104 .. 106
    assert w["s"] == 2.0
    assert w["swap_pages_s"] == 600.0        # (600 + 600) pages over 2 s
    assert w["majflt_s"] == 100.0
    assert w["cpu_busy_pct"] == 50.0
    assert w["procs_running_max"] == 9
    quiet = SH.window(r, 100.5, 103.5)
    assert quiet["swap_pages_s"] == 0.0 and quiet["majflt_s"] == 0.0 and quiet["cpu_busy_pct"] == 10.0
    assert SH.window(r, 99.0, 101.0) is None   # not covered before the first sample
    assert SH.window(r, 109.5, 111.0) is None  # nor after the last


def test_host_reps_joins_samples_with_rep_windows(tmp_path):
    sp, mp = tmp_path / "host_samples.txt", tmp_path / "matrix_bench.json"
    rows = [_row(200 + i, swi=(0 if i < 6 else 50 * (i - 5)), busy=10 * i, tot=100 * i) for i in range(12)]
    _write_samples(sp, rows)
    _mb(mp, [35.5, 29.6, 34.7], [(201.1, 204.9), (205.1, 208.9), (209.0, 210.5)])
    h = SH.host_reps(str(sp), str(mp))
    assert [r["rep"] for r in h["reps"]] == [1, 2, 3]
    assert [r["tok_s"] for r in h["reps"]] == [35.5, 29.6, 34.7]
    assert h["reps"][0]["swap_pages_s"] == 0.0
    assert h["reps"][1]["swap_pages_s"] > 0
    assert h["bench"]["s"] == 11.0
    line = SH.summary_line(h)
    assert line.startswith("r1=35.5|sw0|mf0|cpu10.0%") and "r2=29.6|" in line


def test_host_reps_tolerates_missing_or_old_inputs(tmp_path):
    sp, mp = tmp_path / "host_samples.txt", tmp_path / "matrix_bench.json"
    assert SH.host_reps(str(sp), str(mp)) == {}                      # no samples file (mac, old run)
    _write_samples(sp, [_row(1), _row(2), ("garbage",)])
    h = SH.host_reps(str(sp), str(mp))                                # no matrix_bench yet (bench crashed)
    assert "reps" not in h and h["bench"]["s"] == 1.0
    json.dump({"bands": {"8K": {"decode": {"samples": [30.0], "reps_request": [{"rep": 1, "sha256": "x"}]}}}}, open(mp, "w"))
    assert "reps" not in SH.host_reps(str(sp), str(mp))               # a pre-t0/t1 matrix_bench: nothing to join
    assert SH.summary_line({}) == ""
