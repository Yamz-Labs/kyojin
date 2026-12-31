# SPDX-License-Identifier: MIT
"""Decisive per-cell verdict for the fast smoke gate (tools/smoke_matrix.sh).

A cell is judged on its WARM samples: the first rep (cold shape cache / first prompt) is dropped when the cell has
at least 3 samples, and the warm median is compared with the baseline's warm median. Noise only matters when it can
change the answer:

- PASS  every warm sample clears the threshold base * (1 - tol), or the spread is small and the median clears it;
- FAIL  even the best warm sample is under the threshold, or the spread is small and the median is under it;
- NOISY the spread is above max_spread AND the warm samples straddle the threshold: only these cells are rerun.

A cell with no usable baseline is NOBASE (reported, never compared). The baseline itself is only used when it comes
from the same machine and its SHA is an ancestor of the candidate at most `max_merges` trunk merges old
(baseline_freshness); otherwise the gate warns STALE and does not compare (a stale baseline gave a fake +17 %).
"""
from __future__ import annotations

import statistics
import subprocess

MIN_N_DROP_FIRST = 3
ROBUST_MIN_N = 5


def _nums(samples):
    return [float(x) for x in (samples or []) if x is not None]


def warm_samples(samples):
    """samples without the first (cold) rep when there are >= 3 of them, else unchanged"""
    vals = _nums(samples)
    return vals[1:] if len(vals) >= MIN_N_DROP_FIRST else vals


def cell_stats(samples, value=None):
    """{n, median, lo, hi, spread} of the warm samples; falls back to `value` alone when there is no sample"""
    vals = warm_samples(samples)
    if not vals:
        if value is None:
            return None
        v = float(value)
        return {"n": 0, "median": v, "lo": v, "hi": v, "spread": None}
    med = statistics.median(vals)
    core = sorted(vals)[1:-1] if len(vals) >= ROBUST_MIN_N else vals
    spread = (max(core) - min(core)) / med if med > 0 and len(core) >= 2 else 0.0
    return {"n": len(vals), "median": med, "lo": min(vals), "hi": max(vals), "spread": spread}


def decide(cand_samples, cand_value, base_samples, base_value, tol=0.02, max_spread=0.03):
    """verdict dict: verdict PASS/FAIL/NOISY/NOBASE/NODATA, decisive, delta (warm median vs base), stats"""
    c = cell_stats(cand_samples, cand_value)
    b = cell_stats(base_samples, base_value)
    if c is None:
        return {"verdict": "NODATA", "decisive": False, "delta": None, "cand": c, "base": b}
    if b is None or not b["median"]:
        return {"verdict": "NOBASE", "decisive": False, "delta": None, "cand": c, "base": b}
    ref = b["median"]
    thr = ref * (1.0 - tol)
    delta = (c["median"] - ref) / ref
    noisy = any(s is not None and s > max_spread for s in (c["spread"], b["spread"]))
    if c["n"] >= 2 and c["lo"] >= thr:
        verdict, decisive = "PASS", True
    elif c["n"] >= 2 and c["hi"] < thr:
        verdict, decisive = "FAIL", True
    elif noisy:
        verdict, decisive = "NOISY", False
    else:
        verdict, decisive = ("PASS" if c["median"] >= thr else "FAIL"), False
    return {"verdict": verdict, "decisive": decisive, "delta": delta, "cand": c, "base": b}


def needs_rerun(v):
    """only NOISY cells are rerun (a decisive or low-spread FAIL is a real result)"""
    return bool(v) and v.get("verdict") == "NOISY"


def verdict_line(model, cell, v):
    """one line per cell: 'CELL q35.decode_8K PASS +1.2% (n=4 sp=0.8% base=123.4)'"""
    c, b = v.get("cand") or {}, v.get("base") or {}
    d = f"{v['delta'] * 100:+.1f}%" if v.get("delta") is not None else "-"
    sp = f"{c['spread'] * 100:.1f}%" if c.get("spread") is not None else "-"
    bm = f"{b['median']:.1f}" if b.get("median") is not None else "-"
    tag = "" if v.get("verdict") not in ("PASS", "FAIL") else (" decisive" if v.get("decisive") else " median")
    return f"CELL {model}.{cell} {v.get('verdict')} {d} (n={c.get('n', 0)} sp={sp} base={bm}{tag})"


def _git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)


def baseline_freshness(base_meta, machine, cur_sha, repo, max_merges=3):
    """(fresh: bool, reason). Fresh = same machine, baseline SHA ancestor of cur_sha, <= max_merges merges on the
    first-parent path between them."""
    base_meta = base_meta or {}
    bm, bs = base_meta.get("machine"), base_meta.get("sha")
    if bm and machine and bm != machine:
        return False, f"baseline machine {bm} != {machine}"
    if not bs or bs == "unknown":
        return False, "baseline has no sha"
    if not cur_sha or cur_sha == "unknown":
        return False, "candidate sha unknown"
    r = _git(repo, "merge-base", "--is-ancestor", bs, cur_sha)
    if r.returncode == 1:
        return False, f"baseline {bs} is not an ancestor of {cur_sha}"
    if r.returncode != 0:
        return False, f"baseline {bs} unknown to git ({r.stderr.strip()[:80]})"
    r = _git(repo, "rev-list", "--count", "--first-parent", "--merges", f"{bs}..{cur_sha}")
    if r.returncode != 0:
        return False, f"cannot count merges {bs}..{cur_sha}"
    n = int(r.stdout.strip() or 0)
    if n > max_merges:
        return False, f"baseline {bs} is {n} merges old (> {max_merges})"
    return True, f"baseline {bs} {n} merges old"


if __name__ == "__main__":  # python3 tools/smoke_decide.py fresh <baseline.json> <machine> <sha> <repo> [max_merges]
    import json
    import sys

    if len(sys.argv) >= 6 and sys.argv[1] == "fresh":
        meta = json.load(open(sys.argv[2]))
        ok, why = baseline_freshness(meta, sys.argv[3], sys.argv[4], sys.argv[5],
                                     int(sys.argv[6]) if len(sys.argv) > 6 else 3)
        print(("FRESH " if ok else "STALE ") + why)
        sys.exit(0 if ok else 1)
    sys.exit(2)
