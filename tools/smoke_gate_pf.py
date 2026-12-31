# SPDX-License-Identifier: MIT
"""prefill_8K figure the smoke gate compares (tools/smoke_matrix.sh; the release score keeps the V1 cold method).

A model with SSD-streamed row tables (/health row_tables non-empty, whatever its name) reads its first 8K prefill from a cold page cache: sample 1 measures
the disk, not the engine. The gate then compares the WARM median (samples[1:]) against the baseline's warm median (its samples[1:]); a baseline
without samples keeps its prefill_8K. The cold sample stays logged (cold_pf / cold_ttft). Every other model: the cold figure vs the baseline's, as before,
EXCEPT when the two arms have different sample counts (a refined n=6 baseline vs an n=2 candidate): the baseline median then drops its cold first sample
as an outlier while the candidate's keeps it (hy4 prefill_8K: candidate median(608.6 cold, 682.8) = 645.7 against a baseline 732 -> false REJECT). Unequal
counts compare the WARM medians of both arms (samples[1:]), the same basis on each side; equal counts keep the full medians (cold included on both).
The retry rerun of a candidate takes the baseline's sample count (match_reps) so the two arms end at the same n."""
from __future__ import annotations

import statistics

from smoke_stats import robust_spread


def _nums(samples):
    return [float(x) for x in (samples or []) if x is not None]


def match_reps(base_entry, min_n=5):
    """sample count the candidate rerun should take: the baseline's when it was refined (>= min_n samples), else None"""
    n = len(_nums((base_entry or {}).get("prefill_8K_samples")))
    return n if n >= min_n else None


def _warm(samples):
    s = [float(x) for x in (samples or []) if x is not None]
    return statistics.median(s[1:]) if len(s) >= 2 else None


def cold_dip(samples):
    """True when the first sample sits below every later one (page-cache / reclaim cold start): the warm samples[1:] then carry the spread"""
    s = _nums(samples)
    return len(s) >= 2 and s[0] < min(s[1:])


def warm_reps(samples, row_tables=None):
    """sample count of a rerun that can tell a cold dip from a noisy engine: 4 (1 cold + 3 warm) when a non-row-table model shows a cold-dip first
    sample and fewer than 3 samples (a single warm sample has no spread), else None"""
    return 4 if (not row_tables and len(_nums(samples)) < 3 and cold_dip(samples)) else None


def pf_spread(samples, spread, row_tables=None):
    """prefill_8K spread the gate checks. A non-row-table model whose first sample is a cold dip and that has >= 3 samples is judged on its warm
    samples[1:] (a real warm spread > SMOKE_MAX_SPREAD still shows); with fewer samples (or any other shape) the bench's own spread stands, so the
    cell stays INVALID and the retry takes warm_reps. hy4 12-13: [533.5 cold, 746.9] vs base [740.4, 745.1] was spread 16.7 % INVALID, warm +0.2 %."""
    s = _nums(samples)
    if row_tables or len(s) < 3 or not cold_dip(s):
        return robust_spread(samples, spread)
    w = s[1:]
    med = statistics.median(w)
    return robust_spread(w, (max(w) - min(w)) / med if med > 0 else spread)


def gate_pf(tok_s, samples, row_tables, base_entry=None):
    """(current, baseline, warm_mode): the pair the prefill_8K delta is computed on"""
    b = base_entry or {}
    bv = b.get("prefill_8K")
    if not row_tables:
        cs, bs = _nums(samples), _nums(b.get("prefill_8K_samples"))
        if len(cs) >= 2 and len(bs) >= 2 and len(cs) != len(bs):
            return statistics.median(cs[1:]), statistics.median(bs[1:]), True
        return tok_s, bv, False
    cur = _warm(samples)
    if cur is None:
        return tok_s, bv, False
    bw = _warm(b.get("prefill_8K_samples"))
    return cur, (bw if bw is not None else bv), True


if __name__ == "__main__":   # python smoke_gate_pf.py reps BASELINE.json MODEL -> the rerun sample count (empty: keep the default)
    import json
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "warmreps":      # python smoke_gate_pf.py warmreps MODEL_DIR -> 4 when the previous attempt shows a cold dip with n < 3
        try:
            mdir = sys.argv[2]
            cold = (json.load(open(mdir + "/mb/matrix_bench.json")) or {}).get("prefill_cold_8K") or {}
            try:
                rt = (json.load(open(mdir + "/health.json")) or {}).get("row_tables")
            except (OSError, ValueError):
                rt = None
            print(warm_reps(cold.get("samples"), rt) or "")
        except (OSError, ValueError):
            print("")
    elif len(sys.argv) == 4 and sys.argv[1] == "reps":
        try:
            n = match_reps(((json.load(open(sys.argv[2])) or {}).get("models") or {}).get(sys.argv[3]))
        except (OSError, ValueError):
            n = None
        print(n or "")
