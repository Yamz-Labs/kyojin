#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""A/B verdict over `agentic_sessions_bench.py --real-gate` reports run in ABBA order (stdlib only).

    python3 tools/abba_verdict.py a1.json b1.json b2.json a2.json [a3.json b3.json b4.json a4.json ...]

Refuses (REFUSED, exit 2) unless every run is PASS, has a distinct tag, the same prompts / harness / model / machine / backend / sampling defaults, no server build is dirty, and all A runs
share one server commit, all B runs another (or the same one, for an A/A). Per metric: delta = mean B / mean A - 1, dispersion = the larger
(max - min) / mean within A or within B. dispersion >= |delta| is INCONCLUSIF. Overall: REGRESSION if any metric regresses beyond the noise,
else PASS_GAIN if any gains, else INCONCLUSIF. Exit 0 = PASS_GAIN, 1 otherwise."""
from __future__ import annotations

import json
import statistics as st
import sys

METRICS = (("decode_4u_steady.user_tok_s", ("decode_4u_steady", "user_tok_s"), True),
           ("decode_4u_steady.agg_tok_s", ("decode_4u_steady", "agg_tok_s"), True),
           ("ttft_cold.p50", ("ttft_cold", "p50"), False))
SAME = ("prompts_sha256", "harness_sha256", "model", "machine", "backend", "N", "sampling_defaults")


def arms(runs):
    return [r for i, r in enumerate(runs) if i % 4 in (0, 3)], [r for i, r in enumerate(runs) if i % 4 in (1, 2)]


def refusals(runs):
    """why these reports cannot be compared (empty = they can)"""
    if len(runs) < 4 or len(runs) % 4:
        return [f"need 4, 8, ... reports in ABBA order, got {len(runs)}"]
    out = [f"run {i + 1} is {r.get('verdict')}" for i, r in enumerate(runs) if r.get("verdict") != "PASS"]
    out += [f"{k} differs" for k in SAME if len({json.dumps(r.get(k), sort_keys=True) for r in runs}) != 1]
    out += [f"run {i + 1} has a dirty server build" for i, r in enumerate(runs)
            if "+dirty" in str((r.get("commit") or {}).get("server_sha"))]
    if len({r.get("tag") for r in runs}) != len(runs):
        out.append("run tags are not distinct")
    for name, arm in zip("AB", arms(runs)):
        if len({(r.get("commit") or {}).get("server_sha") for r in arm}) != 1:
            out.append(f"the {name} runs have different server commits")
    return out


def compare(runs):
    if why := refusals(runs):
        return {"verdict": "REFUSED", "reasons": why, "metrics": {}}
    a, b = arms(runs)
    metrics = {}
    for name, (win, key), higher in METRICS:
        xa, xb = ([r["windows"][win][key] for r in arm] for arm in (a, b))
        if any(not v for v in xa + xb):
            return {"verdict": "REFUSED", "reasons": [f"{name} is missing in a run"], "metrics": {}}
        ma, mb = st.mean(xa), st.mean(xb)
        delta = mb / ma - 1
        spread = max((max(xa) - min(xa)) / ma, (max(xb) - min(xb)) / mb)
        verdict = "INCONCLUSIF" if spread >= abs(delta) else "PASS_GAIN" if (delta > 0) == higher else "REGRESSION"
        metrics[name] = {"a": round(ma, 4), "b": round(mb, 4), "delta_pct": round(100 * delta, 2), "dispersion_pct": round(100 * spread, 2),
                         "verdict": verdict}
    found = {m["verdict"] for m in metrics.values()}
    overall = "REGRESSION" if "REGRESSION" in found else "PASS_GAIN" if "PASS_GAIN" in found else "INCONCLUSIF"
    return {"verdict": overall, "reasons": [], "metrics": metrics}


def main(argv=None):
    runs = []
    for p in sys.argv[1:] if argv is None else argv:
        with open(p, encoding="utf-8") as fh:
            runs.append(json.load(fh))
    res = compare(runs)
    print(json.dumps(res, indent=1))
    return 0 if res["verdict"] == "PASS_GAIN" else 2 if res["verdict"] == "REFUSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
