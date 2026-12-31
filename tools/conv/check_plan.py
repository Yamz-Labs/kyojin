#!/usr/bin/env python3
"""Compare a finished pack's measured KL / top-1 (RESULTS.jsonl line) with the prediction of plan_bits.py.
  check_plan.py plan.json RESULTS.jsonl --id TEST38_PLAN109_PINNED [--tol 1.25]
Verdict: PASS when the measured KL <= band high * tol, WARN when above the expected value but inside the band, BAD above. Also prints the additive-model
error (measured - expected) so the next plan can be recalibrated (add the measurement as a group in sens_sweep.py collect --groups)."""
import argparse, json, sys


def check(plan, rec, tol=1.25):
    m = rec["kl_mean"]; e = plan["expected_kl"]; lo, hi = plan["expected_kl_band"]
    verdict = "PASS" if m <= e * tol else "PASS(in band)" if m <= hi else "WARN" if m <= hi * tol else "BAD"
    return {"id": rec["id"], "measured_kl": m, "expected_kl": e, "band": [lo, hi], "ratio": m / e if e else None, "abs_err": m - e,
            "measured_top1": rec.get("top1"), "baseline_kl": plan["baseline_kl"], "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("plan"); ap.add_argument("results"); ap.add_argument("--id", required=True); ap.add_argument("--tol", type=float, default=1.25)
    a = ap.parse_args(); plan = json.load(open(a.plan)); rec = None
    for l in open(a.results):
        try: j = json.loads(l)
        except ValueError: continue
        if j.get("id") == a.id and "kl_mean" in j: rec = j
    if rec is None: sys.exit(f"no result with id {a.id} in {a.results}")
    r = check(plan, rec, a.tol); print(json.dumps(r, indent=1)); sys.exit(0 if r["verdict"].startswith("PASS") else 1)


if __name__ == "__main__": main()
