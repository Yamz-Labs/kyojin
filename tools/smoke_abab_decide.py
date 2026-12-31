# SPDX-License-Identifier: MIT
"""Decide a 3-pair interleaved ABAB run triggered by smoke_matrix.sh GATE ABAB_REQUIRED (rc=4).

Reads {run_prefix}_{model}_p{1..pairs}_{A,B}/smoke_summary.json, compares the median across pairs
for prefill_8K (using gate_pf for row_tables consistency) and decode_8K against -tol (default 2%),
and exits: 0 PASS, 1 REJECT, 2 INVALID, 3 INFRA.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_gate_pf import gate_pf


def _load_model(summary_path: str, model: str) -> dict | None:
    if not os.path.isfile(summary_path):
        return None
    try:
        return (json.load(open(summary_path)).get("models") or {}).get(model)
    except Exception:
        return None


def _pf_val(m: dict) -> float | None:
    v, _, _ = gate_pf(m.get("prefill_8K"), m.get("prefill_8K_samples"), m.get("row_tables"), None)
    return float(v) if v is not None else None


def decide(run_prefix: str, models: list[str], pairs: int = 3, tol: float = 0.02) -> tuple[int, list[str]]:
    lines: list[str] = []
    fails: list[str] = []
    infras: list[str] = []
    invalids: list[str] = []
    summary_parts: list[str] = []

    for mod in models:
        a_pf, b_pf, a_dec, b_dec = [], [], [], []
        mod_infra = False
        mod_invalid = False
        mod_reject = False
        for p in range(1, pairs + 1):
            ma = _load_model(f"{run_prefix}_{mod}_p{p}_A/smoke_summary.json", mod)
            mb = _load_model(f"{run_prefix}_{mod}_p{p}_B/smoke_summary.json", mod)
            if ma is None or mb is None or ma.get("srv_died") or mb.get("srv_died"):
                infras.append(f"{mod}.p{p}_missing_or_srv_died")
                mod_infra = True
                break
            if mb.get("passkey_ok") is False:
                fails.append(f"{mod}.p{p}_passkey=FAIL")
                mod_reject = True
                break
            if mb.get("prefill_8K_err"):
                fails.append(f"{mod}.p{p}_pf_err={mb['prefill_8K_err']}")
                mod_reject = True
                break
            if ma.get("contention") or mb.get("contention"):
                invalids.append(f"{mod}.p{p}_contention")
                mod_invalid = True
                break
            va_pf, vb_pf = _pf_val(ma), _pf_val(mb)
            va_d, vb_d = ma.get("decode_8K"), mb.get("decode_8K")
            if va_pf is None or vb_pf is None or va_d is None or vb_d is None:
                infras.append(f"{mod}.p{p}_missing_metric")
                mod_infra = True
                break
            a_pf.append(va_pf)
            b_pf.append(vb_pf)
            a_dec.append(float(va_d))
            b_dec.append(float(vb_d))

        if mod_infra or mod_invalid or mod_reject:
            continue

        med_a_pf, med_b_pf = statistics.median(a_pf), statistics.median(b_pf)
        med_a_dec, med_b_dec = statistics.median(a_dec), statistics.median(b_dec)
        d_pf = (med_b_pf - med_a_pf) / med_a_pf if med_a_pf else 0.0
        d_dec = (med_b_dec - med_a_dec) / med_a_dec if med_a_dec else 0.0
        summary_parts.append(
            f"{mod} pf{d_pf*100:+.1f}%({med_a_pf:.1f}->{med_b_pf:.1f}) "
            f"dec{d_dec*100:+.1f}%({med_a_dec:.2f}->{med_b_dec:.2f})"
        )
        if d_pf < -tol:
            fails.append(f"{mod}.prefill_8K ABAB {med_a_pf:.1f}->{med_b_pf:.1f} ({d_pf*100:+.1f}%, tol -{tol*100:.1f}%)")
        if d_dec < -tol:
            fails.append(f"{mod}.decode_8K ABAB {med_a_dec:.2f}->{med_b_dec:.2f} ({d_dec*100:+.1f}%, tol -{tol*100:.1f}%)")

    if summary_parts:
        lines.append("ABAB_SUMMARY: " + "; ".join(summary_parts))
    if fails:
        lines.append("GATE ABAB REJECT: " + "; ".join(fails))
        return 1, lines
    if infras:
        lines.append("GATE ABAB INFRA: " + "; ".join(infras))
        return 3, lines
    if invalids:
        lines.append("GATE ABAB INVALID: " + "; ".join(invalids))
        return 2, lines
    lines.append("GATE ABAB PASS")
    return 0, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-prefix", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--pairs", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    rc, lines = decide(args.run_prefix, models, pairs=args.pairs, tol=args.tol)
    for ln in lines:
        print(ln)
    sys.exit(rc)


if __name__ == "__main__":
    main()
