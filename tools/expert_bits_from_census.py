#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-expert bits for conv_generic.py --expert-bits, from the routing census (--route-mass-dir files L<k>.json) and the per-layer KL table (sens.json).

  python tools/expert_bits_from_census.py sens.json --mass-dir conv/final_mass --baseline baseline_bits.json --budget-gb 109 --bits 2,3,4 --out expert_bits.json --strategy-out pe.strategy.json

Thin wrapper over tools/conv/plan_bits.py (compare_plans): score per expert = route-mass share x whole-layer KL(b), knapsack on KL per byte over every
expert (and every other unit) at the SAME total size as the per-layer plan. Writes {"<layer>": {"<expert>": K}} (experts off their layer's mode K; pass
--strategy-out as --strategy so the other experts of the layer get the mode K) and prints both predicted KLs. Assumptions: docs/CONV_PLAN.md section 4."""
import argparse, json, os, sys, types
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "conv"))
import plan_bits as PB


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sens"); ap.add_argument("--mass-dir", required=True); ap.add_argument("--baseline", required=True); ap.add_argument("--budget-gb", type=float, required=True)
    ap.add_argument("--bits"); ap.add_argument("--mass-kind", default="gate", choices=("count", "gate", "gate2")); ap.add_argument("--mass-floor", type=float, default=0.1)
    ap.add_argument("--baseline-kl", type=float); ap.add_argument("--fixed-gb", type=float); ap.add_argument("--pessimism", type=float, default=0.0); ap.add_argument("--base-strategy")
    ap.add_argument("--no-equal-size", dest="equal_size", action="store_false"); ap.add_argument("--out", required=True); ap.add_argument("--strategy-out")
    a = ap.parse_args()
    a.merge_gap = 0
    c = PB.compare_plans(json.load(open(a.sens)), a, PB.load_mass(a.mass_dir, a.mass_kind, a.mass_floor))
    json.dump(c["expert_bits"], open(a.out, "w"))
    if a.strategy_out: json.dump(c["strategy"], open(a.strategy_out, "w"), indent=1)
    print(f"per-layer {c['per_layer']['total_gb']:.3f} GB KL {c['per_layer']['expected_kl']}; per-expert {c['per_expert']['total_gb']:.3f} GB KL {c['per_expert']['expected_kl']}; "
          f"{sum(len(v) for v in c['expert_bits'].values())} experts off their layer mode in {len(c['expert_bits'])} layers -> {a.out}")


if __name__ == "__main__": main()
