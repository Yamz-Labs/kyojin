#!/usr/bin/env python3
"""End-to-end plan from a config.json alone (CPU, no model weights): catalog -> synthetic sens (or --sens real sens.json) -> per-layer plan -> per-expert plan.

  plan_from_config.py CONFIG.json -o OUT [--sens sens.json --mass-dir DIR] [--budget-gb G] [--seed 0]

Budget default = the size of the baseline pack (uniform bits per class), i.e. "same bytes, better bits". With a MoE config the per-expert plan runs at the
bytes of the per-layer plan (equal size). Writes OUT.catalog.json, OUT.sens.json, OUT.json (summary), OUT.md (summary) and the plan_bits outputs
(OUT.plan.*, OUT.compare.*). Dense configs have no `exp` units: only the per-layer plan (classes dense/attn) is produced.
"""
import argparse, json, os, sys, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_catalog as MC, plan_bits as PB


def plan_args(budget_gb, baseline_path, out, **kw):
    d = dict(bits=None, pessimism=0.0, baseline=baseline_path, baseline_kl=None, fixed_gb=None, budget_gb=budget_gb, base_strategy=None, merge_gap=0,
             conv="tools/conv_generic.py", src="$SRC", work="$WORK", cal="$CAL", old_pack="$OLD_PACK", conv_extra="", strategy_path=out + ".plan.strategy.json",
             mass_kind="gate", mass_floor=0.1, equal_size=True, o=out + ".plan")
    d.update(kw); return types.SimpleNamespace(**d)


def run(cfg, out, sens=None, mass_dir=None, budget_gb=None, seed=0, **catkw):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    cat = MC.catalog_from_config(cfg, **catkw); json.dump(cat, open(out + ".catalog.json", "w"), indent=1)
    sj = json.load(open(sens)) if sens else MC.synth_sens(cat, seed)
    json.dump(sj, open(out + ".sens.json", "w"))
    moe = bool(cat["model"]["moe_layers"])
    if moe and not mass_dir:
        mass_dir = out + ".mass"; MC.synth_mass(cat, mass_dir, seed)
    base = cat["baseline_bits"]; bpath = out + ".baseline.json"; json.dump(base, open(bpath, "w"))
    base_gb = MC.total_gb(cat, base); budget = budget_gb if budget_gb is not None else base_gb
    a = plan_args(budget, bpath, out)
    sj_run = {k: v for k, v in sj.items() if k != "truth"}
    sj_run["sens"] = {u: r for u, r in sj["sens"].items() if u in cat["units"]}
    if moe:
        c = PB.compare_plans(sj_run, a, PB.load_mass(mass_dir, a.mass_kind, a.mass_floor))
        json.dump(c, open(out + ".compare.json", "w"), indent=1); open(out + ".compare.md", "w").write(PB.compare_md(c))
        pl, pe = c["per_layer"], c["per_expert"]
    else:
        p = PB.plan(sj_run, a); json.dump(p, open(out + ".plan.json", "w"), indent=1)
        pl, pe, c = {"total_gb": p["total_gb"], "expected_kl": p["expected_kl"], "kl_sum": p["additive_plan_sum"]}, None, None
    summary = {"model": cat["model"], "baseline_gb": base_gb, "budget_gb": budget, "fixed_gb": cat["fixed_gb"], "per_layer": pl, "per_expert": pe,
               "baseline_kl_sum": PB.evaluate(PB.prep(sj_run, a)[1], PB.prep(sj_run, a)[2])[1],
               "respects_budget": pl["total_gb"] <= budget + 1e-9 and (pe is None or pe["total_gb"] <= pl["total_gb"] + 1e-9)}
    json.dump(summary, open(out + ".json", "w"), indent=1, default=str)
    L = [f"# plan from config: {cat['model']['num_layers']} layers, {len(cat['model']['moe_layers'])} MoE x {cat['model']['n_experts']} experts, {len(cat['model']['dense_layers'])} dense", "",
         "| plan | total GB | additive KL sum |", "|---|---|---|", f"| baseline (uniform) | {base_gb:.3f} | {summary['baseline_kl_sum']:.5f} |",
         f"| per-layer | {pl['total_gb']:.3f} | {pl['kl_sum']:.5f} |"]
    if pe: L.append(f"| per-expert (equal bytes) | {pe['total_gb']:.3f} | {pe['kl_sum']:.5f} |")
    L.append(f"\nbudget {budget:.3f} GB, respected: {summary['respects_budget']}")
    open(out + ".md", "w").write("\n".join(L) + "\n")
    return summary, cat, sj_run, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config"); ap.add_argument("-o", default="plan_cfg"); ap.add_argument("--sens"); ap.add_argument("--mass-dir"); ap.add_argument("--budget-gb", type=float); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); s, *_ = run(MC.load_config(a.config), a.o, a.sens, a.mass_dir, a.budget_gb, a.seed)
    print(open(a.o + ".md").read())


if __name__ == "__main__": main()
