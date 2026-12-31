#!/usr/bin/env python3
"""Sensitivity driver of the conversion planner (docs/CONV_PLAN.md).

  jobs     list the swap-measurement jobs (group = layer range x tensor class, at each candidate bit width) -> jobs.json
  run      emit (default) or execute (--exec) the runner command of every job not yet in RESULTS.jsonl
  collect  jobs.json + RESULTS.jsonl (+ units.json) -> sens.json {unit: {bits: {kl, top1, bytes, src, unc}}}, measured groups, fit

Typical use:
  sens_sweep.py units MODEL_DIR -o units.json
  sens_sweep.py jobs units.json --bits 2,3 --group 2 --out jobs.json
  sens_sweep.py run jobs.json --results RESULTS.jsonl            # prints the shell lines
  sens_sweep.py collect jobs.json --results RESULTS.jsonl --units units.json --baseline-kl 0.097 -o sens.json
"""
import argparse, json, os, shlex, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import unit_sizes as US
import sens_model as SM

# eval_stream style line of the Mac runner (probe pack = the model converted with EVERY layer at the job's bit width, one dir per width)
DEFAULT_TEMPLATE = ("SWAP_KEEP={keep_q} MAC_HEAVY_PRIO=1 mac_heavy $MODEL python eval_stream.py student $EVAL --cache $CACHE --rows 16 "
                    "--swap '{layers}:{ckpt}' --pin-route --id {id} --domains $DOMAINS")
PRINT_TEMPLATE = "echo job {id}: swap {layers} ckpt {ckpt} keep {keep_q}"


def bitrev(n):
    """order 0..n-1 so that any prefix covers the depth range evenly (partial sweeps stay useful)."""
    out, k = [], 1
    while k < n: k *= 2
    for i in range(k):
        r = int(format(i, f"0{max(1, k.bit_length() - 1)}b")[::-1], 2) if k > 1 else 0
        if r < n: out.append(r)
    return out


def make_jobs(units, bits, group, classes, ckpt_tpl, patterns=None, extra=None):
    jobs = []
    for cls in classes:
        us = sorted((u["layer"], k) for k, u in units.items() if u["cls"] == cls and u.get("layer") is not None)
        if cls == "head":
            for b in bits: jobs.append({"id": f"S_head_b{b}", "cls": cls, "units": ["head"], "bits": {"head": b}, "layers": "", "ckpt": ckpt_tpl.format(bits=b)})
            continue
        chunks = [us[i:i + group] for i in range(0, len(us), group)]
        for ci in bitrev(len(chunks)):
            ch = chunks[ci]; ls = [l for l, _ in ch]
            for b in bits:
                lay = f"{ls[0]}-{ls[-1]}" if len(ls) > 1 else str(ls[0])
                jobs.append({"id": f"S_{cls}_L{lay.replace('-', '_')}_b{b}", "cls": cls, "units": [k for _, k in ch], "bits": {k: b for _, k in ch},
                             "layers": lay, "ckpt": ckpt_tpl.format(bits=b)})
    for j in jobs: j["keep"] = US.keep_regex(j["cls"], patterns) if j["cls"] != "head" else "lm_head"
    return jobs


def spec_jobs(units, spec, ckpt_tpl):
    """explicit jobs 'cls:LO-HI:bits[,cls:LO-HI:bits...]' (e.g. exp:35-36:3,exp:12-13:2): the targeted follow-up sweep after a plan."""
    jobs = []
    for item in spec.split(","):
        cls, lay, b = item.split(":"); lo, _, hi = lay.partition("-"); lo, hi, b = int(lo), int(hi or lo), int(b)
        us = [f"L{l}.{cls}" for l in range(lo, hi + 1) if f"L{l}.{cls}" in units]
        if not us: raise SystemExit(f"no {cls} unit in layers {lay}")
        jobs.append({"id": f"S_{cls}_L{lay.replace('-', '_')}_b{b}", "cls": cls, "units": us, "bits": {k: b for k in us}, "layers": lay, "ckpt": ckpt_tpl.format(bits=b)})
    for j in jobs: j["keep"] = dict(US.CLASS_PATTERNS).get(j["cls"], ".")
    return jobs


def done_ids(results):
    ids = {}
    if results and os.path.exists(results):
        for l in open(results):
            try: j = json.loads(l)
            except ValueError: continue
            if "kl_mean" in j: ids[j["id"]] = j
    return ids


def cmd_units(a):
    sh = US.read_shapes(a.model)
    pats = list(json.load(open(a.class_patterns)).items()) if a.class_patterns else None
    units = US.build_units(sh, pats)
    for it in filter(None, (a.scale or "").split(",")):                       # packed storage (two 4-bit values per byte...): params of that class x factor
        c, f = it.split("="); f = float(f)
        for u in units.values():
            if u["cls"] == c: u["params"] = int(u["params"] * f); u["per_bit"] *= f
    json.dump({"units": units, "patterns": pats or US.CLASS_PATTERNS}, open(a.o, "w"), indent=1)
    cnt = {}
    for u in units.values(): cnt[u["cls"]] = cnt.get(u["cls"], 0) + 1
    print(f"{len(units)} units {cnt} -> {a.o}")


def load_units(path):
    j = json.load(open(path)); return j["units"], [tuple(p) for p in j.get("patterns", US.CLASS_PATTERNS)]


def cmd_jobs(a):
    units, pats = load_units(a.units)
    bits = [int(x) for x in a.bits.split(",")]
    jobs = spec_jobs(units, a.spec, a.ckpt) if a.spec else make_jobs(units, bits, a.group, a.classes.split(","), a.ckpt, pats)
    for j in jobs: j["keep"] = US.keep_regex(j["cls"], pats) if j["cls"] != "head" else "lm_head"
    json.dump({"jobs": jobs, "rows": a.rows}, open(a.out, "w"), indent=1)
    print(f"{len(jobs)} jobs -> {a.out}")


def cmd_run(a):
    J = json.load(open(a.jobs))["jobs"]; done = done_ids(a.results)
    tpl = open(a.runner).read().strip() if a.runner and os.path.isfile(a.runner) else (a.runner or (DEFAULT_TEMPLATE if a.eval_style else PRINT_TEMPLATE))
    n = 0
    for j in J:
        if j["id"] in done: continue
        line = tpl.format(keep_q=shlex.quote(j["keep"]), **{k: v for k, v in j.items() if k != "keep"})
        if a.limit and n >= a.limit: break
        n += 1
        if a.exec:
            rc = subprocess.call(line, shell=True); print(f"rc={rc} {j['id']}")
        else: print(line)
    print(f"# {n} job(s) to run, {len(done)} already in {a.results}", file=sys.stderr)


def cmd_collect(a):
    units, pats = load_units(a.units)
    J = json.load(open(a.jobs))["jobs"]; done = done_ids(a.results)
    groups = []
    for j in J:
        r = done.get(j["id"])
        if r: groups.append({"id": j["id"], "units": j["units"], "bits": j["bits"], "kl": r["kl_mean"], "top1": r["top1"], "per_domain": r.get("per_domain")})
    for extra in a.groups or []:                                           # hand-written / legacy measurements: [{id, units, bits, kl, top1}]
        groups += json.load(open(extra))
    bits_by_class = {}
    for j in J:
        for b in j["bits"].values(): bits_by_class.setdefault(j["cls"], set()).add(b)
    for g in groups:
        for k, b in g["bits"].items(): bits_by_class.setdefault(units[k]["cls"], set()).add(b)
    for c in (a.fill_bits or "").split(";"):
        if c: cls, bl = c.split("="); bits_by_class.setdefault(cls, set()).update(int(x) for x in bl.split(","))
    bits_by_class = {c: sorted(v) for c, v in bits_by_class.items()}
    table, F = SM.fill(groups, units, bits_by_class)
    for uid, row in table.items():
        for b, e in row.items(): e["bytes"] = US.unit_bytes(units[uid], int(b))
    out = {"sens": table, "groups": groups, "fit": F, "baseline": {"kl": a.baseline_kl, "top1": a.baseline_top1}, "bits_by_class": bits_by_class,
           "fixed_gb": a.fixed_gb, "n_measured_groups": len(groups)}
    json.dump(out, open(a.o, "w"), indent=1)
    nm = sum(1 for r in table.values() for e in r.values() if e["src"] == "measured")
    print(f"{len(groups)} groups, {len(table)} units, {nm} measured entries, fit g={F['g']:.2f} lam={F['lam']:.2f} sigma={F['sigma']:.2f} -> {a.o}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("units"); p.add_argument("model", help="model dir (safetensors headers), shapes.json"); p.add_argument("--class-patterns"); p.add_argument("--scale", help="packed storage, e.g. exp=2 (shapes of packed fp4 experts hold half the weights)"); p.add_argument("-o", default="units.json"); p.set_defaults(f=cmd_units)
    p = sp.add_parser("jobs"); p.add_argument("units"); p.add_argument("--bits", default="2,3"); p.add_argument("--group", type=int, default=2, help="layers per measured group")
    p.add_argument("--classes", default="exp,attn,shared"); p.add_argument("--ckpt", default="PROBE_PACK_B{bits}", help="probe pack dir template ({bits}): the model converted at that width")
    p.add_argument("--spec", help="explicit jobs cls:LO-HI:bits,... (replaces the grid)"); p.add_argument("--rows", type=int, default=16); p.add_argument("--out", default="jobs.json"); p.set_defaults(f=cmd_jobs)
    p = sp.add_parser("run"); p.add_argument("jobs"); p.add_argument("--results", default="RESULTS.jsonl"); p.add_argument("--runner", help="command template or file ({id} {layers} {ckpt} {keep_q} {cls}); default prints a line per job")
    p.add_argument("--eval-style", action="store_true", help="default template = eval_stream.py + mac_heavy line"); p.add_argument("--exec", action="store_true"); p.add_argument("--limit", type=int, default=0); p.set_defaults(f=cmd_run)
    p = sp.add_parser("collect"); p.add_argument("jobs"); p.add_argument("--results", default="RESULTS.jsonl"); p.add_argument("--units", required=True); p.add_argument("--groups", action="append")
    p.add_argument("--baseline-kl", type=float, default=None); p.add_argument("--baseline-top1", type=float, default=None); p.add_argument("--fixed-gb", type=float, default=0.0)
    p.add_argument("--fill-bits", help="extra candidate widths to interpolate, 'exp=2,3,4;attn=3'"); p.add_argument("-o", default="sens.json"); p.set_defaults(f=cmd_collect)
    a = ap.parse_args(); a.f(a)


if __name__ == "__main__": main()
