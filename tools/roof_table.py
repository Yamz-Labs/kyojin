#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""roof_table: ONE table of "percent of hardware ceiling" per generic op class, per flagship x backend x regime, plus the ranked work list.

    python tools/roof_table.py [--root DIR ...] [--scoreboard SCOREBOARD.md] [-o ROOF.md]

Input = op_profile JSON v1 files (tools/op_profile.py; schema docs/OP_PROFILE_SCHEMA.md) found under --root (default: the work tree;
the newest profile per machine x flagship x goal x ctx x rows wins). Nothing is measured here and nothing is invented: a cell without a
profile is UNMEASURED.

Cell = achieved / ceiling = floor_ms / measured_ms of the op class, floor = bytes / measured bandwidth (decode) or FLOPs / measured peak
(prefill), both stored in the profile. 100 % = the class runs at the hardware limit. Classes with no bytes/FLOPs (glue, host) have no
ceiling: their whole time counts as loss. Share = class ms / sum of class ms (the weight of the cell). Rank = share x (1 - achieved), the
fraction of the pass that a perfect kernel of that class would give back. The top 5 are the work list.
Predicted tok/s = rows / sum of kernel class ms of the eager profile (the executor's between-node python time is dropped: a served pass is compiled); served = SCOREBOARD cell; the difference is the glue / schedule gap.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import optable_gen as G  # noqa: E402

HW = os.path.expanduser("~/work")
FLAGSHIPS = {"nano": "Nano", "q35": "Qwen4-35B", "ds41": "DS4.1"}   # profile model name (prefix) -> label
BACKEND = {"mac": "MLX/Mac", "strix": "ROCm/Strix", "rtx": "CUDA/RTX"}
ROWS = [
    ("dense", "dense GEMM/GEMV"),
    ("moe", "MoE grouped experts"),
    ("attn", "attention (+window/indexer)"),
    ("scan", "scan / recurrence"),
    ("glue", "norms + elementwise glue"),
    ("host", "sampling + host loop"),
]
ROW_IDS = [r for r, _ in ROWS]
NEEDS_BYTES = ("dense", "moe", "attn", "scan")      # classes that always read weights/KV: a zero floor means the profile could not cost them


def flagship(model: str):
    m = model.lower()
    if "smallpf" in m:
        return None
    for k in FLAGSHIPS:
        if m.startswith(k) or (k == "q35" and m.startswith("qwen")) or (k == "nano" and m.startswith("nemochonk") and "nano" in m):
            return k
    return None


def op_row(o) -> str:
    """generic op row of one profiled op (class from op_profile, node = sub-kind)."""
    c, n = o.get("class"), (o.get("node") or "")
    if c == "dense_linear":
        return "dense"
    if c in ("moe_experts", "moe_router"):
        return "moe"
    if c == "attention":
        return "scan" if re.search(r"gdn|scan|ssm|mamba|delta|linattn|recurr", n) else "attn"
    if c == "lm_head":
        return "host" if "sampl" in n else "dense"
    if c in ("launch_gaps", "host_syncs") or "between nodes" in n:
        return "host"
    if "indexer" in n:
        return "attn"
    return "glue"           # norm, rope, mhc, glue


def aggregate(p):
    """-> {row: [ms, bytes, flops]}, wall_ms. Floors are summed per row from the op floors (no cross-op averaging)."""
    prefill = p["goal"] == "prefill"
    bw, pk = (p.get("bandwidth_gbs") or 0) * 1e9, (p.get("flops_peak_tflops") or 0) * 1e12
    out = {r: [0.0, 0.0] for r in ROW_IDS}                     # ms, floor_ms
    for o in p.get("ops", []):
        if "between nodes" in (o.get("node") or ""):          # python executor overhead of the EAGER profile: not part of a compiled/served pass
            continue
        r = op_row(o)
        ms = o.get("ms") or 0.0
        amount = (o.get("flops") if prefill else o.get("bytes")) or 0
        rate = pk if prefill else bw
        out[r][0] += ms
        out[r][1] += amount / rate * 1e3 if rate else 0.0
    return out


def load_profiles(roots):
    best = {}
    for root in roots:
        for f in glob.glob(os.path.join(root, "**", "*.json"), recursive=True):
            b = os.path.basename(f)
            if not b.startswith(tuple(BACKEND) ) or "/wt" in f or "node_modules" in f:
                continue
            try:
                p = json.load(open(f))
            except Exception:
                continue
            if not isinstance(p, dict) or p.get("schema") != 1 or not p.get("ops") or not p.get("machine"):
                continue
            fl = flagship(p.get("model", ""))
            if fl is None:
                continue
            p["_path"], p["_fl"] = f, fl
            key = (p["machine"], fl, p["goal"], p["ctx"], p.get("rows_per_pass"))
            rank = (p.get("date") or "", os.path.getmtime(f))
            if key not in best or rank > best[key][0]:
                best[key] = (rank, p)
    return {k: v[1] for k, v in best.items()}


def pick(profs, machine, fl, regime):
    """regime 'dec' = decode_t1 at ctx nearest 8K (<= 8K preferred); 'pf' = prefill with chunk rows >= 2048 at ctx nearest 8K; 'rows' = decode_rows R=4."""
    goal = {"dec": "decode_t1", "pf": "prefill", "rows": "decode_rows"}[regime]
    c = [p for k, p in profs.items() if k[0] == machine and k[1] == fl and k[2] == goal
         and (regime != "pf" or (p.get("rows_per_pass") or 0) >= 2048) and (regime != "rows" or p.get("rows_per_pass") == 4)]
    if not c:
        return None
    return min(c, key=lambda p: (abs(p["ctx"] - 8192) + (0 if p["ctx"] <= 8192 else 1), -(p.get("rows_per_pass") or 0)))


def served_cells(path):
    """SCOREBOARD.md rows '| machine | model | cell | value | ...' -> {(machine, model, cell): value}."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for ln in open(path, errors="replace"):
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) > 4 and c[0] in ("mac", "strix1", "strix2", "rtx") and re.match(r"^[\d.]+$", c[3]):
            out.setdefault((c[0].replace("strix1", "strix").replace("strix2", "strix"), c[1], c[2]), float(c[3]))
    return out


def build(profs, served):
    cells = []            # (rank, fl, machine, regime, row, share, pct)
    lines, gaps, odd = [], [], []
    active = [m for m in BACKEND if any(k[0] == m for k in profs)]
    for fl, label in FLAGSHIPS.items():
        lines += [f"### {label}", "| op class | " + " | ".join(f"{BACKEND[m]} {rg}" for m in active for rg in ("dec T=1", "R=4", "pf")) + " |",
                  "|---|" + "---|" * (3 * len(active))]
        cols = {}
        for m in active:
            for rg in ("dec", "rows", "pf"):
                p = pick(profs, m, fl, rg)
                if not p:
                    continue
                a = aggregate(p)
                tot = sum(v[0] for v in a.values()) or 1.0
                rows = p.get("rows_per_pass") or 1
                cols[(m, rg)] = (a, tot, p)
                for r in ROW_IDS:
                    ms, fl_ms = a[r]
                    if ms > 0 and not (r in NEEDS_BYTES and fl_ms <= 0):      # no bytes/FLOPs in the profile: unknown, never 0 %
                        pct = min(fl_ms / ms, 1.0)
                        cells.append(((ms / tot) * (1 - pct), fl, m, rg, r, ms / tot, pct, p["ctx"]))
                # predicted vs served
                pred = (rows if rg == "pf" else 1) * 1000.0 / tot
                key = (m, {"nano": "nano", "q35": "q35", "ds41": "ds41"}[fl], {"dec": "dec1u", "pf": "pf8K"}.get(rg))
                sv = served.get(key)
                if rg != "rows":
                    gaps.append((fl, m, rg, p["ctx"], pred, sv))
        for r, name in ROWS:
            row = [name]
            for m in active:
                for rg in ("dec", "rows", "pf"):
                    if (m, rg) not in cols:
                        row.append("n/a" if fl == "ds41" and m != "mac" else "UNMEASURED")
                        continue
                    a, tot, p = cols[(m, rg)]
                    ms, fl_ms = a[r]
                    row.append("-" if ms <= 0 else "no-bytes" if r in NEEDS_BYTES and fl_ms <= 0 else f"{min(fl_ms / ms, 1.0) * 100:.0f}% (w{ms / tot * 100:.0f})")
            lines.append("| " + " | ".join(row) + " |")
        for (m, rg), c in cols.items():
            if c[2]["ctx"] != 8192:
                odd.append(f"{label} {BACKEND[m]} {rg}@{c[2]['ctx']}")
    if odd:
        lines.append("ctx 8192 except: " + ", ".join(odd))
    return lines, sorted(cells, reverse=True), gaps


def render(profs, served, cmd):
    lines, cells, gaps = build(profs, served)
    out = ["# ROOF - percent of hardware ceiling per generic op (regenerated by `" + cmd + "`; do not edit)",
           "Cell = floor/measured of the op class (decode floor = bytes/BW, prefill floor = FLOPs/peak, both measured in the profile), (wN) = N % of the pass time.",
           "Glue/host classes have no ceiling (0 %: all their time is loss). Source = newest op_profile JSON per cell (eager executor, per-op sync, ctx nearest 8K: Mac decode cells are",
           "a lower bound, small ops pay the sync). n/a = DS4.1 (415 GB pack) fits Mac only; UNMEASURED = no profile; no-bytes = profile could not cost the class (excluded from ranking).", ""]
    out += [x for x in lines if x]
    off = [BACKEND[m] for m in BACKEND if not any(k[0] == m for k in profs)]
    out.append("No profile on: " + (", ".join(off) or "-") + " (UNMEASURED; RTX is off)." if off else "")
    out.append("")
    out.append("## Work list: rank = share x (1 - achieved) = share of the pass a perfect kernel gives back (top 5)")
    names = dict(ROWS)
    for i, (rk, fl, m, rg, r, sh, pct, ctx) in enumerate(cells[:5], 1):
        out.append(f"{i}. {FLAGSHIPS[fl]} {BACKEND[m]} {({'dec': 'decode T=1', 'rows': 'R=4 rows', 'pf': 'prefill'})[rg]}@{ctx}: {names[r]} at {pct * 100:.0f}% of ceiling, {sh * 100:.0f}% of the pass -> {rk * 100:.0f}% recoverable" + (" [eager per-op sync, confirm served]" if m == "mac" and rg != "pf" else ""))
    out.append("")
    out.append("## Predicted tok/s (1 / sum of kernel ms) / served tok/s (ratio): the gap = glue / schedule / compiled path / spec (served dec may use spec)")
    for fl, label in FLAGSHIPS.items():
        parts = [f"{BACKEND[m].split('/')[1]} {'dec' if rg == 'dec' else 'pf'}@{ctx // 1024}K {pred:.0f}/{sv:g} ({pred / sv:.2f})" if sv else
                 f"{BACKEND[m].split('/')[1]} {'dec' if rg == 'dec' else 'pf'}@{ctx // 1024}K {pred:.0f}/-" for f2, m, rg, ctx, pred, sv in gaps if f2 == fl]
        out.append(f"- {label}: " + "; ".join(parts))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", action="append", default=None)
    ap.add_argument("--scoreboard", default=os.path.join(HW, "state", "SCOREBOARD.md"))
    ap.add_argument("-o", "--out", default=os.path.join(HW, "state", "ROOF.md"))
    a = ap.parse_args(argv)
    roots = a.root or [os.path.join(HW, d) for d in ("roof/json", "raw", "optable", "scratch-mac-pfb/json")]
    profs = load_profiles([r for r in roots if os.path.isdir(r)])
    text = render(profs, served_cells(a.scoreboard), "python tools/roof_table.py")
    open(a.out, "w").write(text)
    print(f"{len(profs)} profiles -> {a.out} ({text.count(chr(10))} lines)")


if __name__ == "__main__":
    main()
