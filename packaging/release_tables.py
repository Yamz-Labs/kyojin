#!/usr/bin/env python3
"""Render the public README speed tables from the scoreboard rows.

    python3 tools/v2_scoreboard.py --sha SHA --targets T.json --json RUN/matrix_bench.json > rows.json
    python3 packaging/release_tables.py rows.json [--machine mac] > tables.md

One table per machine; one row per model; one column per (metric, ctx) cell.
A cell shows the V2 value, the ratio against V1 when known, and '*' when the
value was carried from an older engine SHA. Missing cells print '?', never a guess.
Input is either the JSON list printed by `v2_scoreboard.py --json` or a path to it.
"""
import argparse
import json
import sys

MACHINE_NAMES = {"mac": "Mac Studio", "rtx": "RTX 3090", "strix": "Strix Halo"}


def fmt(v):
    return "?" if v is None else (f"{v:.0f}" if v >= 100 else f"{v:.1f}")


def cell(r):
    if r is None or r.get("v2") is None:
        return "?"
    s = fmt(r["v2"])
    if r.get("carried"):
        s += "*"
    if r.get("ratio") is not None:
        s += f" ({r['ratio']:.2f}x)"
    if r.get("status") in ("FAIL", "INVALID"):
        s += " !"
    return s


def render(rows, machine=None):
    out = []
    machines = sorted({r["machine"] for r in rows})
    for m in machines:
        if machine and m != machine:
            continue
        mr = [r for r in rows if r["machine"] == m]
        cols = []
        for r in mr:
            k = (r["metric"], r.get("ctx") or "-")
            if k not in cols:
                cols.append(k)
        models = []
        for r in mr:
            if r["model"] not in models:
                models.append(r["model"])
        idx = {(r["model"],) + (r["metric"], r.get("ctx") or "-"): r for r in mr}
        out.append(f"### {MACHINE_NAMES.get(m, m)}\n")
        head = ["Model"] + [f"{a} {c}" if c != "-" else a for a, c in cols]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join(["---"] * len(head)) + "|")
        for mod in models:
            out.append("| " + " | ".join([mod] + [cell(idx.get((mod,) + c)) for c in cols]) + " |")
        out.append("")
    out.append("`*` carried from an older engine SHA; `(Nx)` = ratio vs V1; `!` = failed or invalid cell.")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rows", help="JSON from v2_scoreboard.py --json")
    ap.add_argument("--machine")
    a = ap.parse_args(argv)
    print(render(json.load(open(a.rows)), a.machine))
    return 0


if __name__ == "__main__":
    sys.exit(main())
