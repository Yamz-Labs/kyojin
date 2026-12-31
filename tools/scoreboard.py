#!/usr/bin/env python3
"""scoreboard: V2 vs V1 vs best competitor vs roofline, per machine x model, plus LOC removed per merge. CPU only, no server.

    python3 tools/scoreboard.py [--cells state/scoreboard_cells.json] [--out state/SCOREBOARD.md] [--base dfe1daa08] [--trunk HEAD]

Input = a cells JSON where every number is a MEASURED value with engine SHA and source (raw json dir / LOG line / doc). Nothing is estimated:
a missing cell prints "not measured". Columns: pf 8K/32K/128K, dec 1u/4u/8u. Per cell: trunk value (+ SHA, commits behind trunk), V1 and
V2/V1 ratio, best competitor (engine, source), roofline % (bytes/token / bandwidth, or a quoted % of peak), status vs the 0.95x bar
(AGENTS.md): GREEN >= 1.0, RED < 1.0 (owner named), NO_V1 / NOT-COMPARABLE when V1 does not exist or cannot be compared (then the
competitor ratio is shown, RED-COMP below 0.95). Arms (list) are averaged. Stale = the measurement is older than STALE_AFTER_H hours
(one parameter): cell `t` (ISO time or epoch of the measurement) or, when a cell carries none, the commit time of its engine SHA (the
earliest it could have been measured). Commits behind trunk (rev-list sha..trunk) and the SHA stay as information, never as staleness.
Curves: state/ladders/<machine>__<model>[__<sha>].json = tools/ctx_ladder.py output; each rung vs the 8K value, bar 0.90.
LOC block: git diff --shortstat per first-parent commit of the trunk since --base.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time

COLS = ["pf8K", "pf32K", "pf128K", "dec1u", "dec4u", "dec8u"]
BAR = 1.0
STALE_AFTER_H = 12.0            # a cell is STALE when measured more than this many hours ago (one parameter)


def git(*a, cwd=None):
    try:
        return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def mean(v):
    if v is None:
        return None
    return statistics.fmean(v) if isinstance(v, list) else float(v)


def fmt(x):
    x = None if x is None else float(x)
    return "-" if x is None else (f"{x:.0f}" if x >= 1000 else f"{x:.1f}")


def owner_for(owners, m, col):
    for k in (f"{m}:{col}", f"{m}:{col[:2]}", f"{m}:{col[:3]}"):
        if k in owners:
            return owners[k]
    return owners.get("default", "unassigned")


def ts_of(v):
    """cell measurement time -> epoch seconds. ISO 8601 string (naive = local time) or a number; None when absent/unreadable."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except ValueError:
        pass
    try:
        return dt.datetime.fromisoformat(str(v).strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def commit_time(sha, cwd):
    """commit time of the cell's engine SHA -> epoch seconds (None when the SHA does not resolve)"""
    if not sha or not git("rev-parse", "-q", "--verify", str(sha) + "^{commit}", cwd=cwd):
        return None
    t = git("log", "-1", "--format=%ct", str(sha), cwd=cwd)
    return float(t) if t else None


def measured_at(c, cwd):
    """when the cell was measured: its own `t`, else the commit time of its SHA (the earliest it could have been measured)"""
    return ts_of(c.get("t")) or commit_time(c.get("sha"), cwd)


def behind(sha, trunk, cwd):
    if not git("rev-parse", "-q", "--verify", sha + "^{commit}", cwd=cwd):
        return None
    n = git("rev-list", "--count", f"{sha}..{trunk}", cwd=cwd)
    return int(n) if n is not None else None


TMODEL = {"qwen35": "q35", "flashnext": "fn", "inkling2": "ink2"}
TMACH = {"mac": ["mac"], "rtx": ["rtx"], "strix": ["strix1", "strix2"]}


def target_col(t):
    """targets_v2.json (metric, ctx) -> cells column. decode at 8K or 1u = dec1u (matrix convention); others keep their ctx."""
    m, c = t["metric"], str(t["ctx"])
    if m in ("prefill", "prefill_rand"):
        return ("pf" if m == "prefill" else "pfrand") + c
    if m in ("users_4u", "users_decode_4u"):
        return "dec4u"
    if m == "decode":
        return "dec1u" if c in ("8K", "1u") else "dec" + c
    return m + c


def target_refs(path):
    """every V1 reference of targets_v2.json -> {(m, mod, col): v1}; entries without V1 are not references"""
    refs = {}
    if not path or not os.path.exists(path):
        return refs
    for t in json.load(open(path)):
        if t.get("v1") is None:
            continue
        mod = TMODEL.get(t["model"], t["model"])
        for m in TMACH.get(t["machine"], [t["machine"]]):
            refs[(m, mod, target_col(t))] = t["v1"]
    return refs


CURVE_BAR = 0.90
CURVE_COLS = [("pf_tps", "pf"), ("dec1_tps", "dec1u"), ("dec4u_tps", "dec4u"), ("dec8u_tps", "dec8u")]


def load_curves(d):
    """state/ladders/<machine>__<model>[__<sha>].json = one tools/ctx_ladder.py output; newest file per (machine, model) wins.
    Optional keys machine / label / sha in the JSON override the file name."""
    best = {}
    if not d or not os.path.isdir(d):
        return []
    for fn in sorted(os.listdir(d)):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(d, fn)
        try:
            j = json.load(open(path))
        except ValueError:
            continue
        parts = fn[:-5].split("__")
        m = j.get("machine") or (parts[0] if len(parts) > 1 else "?")
        mod = j.get("label") or (parts[1] if len(parts) > 1 else parts[0])
        sha = j.get("sha") or (parts[2] if len(parts) > 2 else "?")
        k = (m, mod)
        if k not in best or os.path.getmtime(path) >= best[k][0]:
            best[k] = (os.path.getmtime(path), dict(machine=m, model=mod, sha=sha, file=fn, rows=j.get("rows", [])))
    out = []
    for c in (v[1] for v in best.values()):
        rows = c["rows"]
        ref = next((r for r in rows if r.get("rung") == 8192), rows[0] if rows else None)
        c["ref"] = ref
        c["cells"] = []
        for r in rows:
            cells = {}
            for key, name in CURVE_COLS:
                v, rv = r.get(key), (ref or {}).get(key)
                if v is None or not rv:
                    cells[name] = None
                else:
                    cells[name] = (v, v / rv)
            c["cells"].append((r, cells))
        c["red"] = sum(1 for _, cs in c["cells"] for x in cs.values() if x and x[1] < CURVE_BAR)
        c["ok"] = sum(1 for _, cs in c["cells"] for x in cs.values() if x and x[1] >= CURVE_BAR)
        c["maxrung"] = max((r["rung"] for r in rows if r.get("key") == "HIT"), default=0)
        out.append(c)
    return sorted(out, key=lambda c: (c["machine"], c["model"]))


def curve_lines(curves):
    L = [f"## Context curves (tools/ctx_ladder.py JSON in state/ladders/): each rung vs the first (8K) value, bar {CURVE_BAR:.2f}x", ""]
    if not curves:
        return L + ["- no ladder run yet", ""]
    for c in curves:
        lab = lambda n: f"{n // 1048576}M" if n >= 1048576 and n % 1048576 == 0 else f"{n // 1024}K"
        L += [f"### {c['machine']} {c['model']} ({c['file']}, sha {c['sha']}): {c['ok']} cells >= {CURVE_BAR:.2f}x, {c['red']} below, "
              f"pass-key HIT up to {lab(c['maxrung']) if c['maxrung'] else 'none'}", "",
              "| rung | pass-key | pf tok/s | dec1u | dec4u | dec8u |", "|---|---|---|---|---|---|"]
        for r, cs in c["cells"]:
            def f(x):
                return "-" if x is None else f"{fmt(x[0])} = {x[1]:.2f}x" + ("" if x[1] >= CURVE_BAR else " RED")
            L.append(f"| {lab(r['rung'])} | {r.get('key', '-')} | " + " | ".join(f(cs[n]) for _, n in CURVE_COLS) + " |")
        L.append("")
    return L


def build(data, trunk, cwd, refs=None, now=None, stale_after_h=STALE_AFTER_H):
    refs = refs or {}
    now = time.time() if now is None else float(now)
    for c in data["cells"]:
        if c.get("v1") is None and (c["m"], c["mod"], c["col"]) in refs:
            c["v1"] = refs[(c["m"], c["mod"], c["col"])]
            c["v1src"] = "chef/targets_v2.json"
    comps = {(c["m"], c["mod"], c["col"]): c for c in data.get("competitors", []) if c.get("v") is not None}
    roofs = {(r["m"], r["mod"], r["col"]): r for r in data.get("roofline", [])}
    rows = []
    for c in data["cells"]:
        v, v1 = mean(c["v"]), mean(c.get("v1"))
        comp = comps.get((c["m"], c["mod"], c["col"]))
        ratio = v / v1 if (v1 and c.get("cmp", True)) else None
        cr = v / comp["v"] if comp else None
        if c.get("invalid"):                                   # a cell whose raw run broke its own contract (pf cached_tokens > 0): never a number
            ratio, status = None, "INVALID"
        elif ratio is not None:
            status = "GREEN" if ratio >= BAR else "RED"
        elif v1 and not c.get("cmp", True):
            status = "NOT-COMPARABLE"
        else:
            status = "NO_V1"
        weak = comp is not None and ("other hardware" in comp.get("note", "") or "different model" in comp.get("note", ""))
        if status in ("NO_V1", "NOT-COMPARABLE") and comp is not None and cr is not None and cr < BAR and not weak:
            status += "/RED-COMP"
        roof = None
        r = roofs.get((c["m"], c["mod"], c["col"]))
        if r:
            if "pct" in r:
                roof = f"{r['pct']}% ({r['src'].split(' ')[0]})"
            else:
                bw = data["machines"][c["m"]]["bw_gbs"]
                roof = f"{100 * v * r['bytes_gb'] / bw:.0f}% ({r['bytes_gb']} GB/tok / {bw} GB/s)"
        n = behind(c["sha"], trunk, cwd)
        t = measured_at(c, cwd)
        age_h = None if t is None else max(0.0, (now - t) / 3600.0)
        stale = age_h is None or age_h > stale_after_h
        rows.append(dict(c, vm=v, v1m=v1, ratio=ratio, comp=comp, cr=cr, weak=weak, status=status, roof=roof, behind=n,
                         measured=t, age_h=age_h, stale=stale,
                         owner=owner_for(data["owners"], c["m"], c["col"]) if "RED" in status else "-"))
    return rows


def grid_cell(r):
    if r is None:
        return "not measured"
    if r["status"] == "INVALID":
        return "INVALID"
    s = fmt(r["vm"])
    if r["ratio"] is not None:
        s += f" / V1 {fmt(r['v1m'])} = {r['ratio']:.2f}x {r['status']}"
    elif r["status"].startswith("NOT-COMP"):
        s += f" (V1 {fmt(r['v1m'])} not comparable)"
    if r["cr"] is not None and r["ratio"] is None:
        s += f" / comp {fmt(r['comp']['v'])}" + ("" if r["weak"] else f" = {r['cr']:.2f}x") + (" RED-COMP" if "RED-COMP" in r["status"] else "")
    return s


def loc_block(base, trunk, cwd):
    out = ["| commit (first-parent) | subject | files | + | - | net |", "|---|---|---:|---:|---:|---:|"]
    tot = [0, 0, 0]
    lines = git("log", "--first-parent", "--reverse", "--format=%h%x09%s", f"{base}..{trunk}", cwd=cwd)
    for ln in (lines or "").splitlines():
        h, s = ln.split("\t", 1)
        st = git("diff", "--shortstat", f"{h}^1", h, cwd=cwd) or ""
        nums = {k: 0 for k in ("files", "ins", "del")}
        for part in st.split(","):
            p = part.split()
            if not p:
                continue
            key = "files" if "file" in part else "ins" if "insertion" in part else "del" if "deletion" in part else None
            if key:
                nums[key] = int(p[0])
        if not st:
            continue
        tot[0] += nums["ins"]
        tot[1] += nums["del"]
        tot[2] += 1
        if len(s) > 70:
            s = s[:67] + "..."
        out.append(f"| {h} | {s} | {nums['files']} | +{nums['ins']} | -{nums['del']} | {nums['ins'] - nums['del']:+d} |")
    whole = git("diff", "--shortstat", base, trunk, cwd=cwd) or "n/a"
    out.append("")
    out.append(f"First-parent commits listed: {tot[2]}; sum +{tot[0]} / -{tot[1]}. Whole range {base}..{trunk} (git diff --shortstat): {whole}.")
    return out


def main():
    ap = argparse.ArgumentParser()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--cells", default=os.path.join(root, "state", "scoreboard_cells.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--targets", default=os.path.join(root, "state", "targets_v2.json"))
    ap.add_argument("--ladders", default=os.path.join(root, "state", "ladders"))
    ap.add_argument("--base", default="dfe1daa08")
    ap.add_argument("--stale-hours", type=float, default=STALE_AFTER_H, help="a cell is STALE when measured more than this many hours ago")
    ap.add_argument("--trunk", default="HEAD")
    a = ap.parse_args()
    data = json.load(open(a.cells))
    head = git("rev-parse", "--short=9", a.trunk, cwd=root) or a.trunk
    when = git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M", a.trunk, cwd=root) or "?"
    refs = target_refs(a.targets)
    rows = build(data, a.trunk, root, refs, stale_after_h=a.stale_hours)
    by = {(r["m"], r["mod"], r["col"]): r for r in rows}
    L = [f"# Kyojin V2 scoreboard (trunk {head}, commit {when}; generated by tools/scoreboard.py, do not edit by hand)", "",
         f"Source = measured numbers only (cells JSON: SHA + raw dir/LOG per cell). `not measured` = no measurement exists. Bar = {BAR}x V1 (AGENTS.md); "
         f"STALE = measured more than {a.stale_hours:g} h ago (cell `t`, else the commit time of its SHA; SHA and commits behind are info only). Arms are averaged. Competitor numbers are second-hand (public pages, source+date given), other hardware where noted.", ""]
    n = len(rows)
    red = [r for r in rows if "RED" in r["status"] and r["status"] != "INVALID"]
    green = [r for r in rows if r["status"] == "GREEN"]
    inv = [r for r in rows if r["status"] == "INVALID"]
    stale = [r for r in rows if r["stale"]]
    have = {(r["m"], r["mod"], r["col"]) for r in rows}
    unm = sorted(k for k in refs if k not in have)
    L += [f"**SUMMARY green {len(green)} / red {len(red)} / invalid {len(inv)} / unmeasured V1 refs {len(unm)} (of {len(refs)} refs in targets_v2.json x machines); stale {len(stale)} of {n} cells**", ""]
    cv = load_curves(a.ladders)
    L += [f"**CURVES {sum(1 for c in cv if not c['red'] and c['ok'])} flat / {sum(1 for c in cv if c['red'])} not flat / ladders {len(cv)}**", ""]
    L += [f"**cells {n} | GREEN {len(green)} | RED {len(red)} | INVALID {len(inv)} | no V1 or not comparable {n - len(green) - len(red) - len(inv)} | stale (> {a.stale_hours:g} h old) {len(stale)}**", ""]
    # grid per machine
    for m, mi in data["machines"].items():
        mods = [k for k in data["models"] if any(r["m"] == m and r["mod"] == k for r in rows)]
        if not mods:
            continue
        L += [f"## {m}: {mi['label']} (BW {mi['bw_gbs']} GB/s: {mi['bw_src']})", "",
              "| model | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
        for k in mods:
            L.append(f"| {k} | " + " | ".join(grid_cell(by.get((m, k, c))) for c in COLS) + " |")
        L.append("")
    # detail
    L += ["## Detail (one line per measured cell)", "",
          "| machine | model | cell | trunk | SHA (behind) | v1.9.1 / V1 | V2/V1 | best competitor | roofline | status | owner (red) | source | note |",
          "|---|---|---|---:|---|---:|---:|---|---|---|---|---|---|"]
    for r in rows:
        comp = r["comp"]
        cs = f"{fmt(comp['v'])} {comp['eng']} ({comp['src']}){' - ' + comp['note'] if comp.get('note') else ''}" if comp else "none cited"
        bh = "?" if r["behind"] is None else r["behind"]
        stl = " STALE" + (f" {r['age_h']:.0f}h" if r["age_h"] is not None else " (age?)") if r["stale"] else ""
        v1 = "-" if r["v1m"] is None else f"{fmt(r['v1m'])} ({r['v1src']})"
        rs = "-" if r["ratio"] is None else f"{r['ratio']:.3f}"
        L.append(f"| {r['m']} | {r['mod']} | {r['col']} | {fmt(r['vm'])} | {r['sha']} (-{bh}{stl}) | {v1} | {rs} | {cs} | {r['roof'] or 'not measured: no bytes/token source'} | {r['status']} | {r['owner']} | {r['src']} | {r.get('note', '')} |")
    L += ["", f"## Unmeasured V1 references ({len(unm)}): in targets_v2.json, no cell yet", "",
          "| machine | model | cell | V1 |", "|---|---|---|---:|"]
    L += [f"| {m} | {mod} | {col} | {fmt(refs[(m, mod, col)])} |" for m, mod, col in unm]
    curves = load_curves(a.ladders)
    L += [""] + curve_lines(curves)
    L += ["## Red rows and owners", ""]
    for r in sorted(red, key=lambda r: r["ratio"] if r["ratio"] is not None else 9):
        rt = f"{r['ratio']:.2f}x" if r["ratio"] is not None else f"comp {r['cr']:.2f}x"
        L.append(f"- {r['m']} {r['mod']} {r['col']}: {fmt(r['vm'])} ({rt}) -> {r['owner']}")
    if not red:
        L.append("- none")
    L += ["", f"## LOC per merge on trunk since {a.base}", ""] + loc_block(a.base, a.trunk, root) + [""]
    text = "\n".join(L)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)
        print(f"wrote {a.out}: green {len(green)} / red {len(red)} / invalid {len(inv)} / unmeasured {len(unm)} ; {n} cells, {len(stale)} stale")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
