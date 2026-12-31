#!/usr/bin/env python3
"""gen_targets_v2: every PUBLISHED V1 cell (V1 READMEs + V1_TARGETS.md + V1_TARGETS_RTX.json) -> one targets_v2.json row.

    python3 tools/gen_targets_v2.py --chef DIR --mac-readme F --strix-readme F --strix-results F [--targets IN.json] [--out OUT.json] [--cells-out CELLS.json]

v1_cells(...) returns [{machine, model, metric, ctx, v1, source}] with the metric names tools/v2_scoreboard.py matches:
decode | prefill | spec_decode (Hy4, served speculative decode by context) | spec_prose/spec_chat/spec_code | plain_decode | users_4u.
merge(targets, cells) keeps every existing row (V1 stays the max of the row and the published number) and appends one row per missing published cell.
Cells of models V2 does not ship are listed in EXCLUDED with the reason (the test asserts nothing else is dropped). Standard library only."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrix_table as mt  # noqa: E402

MACHINE = {"strix": "strix", "rtx": "rtx", "mac": "mac"}
MODEL = [("glm", "glm"), ("qwen3.8-flash-next", "flashnext"), ("hy4", "hy4"), ("ds4.1", "ds41"), ("deepseek", "ds41"),
         ("q27", "q27"), ("qwen3.8-27b", "q27"), ("qwen 27b", "q27"), ("qwen 35b", "q35")]
# published V1 cells of models that are not in the V2 release matrix: (machine, model) -> reason
EXCLUDED = {("strix", "mimo"): "MiMo-V2.6-Flash is not in the V2 model set (V1 benchmarks.md only)",
            ("strix", "ds41"): "DS4.1 on Strix dropped by the owner (2026-11-30), SSD expert tier experimental"}


def machine_of(h: str):
    h = h.lower()
    return "strix" if h.startswith("strix") else "rtx" if h.startswith("rtx") else "mac" if h.startswith("mac") else None


def model_of(name: str):
    n = name.lower()
    if "mimo" in n:
        return "mimo"
    return next((v for k, v in MODEL if n.startswith(k) or k in n), None)


def _nums(s: str):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]


def from_targets_md(md: str, rtx_rows: list):
    t, _ = mt.parse_targets(md)
    mt.merge_json(t, rtx_rows)
    out = []
    for (mach, model, metric, ctx), (v1, src) in t.items():
        m, mo = machine_of(mach), model_of(model)
        if not m or not mo:
            continue
        if metric.startswith("spec ") and ctx is None:
            metric, ctx = metric.replace(" ", "_"), "-"
        elif metric.startswith("spec "):
            metric = metric.replace(" ", "_")
        elif metric.startswith("plain "):
            metric = "plain_decode"
        elif metric.startswith("users wall"):
            metric = "users_4u"
        elif metric == "decode" and mo == "hy4":
            metric = "spec_decode"                                  # V1 Hy4 decode cells are speculative (served default)
        out.append({"machine": m, "model": mo, "metric": metric, "ctx": ctx, "v1": v1, "source": str(src)})
    return out


def from_mac_readme(txt: str):
    """'| DeepSeek V4.1 Flash, prefill at 983K | 2199-2291 |' ... (the kyojin-mac speed table)"""
    out = []
    for line in txt.splitlines():
        m = re.match(r"^\|\s*(DeepSeek V4\.1 Flash|Qwen 35B-A3B[^,]*|Qwen 27B NVFP4),\s*(prefill|decode)(?: at)? (\d+K)([^|]*)\|\s*([~\d.\- ]+)\s*\|", line)
        if m:
            nums = _nums(m.group(5))
            out.append({"machine": "mac", "model": model_of(m.group(1)), "metric": m.group(2), "ctx": m.group(3), "v1": max(nums), "source": "kyojin-mac README speed table"})
            continue
        m = re.match(r"^\|\s*DeepSeek V4\.1 Flash, (\d+) sessions, (\d+K), aggregate decode\s*\|\s*([\d.]+)", line)
        if m:
            out.append({"machine": "mac", "model": "ds41", "metric": f"users_decode_{m.group(1)}u", "ctx": m.group(2), "v1": float(m.group(3)), "source": "kyojin-mac README speed table"})
    return out


def from_strix_readme(txt: str):
    """Hy4 table: | 4K | pf 1.9.0 | pf 1.9.1 | spec 1.9.0 | spec 1.9.1 | tau | plain 1.9.0 | plain 1.9.1 |"""
    out = []
    for line in txt.splitlines():
        m = re.match(r"^\|\s*(\d+K)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*[\d.]+\s*\|\s*[-\d.]+\s*\|\s*([-\d.]+)\s*\|\s*$", line)
        if m:
            c = m.group(1)
            out += [{"machine": "strix", "model": "hy4", "metric": "prefill", "ctx": c, "v1": float(m.group(2)), "source": "README Hy4 table 1.9.1"},
                    {"machine": "strix", "model": "hy4", "metric": "spec_decode", "ctx": c, "v1": float(m.group(3)), "source": "README Hy4 table 1.9.1"}]
            if m.group(4) != "-":
                out.append({"machine": "strix", "model": "hy4", "metric": "plain_decode", "ctx": c, "v1": float(m.group(4)), "source": "README Hy4 table 1.9.1"})
    return out


def from_strix_results(txt: str):
    """benchmarks.md: the prefill+spec table and the decode-by-context table (Qwen3.8-Flash-Next, GLM, MiMo)"""
    out = []
    ctxs = ["8K", "32K", "64K", "128K", "256K", "500K"]
    for line in txt.splitlines():
        if not line.startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        mo = model_of(cols[0]) if cols else None
        if mo is None or cols[0] == "Model":
            continue
        if len(cols) == 11:                                           # Model | Pack | pf x6 | spec prose | chat | code
            for c, v in zip(ctxs, cols[2:8]):
                if re.fullmatch(r"[\d.]+", v):
                    out.append({"machine": "strix", "model": mo, "metric": "prefill", "ctx": c, "v1": float(v), "source": "benchmarks.md prefill table"})
            for k, v in zip(("prose", "chat", "code"), cols[8:11]):
                out.append({"machine": "strix", "model": mo, "metric": f"spec_{k}", "ctx": "-", "v1": float(v), "source": "benchmarks.md prefill table"})
        elif len(cols) == 7:                                          # Model | decode x6
            for c, v in zip(ctxs, cols[1:7]):
                if re.fullmatch(r"[\d.]+", v):
                    out.append({"machine": "strix", "model": mo, "metric": "decode", "ctx": c, "v1": float(v), "source": "benchmarks.md decode-by-context table"})
    return out


def v1_cells(chef: str, mac_readme: str, strix_readme: str, strix_results: str) -> list:
    rd = lambda p: open(p, encoding="utf-8").read()                     # noqa: E731
    cells = from_targets_md(rd(os.path.join(chef, "V1_TARGETS.md")), json.load(open(os.path.join(chef, "V1_TARGETS_RTX.json"))))
    cells += from_mac_readme(rd(mac_readme)) + from_strix_readme(rd(strix_readme)) + from_strix_results(rd(strix_results))
    best = {}
    for c in cells:
        k = (c["machine"], c["model"], c["metric"], c["ctx"])
        if k not in best or c["v1"] > best[k]["v1"]:
            best[k] = c
    return sorted(best.values(), key=lambda c: (c["machine"], c["model"], c["metric"], str(c["ctx"])))


# Published V1 cells carry the legacy model key; the V2 target split names the model
# explicitly (Mac q35 = Qwen3.5-35B-A3B qwen3_5_moe pack, distinct from Qwen4-35B-A3B).
V1_TARGET_MODEL = {("mac", "q35"): "qwen35"}


def key(r: dict):
    m, mo = r["machine"], r["model"]
    return (m, V1_TARGET_MODEL.get((m, mo), mo), r["metric"], r.get("ctx"))


def split_excluded(cells: list):
    return [c for c in cells if (c["machine"], c["model"]) not in EXCLUDED], [c for c in cells if (c["machine"], c["model"]) in EXCLUDED]


def merge(targets: list, cells: list):
    rows = [dict(r) for r in targets]
    idx = {key(r): r for r in rows}
    added, raised = [], []
    for c in cells:
        r = idx.get(key(c))
        if r is None:
            r = {"machine": c["machine"], "model": c["model"], "metric": c["metric"], "ctx": c["ctx"], "v1": c["v1"], "target": c["v1"], "stretch": None,
                 "ceiling": None, "rule": "V1 parity", "note": c["source"], "v1_same_harness": False}
            rows.append(r)
            idx[key(c)] = r
            added.append(key(c))
        elif r.get("v1") and c["v1"] > r["v1"]:
            raised.append((key(c), r["v1"], c["v1"]))
            r["v1"] = c["v1"]
            r["target"] = max(r.get("target") or 0, c["v1"])
        elif r.get("v1") is None:
            r["v1"] = c["v1"]
            r["target"] = max(r.get("target") or 0, c["v1"])
            raised.append((key(c), None, c["v1"]))
    return rows, added, raised


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--chef", required=True)
    ap.add_argument("--mac-readme", required=True)
    ap.add_argument("--strix-readme", required=True)
    ap.add_argument("--strix-results", required=True)
    ap.add_argument("--targets", help="existing targets_v2.json (default: CHEF/targets_v2.json)")
    ap.add_argument("--out")
    ap.add_argument("--cells-out")
    a = ap.parse_args(argv)
    cells, excl = split_excluded(v1_cells(a.chef, a.mac_readme, a.strix_readme, a.strix_results))
    tg = json.load(open(a.targets or os.path.join(a.chef, "targets_v2.json")))
    rows, added, raised = merge(tg, cells)
    print(f"published V1 cells {len(cells)} (+{len(excl)} excluded), rows {len(tg)} -> {len(rows)}, added {len(added)}, V1 raised {len(raised)}")
    for k in added:
        print("  +", *k)
    for k, o, n in raised:
        print("  ^", *k, o, "->", n)
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)
        open(a.out, "a").write("\n")
    if a.cells_out:
        json.dump({"cells": cells, "excluded": excl}, open(a.cells_out, "w"), indent=1)
        open(a.cells_out, "a").write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
