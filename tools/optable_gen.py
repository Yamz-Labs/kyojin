#!/usr/bin/env python3
"""Generate the per-(machine, model) OP TABLE markdown from op_profile JSON v1 files.

Usage:
  optable_gen.py prof1.json [prof2.json ...] [-o table.md] [--rules rules.json] [--owners owners.json]
  optable_gen.py prof.json --check-rules          # list kernels no rule matches
  optable_gen.py --from-kernel-list k.tsv --machine M --model X --goal decode_t1 --wall-ms 50 -o prof.json

Schema: docs/OP_PROFILE_SCHEMA.md. Rules: tools/optable_rules.json (ordered regex -> class).
Floor: decode = bytes / bandwidth_gbs, prefill = flops / flops_peak_tflops. Lost = ms - floor.
Any cell that cannot be computed is '?'.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_RULES = HERE / "optable_rules.json"

# (class id, label shown in the table), in table order.
CLASSES = [
    ("dense_linear", "dense linear (quantised formats)"),
    ("moe_router", "MoE router + top-k"),
    ("moe_experts", "MoE experts"),
    ("attention", "attention (MLA / GQA / sliding / pool)"),
    ("norm", "norm"),
    ("rope", "rope"),
    ("mhc", "mHC / hyper-connections"),
    ("lm_head", "lm_head + sampler"),
    ("glue", "glue (casts, copies, reshapes)"),
    ("launch_gaps", "launch gaps (GPU idle)"),
    ("host_syncs", "host syncs"),
]
CLASS_IDS = [c for c, _ in CLASSES]
UNCLASSIFIED = "unclassified"
Q = "?"
REF_CTX = 2048
REQUIRED = ("schema", "machine", "model", "goal", "wall_ms")


# ---------------------------------------------------------------- loading
def load_rules(path=None):
    d = json.loads(Path(path or DEFAULT_RULES).read_text())
    rules = [(re.compile(r["pattern"], re.I), r["class"]) for r in d["rules"]]
    return rules, d.get("owners", {})


def classify(name, rules):
    for rx, cls in rules:
        if rx.search(name):
            return cls
    return None


def load_profile(path):
    p = json.loads(Path(path).read_text())
    miss = [k for k in REQUIRED if p.get(k) is None]
    if miss:
        raise ValueError(f"{path}: missing required field(s) {miss}")
    if p["schema"] != 1:
        raise ValueError(f"{path}: unsupported schema {p['schema']}")
    p["_path"] = str(path)
    return p


def kernels_from_text(text):
    """Parse 'name<TAB or ,>count<TAB or ,>total_ms' lines (torch profiler table shape)."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [x.strip() for x in re.split(r"\t|,(?=[^,]*,[^,]*$)", line)]
        if len(parts) != 3:
            parts = line.rsplit(None, 2)
        try:
            out.append({"name": parts[0], "count": int(float(parts[1])), "total_ms": float(parts[2])})
        except (ValueError, IndexError):
            continue  # header or junk line
    return out


# ---------------------------------------------------------------- stats
def _add(a, b):
    """Sum of optional numbers: None if either side is unknown."""
    return None if a is None or b is None else a + b


def _blank():
    return {"ms": 0.0, "count": 0, "bytes": 0.0, "flops": 0.0, "extra": 0.0, "exact": [], "n": 0}


def class_stats(p, rules):
    """-> ({class: stats}, unclassified_ms or None). stats fields may be None (unknown)."""
    st = {}
    unclassified = None

    def acc(cls, ms, count, nbytes, flops, exact, extra):
        s = st.setdefault(cls, _blank())
        s["ms"] = _add(s["ms"], ms)
        s["count"] = _add(s["count"], count)
        s["bytes"] = _add(s["bytes"], nbytes)
        s["flops"] = _add(s["flops"], flops)
        s["extra"] = _add(s["extra"], extra)
        s["exact"].append(exact)
        s["n"] += 1

    if p.get("ops"):
        unclassified = 0.0
        for o in p["ops"]:
            cls = o.get("class")
            if cls not in CLASS_IDS:
                unclassified += o.get("ms") or 0.0
                continue
            acc(cls, o.get("ms"), o.get("count"), o.get("bytes"), o.get("flops"), o.get("exact_rows"),
                o.get("extra_bytes", 0.0))
    if p.get("kernels"):
        use_for_cells = not p.get("ops")
        unclassified = unclassified or 0.0
        for k in p["kernels"]:
            cls = classify(k["name"], rules)
            if cls is None:
                unclassified += k.get("total_ms", 0.0)
            elif use_for_cells:
                acc(cls, k.get("total_ms"), k.get("count"), None, None, None, None)
    # launch gaps / host syncs from the top-level counters when no op row provides them
    if "launch_gaps" not in st and p.get("gpu_idle_ms") is not None:
        acc("launch_gaps", p["gpu_idle_ms"], None, 0.0, 0.0, None, None)
    if "host_syncs" not in st and p.get("host_sync_count") is not None:
        acc("host_syncs", None, p["host_sync_count"], 0.0, 0.0, None, None)
    return st, unclassified


def floor_ms(s, p, prefill):
    """Floor in ms for a class, or None when bytes/flops or the rate is unknown."""
    if s is None or s["ms"] is None:
        return None
    amount = s["flops"] if prefill else s["bytes"]
    if amount is None:
        return None
    if amount == 0:
        return 0.0
    rate = (p.get("flops_peak_tflops") or 0) * 1e12 if prefill else (p.get("bandwidth_gbs") or 0) * 1e9
    return amount / rate * 1e3 if rate else None


# ---------------------------------------------------------------- column choice
def _ctx_dist(p):
    c = p.get("ctx")
    return abs(c - REF_CTX) if isinstance(c, (int, float)) else 10**9


def _newest(ps):
    return sorted(ps, key=lambda p: (str(p.get("date") or ""), p["_path"]))[-1]


def select(profiles):
    """Pick the profile feeding each table column."""
    t1 = [p for p in profiles if p["goal"] == "decode_t1"]
    sel = {"t1": None, "max": None, "r4": None, "r8": None, "pf": None}
    if t1:
        best = min(_ctx_dist(p) for p in t1)
        sel["t1"] = _newest([p for p in t1 if _ctx_dist(p) == best])
        with_ctx = [p for p in t1 if isinstance(p.get("ctx"), (int, float))]
        if with_ctx:
            mx = max(p["ctx"] for p in with_ctx)
            cand = _newest([p for p in with_ctx if p["ctx"] == mx])
            if cand is not sel["t1"]:
                sel["max"] = cand
    for key, r in (("r4", 4), ("r8", 8)):
        c = [p for p in profiles if p["goal"] == "decode_rows" and p.get("rows_per_pass") == r]
        if c:
            best = min(_ctx_dist(p) for p in c)
            sel[key] = _newest([p for p in c if _ctx_dist(p) == best])
    pf = [p for p in profiles if p["goal"] == "prefill"]
    if pf:
        best = min(_ctx_dist(p) for p in pf)
        sel["pf"] = _newest([p for p in pf if _ctx_dist(p) == best])
    return sel


# ---------------------------------------------------------------- formatting
def f2(x):
    return Q if x is None else f"{x:.2f}"


def _cell(ms, fl, with_lost=True):
    if ms is None:
        return Q
    lost = None if fl is None else ms - fl
    if with_lost:
        return f"{f2(ms)} ({f2(fl)}, {f2(lost)})"
    return f"{f2(ms)} ({f2(fl)})"


def _scale(p, key):
    """Divisor / multiplier applied to a column's numbers."""
    rows = p.get("rows_per_pass")
    if key in ("r4", "r8"):
        return 1.0 / rows
    if key == "pf":
        return REF_CTX / rows if rows else 1.0  # normalise to a 2K-token chunk
    return 1.0


def col_cell(cls, key, p, stats, prefill):
    if p is None:
        return Q
    s = stats[id(p)][0].get(cls)
    if s is None or s["ms"] is None:
        return Q
    k = _scale(p, key)
    fl = floor_ms(s, p, prefill)
    if cls in ("launch_gaps", "host_syncs") and fl is None:
        fl = 0.0  # idle time and syncs have no bytes: floor is zero
    return _cell(s["ms"] * k, None if fl is None else fl * k, with_lost=not prefill)


def exact_cell(cls, profiles, stats):
    vals = []
    for p in profiles:
        s = stats[id(p)][0].get(cls)
        if s:
            vals += s["exact"]
    known = [v for v in vals if v is not None]
    if not known:
        return Q
    return "no" if not all(known) else ("yes" if len(known) == len(vals) else "yes (partial)")


def build_table(profiles, rules, owners, title=None):
    stats = {id(p): class_stats(p, rules) for p in profiles}
    sel = select(profiles)
    head = profiles[0]
    out = []
    backends = sorted({p.get("backend") for p in profiles if p.get("backend")})
    out.append(f"# OP TABLE: {title or head['machine'] + ' x ' + head['model']}")
    meta = [f"machine {head['machine']}", f"model {head['model']}"]
    if head.get("pack"):
        meta.append(f"pack {head['pack']}")
    if backends:
        meta.append("backend " + "/".join(backends))
    bws = sorted({p["bandwidth_gbs"] for p in profiles if p.get("bandwidth_gbs")})
    pks = sorted({p["flops_peak_tflops"] for p in profiles if p.get("flops_peak_tflops")})
    meta.append("bandwidth " + (", ".join(f"{b:g} GB/s" for b in bws) or Q))
    meta.append("peak " + (", ".join(f"{b:g} TFLOPS" for b in pks) or Q))
    dates = sorted({str(p["date"]) for p in profiles if p.get("date")})
    tools = sorted({str(p["tool"]) for p in profiles if p.get("tool")})
    if dates:
        meta.append("date " + ", ".join(dates))
    if tools:
        meta.append("tool " + ", ".join(tools))
    out.append("Generated by tools/optable_gen.py. " + "; ".join(meta) + ".")
    out.append("Floor: decode = bytes / measured bandwidth, prefill = FLOPs / sustained peak. Lost = measured - floor. "
               "'?' = not measured / not in the profile.")
    out.append("")
    cols = [("t1", "decode T=1 ms @2K (floor, lost)"), ("max", "decode @max ctx (floor, lost)"),
            ("r4", "R=4 ms/row (floor, lost)"), ("r8", "R=8 ms/row (floor, lost)"),
            ("pf", "prefill ms per 2K chunk (FLOP floor)")]
    names = {k: (f"{h}" if sel[k] is None or sel[k].get("ctx") is None or k not in ("max",)
                 else f"{h} [ctx {sel[k]['ctx']}]") for k, h in cols}
    out.append("| op class | " + " | ".join(names[k] for k, _ in cols)
               + " | kernels/token | exact rows? | extra memory | owner |")
    out.append("|" + "---|" * (len(cols) + 5))
    for cls, label in CLASSES:
        cells = [col_cell(cls, k, sel[k], stats, k == "pf") for k, _ in cols]
        kt = Q
        if sel["t1"]:
            s = stats[id(sel["t1"])][0].get(cls)
            if s and s["count"] is not None:
                kt = f"{s['count']} syncs" if cls == "host_syncs" else str(s["count"])
        extra = Q
        for p in profiles:
            s = stats[id(p)][0].get(cls)
            if s and s["extra"]:
                extra = f"{s['extra'] / 2**20:.0f} MiB"
        out.append(f"| {label} | " + " | ".join(cells) + f" | {kt} | {exact_cell(cls, profiles, stats)} | {extra} | "
                   f"{owners.get(cls, Q)} |")
    # totals
    tcells = []
    for k, _ in cols:
        p = sel[k]
        if p is None:
            tcells.append(Q)
            continue
        ms, fl, comp = 0.0, 0.0, True
        for cls in CLASS_IDS:
            s = stats[id(p)][0].get(cls)
            if s and s["ms"] is not None:
                ms += s["ms"]
                f = floor_ms(s, p, k == "pf")
                f = 0.0 if f is None and cls in ("launch_gaps", "host_syncs") else f
                fl = fl + f if f is not None else fl
                comp = comp and f is not None
        sc = _scale(p, k)
        tcells.append(_cell(ms * sc, fl * sc if comp else None, with_lost=k != "pf"))
    out.append("| TOTAL (classified) | " + " | ".join(tcells) + " | | | | |")
    out.append("")
    out.append("Footer (per profile used; classified total vs wall_ms):")
    for k, h in cols:
        p = sel[k]
        if p is None:
            continue
        st, unc = stats[id(p)]
        tot = sum(s["ms"] for s in st.values() if s["ms"] is not None)
        wall = p["wall_ms"]
        gap = wall - tot
        dev = p.get("device_ms")
        ctx = p.get("ctx", Q)
        out.append(f"- {h.split(' (')[0]} [{p['goal']}, ctx {ctx}, rows {p.get('rows_per_pass', Q)}, "
                   f"{Path(p['_path']).name}]: classified {f2(tot)} ms vs wall {f2(wall)} ms "
                   f"(unexplained {f2(gap)} ms), device {f2(dev)} ms, unclassified kernels {f2(unc)} ms")
    unused = [p for p in profiles if all(p is not v for v in sel.values())]
    for p in unused:
        out.append(f"- not shown (superseded or no column): {Path(p['_path']).name} "
                   f"[{p['goal']}, ctx {p.get('ctx', Q)}, rows {p.get('rows_per_pass', Q)}]")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- CLI
def check_rules(profiles, rules):
    seen = {}
    for p in profiles:
        for k in p.get("kernels") or []:
            if classify(k["name"], rules) is None:
                e = seen.setdefault(k["name"], [0, 0.0])
                e[0] += k.get("count", 0)
                e[1] += k.get("total_ms", 0.0)
    lines = [f"{ms:10.3f} ms  x{n:<7d} {name}" for name, (n, ms) in sorted(seen.items(), key=lambda kv: -kv[1][1])]
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profiles", nargs="*")
    ap.add_argument("-o", "--out")
    ap.add_argument("--rules", default=None)
    ap.add_argument("--owners", help="JSON {class: owner} for the owner column (default: from the rules file, else ?)")
    ap.add_argument("--title")
    ap.add_argument("--check-rules", action="store_true")
    ap.add_argument("--allow-mixed", action="store_true", help="accept different machine/model in the inputs")
    ap.add_argument("--from-kernel-list", metavar="FILE", help="convert 'name count total_ms' lines to a profile JSON")
    ap.add_argument("--machine")
    ap.add_argument("--model")
    ap.add_argument("--goal", default="decode_t1")
    ap.add_argument("--backend")
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--wall-ms", type=float)
    a = ap.parse_args(argv)
    rules, owners = load_rules(a.rules)
    if a.owners:
        owners = json.loads(Path(a.owners).read_text())

    if a.from_kernel_list:
        if not (a.machine and a.model and a.wall_ms is not None):
            ap.error("--from-kernel-list needs --machine --model --wall-ms")
        prof = {"schema": 1, "machine": a.machine, "model": a.model, "goal": a.goal, "wall_ms": a.wall_ms,
                "kernels": kernels_from_text(Path(a.from_kernel_list).read_text())}
        for k, v in (("backend", a.backend), ("ctx", a.ctx)):
            if v is not None:
                prof[k] = v
        text = json.dumps(prof, indent=1) + "\n"
        (Path(a.out).write_text(text) if a.out else sys.stdout.write(text))
        return 0

    if not a.profiles:
        ap.error("no input profile")
    profiles = [load_profile(x) for x in a.profiles]
    if a.check_rules:
        lines = check_rules(profiles, rules)
        print("\n".join(lines) if lines else "all kernels classified")
        return 0
    keys = {(p["machine"], p["model"]) for p in profiles}
    if len(keys) > 1 and not a.allow_mixed:
        ap.error(f"inputs mix several (machine, model): {sorted(keys)}")
    text = build_table(profiles, rules, owners, a.title)
    (Path(a.out).write_text(text) if a.out else sys.stdout.write(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
