#!/usr/bin/env python3
"""v2_table: machine x model table, V2 trunk vs REAL shipped V1, from raw matrix_bench.json files. No GPU, standard library only.

Scans the given roots for matrix_bench.json (schema matrix_bench/1). A run is:
  V2  if identity.engine_sha starts with one of --v2 (trunk SHAs),
  V1  if its engine_tree / tag ("<tree>@<sha>") names a shipped V1 tag SHA (V1_TAGS); any other tree is ignored (not shipped V1).
Each cell = median over the runs of that (machine, model, version) since --since (ABAB legs of one pass), with the run count.
Ratio = V2 / real V1 per cell; PASS = ratio >= --pass (0.95) and every passkey of the V2 runs correct.
The published V1 number (tests/data/targets_v2.json, field v1) is shown next to the real V1 run: if the real V1 misses it on
today's drivers, both stay visible and the reference is picked by a human.

  python3 tools/v2_table.py ~/runs_dir [more dirs] --since 2026-12-10T00:00 --md out.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import statistics
import sys

# Shipped V1 tags of the public V1 repo (first 8 hex of the tag commit). Trees of the V2 lineage are NOT V1.
# Shipped V1 = public tags of Yamz-Labs/kyojin (Strix, RTX) and Yamz-Labs/kyojin-mac ("mac-" prefix): tag commit sha[:8] -> tag.
V1_TAGS = {
    "0c5b91a0": "v1.8.0", "98ad3ff1": "v1.8.1", "e2f37564": "v1.8.2", "2132bd24": "v1.8.3", "ad1a0d84": "v1.8.5",
    "fbde8a36": "v1.8.6", "f52fb101": "v1.8.7", "79cc8e41": "v1.8.8", "34a99712": "v1.8.9", "d83cfeb3": "v1.8.10",
    "a4845bc2": "v1.8.11", "22480ebc": "v1.8.12", "d8a29251": "v1.8.13", "928b894a": "v1.8.14", "ca5c5e89": "v1.8.15",
    "244240ef": "v1.8.16", "14df5fd2": "v1.8.17", "84514fc6": "v1.8.18", "30a49e11": "v1.8.19", "911bedd3": "v1.8.20",
    "b25918c1": "v1.8.21", "60081a93": "v1.8.22", "453fd2fe": "v1.8.23", "906931ce": "v1.8.24", "ee0e6508": "v1.8.25",
    "17dd1115": "v1.8.26", "58a74f3f": "v1.9.0", "b7c48a3b": "v1.9.1", "2737459c": "v1.9.2", "aac33f72": "v1.9.2.1",
    "7312b819": "v1.9.2.2", "96f2dc74": "v1.9.3",
    "97e51770": "mac-v1.8.9", "7901a439": "mac-v1.10.0", "8ea552fc": "mac-v1.10.1", "1c7ea0c1": "mac-v1.10.2", "b387d0a8": "mac-v1.10.3",
}


def v1_tag(sha):
    """Shipped V1 tag of a tree sha (>= 7 hex, prefix match either way), else None."""
    s = str(sha or "").lower()
    if len(s) < 7:
        return None
    for k, v in V1_TAGS.items():
        if k.startswith(s[:8]) or s.startswith(k):
            return v
    return None
# V2 trunk shas; b20f566f / 4a11faa9 / 4d7fa631 differ from 0e54c79d only in tools/ and MLX backend files:
# same engine on ROCm / CUDA. The row shows the exact sha.
V2_SHAS = ("3d746d27", "5aec6de2", "b20f566f", "0e54c79d", "4d7fa631", "4a11faa9")
# Label of the targets_v2.json v1 row per machine group when it is NOT a shipped-release number (a human picks the reference).
REF_LABEL = {"rtx": "targets_v2 board ref (unshipped bc3d1272c)"}
SPEC_PLAUSIBLE_X = 3.0   # a spec leg above 3x the group's median 8K decode-like value is dropped as implausible (marked '!')
MACHINE_GROUP = {"strix1": "strix", "strix2": "strix", "strix": "strix", "rtx": "rtx", "mac": "mac"}

# (column, extractor path, targets_v2 lookup [(metric, ctx), ...])
CELLS = (
    ("pf8K", ("prefill_cold_8K", "tok_s"), [("prefill", "8K")]),
    ("pf32K", ("bands", "32K", "prefill", "tok_s"), [("prefill", "32K")]),
    ("dec8K", ("bands", "8K", "decode", "tok_s"), [("decode", "8K")]),
    ("dec32K", ("bands", "32K", "decode", "tok_s"), [("decode", "32K"), ("plain_decode", "32K")]),
    ("4u@8K", ("bands", "8K", "users_warm", "agg_decode_tok_s"), [("users_4u", "8K"), ("users_decode_4u", "8K")]),
    ("spec_prose", ("spec_cell", "prose", "8K", "tok_s"), [("spec_prose", "-"), ("spec_prose", "12K")]),
    ("spec_code", ("spec_cell", "code", "8K", "tok_s"), [("spec_code", "-"), ("spec_code", "12K")]),
    ("spec_chat", ("spec_cell", "chat", "8K", "tok_s"), [("spec_chat", "-"), ("spec_chat", "12K")]),
)


def get(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def get_obj(d, path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def passkeys(o, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "passkey" and isinstance(v, dict) and "correct" in v:
                out.append(bool(v["correct"]))
            else:
                passkeys(v, out)
    elif isinstance(o, list):
        for v in o:
            passkeys(v, out)
    return out


def version_of(d, v2_shas):
    sha = str((d.get("identity") or {}).get("engine_sha") or "")
    if sha and any(sha.startswith(s) for s in v2_shas):
        return "V2", sha[:8]
    for field in ("engine_tree", "tag"):
        t = str(d.get(field) or "")
        if "@" in t:
            tag = v1_tag(t.rsplit("@", 1)[1])
            if tag:
                return "V1", tag
    return None, None


def load_runs(roots, since, v2_shas):
    runs = {}
    for root in roots:
        for p in glob.glob(os.path.join(os.path.expanduser(root), "**", "matrix_bench.json"), recursive=True):
            try:
                d = json.load(open(p))
            except Exception:
                continue
            if not isinstance(d, dict) or d.get("schema") != "matrix_bench/1" or str(d.get("date", "")) < since:
                continue
            ver, vid = version_of(d, v2_shas)
            if ver is None:
                continue
            why = leg_invalid(os.path.dirname(p))
            if why:
                INVALID_LEGS.append((p, why))
                continue
            d["_bench_invalid"] = bench_log_invalid(os.path.dirname(p))
            key = (str(d.get("machine", "?")), str(d.get("model_label") or d.get("model", "?")), ver, vid)
            runs.setdefault(key, []).append((p, d))
    return runs


# bench.log row label (matrix_bench markdown) -> table column; an INVALID row there also invalidates the cell here
BENCH_ROW_COL = (("decode agg", "4u@8K"), ("prefill @8K (cold)", "pf8K"), ("prefill per band", "pf32K"),
                 ("SPEC cell, chat prose", "spec_prose"), ("SPEC cell, chat code", "spec_code"), ("SPEC cell, chat chat", "spec_chat"))


def leg_invalid(leg_dir):
    """Whole-leg INVALID: an INVALID file or an 'INVALID' line in leg.txt (runner: host swap / majflt / aborted), or a
    bench.log engine-identity warning (every core cell INVALID). Returns the reason or ''."""
    f = os.path.join(leg_dir, "INVALID")
    if os.path.exists(f):
        return (open(f).read().strip() or "INVALID file")[:160]
    for name in ("leg.txt", "bench.log"):
        f = os.path.join(leg_dir, name)
        if os.path.exists(f):
            for line in open(f, errors="replace"):
                if line.startswith("INVALID") or line.startswith("WARNING: engine identity"):
                    return f"{name}: {line.strip()[:150]}"
    return ""


def bench_log_invalid(leg_dir):
    """Columns whose matrix_bench markdown row in bench.log reads INVALID (cell-level markers)."""
    out, f = {}, os.path.join(leg_dir, "bench.log")
    if os.path.exists(f):
        for line in open(f, errors="replace"):
            if "| INVALID |" in line:
                for prefix, col in BENCH_ROW_COL:
                    if prefix in line:
                        out[col] = line.split("(")[-1].rstrip(" |)\n")[:120] if "(" in line else "INVALID"
    return out


def bursty(x):
    """A decode stream that arrives in bursts (spec/MTP draft on, or a buffering server): its median inter-event ms
    is not a decode speed (accepted tokens arrive together), only tokens / span is."""
    if not isinstance(x, dict):
        return False
    ev, fg, tpf = x.get("events"), x.get("flush_groups"), x.get("tokens_per_flush")
    return bool(x.get("buffered") or "speculative" in str(x.get("approx", "")) or (tpf and tpf > 1.05)
                or (ev and fg and fg < 0.95 * ev))


DECODE_COLS = ("dec8K", "dec32K")
U4_COL = "4u@8K"
U4_SPAN_OK = ("arrived in bursts", "did not overlap", "serialised them")   # agg_decode absent for these reasons only: agg_span still measures the 4 streams


def span_align(rows):
    """Like-for-like decode: if either arm of a (machine, model) streamed a decode cell in bursts, every arm of that cell
    uses tok_s_avg (tokens / span) instead of the median inter-event tok/s. Marked 'ˢ' in the rows.
    4u@8K: if either arm has a bursty user stream or no agg_decode, BOTH arms use agg_span_tok_s
    (all completion tokens / earliest first token -> latest last token); an arm without agg_span has no value (never mixed)."""
    for c in DECODE_COLS:
        if any(r.get(c + "B") for r in rows):
            for r in rows:
                if r.get(c + "_avg") is not None:
                    r[c], r[c + "S"], r[c + "v"] = r[c + "_avg"], True, r.get(c + "_avgv") or []
    c = U4_COL
    if any(r.get(c + "B") for r in rows):
        for r in rows:
            used = set(r.get(c + "_avgp") or [])
            r[c], r[c + "S"], r[c + "v"] = r.get(c + "_avg"), True, r.get(c + "_avgv") or []
            INVALID_CELLS[:] = [x for x in INVALID_CELLS if not (x[0] == c and x[2] in used)]   # those legs are measured on the span
            r[c + "x"] = sum(1 for x in INVALID_CELLS if x[0] == c and x[2] in set(r["paths"]))


INVALID_CELLS = []   # (column, reason, raw path): a cell marked invalid in the JSON or in bench.log, listed and never used
NEW_TOKENS_TOL = 1.10   # chained prefill legs must prefill the same number of new tokens within 10 %
UNEQUAL = []   # (machine, model, cell, V1 new tokens, V2 new tokens): ratio shown, no verdict
REQ_TOL = 0.01   # spec cells: per seed, both arms must send the same request bytes and count prompt_tokens within 1 %
UNEQUAL_REQ = []   # (machine, model, cell, detail): spec requests differ between the arms, ratio shown, no verdict
INVALID_LEGS = []   # (raw path, reason): whole legs marked INVALID, listed and never used
DROPPED = []   # (column, value, group reference, raw path): every dropped leg is listed under the table


def req_mismatch(q1, q2):
    """spec cell like-for-like check (CHEF 12-10): legs from the 12-10 harness on carry one request record per rep (seed, sha256 of the
    JSON body, prompt_tokens). Returns why two arms did not send the same requests, '' when they did; when an arm has no record
    (older harness), the cell keeps its verdict and the footer says it is unverified."""
    if not q1 or not q2:
        if q1 or q2:
            UNVERIFIED_REQ.add("one arm without per-rep request records")
        return ""
    out = []
    for seed in sorted(set(q1) | set(q2), key=str):
        if seed not in q1 or seed not in q2:
            out.append(f"seed {seed} only in {'V1' if seed in q1 else 'V2'}")
            continue
        (s1, p1), (s2, p2) = q1[seed], q2[seed]
        if s1 != s2:
            out.append(f"seed {seed} sha V1 {sorted(x[:12] for x in s1 if x)} vs V2 {sorted(x[:12] for x in s2 if x)}")
        p = [x for x in p1 + p2 if x]
        if p and max(p) > (1 + REQ_TOL) * min(p):
            out.append(f"seed {seed} prompt_tokens V1 {p1} vs V2 {p2}")
    return "; ".join(out)


UNVERIFIED_REQ = set()
NOT_DECISIVE = []   # (machine, model, cell, why): too few legs or too wide a spread, ratio shown, no verdict (API-AUDIT 12-10 14:37)


def decisive(r1, r2, c, min_legs, max_spread):
    """'' when both arms have >= min_legs valid legs for the cell and each arm's spread (max - min) / median <= max_spread; else why not."""
    why = []
    for arm, r in (("V1", r1), ("V2", r2)):
        v = r.get(c + "v") or []
        if len(v) < min_legs:
            why.append(f"{arm} n={len(v)} < {min_legs}")
        elif statistics.median(v) > 0 and (max(v) - min(v)) / statistics.median(v) > max_spread:
            why.append(f"{arm} spread {(max(v) - min(v)) / statistics.median(v):.0%} > {max_spread:.0%} ({', '.join(f'{x:.4g}' for x in v)})")
    return "; ".join(why)


def summarize(items):
    row = {"n": len(items), "paths": [p for p, _ in items]}
    # plausibility reference: median of every 8K decode-like value of the group (band decode + spec kinds, all legs);
    # one leg's own band decode can itself be off, the group median is not moved by one bad stream
    pool = [v for _, d in items for v in [get(d, ("bands", "8K", "decode", "tok_s"))] +
            [get(d, ("spec_cell", k, "8K", "tok_s")) for k in ("prose", "code", "chat")] if v is not None]
    ref = statistics.median(pool) if pool else None
    for col, path, _ in CELLS:
        vals, dropped, bad = [], 0, 0
        for p, d in items:
            parent = get_obj(d, path[:-1])
            why = (parent.get("invalid") or parent.get("error")) if isinstance(parent, dict) else None
            why = why or (d.get("_bench_invalid") or {}).get(col)
            if why:
                bad += 1
                INVALID_CELLS.append((col, str(why)[:120], p))
                continue
            v = get(d, path)
            if v is None:
                continue
            if col.startswith("spec_") and ref and v > SPEC_PLAUSIBLE_X * ref:
                dropped += 1          # stream delivered in one block (ms/token far below the run's own decode): not a decode speed
                DROPPED.append((col, v, ref, p))
                continue
            vals.append(v)
        row[col] = statistics.median(vals) if vals else None
        row[col + "v"] = vals   # the per-leg values behind the median (NOT-DECISIVE guard)
        row[col + "!"] = dropped
        row[col + "x"] = bad
        if col in DECODE_COLS:
            objs = [get_obj(d, path[:-1]) for p_, d in items if get(d, path) is not None and p_ not in {q for c_, _, q in INVALID_CELLS if c_ == col}]
            avg = [o.get("tok_s_avg", o.get("tok_s")) for o in objs if isinstance(o, dict) and o.get("tok_s_avg", o.get("tok_s")) is not None]
            row[col + "_avg"] = statistics.median(avg) if avg else None
            row[col + "_avgv"] = avg
            row[col + "B"] = any(bursty(o) for o in objs)
        if col == U4_COL:
            sp, spp, burst = [], [], False
            for p_, d in items:
                uw = get_obj(d, path[:-1])
                if not isinstance(uw, dict) or uw.get("agg_span_tok_s") is None:
                    continue
                burst = burst or bool(uw.get("bursty_users")) or uw.get("agg_decode_tok_s") is None
                why = [str(uw.get("error") or ""), str((d.get("_bench_invalid") or {}).get(col) or "")]
                if all(not w or any(k in w for k in U4_SPAN_OK) for w in why):
                    sp.append(uw["agg_span_tok_s"])
                    spp.append(p_)
            row[col + "_avg"] = statistics.median(sp) if sp else None
            row[col + "_avgv"], row[col + "_avgp"], row[col + "B"] = sp, spp, burst
        if path[0] == "spec_cell":
            reqs = {}   # seed -> (set of request sha256, list of prompt_tokens), over the legs that carry per-rep requests (harness >= 12-10)
            for _, d in items:
                for x in (get_obj(d, path[:-1]) or {}).get("reps_request") or []:
                    sh, pt = reqs.setdefault(x.get("seed"), (set(), []))
                    sh.add(x.get("sha256"))
                    pt.append(x.get("prompt_tokens"))
            row[col + "R"] = reqs
        if path[-1] == "tok_s" and path[0] == "bands" and path[2] == "prefill":
            nt = [x for x in (get(d, path[:-1] + ("new_tokens",)) for _, d in items) if x is not None]
            row[col + "#"] = nt   # new tokens per leg: a chained prefill is comparable only at equal work
        parent = path[:-1]
        row[col + "~"] = any(isinstance(dd, dict) and dd.get("buffered") for dd in
                             (get_obj(d, parent) for _, d in items))
    pk = [x for _, d in items for x in passkeys(d, [])]
    row["mode"] = "decode bursts (spec/MTP)" if any(row.get(c + "B") for c in DECODE_COLS) else "decode plain"
    row["passkey"] = f"{sum(pk)}/{len(pk)}" if pk else "-"
    row["passkey_ok"] = bool(pk) and all(pk)
    return row


def published(targets, machine, model, lookups):
    grp = MACHINE_GROUP.get(machine, machine)
    for metric, ctx in lookups:
        for t in targets:
            if t.get("machine") == grp and t.get("model") == model and t.get("metric") == metric and t.get("ctx") == ctx \
                    and isinstance(t.get("v1"), (int, float)):
                return t["v1"]
    return None


def fmt(x, approx=False, dropped=0, bad=0, span=False):
    """'~' = the stream arrived in bursts (buffered SSE): per-token timing is approximate, do not judge on it alone.
    '!N' = N implausible legs dropped from the median. 'xN' = N legs with this cell marked INVALID by the harness."""
    mark = ("ˢ" if span else "") + ("~" if approx else "") + (f"!{dropped}" if dropped else "") + (f" x{bad}" if bad else "")
    return ("-" if x is None else (f"{x:.0f}" if x >= 100 else f"{x:.1f}")) + mark


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--since", default="", help="ISO date: only runs at or after it (one measurement pass)")
    ap.add_argument("--v2", action="append", default=[], help="V2 trunk sha prefix (default: V2_SHAS)")
    ap.add_argument("--targets", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "targets_v2.json"))
    ap.add_argument("--pass", dest="pass_ratio", type=float, default=0.95)
    ap.add_argument("--nd-pass", action="store_true", help="release rule: a NOT-DECISIVE cell with median ratio >= --pass "
                    "and passkey OK = PASS (NOT-DECISIVE), its reason still listed")
    ap.add_argument("--min-legs", type=int, default=3, help="valid legs per arm below which a cell has no verdict (NOT-DECISIVE)")
    ap.add_argument("--max-spread", type=float, default=0.10, help="per-arm (max-min)/median above which a cell has no verdict (NOT-DECISIVE)")
    ap.add_argument("--md", default="", help="also write the table to this file")
    ap.add_argument("--unmeasured", action="append", default=[], metavar="MACHINE/MODEL/CELL[=LABEL]",
                    help="no verdict for a disputed cell: UNMEASURED (default) or the agreed LABEL, e.g. =MARGINAL")
    a = ap.parse_args()
    v2_shas = tuple(a.v2) or V2_SHAS
    targets = json.load(open(a.targets)) if os.path.exists(a.targets) else []
    runs = load_runs(a.roots, a.since, v2_shas)
    cols = [c for c, _, _ in CELLS]
    out = [f"# V2 vs REAL shipped V1 (median of ABAB legs; PASS = V2/V1 >= {a.pass_ratio:.2f} + passkey)",
           f"V2 shas: {', '.join(v2_shas)} | V1 = shipped public tags only | since {a.since or 'all'}", "",
           "| machine | model | row | n | " + " | ".join(cols) + " | passkey |", "|" + "---|" * (len(cols) + 5)]
    npass = nfail = 0
    for machine, model in sorted({(k[0], k[1]) for k in runs}):
        v2s = {k[3]: summarize(v) for k, v in runs.items() if k[:3] == (machine, model, "V2")}
        v1s = {k[3]: summarize(v) for k, v in runs.items() if k[:3] == (machine, model, "V1")}
        span_align(list(v2s.values()) + list(v1s.values()))
        for sha, r in sorted(v2s.items()):
            out.append(f"| {machine} | {model} | V2 {sha} [{r['mode']}] | {r['n']} | " + " | ".join(fmt(r[c], r[c + "~"], r[c + "!"], r[c + "x"], r.get(c + "S")) for c in cols) + f" | {r['passkey']} |")
        for tag, r in sorted(v1s.items()):
            out.append(f"| {machine} | {model} | V1 {tag} (real) [{r['mode']}] | {r['n']} | " + " | ".join(fmt(r[c], r[c + "~"], r[c + "!"], r[c + "x"], r.get(c + "S")) for c in cols) + f" | {r['passkey']} |")
        pub = [published(targets, machine, model, lk) for _, _, lk in CELLS]
        if any(p is not None for p in pub):
            label = REF_LABEL.get(MACHINE_GROUP.get(machine, machine), "V1 published")
            out.append(f"| {machine} | {model} | {label} | - | " + " | ".join(fmt(p) for p in pub) + " | - |")
        for sha, r2 in sorted(v2s.items()):
            for tag, r1 in sorted(v1s.items()):
                cells = []
                for c in cols:
                    forced = {u.split("=")[0]: (u.split("=", 1)[1] if "=" in u else "UNMEASURED (disputed)") for u in a.unmeasured}
                    if f"{machine}/{model}/{c}" in forced:
                        if r2[c] is not None and r1[c]:
                            cells.append(f"{r2[c] / r1[c]:.3f} {forced[f'{machine}/{model}/{c}']}")
                        else:
                            cells.append(forced[f"{machine}/{model}/{c}"])
                        continue
                    if r2[c] is None or not r1[c]:
                        cells.append("UNMEASURED (no valid leg)" if (r2[c] is None and r2[c + "x"]) or (not r1[c] and r1[c + "x"]) else "-")
                        continue
                    ratio = r2[c] / r1[c]
                    n2, n1 = r2.get(c + "#"), r1.get(c + "#")
                    if n2 and n1 and (max(n2 + n1) > NEW_TOKENS_TOL * min(n2 + n1)):
                        # different prefix-cache hits (e.g. a cache kept across restarts): not the same work, no verdict
                        cells.append(f"{ratio:.2f} ≠work")
                        UNEQUAL.append((machine, model, c, sorted(set(n1)), sorted(set(n2))))
                        continue
                    if c.startswith("spec_"):
                        q2, q1 = r2.get(c + "R") or {}, r1.get(c + "R") or {}
                        why = req_mismatch(q1, q2)
                        if why:
                            cells.append(f"{ratio:.2f} ≠req")
                            UNEQUAL_REQ.append((machine, model, c, why))
                            continue
                    nd = decisive(r1, r2, c, a.min_legs, a.max_spread) if (r1.get(c + "v") or r2.get(c + "v")) else ""
                    if nd:
                        NOT_DECISIVE.append((machine, model, c, nd))
                        if a.nd_pass and ratio >= a.pass_ratio and r2["passkey_ok"]:
                            # a NOT-DECISIVE cell whose median ratio is >= the pass ratio counts as PASS (reason still listed)
                            cells.append(f"{ratio:.2f} PASS (NOT-DECISIVE)")
                            npass += 1
                            continue
                        cells.append(f"{ratio:.2f} NOT-DECISIVE")
                        continue
                    ok = ratio >= a.pass_ratio and r2["passkey_ok"]
                    npass += ok
                    nfail += not ok
                    cells.append(f"{ratio:.2f} {'PASS' if ok else 'FAIL'}")
                out.append(f"| {machine} | {model} | V2/V1 {tag} | - | " + " | ".join(cells) + " | - |")
    if UNEQUAL:
        out += ["", "≠work = chained prefill with different new-token counts (prefix-cache hits differ): ratio shown, no verdict:"]
        out += [f"- {m}/{mo} {c}: V1 new {n1} vs V2 new {n2}" for m, mo, c, n1, n2 in UNEQUAL]
    if NOT_DECISIVE:
        out += ["", f"NOT-DECISIVE = fewer than {a.min_legs} valid legs on an arm or an arm's spread (max-min)/median > {a.max_spread:.0%}: ratio shown, no verdict:"]
        out += [f"- {m}/{mo} {c}: {why}" for m, mo, c, why in NOT_DECISIVE]
    if UNEQUAL_REQ:
        out += ["", "≠req = spec cell whose requests differ between the arms (request sha256 or prompt_tokens > 1 % for the same seed): ratio shown, no verdict:"]
        out += [f"- {m}/{mo} {c}: {why}" for m, mo, c, why in UNEQUAL_REQ]
    if UNVERIFIED_REQ:
        out += ["", "spec cells with legs from the harness before 12-10 (no per-rep request record): requests unverified, verdict kept"]
    if INVALID_LEGS:
        out += ["", "INVALID legs (whole leg not used):"] + [f"- {p} ({why})" for p, why in INVALID_LEGS]
    if INVALID_CELLS:
        out += ["", "INVALID cells (marked by the harness in the JSON / bench.log, not used; xN in the rows):"]
        out += [f"- {c}: {why}: {p}" for c, why, p in INVALID_CELLS]
    if a.unmeasured:
        out += ["", "No verdict (disputed or agreed MARGINAL, a human decides): " + ", ".join(a.unmeasured)]
    if DROPPED:
        out += ["", "Dropped legs (kept out of the medians, raw kept):"]
        out += [f"- {col} {v:.1f} tok/s > {SPEC_PLAUSIBLE_X:.0f}x group median {ref:.1f}: {p}" for col, v, ref, p in DROPPED]
    if not runs:
        out.append("| - | - | no V1/V2 run found | - | " + " | ".join("-" for _ in cols) + " | - |")
    out += ["", f"cells PASS {npass} / FAIL {nfail} (ratio cells with both sides measured)",
            "Sources: " + "; ".join(sorted({os.path.dirname(p) for v in runs.values() for p, _ in v})),
            "ˢ = decode cell on tokens/span (tok_s_avg; 4u@8K: agg_span_tok_s) for every arm because one arm streamed it in bursts (spec/MTP) or had no 4u decode aggregate; "
            "[decode ...] = decode mode each arm ran with its shipped/default settings. "
            "~ = buffered SSE stream (decode timed first to last burst): approximate. "
           f"!N = N legs dropped: spec tok/s > {SPEC_PLAUSIBLE_X:.0f}x the group median 8K decode-like value (stream delivered in one block).",
           f"generated {dt.datetime.now():%Y-%m-%d %H:%M}"]
    text = "\n".join(out)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
