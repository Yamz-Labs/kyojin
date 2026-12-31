#!/usr/bin/env python3
"""matrix_table: matrix_bench JSON results + the V1 targets (a Markdown file shaped like V1_TARGETS.md) -> MATRIX rows with the V2 number, the
V1 target, the ratio, the gate and the engine SHA. Standard library only.

    python3 tools/matrix_table.py --targets V1_TARGETS.md RUN1/matrix_bench.json [RUN2/...] [--target-model GLM] [--target-machine Strix]
    python3 tools/matrix_table.py --targets-json extra.json ...        # more targets: [{"model", "machine", "metric", "ctx", "v1", "source"}]

Targets. Under each '## <machine>' heading, a table row | Model | Cell | V1 public | Source | ... | is read when its Cell is '<metric> <ctx>
/ <ctx> / ...' (or '<metric> <kind> / <kind>' for 'spec prose / chat / code') and its V1 public column holds as many numbers ('633 / 609',
ranges '2681-2768' count as their upper end, '~7000' as 7000). A short model name that starts an earlier row's model of the
same section (GLM after 'GLM-5.3-Flash EXL3'), or sits in its parentheses, is that model. Every other row is listed as unparsed (never guessed). The target of a cell is the max over every
source (the rule of V1_TARGETS: max(public V1, old best, same-harness V1)).
Matching. A report's model_label matches a target model when --target-model names it (case-insensitive), else only when they are equal;
its machine matches a '## ' heading whose text starts with --target-machine or the report's machine. Metric names: decode (served default,
speculation on: also the V1 'spec decode' / 'spec depth N decode' rows), decode code, prefill (cold 8K first, else the band's new-token prefill), spec <kind>
(the SPEC cell), users wall @8K.
Mode. A decode target and a V2 cell compare only in the same mode: 'served' (the server's default; V1 had speculation on by default, so
a bare V1 'decode' and 'spec decode' are served) or 'plain' (speculation off: V1 'plain decode' or a '(no draft)' note; V2 the matrix_bench
--spec-arm spec_off arm (MLX only: the torch engines keep the decoder they built), a report whose "server_env" has KYOJIN_SPEC=0 (the sweep's
plain twin), or a cell whose server reported zero drafts). A cell whose only target is in the other mode says so, uncompared.
Gate. GREEN = ratio >= 1.00 with a valid cell (engine identity complete, no invalid measurement, the report's passkey correct);
RED = below 1.00; '?' = no target; INVALID = the cell or its identity is invalid, or a passkey request was aborted."""
from __future__ import annotations

import argparse
import json
import re
import sys

NUM = re.compile(r"~?(\d+(?:\.\d+)?)(?:\s*-\s*(\d+(?:\.\d+)?))?")
CTX = re.compile(r"^\d+(?:\.\d+)?K$|^max$")
KINDS = ("prose", "chat", "code")
SPEC_DECODE = re.compile(r"^spec( depth \d+)? decode$")  # V1 rows measured with speculation on = V2's served default decode
PLAIN_NOTE = re.compile(r"\((?:[^)]*\b)?(no draft|no spec|plain)\b[^)]*\)", re.I)   # 'decode 8K (no draft)': measured with speculation off
PLAIN = "plain "                                          # internal metric prefix of the plain mode: 'plain decode' (speculation off)


def _metric(m: str, plain: bool = False) -> str:
    if SPEC_DECODE.match(m):
        return "decode"
    if plain and m.startswith("decode"):
        return PLAIN + m
    return m


def mode_of(metric: str) -> str:
    """'plain' = measured with speculation off (V1 'plain decode' / '(no draft)', V2 spec_off arm); 'served' = the server's default
    (V1 had speculation on by default, so a bare V1 'decode' and 'spec decode' are served; V2's base cells are served)"""
    if metric.startswith(PLAIN):
        return "plain"
    return "served" if metric.startswith("decode") else "-"


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


# ---------------------------------------------------------------------------------------------------------------- targets
def _numbers(cell: str):
    out = []
    for part in re.sub(r"\([^)]*\)", "", cell).split("/"):
        m = NUM.fullmatch(part.strip())
        if not m:
            return None
        out.append(float(m.group(2) or m.group(1)))
    return out


def _cell(cell: str):
    """'prefill 8K / 32K (1.9.1)' -> ('prefill', ['8K', '32K']); 'spec prose / chat / code' -> [('spec prose', None), ...] form; None if irregular"""
    plain = bool(PLAIN_NOTE.search(cell))
    c = re.sub(r"\([^)]*\)", "", cell).strip()
    parts = [p.strip().lstrip("@") for p in c.split("/")]
    head = parts[0].split()
    if len(head) < 2:
        return None
    at = next((w[1:].upper() for w in head[:-1] if re.fullmatch(r"@\d+[kK]", w)), None)      # 'spec @12K code / prose': the cell's context
    words = [w for w in head[:-1] if not re.fullmatch(r"@\d+[kK]", w)]
    metric, first = " ".join(words).lower(), head[-1].lstrip("@")
    keys = [first] + parts[1:]
    if not at and all(CTX.match(k) for k in keys):
        return [(_metric(metric, plain), k) for k in keys]
    if all(k.lower() in KINDS for k in keys):
        return [(f"{metric} {k.lower()}", at) for k in keys]
    return None


def parse_targets(md: str, source_name: str = "targets"):
    """-> (targets {(machine heading, model, metric, ctx): (v1, source)}, unparsed [(machine, model, cell)])"""
    targets, unparsed = {}, []
    machine, fulls = "?", []
    for line in md.splitlines():
        if line.startswith("## "):
            machine, fulls = line[3:].strip(), []
            continue
        if not line.startswith("|") or set(line.replace("|", "").strip()) <= {"-", " "}:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 3 or cols[0].lower() == "model":
            continue
        model, cell, v1 = cols[0], cols[1], cols[2]
        full = next((f for f in reversed(fulls) if f != model and (f.lower().startswith(model.lower()) or f"({model.lower()})" in f.lower())), None)
        if full:
            model = full
        elif model not in fulls:
            fulls.append(model)
        keys, nums = _cell(cell), _numbers(v1)
        if not keys or not nums or len(keys) != len(nums):
            unparsed.append((machine, model, cell))
            continue
        src = cols[3] if len(cols) > 3 else source_name
        for (metric, ctx), v in zip(keys, nums):
            k = (machine, model, metric, ctx)
            if k not in targets or v > targets[k][0]:
                targets[k] = (v, src)
    return targets, unparsed


def merge_json(targets: dict, rows: list):
    for r in rows:
        k = (r["machine"], r["model"], norm(r["metric"]), r.get("ctx"))
        if k not in targets or float(r["v1"]) > targets[k][0]:
            targets[k] = (float(r["v1"]), r.get("source", "targets-json"))


# ---------------------------------------------------------------------------------------------------------------- V2 cells
def identity_missing(rep: dict) -> list:
    i = rep.get("identity") or {}
    miss = [k for k in ("engine", "engine_sha", "engine_backend") if not i.get(k) or i.get(k) in ("unknown", "?")]
    if i.get("engine") and i.get("engine") != "kyojin_core":
        miss.append(f"engine={i['engine']}")
    return miss


def _spread(d: dict):
    """relative half-range of the cell's reps: the bench's own `spread`, else derived from `samples`, else None"""
    sp = d.get("spread")
    if sp is not None:
        return sp
    xs = [x for x in (d.get("samples") or []) if isinstance(x, (int, float)) and x > 0]
    if len(xs) >= 2:
        xs.sort()
        med = xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
        return (xs[-1] - xs[0]) / (2.0 * med)
    return None


def cells(rep: dict) -> list:
    """one report -> [{metric, ctx, v2, invalid}] (numbers as measured, no rounding)"""
    out, b = [], rep.get("bands") or {}

    def add(metric, ctx, d, key="tok_s"):
        if isinstance(d, dict) and (d.get(key) is not None or d.get("invalid")):
            out.append({"metric": metric, "ctx": ctx, "v2": d.get(key), "invalid": d.get("invalid"), "spread": _spread(d)})
    off = str((rep.get("server_env") or {}).get("KYOJIN_SPEC", "")).strip().lower() in ("0", "off", "false", "no")   # a whole plain server (sweep twin)
    for label, cell in b.items():
        add(PLAIN + "decode" if off else "decode", label, cell.get("decode"))
    for label, cell in ((rep.get("code") or {}).get("bands") or {}).items():
        add(PLAIN + "decode code" if off else "decode code", label, cell.get("decode"))
    cold = rep.get("prefill_cold_8K")
    if isinstance(cold, dict) and cold.get("tok_s"):
        add("prefill", "8K", cold)
    for label, cell in b.items():
        if label == "8K" and any(c["metric"] == "prefill" and c["ctx"] == "8K" for c in out):
            continue
        add("prefill", label, cell.get("prefill"))
    for label, d in ((rep.get("arms") or {}).get("spec_off") or {}).items():          # matrix_bench --spec-arm: KYOJIN_SPEC=0, same prompts
        if isinstance(d, dict):
            add(PLAIN + "decode", label, d, "tok_s_mean")
    for label, cell in b.items():                                                      # a base cell whose server reported zero drafts is plain too
        sp = (cell.get("decode") or {}).get("spec") if isinstance(cell.get("decode"), dict) else None
        drafted = any(isinstance(x, dict) and (x.get("draft_n") or 0) > 0 for x in ((cell.get("decode") or {}).get("samples_spec") or []))   # headline spec counters = rep 1 only: a later rep that drafted makes the median spec-on
        if isinstance(sp, dict) and sp.get("draft_n") == 0 and not drafted and not any(c["metric"] == PLAIN + "decode" and c["ctx"] == label for c in out):
            add(PLAIN + "decode", label, cell.get("decode"))
    for kind, bands in (rep.get("spec_cell") or {}).items():
        for label, d in (bands or {}).items():
            add(f"spec {kind}", label, d)
    u = (b.get("8K") or {}).get("users")
    if isinstance(u, dict) and u.get("agg_wall_tok_s"):
        out.append({"metric": f"users wall {u.get('users')}u", "ctx": "8K", "v2": u["agg_wall_tok_s"], "invalid": None})
    uw = (b.get("8K") or {}).get("users_warm")                 # warm decode-only aggregate over the overlap window (V1 'N sessions aggregate decode')
    if isinstance(uw, dict) and uw.get("agg_decode_tok_s"):
        out.append({"metric": f"users decode {uw.get('users') or (b.get('8K') or {}).get('users', {}).get('users')}u", "ctx": "8K", "v2": uw["agg_decode_tok_s"], "invalid": None})
    return out


def passkey_aborted(pk):
    """reason string when a passkey request did not complete (aborted stream / transport error), else None."""
    if not isinstance(pk, dict):
        return None
    if pk.get("status") == "ABORTED" or pk.get("aborted"):
        return str(pk.get("aborted") or pk.get("error") or "passkey request aborted")[:200]
    if pk.get("error"):
        return str(pk["error"])[:200]
    if "completion_tokens" in pk and pk["completion_tokens"] is None:
        return "completion_tokens is None (stream incomplete)"
    if "tok_s" in pk and pk["tok_s"] is None and pk.get("completion_tokens") is None:      # a counted reply is complete: its tokens may arrive in one
        return "tok_s is None (stream incomplete)"                                         # flush, too close together to time, and still hold the key
    return None


def passkey_state(rep: dict):
    """('OK'|'WRONG'|'ABORTED', reason) over the report's band passkeys; (None, None) when absent."""
    seen, wrong = False, False
    for cell in (rep.get("bands") or {}).values():
        pk = cell.get("passkey") if isinstance(cell, dict) else None
        if isinstance(pk, dict):
            seen = True
            why = passkey_aborted(pk)
            if why:
                return "ABORTED", why
            if not pk.get("correct"):
                wrong = True
    if wrong:
        return "WRONG", None
    return ("OK", None) if seen else (None, None)


# ---------------------------------------------------------------------------------------------------------------- rows
def _machine_ok(heading: str, want: str) -> bool:
    return bool(want) and norm(heading).startswith(norm(want))


def _model_ok(model: str, label: str, want: str | None) -> bool:
    return norm(model) == norm(want) if want else norm(model) == norm(label)


def lookup(targets: dict, rep: dict, metric: str, ctx, want_model=None, want_machine=None):
    label, machine = str(rep.get("model_label") or rep.get("model") or ""), want_machine or rep.get("machine") or ""
    best = None
    for (mc, model, m, c), (v, src) in targets.items():
        if m != metric or not _machine_ok(mc, machine) or not _model_ok(model, label, want_model):
            continue
        if c == ctx or (c is None and ctx == "8K"):                     # a context-free V1 cell (spec prose / chat / code) compares at 8K
            if best is None or v > best[0]:
                best = (v, src)
    return best


def fmtn(x) -> str:
    if x is None:
        return "?"
    return f"{x:.0f}" if x >= 100 else f"{x:.2f}"


def rows_for(rep: dict, targets: dict, want_model=None, want_machine=None) -> list:
    label = rep.get("model_label") or rep.get("model") or "?"
    miss = identity_missing(rep) if rep.get("engine", "core") == "core" else ["engine=old"]
    sha = (rep.get("identity") or {}).get("engine_sha") or "?"
    pk, pk_why = passkey_state(rep)
    out = []
    for c in cells(rep):
        t = lookup(targets, rep, c["metric"], c["ctx"], want_model, want_machine)
        ratio = (c["v2"] / t[0]) if (t and c["v2"] and t[0]) else None
        if miss or c["invalid"]:
            gate = "INVALID"
            why = c["invalid"] or "identity: " + ", ".join(miss)
        elif ratio is None:
            other = c["metric"][len(PLAIN):] if c["metric"].startswith(PLAIN) else PLAIN + c["metric"]
            gate, why = "?", "no V1 target"
            if not t and mode_of(c["metric"]) != "-" and lookup(targets, rep, other, c["ctx"], want_model, want_machine):
                why = f"no V1 target in mode {mode_of(c['metric'])} (the V1 target is {mode_of(other)}: unmatched, not compared)"
        elif pk == "ABORTED":
            gate, why = "INVALID", f"passkey aborted: {pk_why}"
        elif pk == "WRONG":
            gate, why = "RED", "passkey wrong"
        else:
            gate, why = ("GREEN" if ratio >= 1.0 else "RED"), ""
        out.append({"model": label, "machine": rep.get("machine") or "?", "metric": c["metric"].removeprefix(PLAIN), "mode": mode_of(c["metric"]),
                    "ctx": c["ctx"], "v2": c["v2"],
                    "v1": t[0] if t else None, "v1_source": t[1] if t else None, "ratio": round(ratio, 3) if ratio is not None else None,
                    "gate": gate, "why": why, "sha": sha, "date": (rep.get("date") or "")[:16], "tag": rep.get("tag") or ""})
    return out


def markdown(rows: list) -> str:
    lines = ["| Model | Machine | Metric | Mode | Ctx | V2 | V1 target | Ratio | Gate | SHA | Source |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        src = "; ".join(x for x in (f"V1: {r['v1_source']}" if r["v1_source"] else "", f"matrix_bench {r['date']} {r['tag']}".strip(), r["why"]) if x)
        ratio = "?" if r["ratio"] is None else f"{r['ratio']:.2f}"
        gate = f"**{r['gate']}**" if r["gate"] == "GREEN" else r["gate"]
        lines.append(f"| {r['model']} | {r['machine']} | {r['metric']} | {r['mode']} | {r['ctx'] or '-'} | {fmtn(r['v2'])} | {fmtn(r['v1'])} | {ratio} | {gate} | {r['sha']} | {src} |")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("reports", nargs="+", help="matrix_bench.json files")
    ap.add_argument("--targets", action="append", default=[], help="Markdown targets file (V1_TARGETS.md shape); repeatable")
    ap.add_argument("--targets-json", action="append", default=[], help="JSON list of extra targets; repeatable")
    ap.add_argument("--target-model", default=None, help="model name of the targets file the reports compare against")
    ap.add_argument("--target-machine", default=None, help="machine heading (prefix) of the targets file")
    ap.add_argument("--json", default=None, help="also write the rows as JSON")
    ap.add_argument("--unparsed", action="store_true", help="list the target rows the parser could not read")
    a = ap.parse_args(argv)
    targets, unparsed = {}, []
    for p in a.targets:
        t, u = parse_targets(open(p, encoding="utf-8").read(), p)
        for k, v in t.items():
            if k not in targets or v[0] > targets[k][0]:
                targets[k] = v
        unparsed += u
    for p in a.targets_json:
        merge_json(targets, json.load(open(p, encoding="utf-8")))
    rows = []
    for p in a.reports:
        rows += rows_for(json.load(open(p, encoding="utf-8")), targets, a.target_model, a.target_machine)
    print(markdown(rows))
    if a.unparsed and unparsed:
        print("\nTarget rows not read (irregular cell / value list):")
        for mc, model, cell in unparsed:
            print(f"- {mc} | {model} | {cell}")
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
