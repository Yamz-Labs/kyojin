#!/usr/bin/env python3
"""v2_scoreboard: the release table. matrix_bench JSONs of ONE engine SHA + the target list -> one row per target cell:
V2 median, V1 reference = same-harness V1 median when measured (else published 'public'), V2/V1, PASS/FAIL (lo > V1), % of vendor-spec ceiling, NOT MEASURED count.

    python3 tools/v2_scoreboard.py --sha 838b73d4 --targets state/chef/targets_v2.json RUN/matrix_bench.json [RUN2 ...] [--v1 OLD/matrix_bench.json ...]

Targets (JSON list): {machine, model, metric, ctx, v1, target, stretch, ceiling, v1_same_harness, ...}. metric: decode | prefill | prefill_rand (matrix_bench --prefill-rand) | spec_decode | spec_prose | spec_chat | spec_code | plain_decode | users_4u (wall) | users_decode_4u (warm overlap-window aggregate).
ctx: a band label (8K) | "1u" (single-user decode at the smallest measured band) | "-" (cold 8K prefill). ceiling = tok/s roofline (BW for decode, compute for prefill), null = none.
Reports: only those whose identity.engine_sha equals --sha (prefix; a '+dirty' suffix is refused unless --allow-dirty) count as V2; others are listed as ignored.
--v1 reports (matrix_bench engine=old, same harness) raise the V1 reference. A cell nobody measured is NOT MEASURED (never guessed, never zero).
PASS = V2 lower bound > V1, lower bound = V2 x (1 - spread), spread = the cell's measured half-range / median (matrix_bench "spread"; absent = a single rep: printed "-", not 0.0%, and the bound is the plain number); the spread, the
V2/V1 ratio, the stretch bar (> 1.05x) and the % of ceiling are printed as information. A cell without any V1 passes when V2 >= target (shown as PASS*).
--carry MACHINE=report.json (repeatable): a per-machine carry-forward report, measured at an older SHA, counts for the targets of that machine; the table prints
the measured SHA next to the release SHA (--sha). --sha A,B,RELEASE: reports of any listed SHA count; the last is the release SHA, rows from the others are marked carried with their measured SHA. A spec_* row whose leg server ran without a drafter (srv.log 'drafter None' / 'spec auto-off' / PlainDecode, health.json decoder plain, or an exported draft_n of 0 in every band of the report; a report with no spec counters is not judged) is INVALID (reason printed), not FAIL. A report whose band or spec-cell passkey request was aborted (completion_tokens/tok_s null or transport error) is INVALID too (an aborted request is never a WRONG verdict). A users_* row is INVALID too when the leg server had slots < users (health.json / srv.log) or fewer user streams completed than asked. Exit 1 with --strict when anything is FAIL, NOT MEASURED or INVALID.
Standard library only; reuses matrix_table.cells for the per-report numbers."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrix_table as mt  # noqa: E402
import roofline as rf  # noqa: E402

GATE = 1.05                                                  # stretch bar (information only): the PASS bar is V2 lower bound > V1
ALIASES = {"ink2": "inkling2", "fn": "flashnext", "flash-next": "flashnext", "hy4-flash": "hy4", "hy4_flash": "hy4", "ds4.1": "ds41", "ds4": "ds41"}


GENERIC = {"spec_prose": "spec prose", "spec_chat": "spec chat", "spec_code": "spec code", "plain_decode": mt.PLAIN + "decode", "users_4u": "users wall 4u", "users_decode_4u": "users decode 4u"}


def slug(s) -> str:
    return re.sub(r"[^a-z0-9.]+", "", mt.norm(s).replace("-", "").replace("_", ""))


def model_match(key: str, rep: dict) -> bool:
    k = slug(key)
    names = {slug(rep.get("model_label")), slug(rep.get("model"))}
    names |= {slug(ALIASES.get(n, n)) for n in list(names)}
    names |= {slug(ALIASES.get(mt.norm(x), "")) for x in (rep.get("model_label"), rep.get("model")) if x}
    return any(n and (n == k or n.startswith(k)) for n in names)


def machine_match(key: str, rep: dict) -> bool:
    return mt.norm(rep.get("machine")).startswith(mt.norm(key))


def band_order(label: str) -> float:
    m = re.match(r"^(\d+(?:\.\d+)?)K$", label)
    return float(m.group(1)) if m else 1e9


PLAIN_V1 = {("mac", "q27")}                                  # V1 published these decode cells with NO draft (V1 NVFP4 41-43 on Mac); V1 rtx/q27 decode (75/57.7/60.8) was spec-ON (RESULTS q27ab2: spec default 67.3 vs off 44.0)
PLAIN_NOTE = re.compile(r"\b(no draft|no spec|spec off|plain)\b", re.I)


def target_mode(t: dict) -> str:
    """'plain' = the V1 reference of this decode target ran speculation off: V2 must be graded on a plain number (the --spec-arm spec_off arm, a KYOJIN_SPEC=0
    server, or a decode cell proven draft-free), never on a spec-on decode. Explicit t['mode'] wins; else the (machine, model) set above or a '(no draft)' note."""
    if t.get("mode") in ("plain", "served"):
        return t["mode"]
    if t.get("metric") != "decode":
        return "served"
    if (norm_machine(t.get("machine", "")), slug(t.get("model", ""))) in PLAIN_V1 or PLAIN_NOTE.search(str(t.get("note") or "")):
        return "plain"
    return "served"


def _plain_cell(rep: dict, t: dict):
    pool = [c for c in mt.cells(rep) if c["v2"] and not c["invalid"] and c["metric"] == mt.PLAIN + "decode"]
    ctx = t.get("ctx")
    if ctx == "1u" or ctx in (None, "-"):
        pool.sort(key=lambda c: band_order(c["ctx"]))
        return pool[0] if pool else None
    return next((c for c in pool if c["ctx"] == ctx), None)


def spec_evidence(rep: dict, ctx: str):
    """'on' | 'off' | 'unknown': did the served decode cell of band `ctx` run with drafts? on = a rep drafted (samples_spec / spec.draft_n > 0); off = draft_n == 0, or the
    harness exports spec counters (some spec_cell draft_n > 0) and no rep of the cell carries any; unknown = a harness that exports no counters (proves nothing)"""
    cell = ((rep.get("bands") or {}).get(ctx) or {}).get("decode")
    if not isinstance(cell, dict):
        return "unknown"
    ss = [x for x in (cell.get("samples_spec") or []) if isinstance(x, dict)]
    sp = cell.get("spec") if isinstance(cell.get("spec"), dict) else None
    if any((x.get("draft_n") or 0) > 0 for x in ss) or (sp and (sp.get("draft_n") or 0) > 0):
        return "on"
    if sp and sp.get("draft_n") == 0:
        return "off"
    exports = any(isinstance(d.get("spec"), dict) and (d["spec"].get("draft_n") or 0) > 0
                  for bands in (rep.get("spec_cell") or {}).values() if isinstance(bands, dict) for d in bands.values() if isinstance(d, dict))
    if exports and "samples_spec" in cell and cell["samples_spec"]:
        return "off"
    return "unknown"


def plain_invalid(path: str, t: dict):
    """INVALID reason when a plain-mode decode target (V1 had no draft) would be graded on a decode number that may be spec-on, else None. A report with the plain arm
    (or a KYOJIN_SPEC=0 server) for that band is valid; so is a served decode cell whose reps are proven draft-free."""
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return None
    if _plain_cell(rep, t):
        return None
    pool = [c for c in mt.cells(rep) if c["v2"] and not c["invalid"] and c["metric"] == "decode"]
    ctx = t.get("ctx")
    if ctx == "1u" or ctx in (None, "-"):
        pool.sort(key=lambda c: band_order(c["ctx"]))
        c = pool[0] if pool else None
    else:
        c = next((c for c in pool if c["ctx"] == ctx), None)
    if c is None:
        return None
    ev = spec_evidence(rep, c["ctx"])
    if ev == "off":
        return None
    if ev == "on":
        return f"V1 reference is plain decode but this decode {c['ctx']} cell ran speculation (drafted reps): graded only on a plain arm (--spec-arm --arm-band {c['ctx']} or a KYOJIN_SPEC=0 server)"
    return f"V1 reference is plain decode and decode {c['ctx']} carries no proof that speculation was off (no plain arm, no spec counters): run --spec-arm --arm-band {c['ctx']} or a KYOJIN_SPEC=0 server"


def slots_of(path: str):
    """server slots of the leg that produced report `path` (health.json 'slots', else the srv.log banner 'slots N'), None = unknown"""
    ldir = os.path.dirname(os.path.dirname(os.path.abspath(path))) if path else ""
    try:
        h = json.load(open(os.path.join(ldir, "health.json")))
        if isinstance(h, dict) and isinstance(h.get("slots"), int):
            return h["slots"]
    except (OSError, ValueError):
        pass
    try:
        mm = re.search(r"\bslots\s+(\d+)\b", open(os.path.join(ldir, "srv.log"), errors="replace").read())
        return int(mm.group(1)) if mm else None
    except OSError:
        return None


def cell_of(rep: dict, t: dict):
    """(number, relative half-range spread or None) of target cell `t` in report `rep`, None = not in this report"""
    cs = [c for c in mt.cells(rep) if c["v2"] and not c["invalid"]]
    m, ctx = t["metric"], t.get("ctx")
    if m == "decode" and target_mode(t) == "plain":
        pc = _plain_cell(rep, t)
        if pc:
            return pc["v2"], pc.get("spread")
    if m == "decode":
        pool = [c for c in cs if c["metric"] == "decode"]
        if ctx == "1u":
            pool.sort(key=lambda c: band_order(c["ctx"]))
            return (pool[0]["v2"], pool[0].get("spread")) if pool else None
        return next(((c["v2"], c.get("spread")) for c in pool if c["ctx"] == ctx), None)
    if m == "prefill":
        want = "8K" if ctx in ("-", None) else ctx
        return next(((c["v2"], c.get("spread")) for c in cs if c["metric"] == "prefill" and c["ctx"] == want), None)
    if m == "spec_decode":
        want = ctx if ctx not in ("-", "1u", None) else "8K"
        return next(((c["v2"], c.get("spread")) for c in cs if c["metric"] == "spec prose" and c["ctx"] == want), None)
    if m in GENERIC:                                    # spec_prose/chat/code, plain_decode, users_4u: the matrix_table cell of that name
        pool = [c for c in cs if c["metric"] == GENERIC[m]]
        if ctx in (None, "-", "1u"):                    # no context in the V1 cell: 8K (as matrix_table), else the smallest measured band
            pool.sort(key=lambda c: (c["ctx"] != "8K", band_order(c["ctx"])))
            return (pool[0]["v2"], pool[0].get("spread")) if pool else None
        return next(((c["v2"], c.get("spread")) for c in pool if c["ctx"] == ctx), None)
    if m == "prefill_rand":                             # matrix_bench --prefill-rand: cold random-word prompt at 8K
        d = rep.get("prefill_rand_8K")
        v = d.get("tok_s") if isinstance(d, dict) and not d.get("error") else None
        return (v, d.get("spread")) if (v and (ctx in ("8K", "-", None))) else None
    return None


def load(paths):
    out = []
    for p in paths:
        try:
            r = json.load(open(p))
        except (OSError, ValueError) as e:
            print(f"skip {p}: {e}", file=sys.stderr)
            continue
        r["_path"] = p
        out.append(r)
    return out


def cell_invalid(path: str, metric: str, t: dict = None):
    """INVALID reason of the cell of `metric` measured in report `path` (aborted passkey, spec_* without a drafter, users_* without enough slots), else None"""
    if not path:
        return None
    why = passkey_invalid(path)
    if why:
        return why
    if metric in SPEC_METRICS:
        return spec_invalid(path, SPEC_METRICS[metric])
    if metric.startswith("users_"):
        return users_invalid(path, metric)
    if t is not None and metric == "decode" and target_mode(t) == "plain":
        return plain_invalid(path, t)
    return None


def pick(reps, t, sha, allow_dirty, carry=None, also=(), prefer=()):
    """best report cell for target t among reports of the SHA: a report whose cell is valid beats one that is INVALID (spec off / too few slots), then a --prefer path wins, else the report with the most bands wins (the full ladder of a leg, measured on a fresh server,
    beats a later short follow-up run on the same server), a tie goes to the latest date. Every other eligible report that has the cell is returned in
    best[6] as (path, value) so build() can flag a collision."""
    best, seen = None, []
    for r in reps:
        if not (model_match(t["model"], r) and machine_match(t["machine"], r)):
            continue
        i = r.get("identity") or {}
        s = str(i.get("engine_sha") or "")
        tm = norm_machine(t["machine"])
        carried = bool(carry) and any(r.get("_path") in ps and (tm.startswith(k) or k.startswith(tm)) for k, ps in carry.items())      # per-machine carry-forward: older measured SHA accepted
        if sha is not None:
            if "+dirty" in s and not allow_dirty:
                continue
            if not s.startswith((sha,) + tuple(also)) and not carried:
                continue
        if mt.identity_missing(r) and sha is not None:
            continue
        c = cell_of(r, t)
        if c is None:
            continue
        sl = slots_of(r.get("_path", ""))
        multi = sl is not None and sl > 1 and not t["metric"].startswith("users_")      # a multi-slot leg (q27-4u, flashnext-16slot, ds41 --slots 4) measures concurrency: its 1-slot-looking cells never outrank / collide with a 1-slot leg's
        twin = str((r.get("server_env") or {}).get("KYOJIN_SPEC", "")).strip().lower() in ("0", "off", "false", "no") and not (t["metric"] == "plain_decode" or (t["metric"] == "decode" and target_mode(t) == "plain"))
        inv = cell_invalid(r.get("_path", ""), t["metric"], t)
        seen.append((r.get("_path", "?"), c[0], multi or twin or bool(inv)))      # another kind of server / an invalid cell: expected to differ, never a collision with the chosen one
        rank = (not inv, not twin, any(x in str(r.get("_path", "")) for x in prefer), not multi, len(r.get("bands") or {}), r.get("date") or "")
        if best is None or rank > best[7]:
            best = (c[0], r.get("date") or "", r.get("_path", "?"), (None if c[1] is None else float(c[1])), s, (carried or bool(also)) and not s.startswith(sha or ""), None, rank)
    if best:
        best_multi = next((m for p, v, m in seen if p == best[2]), False)
        best = best[:6] + ([(p, v) for p, v, m in seen if p != best[2] and (best_multi or not m) and abs(v - best[0]) > 0.05 * max(abs(best[0]), 1e-9)],) + best[7:]
    return best


SPEC_METRICS = {"spec_decode": "prose", "spec_prose": "prose", "spec_chat": "chat", "spec_code": "code"}
NO_DRAFTER = re.compile(r"drafter\s+None|spec(?:ulation)?\s+auto-?off|PlainDecode", re.I)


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


def _aborted_passkey(bands, where: str):
    if not isinstance(bands, dict):
        return None
    for label, d in bands.items():
        why = passkey_aborted(d.get("passkey")) if isinstance(d, dict) else None
        if why:
            return f"{where} passkey @{label} ABORTED ({why})"
    return None


def passkey_invalid(path: str):
    """reason when a regular band passkey of the report was aborted, else None."""
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return None
    return _aborted_passkey(rep.get("bands") or {}, "bands")


def spec_invalid(path: str, kind: str):
    """reason string when the spec cell of a report did not really speculate or its passkey request was aborted, else None. Evidence: the sibling srv.log / health.json of the leg
    (RUN/<machine>/<leg>/bN/matrix_bench.json -> RUN/<machine>/<leg>/srv.log) says 'drafter None' / 'spec auto-off' / PlainDecode, the report's
    spec_cell/<kind> passkey was aborted (completion_tokens/tok_s null or transport error), or the report's spec_cell/<kind> has no proposed draft token in any band."""
    ldir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    try:
        txt = open(os.path.join(ldir, "srv.log"), errors="replace").read()
    except OSError:
        txt = ""
    # --spec-arm toggles PlainDecode dynamically after the server boots with a drafter; check only the boot section up to the ready banner.
    m_boot = re.search(r"kyojin core server [^\n]*", txt)
    boot_txt = txt[:m_boot.end()] if m_boot else txt
    m = NO_DRAFTER.search(boot_txt)
    if m:
        return f"server ran without a drafter ('{m.group(0)}' in srv.log)"
    try:
        h = json.load(open(os.path.join(ldir, "health.json")))
    except (OSError, ValueError):
        h = {}
    de = h.get("drafter_error") if isinstance(h, dict) else None
    if de and os.environ.get("KYOJIN_SPEC", "") != "0":
        return f"health.json drafter_error ({de.get('kind') if isinstance(de, dict) else de}: {de.get('where') if isinstance(de, dict) else ''} {de.get('message') if isinstance(de, dict) else ''})"
    dec = str(h.get("decoder") or "") if isinstance(h, dict) else ""
    if re.search(r"plain", dec, re.I):
        return f"health.json decoder={dec}"
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return None
    bands = (rep.get("spec_cell") or {}).get(kind)
    why = _aborted_passkey(bands, f"spec_cell {kind}")
    if why:
        return why
    if isinstance(bands, dict) and bands:
        dicts = [d for d in bands.values() if isinstance(d, dict)]
        counted = [d for d in dicts if isinstance(d.get("spec"), dict) and "draft_n" in d["spec"]]
        # a harness that exports no spec counters at all (RTX torch engine) proves nothing either way: only an exported draft_n of 0 everywhere is INVALID
        if counted and not any((d["spec"]["draft_n"] or 0) > 0 for d in counted):
            return f"spec_cell {kind}: proposed == 0 (no draft token in any band)"
    return None


def users_invalid(path: str, metric: str):
    """reason string when a users_* cell was not measured with that many concurrent slots, else None. Evidence: the leg's health.json 'slots' / srv.log banner
    'slots N' is below the target's user count, or the report's users block says fewer streams completed than asked (users_ok < users)."""
    m = re.search(r"(\d+)u$", metric)
    if not m:
        return None
    n = int(m.group(1))
    ldir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    slots = None
    try:
        h = json.load(open(os.path.join(ldir, "health.json")))
        if isinstance(h, dict) and isinstance(h.get("slots"), int):
            slots = h["slots"]
    except (OSError, ValueError):
        pass
    if slots is None:
        try:
            mm = re.search(r"\bslots\s+(\d+)\b", open(os.path.join(ldir, "srv.log"), errors="replace").read())
            slots = int(mm.group(1)) if mm else None
        except OSError:
            pass
    if slots is not None and slots < n:
        return f"server had slots={slots} < {n} users (streams serialised, not concurrent)"
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return None
    for d in (rep.get("bands") or {}).values():
        u = d.get("users") if isinstance(d, dict) else None
        if isinstance(u, dict) and u.get("users") == n and isinstance(u.get("users_ok"), int) and u["users_ok"] < n:
            return f"only {u['users_ok']}/{n} user streams completed"
    return None


def _cell_tau(path: str, t: dict):
    """mean accepted tokens/round (tau > 0) for a spec-enabled cell in report `path`, else None."""
    if not path:
        return None
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return None
    m, ctx = t["metric"], t.get("ctx")
    if m in SPEC_METRICS:
        bands = (rep.get("spec_cell") or {}).get(SPEC_METRICS[m]) or {}
        want = ctx if ctx not in ("-", "1u", None) else "8K"
        d = bands.get(want) or (next(iter(bands.values())) if len(bands) == 1 else None)
        sp = d.get("spec") if isinstance(d, dict) else None
        tau = sp.get("tau") if isinstance(sp, dict) else None
        return float(tau) if isinstance(tau, (int, float)) and tau > 0 else None
    if m == "decode":
        bands = rep.get("bands") or {}
        want = ctx if ctx not in ("-", "1u", None) else (sorted(bands.keys(), key=band_order)[0] if bands else None)
        dec = (bands.get(want) or {}).get("decode") if want else None
        if isinstance(dec, dict):
            sp = dec.get("spec") if isinstance(dec.get("spec"), dict) else None
            if sp and isinstance(sp.get("tau"), (int, float)) and sp["tau"] > 0:
                return float(sp["tau"])
            ss = [x.get("tau") for x in (dec.get("samples_spec") or []) if isinstance(x, dict) and isinstance(x.get("tau"), (int, float)) and x["tau"] > 0]
            if ss:
                ss.sort()
                return float(ss[len(ss) // 2])
    return None


def _health_of(path: str | None) -> dict:
    if not path:
        return {}
    ldir = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    try:
        h = json.load(open(os.path.join(ldir, "health.json")))
        return h if isinstance(h, dict) else {}
    except (OSError, ValueError):
        return {}


def _ctx_tokens(ctx) -> int:
    m = re.match(r"^(\d+)([KkMm])$", str(ctx or "").strip())
    if not m:
        return 0
    return int(m.group(1)) * (1024 if m.group(2).lower() == "k" else 1024 * 1024)


def _axis_of(t: dict) -> str:
    m, ctx = str(t.get("metric") or ""), str(t.get("ctx") or "")
    if m.startswith("spec_"):
        return "spec"
    if m.startswith("users_"):
        return "multi_user"
    if m.startswith("prefill"):
        return "max_ctx" if _ctx_tokens(ctx) >= 32768 else "prefill"
    if m in ("decode", "plain_decode"):
        return "max_ctx" if _ctx_tokens(ctx) >= 32768 else "decode"
    return m or "other"


def build(targets, v2_reps, v1_reps, sha, allow_dirty=False, carry=None, also=(), prefer=()):
    rows = []
    for t in targets:
        b = pick(v2_reps, t, sha, allow_dirty, carry, also, prefer)
        same = pick(v1_reps, t, None, True)
        if same:
            v1, v1_src = same[0], "same-harness"
        elif t.get("v1") is not None:
            v1, v1_src = t.get("v1"), "public"
        else:
            v1, v1_src = None, None
        v2 = b[0] if b else None
        ratio = v2 / v1 if (v2 and v1) else None
        spread = b[3] if b else None
        lo = v2 * (1.0 - spread) if (v2 and spread is not None) else v2
        why = cell_invalid(b[2], t["metric"], t) if b else None
        if why:
            st = "INVALID"                                        # speculation was off (spec_* vs a spec V1) or on (decode vs a plain V1) / too few slots: never grade the number against the other mode
        elif v2 is None:
            st = "NOT MEASURED"
        elif ratio is not None:
            st = "PASS" if lo > v1 else "FAIL"
        elif t.get("target"):
            st = "PASS*" if v2 >= t["target"] else "MEASURED"       # no V1 to beat: a stretch target missed is information, not a failure
        else:
            st = "NOT MEASURED"
        ceil = t.get("ceiling")
        ckind = t.get("ceiling_kind")
        h = _health_of(b[2]) if b else {}
        kv_fmt = h.get("kv_format")
        kv_bpt = h.get("kv_bytes_per_token")
        wt_gb = h.get("weights_gb")
        ctx_n = _ctx_tokens(t.get("ctx"))
        bw_gbps = rf.MACHINE_PEAK_GBPS.get(norm_machine(t["machine"]))
        base_ceil = ceil
        kv_adj = False
        if base_ceil and ckind in ("bw_1u", "bw_round_x_tau") and ctx_n >= 16384 and bw_gbps and (kv_fmt or kv_bpt):
            adj = rf.adjust_long_ctx_ceiling(float(base_ceil), bw_gbps, float(wt_gb) if wt_gb else None, ctx_n,
                                             kv_format=kv_fmt, kv_bytes_per_tok=float(kv_bpt) if kv_bpt else None)
            if abs(adj - float(base_ceil)) > 0.01 * float(base_ceil):
                base_ceil = adj
                kv_adj = True
        tau = _cell_tau(b[2], t) if (b and base_ceil and ckind == "bw_round_x_tau") else None
        v1_tau = _cell_tau(same[2], t) if (same and base_ceil and ckind == "bw_round_x_tau") else t.get("v1_tau")
        eff_ceil = rf.spec_ceiling(base_ceil, tau) if ckind == "bw_round_x_tau" else base_ceil
        rows.append({"machine": t["machine"], "model": t["model"], "metric": t["metric"], "ctx": t.get("ctx"), "axis": _axis_of(t),
                     "v2": v2, "v2_lo": lo, "spread": spread, "stretch_ok": (ratio > GATE) if ratio is not None else None, "measured_sha": b[4] if b else None,
                     "release_sha": sha, "carried": bool(b and b[5]), "collision": (b[6] if b else None) or None, "v1": v1,
                     "v1_src": v1_src, "ratio": ratio, "status": st, "invalid_reason": why,
                     "target": t.get("target"), "tgt_ok": (v2 >= t["target"]) if (v2 and t.get("target")) else None,
                     "pct_ceiling": 100 * v2 / eff_ceil if (v2 and eff_ceil) else None, "ceiling": base_ceil,
                     "ceiling_kind": ckind, "ceiling_tau": tau, "v1_tau": v1_tau, "kv_format": kv_fmt if kv_adj else None,
                     "ceiling_src": t.get("ceiling_src"), "src": b[2] if b else None})
    return rows


def norm_machine(m: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(m).lower())


def f(x, nd=1):
    return "-" if x is None else (f"{x:.0f}" if x >= 100 else f"{x:.{nd}f}")


def render(rows) -> str:
    h = "| machine | model | cell | V2 | spread | V2 lo | V1 ref (src) | V2/V1 | gate lo>V1 | >1.05x (stretch) | target ok | vendor ceiling | % of ceiling | measured SHA |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    L = [h]
    for r in rows:
        v1 = "-" if r["v1"] is None else f"{f(r['v1'])} ({r['v1_src']})"
        tg = "-" if r["tgt_ok"] is None else ("yes" if r["tgt_ok"] else "NO")
        ck = r.get("ceiling_kind")
        if r["ceiling"] is None:
            vc, pc = "-", "-"
        elif ck == "bw_round_x_tau":
            vc = f"{f(r['ceiling'])}x{r['ceiling_tau']:.2f}" if r.get("ceiling_tau") else f"{f(r['ceiling'])}xtau"
            if r.get("v1_tau"):
                vc += f" (v1 tau={r['v1_tau']:.2f})"
            if r.get("kv_format"):
                vc += f" [{r['kv_format']}]"
            pc = "-" if r["pct_ceiling"] is None else f"{r['pct_ceiling']:.0f}%"
        else:
            vc = f(r["ceiling"]) + (f" [{r['kv_format']}]" if r.get("kv_format") else "")
            pc = "-" if r["pct_ceiling"] is None else f"{r['pct_ceiling']:.0f}% of {f(r['ceiling'])}"
        rt = "-" if r["ratio"] is None else "%.2fx" % r["ratio"]
        sp = "-" if r["spread"] is None else f"{100 * r['spread']:.1f}%"
        st1 = "-" if r["stretch_ok"] is None else ("yes" if r["stretch_ok"] else "no")
        ms = "-" if not r["measured_sha"] else (f"{r['measured_sha'][:8]} (carried, release {str(r['release_sha'])[:8]})" if r["carried"] else str(r["measured_sha"])[:8])
        L.append(f"| {r['machine']} | {r['model']} | {r['metric']} {r['ctx'] or ''} | {f(r['v2'], 2)} | {sp} | {f(r['v2_lo'], 2)} | {v1} | {rt} | {r['status']} | {st1} | {tg} | {vc} | {pc} | {ms}{' COLLISION' if r.get('collision') else ''} |")
    for r in rows:
        if r.get("collision"):
            L.append(f"collision: {r['machine']} {r['model']} {r['metric']} {r['ctx'] or ''}: used {r['v2']} from {r['src']}; other report(s) differ >5%: " + ", ".join(f"{v} ({p})" for p, v in r["collision"]))
    for r in rows:
        if r["status"] == "INVALID":
            L.append(f"INVALID: {r['machine']} {r['model']} {r['metric']} {r['ctx'] or ''}: {r['invalid_reason']} ({r['src']})")
    srcs = []
    for r in rows:
        s = r.get("ceiling_src")
        if s and (r["machine"], s) not in srcs:
            srcs.append((r["machine"], s))
    if srcs:
        L.append("\nVendor ceiling sources:")
        for m, s in srcs:
            L.append(f"  - {m}: {s}")
    n = {k: sum(r["status"] == k for r in rows) for k in ("PASS", "PASS*", "MEASURED", "FAIL", "NOT MEASURED", "INVALID")}
    L.append(f"\nPASS {n['PASS']}  PASS* (no V1, target met) {n['PASS*']}  MEASURED (no V1, target not met: see % of target/ceiling) {n['MEASURED']}  FAIL {n['FAIL']}  NOT MEASURED {n['NOT MEASURED']}  INVALID (spec off / users serialised) {n['INVALID']}  of {len(rows)} cells")
    ax = render_axes(rows)
    if ax:
        L.append("\n" + ax)
    return "\n".join(L)


def render_axes(rows) -> str:
    """Compact Axis x Machine summary: median % of target and median % of vendor ceiling."""
    groups = {}
    for r in rows:
        k = (r["machine"], r.get("axis") or _axis_of(r))
        groups.setdefault(k, []).append(r)
    if not groups:
        return ""
    out = ["Axis x Machine summary:",
           "| machine | axis | rows (P/F/noV1/NM) | med % target | med % ceiling |",
           "|---|---|---|---:|---:|"]
    for (m, a) in sorted(groups):
        rs = groups[(m, a)]
        p = sum(r["status"] in ("PASS", "PASS*") for r in rs)
        fl = sum(r["status"] in ("FAIL", "INVALID") for r in rs)
        nv = sum(r["status"] == "MEASURED" for r in rs)
        nm = sum(r["status"] == "NOT MEASURED" for r in rs)
        pt = [100.0 * r["v2"] / r["target"] for r in rs if r.get("v2") and r.get("target")]
        pc = [r["pct_ceiling"] for r in rs if r.get("pct_ceiling") is not None]
        pts = f"{statistics.median(pt):.1f}%" if pt else "-"
        pcs = f"{statistics.median(pc):.1f}%" if pc else "-"
        out.append(f"| {m} | {a} | {len(rs)} ({p}/{fl}/{nv}/{nm}) | {pts} | {pcs} |")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("reports", nargs="*", help="matrix_bench.json of the V2 engine")
    ap.add_argument("--targets", required=True)
    ap.add_argument("--sha", required=True, help="engine SHA (prefix) every V2 report must carry; a comma list A,B,RELEASE accepts reports of every listed SHA, the LAST is the release SHA and rows measured at another one print as carried")
    ap.add_argument("--v1", action="append", default=[], help="matrix_bench.json of V1 measured with the same harness")
    ap.add_argument("--carry", action="append", default=[], metavar="MACHINE=REPORT", help="per-machine carry-forward report (older measured SHA accepted for that machine's targets)")
    ap.add_argument("--prefer", action="append", default=[], metavar="SUBSTR", help="a report whose path contains SUBSTR wins a collision over the others (repeatable; e.g. --prefer rtx/q27/ so the 32K leg beats the 245K q27-max leg)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    shas = [x for x in a.sha.split(",") if x]
    a.sha, also = shas[-1], tuple(shas[:-1])
    targets = json.load(open(a.targets))
    v2 = load(a.reports)
    carry = {}
    for spec in a.carry:
        m, _, path = spec.partition("=")
        if not path:
            ap.error("--carry wants MACHINE=report.json")
        carry.setdefault(norm_machine(m), set()).add(path)
        if path not in a.reports:
            v2 += load([path])
    rows = build(targets, v2, load(a.v1), a.sha, a.allow_dirty, carry, also, tuple(a.prefer))
    ign = [r["_path"] for r in v2 if not str((r.get("identity") or {}).get("engine_sha") or "").startswith((a.sha,) + also) and not any(r["_path"] in ps for ps in carry.values())]
    print(json.dumps(rows, indent=1) if a.json else render(rows))
    if ign:
        print(f"ignored (other SHA): {len(ign)} report(s)", file=sys.stderr)
    bad = [r for r in rows if r["status"] in ("FAIL", "NOT MEASURED", "INVALID")]
    return 1 if (a.strict and bad) else 0


if __name__ == "__main__":
    sys.exit(main())
