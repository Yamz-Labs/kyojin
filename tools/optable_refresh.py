#!/usr/bin/env python3
"""Auto-generate the unified Kyojin V2 Op Table + Live Gate Scoreboard + Regression Guard (Moonshot F).

Combines:
  1. Latest per-machine smoke/gate baseline JSONs (machine, sha, models -> pf8K / dec8K / passkey)
  2. Latest op_profile JSON v1 files (schema=1) via tools/optable_gen.py
  3. Ranked lost-ms gap list across all profiled (machine, model, op class)
  4. Optional regression check against a previous JSON snapshot (--check-regressions)

Usage:
  tools/optable_refresh.py --baselines-dir ~/work/gateq/baseline \\
      --profiles-dir ~/work/optable/json \\
      -o ~/work/state/reports/op_table_auto.md \\
      --snapshot-out ~/work/state/reports/op_table_snapshot.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import optable_gen as OG  # noqa: E402


# ---------------------------------------------------------------- discovery
def _iter_json_files(dirs: list[str]) -> list[Path]:
    files: list[Path] = []
    for d in dirs:
        p = Path(d).expanduser()
        if p.is_file() and p.suffix == ".json":
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.json")))
    return files


def load_latest_baselines(dirs: list[str]) -> dict[str, dict]:
    """Return {machine: baseline_dict} picking the newest valid baseline JSON per machine."""
    latest: dict[str, tuple[float, str, dict]] = {}
    for path in _iter_json_files(dirs):
        try:
            data = json.loads(path.read_text())
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        machine = data.get("machine")
        models = data.get("models")
        if not isinstance(machine, str) or not isinstance(models, dict) or not models:
            continue
        mtime = path.stat().st_mtime
        key = (mtime, path.name)
        prev = latest.get(machine)
        if prev is None or key > (prev[0], prev[1]):
            entry = dict(data)
            entry["_path"] = str(path)
            entry["_mtime"] = dt.datetime.fromtimestamp(mtime, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            latest[machine] = (mtime, path.name, entry)
    return {m: v[2] for m, v in sorted(latest.items())}


def load_profiles_grouped(dirs: list[str]) -> dict[tuple[str, str], list[dict]]:
    """Return {(machine, model): [op_profile_v1, ...]} from all valid schema=1 profile files."""
    grouped: dict[tuple[str, str], list[dict]] = {}
    for path in _iter_json_files(dirs):
        try:
            p = OG.load_profile(path)
        except Exception:
            continue
        grouped.setdefault((p["machine"], p["model"]), []).append(p)
    return dict(sorted(grouped.items()))


# ---------------------------------------------------------------- analysis
def extract_gaps(grouped: dict[tuple[str, str], list[dict]], rules) -> list[dict]:
    """Compute ranked (lost_ms desc) op gaps from each (machine, model)'s selected decode_t1 & prefill profiles."""
    gaps: list[dict] = []
    for (machine, model), profiles in grouped.items():
        stats = {id(p): OG.class_stats(p, rules) for p in profiles}
        sel = OG.select(profiles)
        for col_key, goal_label, is_prefill in (("t1", "decode_t1", False), ("pf", "prefill_2K", True)):
            p = sel.get(col_key)
            if p is None:
                continue
            scale = OG._scale(p, col_key)
            wall = (p.get("wall_ms") or 0.0) * scale
            cls_map, _ = stats[id(p)]
            for cls, label in OG.CLASSES:
                s = cls_map.get(cls)
                if s is None or s["ms"] is None:
                    continue
                ms = s["ms"] * scale
                fl = OG.floor_ms(s, p, is_prefill)
                if cls in ("launch_gaps", "host_syncs") and fl is None:
                    fl = 0.0
                fl_s = None if fl is None else fl * scale
                lost = None if fl_s is None else (ms - fl_s)
                pct_wall = (100.0 * ms / wall) if wall > 0 else None
                pct_ceil = (100.0 * fl_s / ms) if (fl_s is not None and ms > 0 and fl_s > 0) else None
                gaps.append({
                    "machine": machine,
                    "model": model,
                    "goal": goal_label,
                    "class": cls,
                    "label": label,
                    "ms": round(ms, 3),
                    "floor_ms": None if fl_s is None else round(fl_s, 3),
                    "lost_ms": None if lost is None else round(lost, 3),
                    "pct_wall": None if pct_wall is None else round(pct_wall, 1),
                    "pct_ceil": None if pct_ceil is None else round(pct_ceil, 1),
                    "date": str(p.get("date") or ""),
                    "source": Path(p["_path"]).name,
                })
    gaps.sort(key=lambda g: (-(g["lost_ms"] if g["lost_ms"] is not None else -1.0), -g["ms"]))
    return gaps


def build_snapshot(baselines: dict[str, dict], gaps: list[dict], generated_at: str) -> dict:
    """Compact machine-readable snapshot for cross-day regression diffs."""
    served: dict[str, dict[str, dict]] = {}
    for machine, b in baselines.items():
        m_out: dict[str, dict] = {}
        for model, rec in sorted(b.get("models", {}).items()):
            if not isinstance(rec, dict):
                continue
            m_out[model] = {
                "sha": b.get("sha"),
                "prefill_8K": rec.get("prefill_8K"),
                "prefill_8K_spread": rec.get("prefill_8K_spread"),
                "decode_8K": rec.get("decode_8K"),
                "decode_8K_spread": rec.get("decode_8K_spread"),
                "passkey_ok": rec.get("passkey_ok"),
            }
        served[machine] = m_out
    op_map: dict[str, dict] = {}
    for g in gaps:
        k = f"{g['machine']}/{g['model']}/{g['goal']}/{g['class']}"
        op_map[k] = {"ms": g["ms"], "floor_ms": g["floor_ms"], "lost_ms": g["lost_ms"]}
    return {"schema": 1, "generated_at": generated_at, "served": served, "ops": op_map}


def check_regressions(curr: dict, prev: dict, tol_pct: float = 2.0) -> list[str]:
    """Return human-readable regression lines where served tok/s dropped > tol_pct or op ms rose > tol_pct."""
    regressions: list[str] = []
    prev_served = prev.get("served") or {}
    for machine, models in (curr.get("served") or {}).items():
        pm = prev_served.get(machine) or {}
        for model, rec in models.items():
            prec = pm.get(model)
            if not prec:
                continue
            if prec.get("passkey_ok") is True and rec.get("passkey_ok") is False:
                regressions.append(f"PASSKEY REGRESSION: {machine}/{model} True -> False")
            for metric in ("prefill_8K", "decode_8K"):
                a = prec.get(metric)
                b = rec.get(metric)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a > 0:
                    delta_pct = (b - a) / a * 100.0
                    if delta_pct < -tol_pct:
                        regressions.append(
                            f"SERVED REGRESSION: {machine}/{model} {metric} {a:.2f} -> {b:.2f} ({delta_pct:+.2f}%, tol -{tol_pct:.1f}%)"
                        )
    prev_ops = prev.get("ops") or {}
    for key, rec in (curr.get("ops") or {}).items():
        prec = prev_ops.get(key)
        if not prec:
            continue
        a = prec.get("ms")
        b = rec.get("ms")
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a >= 0.5:
            delta_pct = (b - a) / a * 100.0
            if delta_pct > tol_pct:
                regressions.append(
                    f"OP REGRESSION: {key} {a:.3f} -> {b:.3f} ms ({delta_pct:+.2f}%, tol +{tol_pct:.1f}%)"
                )
    return regressions


# ---------------------------------------------------------------- rendering
def _fmt_num(v, decimals: int = 1) -> str:
    return "?" if not isinstance(v, (int, float)) else f"{v:.{decimals}f}"


def _fmt_pct(v) -> str:
    return "?" if not isinstance(v, (int, float)) else f"{v * 100.0:.1f}%"


def _fmt_delta(curr, prev, higher_is_better: bool = True) -> str:
    if not isinstance(curr, (int, float)) or not isinstance(prev, (int, float)) or prev <= 0:
        return "—"
    d = (curr - prev) / prev * 100.0
    flag = ""
    if higher_is_better and d < -2.0:
        flag = " (!)"
    elif not higher_is_better and d > 2.0:
        flag = " (!)"
    return f"{d:+.1f}%{flag}"


def render_report(
    baselines: dict[str, dict],
    grouped: dict[tuple[str, str], list[dict]],
    gaps: list[dict],
    rules,
    owners: dict,
    generated_at: str,
    prev_snapshot: dict | None = None,
    regressions: list[str] | None = None,
    top_gaps: int = 20,
) -> str:
    lines: list[str] = []
    lines.append("# Kyojin V2 — Auto Op Table & Live Gate Scoreboard (Moonshot F)")
    lines.append("")
    lines.append(f"Generated automatically by `tools/optable_refresh.py` at `{generated_at}`.")
    lines.append("Zero hand-edited numbers: every value below is parsed directly from gate baseline JSONs and `op_profile` v1 JSONs.")
    lines.append("")

    if regressions:
        lines.append("## Regression Alerts")
        for r in regressions:
            lines.append(f"- **{r}**")
        lines.append("")

    # 1. Live Gate Scoreboard
    lines.append("## 1. Live Gate Baseline Scoreboard")
    if not baselines:
        lines.append("_No baseline JSONs found._")
    else:
        lines.append("| Machine | Model | SHA | Timestamp | pf8K (tok/s) | pf spread | pf delta | dec8K (tok/s) | dec spread | dec delta | Passkey |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        prev_served = (prev_snapshot or {}).get("served") or {}
        for machine, b in baselines.items():
            sha = b.get("sha") or "?"
            ts = b.get("_mtime") or "?"
            for model, rec in sorted(b.get("models", {}).items()):
                if not isinstance(rec, dict):
                    continue
                prec = (prev_served.get(machine) or {}).get(model) or {}
                pk = "OK" if rec.get("passkey_ok") is True else ("FAIL" if rec.get("passkey_ok") is False else "?")
                lines.append(
                    f"| {machine} | {model} | `{sha}` | {ts} "
                    f"| {_fmt_num(rec.get('prefill_8K'), 1)} | {_fmt_pct(rec.get('prefill_8K_spread'))} "
                    f"| {_fmt_delta(rec.get('prefill_8K'), prec.get('prefill_8K'), True)} "
                    f"| {_fmt_num(rec.get('decode_8K'), 2)} | {_fmt_pct(rec.get('decode_8K_spread'))} "
                    f"| {_fmt_delta(rec.get('decode_8K'), prec.get('decode_8K'), True)} | {pk} |"
                )
    lines.append("")

    # 2. Top Op Gaps ranked by lost_ms
    lines.append(f"## 2. Biggest Profiled Op Gaps (Top {top_gaps} by `lost_ms`)")
    if not gaps:
        lines.append("_No `op_profile` v1 JSON files found._")
    else:
        lines.append("| Machine | Model | Goal | Op Class | Measured (ms) | Floor (ms) | Lost (ms) | % Wall | % Ceiling | Date |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---|")
        for g in gaps[:top_gaps]:
            pct_w = "?" if g["pct_wall"] is None else f"{g['pct_wall']:.1f}%"
            pct_c = "?" if g["pct_ceil"] is None else f"{g['pct_ceil']:.1f}%"
            lines.append(
                f"| {g['machine']} | {g['model']} | {g['goal']} | {g['label']} "
                f"| {_fmt_num(g['ms'], 2)} | {_fmt_num(g['floor_ms'], 2)} | {_fmt_num(g['lost_ms'], 2)} "
                f"| {pct_w} | {pct_c} | {g['date'] or '?'} |"
            )
    lines.append("")

    # 3. Full per-(machine, model) op tables
    lines.append("## 3. Detailed Per-(Machine, Model) Op Tables")
    if not grouped:
        lines.append("_No `op_profile` v1 JSON files found._")
    else:
        all_profiles: list[dict] = []
        for (machine, model), profiles in grouped.items():
            all_profiles.extend(profiles)
            tbl = OG.build_table(profiles, rules, owners, title=f"{machine} x {model}")
            # Demote top-level H1 to H3 so document hierarchy stays valid
            demoted = "\n".join(("### " + ln[2:]) if ln.startswith("# ") else ln for ln in tbl.splitlines())
            lines.append(demoted)
            lines.append("")

        unclassified = OG.check_rules(all_profiles, rules)
        lines.append("## 4. Unclassified Kernels (Rule Coverage)")
        if not unclassified:
            lines.append("All profiled kernels matched `tools/optable_rules.json`.")
        else:
            lines.append("```text")
            lines.extend(unclassified[:40])
            lines.append("```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--baselines-dir", action="append", default=[], help="Directory (or JSON file) with gate baseline JSONs")
    ap.add_argument("--profiles-dir", action="append", default=[], help="Directory (or JSON file) with op_profile v1 JSONs")
    ap.add_argument("--rules", default=None, help="Path to optable_rules.json")
    ap.add_argument("--owners", default=None, help="Optional owners JSON override")
    ap.add_argument("-o", "--out", default=None, help="Output markdown path (stdout if omitted)")
    ap.add_argument("--snapshot-out", default=None, help="Write machine-readable JSON snapshot")
    ap.add_argument("--check-regressions", default=None, help="Previous snapshot JSON to compare against")
    ap.add_argument("--tol-pct", type=float, default=2.0, help="Regression tolerance in percent (default 2.0)")
    ap.add_argument("--top-gaps", type=int, default=20, help="Number of top gaps to list")
    args = ap.parse_args(argv)

    rules, owners = OG.load_rules(args.rules)
    if args.owners:
        owners = json.loads(Path(args.owners).read_text())

    generated_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    baselines = load_latest_baselines(args.baselines_dir)
    grouped = load_profiles_grouped(args.profiles_dir)
    gaps = extract_gaps(grouped, rules)
    snapshot = build_snapshot(baselines, gaps, generated_at)

    prev_snapshot = None
    regressions: list[str] = []
    if args.check_regressions:
        prev_path = Path(args.check_regressions).expanduser()
        if prev_path.is_file():
            prev_snapshot = json.loads(prev_path.read_text())
            regressions = check_regressions(snapshot, prev_snapshot, tol_pct=args.tol_pct)

    report = render_report(
        baselines=baselines,
        grouped=grouped,
        gaps=gaps,
        rules=rules,
        owners=owners,
        generated_at=generated_at,
        prev_snapshot=prev_snapshot,
        regressions=regressions,
        top_gaps=args.top_gaps,
    )

    if args.out:
        out_p = Path(args.out).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report)
    else:
        sys.stdout.write(report)

    if args.snapshot_out:
        snap_p = Path(args.snapshot_out).expanduser()
        snap_p.parent.mkdir(parents=True, exist_ok=True)
        snap_p.write_text(json.dumps(snapshot, indent=2) + "\n")

    if regressions:
        for r in regressions:
            print(r, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
