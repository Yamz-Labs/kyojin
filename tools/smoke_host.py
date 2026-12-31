# SPDX-License-Identifier: MIT
"""Host pressure per measured decode rep, from the 1 Hz host_samples.txt that tools/smoke_matrix.sh records next to the bench
(Linux /proc: swap, major faults, reclaim scans, direct-reclaim stalls, CPU busy, runnable threads) and the per-rep wall windows
(t0 / t1 epoch) that tools/matrix_bench.py stores in reps_request. A memory-bound iGPU decode shares DRAM with the host: this
attributes a slow rep to host activity (or rules it out) after the fact, without rerunning anything."""
from __future__ import annotations

import json
import os

COLS = ("t", "pswpin", "pswpout", "pgmajfault", "pgscan_kswapd", "pgscan_direct", "allocstall", "cpu_busy", "cpu_total", "procs_running")


def read_samples(path: str) -> list[dict]:
    rows = []
    if not os.path.isfile(path):
        return rows
    for ln in open(path, errors="replace"):
        p = ln.split()
        if len(p) != len(COLS):
            continue
        try:
            rows.append({k: (float(v) if k == "t" else int(v)) for k, v in zip(COLS, p)})
        except ValueError:
            continue
    return rows


def window(rows: list[dict], t0: float, t1: float) -> dict | None:
    """Counter deltas over [t0, t1] from the last sample at/before t0 to the first at/after t1 (None: window not covered)."""
    a = [r for r in rows if r["t"] <= t0]
    b = [r for r in rows if r["t"] >= t1]
    if not a or not b:
        return None
    a, b = a[-1], b[0]
    dt = b["t"] - a["t"]
    if dt <= 0:
        return None
    inside = [r["procs_running"] for r in rows if a["t"] <= r["t"] <= b["t"]]
    dtot = b["cpu_total"] - a["cpu_total"]
    return {
        "s": round(dt, 1),
        "swap_pages_s": round((b["pswpin"] - a["pswpin"] + b["pswpout"] - a["pswpout"]) / dt, 1),
        "majflt_s": round((b["pgmajfault"] - a["pgmajfault"]) / dt, 1),
        "scan_s": round((b["pgscan_kswapd"] - a["pgscan_kswapd"] + b["pgscan_direct"] - a["pgscan_direct"]) / dt, 1),
        "allocstall": b["allocstall"] - a["allocstall"],
        "cpu_busy_pct": round(100.0 * (b["cpu_busy"] - a["cpu_busy"]) / dtot, 1) if dtot > 0 else None,
        "procs_running_max": max(inside) if inside else None,
    }


def host_reps(samples_path: str, mb_path: str, band: str = "8K") -> dict:
    """{'reps': [{rep, tok_s, <window stats>}], 'bench': <window stats over all samples>} ({} when there is nothing to join)."""
    rows = read_samples(samples_path)
    if len(rows) < 2:
        return {}
    out: dict = {"bench": window(rows, rows[0]["t"], rows[-1]["t"])}
    try:
        dec = ((json.load(open(mb_path)).get("bands") or {}).get(band) or {}).get("decode") or {}
    except (OSError, ValueError):
        dec = {}
    samples = dec.get("samples") or []
    reps = []
    for i, rq in enumerate(dec.get("reps_request") or []):
        t0, t1 = rq.get("t0"), rq.get("t1")
        if t0 is None or t1 is None:
            continue
        w = window(rows, float(t0), float(t1))
        if w is not None:
            reps.append(dict(rep=rq.get("rep", i + 1), tok_s=samples[i] if i < len(samples) else None, **w))
    if reps:
        out["reps"] = reps
    return out


def summary_line(h: dict) -> str:
    """one stderr line for the gate log: per rep tok/s | swap pages/s | majflt/s | cpu busy %"""
    reps = h.get("reps") or []
    if not reps:
        return ""
    return " ".join(f"r{r['rep']}={r['tok_s']}|sw{r['swap_pages_s']:.0f}|mf{r['majflt_s']:.0f}|cpu{r['cpu_busy_pct']}%" for r in reps)
