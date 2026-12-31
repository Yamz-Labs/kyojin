#!/usr/bin/env python3
"""A/B measurement-hygiene harness (stdlib only).

Counterbalanced ordering, fresh server per arm-run, untimed warm-up, a GPU
temperature gate before every measured run, small-n statistics and a
kill/ship verdict that refuses to decide when measurement noise is >= 1 %.

CLI:
  ab_harness.py run  --a CMD --b CMD [--start-a CMD --start-b CMD --stop CMD]
                     --regex RE --reps 4 --warm 2 --temp-target 70 --out r.json
  ab_harness.py null --a CMD [...]      # A/A noise check (both arms = A)
  ab_harness.py report r.json
"""
import argparse
import glob
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone

# two-sided 95 % Student t, df 1..30 (then normal approximation)
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
       8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
       14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
       20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
       26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
NOISE_LIMIT_PCT = 1.0


def t95(df):
    if df < 1:
        return math.inf
    return T95.get(df, 1.96 if df > 30 else T95[30])


# ---------------------------------------------------------------- schedule
def schedule(arms, reps, style="abba"):
    """Return a list of blocks (lists of arm names); each arm runs `reps` times.

    abba : block = rotation r of the arms followed by its reverse
           (2 arms: ABBA, BAAB, ABBA...), 2 runs per arm per block.
    latin: block = rotation r only (Latin-square rotation), 1 run per arm.
    An odd remainder is covered by one single rotation block.
    """
    arms = list(arms)
    n = len(arms)
    if n < 2 or reps < 1:
        raise ValueError("need >= 2 arms and reps >= 1")
    if style not in ("abba", "latin"):
        raise ValueError("style must be 'abba' or 'latin'")
    blocks, done, r = [], 0, 0
    while done < reps:
        rot = arms[r % n:] + arms[:r % n]
        if style == "abba" and reps - done >= 2:
            blocks.append(rot + rot[::-1])
            done += 2
        else:
            blocks.append(rot)
            done += 1
        r += 1
    return blocks


def flatten(blocks):
    return [a for b in blocks for a in b]


# ------------------------------------------------------------------- stats
def arm_stats(values):
    n = len(values)
    mean = statistics.fmean(values) if n else float("nan")
    std = statistics.stdev(values) if n > 1 else None
    half = t95(n - 1) * std / math.sqrt(n) if std is not None else None
    return {
        "n": n, "mean": mean, "std": std,
        "min": min(values) if n else None, "max": max(values) if n else None,
        "rel_std_pct": (100 * std / abs(mean)) if std is not None and mean else None,
        "rel_spread_pct": (100 * (max(values) - min(values)) / abs(mean)) if n and mean else None,
        "ci95_half": half,
        "ci95": [mean - half, mean + half] if half is not None else None,
    }


def paired_delta(samples, a="A", b="B"):
    """Per-block (B vs A) delta in % of the block's A mean, with 95 % CI."""
    by_block = {}
    for s in samples:
        by_block.setdefault(s["block"], {}).setdefault(s["arm"], []).append(s["value"])
    deltas = []
    for blk in sorted(by_block):
        d = by_block[blk]
        if a in d and b in d:
            ma, mb = statistics.fmean(d[a]), statistics.fmean(d[b])
            if ma:
                deltas.append(100 * (mb - ma) / abs(ma))
    n = len(deltas)
    out = {"blocks": n, "per_block_pct": deltas,
           "mean_pct": statistics.fmean(deltas) if n else None,
           "std_pct": None, "ci95_half_pct": None, "ci95_pct": None}
    if n > 1:
        sd = statistics.stdev(deltas)
        half = t95(n - 1) * sd / math.sqrt(n)
        m = out["mean_pct"]
        out.update(std_pct=sd, ci95_half_pct=half, ci95_pct=[m - half, m + half])
    return out


def verdict(delta, threshold_pct=2.0, higher_is_better=True, reps=0):
    """Return (verdict, improvement_pct, noise_pct, extra_reps_needed)."""
    if delta["mean_pct"] is None:
        return "INCONCLUSIVE", None, None, None
    sign = 1 if higher_is_better else -1
    imp = sign * delta["mean_pct"]
    noise = delta["ci95_half_pct"]
    if noise is None or noise >= NOISE_LIMIT_PCT:
        extra = None
        if noise is not None and reps:
            extra = max(1, math.ceil(reps * (noise / NOISE_LIMIT_PCT) ** 2) - reps)
        return "INCONCLUSIVE", imp, noise, extra
    lo, hi = delta["ci95_pct"]
    excludes0 = lo > 0 or hi < 0
    if abs(imp) >= threshold_pct and excludes0:
        return ("SHIP-WIN" if imp > 0 else "KILL-LOSS"), imp, noise, 0
    return "KILLED-NO-GAIN", imp, noise, 0


# ----------------------------------------------------------- number parsing
def parse_number(text, regex=None):
    """Float from the text: last regex match (group 1 if present), else last line."""
    if regex:
        ms = list(re.finditer(regex, text))
        if not ms:
            raise ValueError("regex %r did not match output" % regex)
        m = ms[-1]
        return float(m.group(1) if m.re.groups else m.group(0))
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty output")
    return float(lines[-1])


def shell_callable(cmd, regex=None, timeout=None):
    def run():
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError("command failed (%d): %s" % (p.returncode, p.stderr.strip()[-300:]))
        return parse_number(p.stdout, regex)
    return run


def shell_action(cmd, timeout=None):
    def run():
        subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, check=False)
    return run


# ------------------------------------------------------------ temperature
def make_probe(cmd=None, sysfs_glob=None):
    """Return probe() -> temperature in C or None (no sensor)."""
    def from_cmd():
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
        vals = re.findall(r"-?\d+(?:\.\d+)?", p.stdout)
        return max(float(v) for v in vals) if vals else None

    def from_sysfs():
        vals = []
        for f in glob.glob(sysfs_glob):
            try:
                vals.append(float(open(f).read().strip()) / 1000.0)  # millidegrees
            except (OSError, ValueError):
                pass
        return max(vals) if vals else None

    def default():
        if shutil.which("nvidia-smi") is None:
            return None
        p = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=15)
        vals = re.findall(r"-?\d+(?:\.\d+)?", p.stdout)
        return max(float(v) for v in vals) if vals else None

    if cmd:
        return from_cmd
    if sysfs_glob:
        return from_sysfs
    return default


def temp_gate(probe, target=70.0, band=2.0, window=60.0, timeout=900.0,
              poll=5.0, clock=time.monotonic, sleep=time.sleep):
    """Wait until temp <= target and spread over the last `window` s <= band.

    Returns {"temp": last reading, "hot": bool, "waited": seconds}. On timeout the
    caller runs anyway; the sample is flagged hot. No sensor -> passes, temp None.
    """
    t0 = clock()
    hist = []
    while True:
        now = clock()
        temp = probe()
        if temp is None:
            return {"temp": None, "hot": False, "waited": now - t0}
        hist.append((now, temp))
        hist = [(t, v) for t, v in hist if now - t <= window]
        spread = max(v for _, v in hist) - min(v for _, v in hist)
        if temp <= target and spread <= band:
            return {"temp": temp, "hot": False, "waited": now - t0}
        if now - t0 >= timeout:
            return {"temp": temp, "hot": True, "waited": now - t0}
        sleep(poll)


# ------------------------------------------------------------- readiness
def wait_ready(ready, timeout=120.0, poll=0.5, clock=time.monotonic, sleep=time.sleep):
    """ready: callable -> truthy, or an http(s) URL polled until 2xx."""
    if ready is None:
        return
    if isinstance(ready, str):
        url = ready

        def ready():
            try:
                with urllib.request.urlopen(url, timeout=5) as r:
                    return 200 <= r.status < 300
            except Exception:
                return False
    t0 = clock()
    while True:
        try:
            if ready():
                return
        except Exception:
            pass
        if clock() - t0 >= timeout:
            raise TimeoutError("server not ready after %.0fs" % timeout)
        sleep(poll)


# --------------------------------------------------------------- runner
class Arm:
    """One experiment arm. measure() -> float (required); start/stop optional."""

    def __init__(self, name, measure, start=None, stop=None, ready=None):
        self.name, self.measure, self.start, self.stop, self.ready = name, measure, start, stop, ready


def _now():
    return datetime.now(timezone.utc).isoformat()


def run_experiment(arms, reps=4, warm=2, probe=None, temp_target=70.0, band=2.0,
                   temp_timeout=900.0, temp_poll=5.0, ready_timeout=120.0,
                   style="abba", clock=time.monotonic, sleep=time.sleep):
    """Run the counterbalanced schedule. arms: dict name -> Arm. Returns samples."""
    probe = probe or (lambda: None)
    samples, order = [], 0
    for bi, block in enumerate(schedule(list(arms), reps, style)):
        for name in block:
            arm = arms[name]
            started = False
            try:
                if arm.start:
                    started = True
                    arm.start()
                wait_ready(arm.ready, ready_timeout, sleep=sleep, clock=clock)
                for _ in range(warm):
                    arm.measure()
                gate = temp_gate(probe, temp_target, band, 60.0, temp_timeout,
                                 temp_poll, clock, sleep)
                t_start = _now()
                temp_before = gate["temp"]
                value = arm.measure()
                t_end = _now()
                temp_after = probe()
            finally:
                if started or arm.stop:
                    if arm.stop:
                        arm.stop()
            samples.append({"arm": name, "order": order, "block": bi, "value": value,
                            "temp_before": temp_before, "temp_after": temp_after,
                            "hot": gate["hot"], "gate_wait_s": round(gate["waited"], 3),
                            "t_start": t_start, "t_end": t_end})
            order += 1
    return samples


def analyse(samples, a="A", b="B", threshold_pct=2.0, higher_is_better=True,
            reps=0, unit="", null=False, label=""):
    stats = {n: arm_stats([s["value"] for s in samples if s["arm"] == n])
             for n in sorted({s["arm"] for s in samples})}
    delta = paired_delta(samples, a, b)
    v, imp, noise, extra = verdict(delta, threshold_pct, higher_is_better, reps)
    if null:
        ci = delta["ci95_pct"]
        ok = noise is not None and noise < NOISE_LIMIT_PCT and ci[0] <= 0 <= ci[1]
        v = "NULL-OK" if ok else "NULL-NOISY"
    res = {"label": label, "unit": unit, "null": null, "higher_is_better": higher_is_better,
           "threshold_pct": threshold_pct, "reps": reps, "arms": stats, "delta": delta,
           "improvement_pct": imp, "noise_pct": noise, "extra_reps_needed": extra,
           "a_rel_std_pct": stats.get(a, {}).get("rel_std_pct"),
           "hot_samples": sum(1 for s in samples if s["hot"]),
           "verdict": v, "samples": samples}
    res["summary"] = summary_line(res)
    return res


def summary_line(res):
    def f(x, spec="%.1f"):
        return spec % x if x is not None else "n/a"
    a = res["arms"].get("A", {}).get("mean")
    b = res["arms"].get("B", {}).get("mean")
    n = res["arms"].get("A", {}).get("n", 0)
    imp, noise = res["improvement_pct"], res["noise_pct"]
    s = "%s -> %s (%s) %s %% +- %s %% (n=%d, noise %s %%) %s" % (
        f(a, "%.4g"), f(b, "%.4g"), res["unit"] or "-",
        f(imp, "%+.1f"), f(noise), n, f(noise), res["verdict"])
    if res["extra_reps_needed"]:
        s += " (need ~%d more reps)" % res["extra_reps_needed"]
    if res["hot_samples"]:
        s += " [%d hot]" % res["hot_samples"]
    return s


# ------------------------------------------------------------------ CLI
def _arms_from_args(args, null):
    to = args.cmd_timeout
    mk = lambda cmd: shell_callable(cmd, args.regex, to)
    act = lambda c: shell_action(c, to) if c else None
    a_cmd = args.a
    b_cmd = args.a if null else args.b
    start_a = args.start_a
    start_b = args.start_a if null else (args.start_b or None)
    ready = args.ready_url or None
    stop = act(args.stop)
    return {"A": Arm("A", mk(a_cmd), act(start_a), stop, ready),
            "B": Arm("B", mk(b_cmd), act(start_b), stop, ready)}


def _cmd_run(args, null=False):
    if not null and not args.b:
        sys.exit("run needs --b")
    probe = make_probe(args.temp_cmd, args.sysfs_glob)
    arms = _arms_from_args(args, null)
    samples = run_experiment(arms, args.reps, args.warm, probe, args.temp_target, args.band,
                             args.temp_timeout, args.temp_poll, args.ready_timeout)
    res = analyse(samples, threshold_pct=args.threshold_pct,
                  higher_is_better=not args.lower_is_better, reps=args.reps,
                  unit=args.unit, null=null, label=args.label)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=2)
    print(res["summary"])
    return 0


def _cmd_report(args):
    with open(args.file) as fh:
        res = json.load(fh)
    print(res["summary"])
    for n, st in res["arms"].items():
        print("  %s: n=%d mean=%.5g std=%s min=%s max=%s spread=%s%%" % (
            n, st["n"], st["mean"], _g(st["std"]), _g(st["min"]), _g(st["max"]),
            _g(st["rel_spread_pct"], "%.2f")))
    d = res["delta"]
    print("  paired delta: %s %% over %d blocks, CI95 %s" % (_g(d["mean_pct"], "%+.2f"), d["blocks"], d["ci95_pct"]))
    print("  hot samples: %d" % res["hot_samples"])
    return 0


def _g(x, spec="%.4g"):
    return spec % x if x is not None else "n/a"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("run", "null"):
        s = sub.add_parser(mode)
        s.add_argument("--a", required=True, help="measure command for arm A")
        s.add_argument("--b", help="measure command for arm B (run only)")
        s.add_argument("--start-a"), s.add_argument("--start-b"), s.add_argument("--stop")
        s.add_argument("--ready-url", help="poll until 2xx after each start")
        s.add_argument("--ready-timeout", type=float, default=120)
        s.add_argument("--regex", help="number regex (group 1 if present); default: last output line")
        s.add_argument("--reps", type=int, default=4)
        s.add_argument("--warm", type=int, default=2)
        s.add_argument("--temp-target", type=float, default=70)
        s.add_argument("--band", type=float, default=2.0)
        s.add_argument("--temp-timeout", type=float, default=900)
        s.add_argument("--temp-poll", type=float, default=5)
        s.add_argument("--temp-cmd", help="command printing GPU temp in C (default nvidia-smi)")
        s.add_argument("--sysfs-glob", help="hwmon temp glob (millidegrees), e.g. iGPU")
        s.add_argument("--threshold-pct", type=float, default=2.0)
        s.add_argument("--lower-is-better", action="store_true", help="latency mode")
        s.add_argument("--unit", default="")
        s.add_argument("--label", default="")
        s.add_argument("--cmd-timeout", type=float, default=None)
        s.add_argument("--out")
    r = sub.add_parser("report")
    r.add_argument("file")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.mode == "report":
        return _cmd_report(args)
    return _cmd_run(args, null=(args.mode == "null"))


if __name__ == "__main__":
    sys.exit(main())
