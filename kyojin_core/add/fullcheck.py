"""FULL CHECK launch (existing harness, reused) and rival comparison."""
import json
import os
import re
import subprocess
import sys

from .errors import AddError

DEFAULT_HARNESS = "full_check.py"
PROFILES = {
    "quick": ["--phases", "P0,P1,P3,P5", "--long-max", "32768"],
    "full": [],  # default phases; pass long_max = lane max
}


def command(base, model, lane, out, profile="quick", long_max=None, extra=(), harness=None):
    if profile not in PROFILES:
        raise AddError("unknown FULL CHECK profile %r (quick|full)" % profile)
    args = list(PROFILES[profile])
    if long_max:
        if "--long-max" in args:
            args[args.index("--long-max") + 1] = str(long_max)
        else:
            args += ["--long-max", str(long_max)]
    return [sys.executable, harness or DEFAULT_HARNESS, "--base", base, "--model", model,
            "--lane", lane, "--out", out] + args + list(extra)


def launch(cmd, timeout=None):
    """Run the harness (it exits 0 unless the endpoint is dead); return parsed summary.json."""
    out = cmd[cmd.index("--out") + 1]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise AddError("FULL CHECK timed out after %s s" % timeout)
    if r.returncode != 0:
        raise AddError("FULL CHECK exited %d: %s" % (r.returncode, r.stdout[-400:].decode("utf-8", "replace")))
    return load_summary(out)


def load_summary(out):
    p = os.path.join(out, "summary.json")
    if not os.path.exists(p):
        raise AddError("FULL CHECK wrote no summary.json in %s" % out)
    return json.load(open(p))


def verdict(summary):
    rows = summary.get("rows", [])
    bad = [r for r in rows if not r.get("ok")]
    return {"checks": len(rows), "failed": len(bad),
            "failed_names": ["%s: %s" % (r.get("phase"), r.get("name")) for r in bad][:20]}


_TPS = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|t/s|tps)", re.I)


def measured_speeds(summary):
    """Best effort: every row whose detail quotes tok/s -> {'P1: name': value}."""
    out = {}
    for r in summary.get("rows", []):
        m = _TPS.search(str(r.get("detail", "")))
        if m:
            out["%s: %s" % (r.get("phase"), r.get("name"))] = float(m.group(1))
    return out


def vs_rivals(speeds, rivals):
    """rivals: {name: tok/s}. Compares each rival to the best measured speed (decode)."""
    if not speeds:
        return {"note": "no tok/s found in FULL CHECK rows; supply speeds explicitly", "rows": []}
    best = max(speeds.values())
    return {"ours": best, "rows": [{"rival": k, "tok_s": v, "ratio": best / v if v else None} for k, v in sorted(rivals.items())]}
