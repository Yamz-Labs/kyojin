#!/usr/bin/env python3
"""One-command benchmark against a running Kyojin server (V1 tools/bench.sh, on the V2 harness). Standard library only.

    tools/bench.sh                                   # http://localhost:8000/v1, model taken from /v1/models
    tools/bench.sh --base http://localhost:8000/v1 --reps 3 [--max-ctx 32768] [--json] [--targets V1_TARGETS.md --target-model NAME]

It runs tools/matrix_bench.py (one long prose text sent as growing prefixes 1K -> 8K -> max ctx: prefill of the new tokens, then 32
decoded tokens per band; a cold 8K prefill; 4 users at 8K; the pass key at the top band; the SPEC cell) and prints ONE Markdown block to
paste into a benchmark report: the machine (OS, CPU, RAM; never the host name), the engine identity the server reports (kyojin_core, SHA,
backend, native), and the MATRIX rows (tools/matrix_table.py: with --targets, the V1 target, ratio and gate of every cell). --json adds a
fenced JSON block with every row. The raw run stays in --out (matrix_bench.json)."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matrix_table as MT                                              # noqa: E402


def get_json(url: str, timeout: float = 30):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", "replace"))
    except Exception:                                                  # noqa: BLE001
        return {}


def root_of(base: str) -> str:
    b = base.rstrip("/")
    return b[:-3] if b.endswith("/v1") else b


def cpu_name() -> str:
    try:
        if sys.platform == "darwin":
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5).strip()
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:                                                  # noqa: BLE001
        pass
    return platform.processor() or platform.machine()


def ram_gib():
    try:
        if sys.platform == "darwin":
            return round(int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5)) / 2 ** 30)
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                return round(int(line.split()[1]) / 2 ** 20)
    except Exception:                                                  # noqa: BLE001
        pass
    return None


def machine_lines(power=None) -> list:
    ram = ram_gib()
    return [f"- OS: {platform.system()} {platform.release()} ({platform.machine()})", f"- CPU: {cpu_name()}",
            f"- RAM: {ram} GiB" if ram else "- RAM: ?", *([f"- Power limit: {power}"] if power else [])]


def run_matrix_bench(a, model: str) -> str:
    """runs matrix_bench into a.out; returns the matrix_bench.json path (SystemExit with its tail on failure)"""
    cmd = [sys.executable, os.path.join(HERE, "matrix_bench.py"), "run", "--base-url", a.base, "--model", model, "--out", a.out,
           "--max-ctx", str(a.max_ctx), "--reps", str(a.reps), "--machine", a.machine or platform.system(),
           *(["--corpus-dir", a.corpus_dir] if a.corpus_dir else []), *(["--spec-tokens", str(a.max_tokens)] if a.max_tokens else [])]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"matrix_bench failed ({p.returncode}):\n{(p.stdout + p.stderr)[-2000:]}")
    return os.path.join(a.out, "matrix_bench.json")


def block(rep: dict, health: dict, rows: list, a) -> str:
    ident = rep.get("identity") or {k: health.get(k) for k in ("engine", "engine_sha", "engine_backend")}
    lines = ["### Kyojin benchmark", "", f"- Date: {time.strftime('%Y-%m-%d')}", f"- Model: {rep.get('model_label') or rep.get('model')}",
             f"- Engine: {ident.get('engine') or '?'} {ident.get('engine_sha') or '?'} backend={ident.get('engine_backend') or '?'}"
             f" native={health.get('native', '?')}",
             f"- Max context: {rep.get('max_ctx', a.max_ctx)}, prefix cache: {rep.get('cache', '?')}, reps: {a.reps}", *machine_lines(a.power_limit),
             "", MT.markdown(rows), "",
             "Method: tools/matrix_bench.py (HTTP, greedy, prose; decode = 32 tokens after each prefix, median of the reps; prefill = new tokens / TTFT).",
             "Ratio and gate: tools/matrix_table.py against the V1 targets (GREEN = ratio >= 1.00 with a valid cell)."]
    if a.json:
        lines += ["", "```json", json.dumps({"schema": "kyojin_bench/2", "identity": ident, "rows": rows}, indent=1), "```"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--base", default="http://localhost:8000/v1", help="OpenAI-style base URL")
    ap.add_argument("--model", help="model id (default: first id from /v1/models)")
    ap.add_argument("--reps", type=int, default=3, help="runs per measurement (default 3)")
    ap.add_argument("--max-ctx", type=int, default=32768, help="top band of the run (the server needs that window)")
    ap.add_argument("--max-tokens", type=int, default=None, help="tokens of the SPEC cell requests (default 128)")
    ap.add_argument("--corpus-dir", default="", help="dir with prose.txt / code.txt (default: the fixed corpus in the repo)")
    ap.add_argument("--corpus", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--power-limit", help="sustained power limit of the machine, as text (example: \"71 W\"); printed in the report")
    ap.add_argument("--machine", default=None, help="machine label in the rows (default: the OS name)")
    ap.add_argument("--out", default=None, help="run directory (default ./kyojin_bench_<time>)")
    ap.add_argument("--targets", action="append", default=[], help="V1 targets Markdown (matrix_table --targets)")
    ap.add_argument("--target-model", default=None)
    ap.add_argument("--target-machine", default=None)
    ap.add_argument("--json", action="store_true", help="also print the rows as a fenced JSON block")
    ap.add_argument("--report", default=None, help="an existing matrix_bench.json: print its block without running")
    a = ap.parse_args(argv)
    if a.corpus:
        raise SystemExit("--corpus FILE (V1): use --corpus-dir DIR with prose.txt (and code.txt) inside; the V2 harness reads text kinds from it")
    health = get_json(root_of(a.base) + "/health")
    if a.report:
        path = a.report
    else:
        model = a.model or ((get_json(a.base.rstrip("/") + "/models").get("data") or [{}])[0].get("id"))
        if not model:
            raise SystemExit(f"no model at {a.base}/models (is the server running?)")
        a.out = a.out or os.path.abspath(f"kyojin_bench_{time.strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(a.out, exist_ok=True)
        path = run_matrix_bench(a, model)
    rep = json.load(open(path, encoding="utf-8"))
    targets = {}
    for p in a.targets:
        t, _ = MT.parse_targets(open(p, encoding="utf-8").read(), p)
        targets.update({k: v for k, v in t.items() if k not in targets or v[0] > targets[k][0]})
    rows = MT.rows_for(rep, targets, a.target_model, a.target_machine)
    print(block(rep, health, rows, a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
