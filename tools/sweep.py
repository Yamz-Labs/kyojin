#!/usr/bin/env python3
"""sweep: the release measurements, one cell at a time, over HTTP. A cell = one machine + one pack + one serve line. Per cell: start the
server, wait until it answers (/health, then a 1-token request), run tools/matrix_bench.py (prefill / decode per band up to the cell's ctx,
cold 8K, 4 users warm, passkey at max ctx, SPEC cell, optional plain arm), tools/client_smoke.py (the client gate), scrape /metrics and /health,
sample the server's resident memory (and GPU memory when nvidia-smi / rocm-smi answer), stop the server, write the cell's JSON. A cell with
spec_arm: true then gets its PLAIN TWIN: the same serve line restarted with KYOJIN_SPEC=0 and KYOJIN_MAC_SPEC=0 (matrix_bench decode bands, one user: the V1 plain rows;
matrix_table sees zero drafts and marks them plain), and the spec = plain agreement (tools/spec_agree.py: greedy 128 tokens, code / prose / chat /
long, collected on both servers). At the end: sweep.json (every cell) and, with --targets, MATRIX.md through tools/matrix_table.py.

    python3 tools/sweep.py --cells tools/sweep_cells.yaml --machine rtx --out OUT            # the cells of this machine, one after another
    python3 tools/sweep.py --cells tools/sweep_cells.yaml --machine rtx --cell q27-8k ...    # one cell
    python3 tools/sweep.py --cells tools/sweep_cells.yaml --dry-run                          # the plan only: commands + env, nothing started
    python3 tools/sweep.py --cells tools/sweep_cells.yaml --machine cpu --out OUT            # the toy cell: real HTTP stack, fake engine, CPU

Machine rules. Cells run strictly one at a time (a GPU is never shared by two servers). A cell whose port already answers
is SKIPPED, never stopped: that is someone else's server (an active conversation is never cut). Family-lane ports (matrix_bench.DENY_PORTS)
are refused. A Mac cell on the external disk names its wrapper (wrapper: "extdisk-run") and it prefixes the serve line. The server is
started in its own process group and stopped with SIGTERM, then SIGKILL after --stop-timeout.

Sampling. matrix_bench and client_smoke send explicit temperature / top_p / top_k / min_p / seed on every request, so no number depends on a
server default (flag or the pack's generation_config.json).

Coverage. Every V1_TARGETS row needs a cell (target_machine + target_model, or a short name of the row in covers:) or a skip line
(skip: <reason>: listed, never run): --coverage V1_TARGETS.md lists each row with its cell, its skip reason or MISSING, and MATRIX.md ends
with the same table. spec_arm is on by default: every spec cell gets the plain twin and the agreement column (a server that drafts nothing
is its own plain run, no twin). SIGTERM / SIGHUP / Ctrl-C stop the running cell's server before the sweep exits.

Cells file: YAML (PyYAML when installed, else the subset below) or JSON. Top level: `defaults:` (a mapping applied to every cell) and
`cells:` (a list of mappings). Keys: name, machine, model_label, pack, serve (with {pack} {port} {ctx} {model} placeholders), port, ctx,
env (mapping), wrapper, users, spec_arm, spec_bands, text, api, budget_s, health_timeout_s, smoke, smoke_args, bench_args, target_model,
target_machine, covers (more V1 model names this cell measures), skip (a reason: the cell is listed, not run), model (the id sent;
default: the first of /v1/models), kv_disk (true: a disk KV tier cell; otherwise every server runs with KYOJIN_KV_DISK_OFF=1, so a prompt
repeated by a new process is never served from disk), vision_gate ({npz, device, modes, timeout_s}: tools/vision_truth.py --gate on the pack after the
servers stopped, on the serve line's device; a failed gate fails the cell), python (the server's interpreter, e.g. $KYOJIN_PY; default: the sweep's), plain_bench_args, agree_long_tokens (the long agreement prompt,
default min(6000, ctx / 2)), lock (a file: held = the cell is skipped; written while the cell
runs, removed after), gpu_mem (false = no nvidia-smi / rocm-smi sampling). pack / serve / wrapper / lock expand $VARS and ~: pack paths come
from the machine's environment (e.g. KYOJIN_PACK_Q27), never from this file. Standard library only (python 3.9+)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shlex
import statistics
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCHEMA = "sweep/1"
PLAIN_ENV = {"KYOJIN_SPEC": "0", "KYOJIN_MAC_SPEC": "0"}           # the plain twin: the kill flag of every engine (MlxEngine reads KYOJIN_MAC_SPEC at load)
# Cell rule (also in the cells file notes): a multi-user or spec cell = 5 reads, median + min-max;
# spread (max - min) / median > UNSTABLE_SPREAD_PCT = verdict UNSTABLE with its cause line (rec["reads"], stamped in matrix_bench.json).
MULTI_SPEC_READS = 5
UNSTABLE_SPREAD_PCT = 15.0
DEFAULTS = {"port": 8433, "ctx": 32768, "users": 4, "spec_arm": True, "health_timeout_s": 1800.0, "budget_s": 900.0, "smoke": True,
            "env": {}, "wrapper": "", "api": "completions", "text": "prose,code", "smoke_args": "", "bench_args": "", "stop_timeout_s": 120.0}
REQUIRED = ("name", "machine", "serve")


# ---------------------------------------------------------------------------------------------------------------- cells file
def _scalar(v: str):
    v = v.strip()
    if not v:
        return None
    if v[0] in "\"'" and v[-1] == v[0] and len(v) >= 2:
        return v[1:-1]
    if v[0] == "[" and v[-1] == "]":
        return [_scalar(x) for x in _split(v[1:-1])] if v[1:-1].strip() else []
    if v[0] == "{" and v[-1] == "}":
        out = {}
        for part in _split(v[1:-1]):
            k, _, x = part.partition(":")
            out[k.strip().strip("\"'")] = _scalar(x)
        return out
    low = v.lower()
    if low in ("true", "yes", "on"):
        return True
    if low in ("false", "no", "off"):
        return False
    if low in ("null", "~"):
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def _split(s: str) -> list:
    """split an inline list / mapping on top-level commas (quotes and brackets respected)"""
    out, cur, depth, q = [], "", 0, None
    for ch in s:
        if q:
            cur += ch
            q = None if ch == q else q
            continue
        if ch in "\"'":
            q = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(cur)
            cur = ""
            continue
        cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _strip_comment(line: str) -> str:
    q = None
    for i, ch in enumerate(line):
        if q:
            q = None if ch == q else q
        elif ch in "\"'":
            q = ch
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            return line[:i]
    return line


def parse_yaml(text: str):
    """the subset of YAML a cells file needs: nested mappings by indentation, lists of mappings / scalars ('- '), inline [..] / {..},
    quoted strings, numbers, booleans, null, comments. No anchors, no multi-line strings."""
    lines = []
    for raw in text.splitlines():
        s = _strip_comment(raw).rstrip()
        if s.strip():
            lines.append((len(s) - len(s.lstrip(" ")), s.strip()))
    pos = [0]

    def block(indent):
        if pos[0] >= len(lines):
            return None
        ind, s = lines[pos[0]]
        if s.startswith("- ") or s == "-":
            out = []
            while pos[0] < len(lines) and lines[pos[0]][0] == ind and lines[pos[0]][1].startswith("-"):
                item = lines[pos[0]][1][1:].strip()
                if not item:
                    pos[0] += 1
                    out.append(block(lines[pos[0]][0]) if pos[0] < len(lines) and lines[pos[0]][0] > ind else None)
                    continue
                if re.match(r"^[\w.-]+\s*:(\s|$)", item) and not item.startswith(("{", "[", "\"", "'")):
                    lines[pos[0]] = (ind + 2, item)                    # '- key: v' opens a mapping at the item's indent
                    out.append(mapping(ind + 2))
                else:
                    pos[0] += 1
                    out.append(_scalar(item))
            return out
        return mapping(ind)

    def mapping(ind):
        out = {}
        while pos[0] < len(lines) and lines[pos[0]][0] == ind and not lines[pos[0]][1].startswith("- "):
            s = lines[pos[0]][1]
            m = re.match(r"^([\w.-]+|\"[^\"]*\"|'[^']*')\s*:(?:\s+(.*))?$", s)
            if not m:
                raise ValueError(f"cells file: cannot read line {s!r}")
            key, val = m.group(1).strip("\"'"), m.group(2)
            pos[0] += 1
            if val is None or not val.strip():
                nxt = lines[pos[0]][0] if pos[0] < len(lines) else -1
                out[key] = block(nxt) if nxt > ind or (nxt == ind and pos[0] < len(lines) and lines[pos[0]][1].startswith("- ")) else None
            else:
                out[key] = _scalar(val)
        return out

    return block(lines[0][0]) if lines else {}


def load_cells(path: str) -> list:
    text = open(path).read()
    if path.endswith(".json"):
        doc = json.loads(text)
    else:
        try:
            import yaml                                              # optional
            doc = yaml.safe_load(text)
        except ImportError:
            doc = parse_yaml(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("cells"), list):
        raise SystemExit(f"{path}: needs a top-level 'cells:' list")
    base = {**DEFAULTS, **(doc.get("defaults") or {})}
    cells, seen = [], set()
    for i, c in enumerate(doc["cells"]):
        if not isinstance(c, dict):
            raise SystemExit(f"{path}: cell {i} is not a mapping")
        cell = {**base, **c, "env": {**(base.get("env") or {}), **(c.get("env") or {})}}
        miss = [k for k in (("name", "machine") if cell.get("skip") else REQUIRED) if not cell.get(k)]   # a skip line needs no serve line
        if miss:
            raise SystemExit(f"{path}: cell {c.get('name', i)!r} lacks {', '.join(miss)}")
        if cell["name"] in seen:
            raise SystemExit(f"{path}: two cells named {cell['name']!r}")
        seen.add(cell["name"])
        cells.append(cell)
    return cells


# ---------------------------------------------------------------------------------------------------------------- one cell
def expand(v: str) -> str:
    """$VAR / ${VAR} from the environment (pack paths live in the machine's env, never in the cells file); an unset one stays visible"""
    return os.path.expanduser(os.path.expandvars(str(v)))


def unresolved(cell: dict) -> list:
    out = []
    for v in ([cell.get(k) or "" for k in ("pack", "serve", "wrapper", "lock", "python")] + list((cell.get("env") or {}).values())
              + [str((cell.get("vision_gate") or {}).get("npz") or "")]):
        out += re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)", expand(v))                 # env values hold machine paths too ($KYOJIN_TOK_HY4)
    return sorted(set(out))


def server_env(cell: dict, plain: bool = False) -> dict:
    """what the cell's server gets on top of the sweep's environment. The disk KV tier is OFF unless the cell is a disk cell (kv_disk: true):
    the spec pass, its plain twin and the next sweep send the same prompts from NEW processes, and a disk hit would be timed as prefill.
    Then the cell's env (expanded), then the plain twin's kill flags."""
    return {**({} if cell.get("kv_disk") else {"KYOJIN_KV_DISK_OFF": "1"}),
            **{str(k): expand(v) for k, v in (cell.get("env") or {}).items()}, **(PLAIN_ENV if plain else {})}


def argv_of(cell: dict) -> list:
    fill = {"pack": expand(cell.get("pack") or ""), "port": cell["port"], "ctx": cell["ctx"], "model": cell.get("model") or ""}
    serve = shlex.split(expand(str(cell["serve"]).format(**fill)))
    if serve and serve[0] in ("python", "python3"):                  # the cell's interpreter (python: $KYOJIN_PY, the server venv), else this one
        serve[0] = expand(cell["python"]) if cell.get("python") else sys.executable
    return shlex.split(expand(cell["wrapper"])) + serve if cell.get("wrapper") else serve


def port_busy(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def http(method: str, url: str, body=None, timeout: float = 30.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
        return r.status, raw


def wait_ready(base: str, proc, timeout: float, model: str | None) -> tuple:
    """-> (model id, seconds): /health 200, then a 1-token completion answered (the engine may finish loading after the port binds)"""
    t0, last = time.monotonic(), ""
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with code {proc.returncode} before it was ready")
        try:
            st, _ = http("GET", base + "/health", timeout=5)
            if st == 200:
                mid = model
                if not mid:
                    _, raw = http("GET", base + "/v1/models", timeout=10)
                    mid = json.loads(raw)["data"][0]["id"]
                st, _ = http("POST", base + "/v1/completions", {"model": mid, "prompt": "Hello", "max_tokens": 1, "temperature": 0, "top_p": 1,
                                                               "top_k": 0, "min_p": 0, "seed": 0}, timeout=600)
                if st == 200:
                    return mid, time.monotonic() - t0
        except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(1.0)
    raise RuntimeError(f"not ready after {timeout:.0f} s ({last})")


def _tree_rss_kb(root: int) -> int:
    """resident KiB of a process and all its descendants (ps; no psutil)"""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    kids, rss = {}, {}
    for line in out.splitlines():
        p = line.split()
        if len(p) == 3 and all(x.isdigit() for x in p):
            pid, ppid, r = map(int, p)
            kids.setdefault(ppid, []).append(pid)
            rss[pid] = r
    total, todo = 0, [root]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo.extend(kids.get(p, ()))
    return total


def gpu_used_mib():
    """GPU memory in use on the machine, MiB (nvidia-smi or rocm-smi), or None"""
    for cmd, parse in ((["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], lambda s: sum(float(x) for x in s.split())),
                       (["rocm-smi", "--showmeminfo", "vram", "--json"], _rocm_used)):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                return round(parse(r.stdout), 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            continue
    return None


def _rocm_used(s: str) -> float:
    d = json.loads(s)
    return sum(int(v) for card in d.values() for k, v in card.items() if "Used" in k and "VRAM" in k) / 2 ** 20


class MemSampler(threading.Thread):
    def __init__(self, pid: int, every: float = 1.0, gpu: bool = True):
        super().__init__(daemon=True)
        self.pid, self.every, self.gpu = pid, every, gpu
        self.peak_rss_kb = self.last_rss_kb = 0
        self.peak_gpu_mib = None
        self._done = threading.Event()

    def run(self):
        while not self._done.is_set():
            r = _tree_rss_kb(self.pid)
            self.last_rss_kb = r or self.last_rss_kb
            self.peak_rss_kb = max(self.peak_rss_kb, r)
            if self.gpu:
                g = gpu_used_mib()
                if g is None:
                    self.gpu = False
                else:
                    self.peak_gpu_mib = max(self.peak_gpu_mib or 0.0, g)
            self._done.wait(self.every)

    def stop(self):
        """returns once the last sample is over: its `ps` has ended and the peaks are final"""
        self._done.set()
        self.join()


def parse_metrics(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if line and not line.startswith("#"):
            p = line.rsplit(" ", 1)
            if len(p) == 2:
                try:
                    out[p[0]] = float(p[1])
                except ValueError:
                    pass
    return out


def stop_server(proc, timeout: float) -> str:
    if proc.poll() is not None:
        return f"exited {proc.returncode}"
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return "gone"
    try:
        proc.wait(timeout)
        return "SIGTERM"
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(30)
        return "SIGKILL"


def server_spec_on(cell: dict) -> bool:
    """the cell's server speculates (default on; KYOJIN_SPEC=0 or KYOJIN_MAC_SPEC=0 kills it)"""
    env = {str(k): str(v) for k, v in (cell.get("env") or {}).items()}
    return env.get("KYOJIN_SPEC") != "0" and env.get("KYOJIN_MAC_SPEC") != "0"


def cell_class(cell: dict, plain: bool = False) -> dict:
    """{'multi': bool, 'spec': bool}: the cells the 5-read rule covers (never the plain twin: it is forced to one user, spec off)"""
    if plain:
        return {"multi": False, "spec": False}
    return {"multi": int(cell.get("users") or 1) > 1, "spec": server_spec_on(cell)}


def _at_least(args: list, flag: str, value: int) -> list:
    """set --flag value to at least `value` (replace a lower explicit value, append when absent)"""
    if flag in args:
        i = args.index(flag)
        if i + 1 < len(args):
            try:
                if int(float(args[i + 1])) >= value:
                    return args
            except ValueError:
                return args
            args[i + 1] = str(value)
            return args
    return args + [flag, str(value)]


def reads_for(cell: dict, plain: bool = False) -> int:
    k = cell_class(cell, plain)
    return MULTI_SPEC_READS if (k["multi"] or k["spec"]) else 1


def bench_argv(cell: dict, base: str, model: str, out: str, plain: bool = False) -> list:
    """matrix_bench's argv. Never --spec-arm: its spec_off arm flips KYOJIN_SPEC through /admin/flags, which the torch engines ignore (the session
    decoder is built once); the plain numbers come from the plain twin, a restart with KYOJIN_SPEC=0 (its replies report zero drafts)."""
    a = [sys.executable, os.path.join(HERE, "matrix_bench.py"), "run", "--base-url", base + "/v1", "--model", model, "--out", out,
         "--max-ctx", str(cell["ctx"]), "--users", str(cell["users"]), "--budget-s", str(cell["budget_s"]), "--api", cell["api"],
         "--text", cell["text"], "--machine", str(cell["machine"]), "--model-label", str(cell.get("model_label") or cell["name"]),
         "--tag", f"sweep:{cell['name']}", "--engine", "core"]
    if cell.get("pack"):
        a += ["--pack-info", os.path.basename(expand(cell["pack"]).rstrip("/"))]       # the name only: no local path in a report
    if plain:                                                          # the plain twin: decode bands only (the V1 plain rows), one user
        a = a + ["--no-cold", "--no-spec-cell", "--text", "prose"]
        a[a.index("--tag") + 1] = f"sweep:{cell['name']}:plain"
        a[a.index("--users") + 1] = "1"
        return a + shlex.split(str(cell.get("plain_bench_args") or ""))
    if cell.get("spec_bands"):
        sb = cell["spec_bands"]
        a += ["--spec-bands", ",".join(sb) if isinstance(sb, list) else str(sb)]
    a = a + shlex.split(str(cell.get("bench_args") or ""))
    k = cell_class(cell)
    if k["multi"] or k["spec"]:                                        # 5 reads: median + min-max, > 15 pct spread = UNSTABLE
        a = _at_least(a, "--reps", MULTI_SPEC_READS)
        a = _at_least(a, "--decode-reps", MULTI_SPEC_READS)
        if k["multi"]:
            a = _at_least(a, "--users-reps", MULTI_SPEC_READS)
        if k["spec"] and "--no-spec-cell" not in a:
            a = _at_least(a, "--spec-reps", MULTI_SPEC_READS)
    return a


def reads_report(mb: dict, cell: dict, plain: bool = False) -> dict | None:
    """the cell rule verdict from one matrix_bench.json: median + min-max over the reads of every metric the cell class covers.
    Multi-user: users.agg_wall_tok_s, users_warm.agg_decode_tok_s. Spec: bands[*].decode, spec_cell.<kind>.<band>.tok_s.
    spread = (max - min) / median; > UNSTABLE_SPREAD_PCT -> verdict UNSTABLE with the cause line."""
    k = cell_class(cell, plain)
    if not (k["multi"] or k["spec"]):
        return None
    metrics = {}
    if k["multi"]:
        for lab, b in (mb.get("bands") or {}).items():
            for blk, name in (("users", "agg_wall_tok_s"), ("users_warm", "agg_decode_tok_s")):
                v = b.get(blk) if isinstance(b, dict) else None
                if not isinstance(v, dict) or v.get(name) is None:
                    continue
                s = v.get("samples") or [v.get(name)]
                if len(s) >= 2:
                    metrics[f"bands.{lab}.{blk}.{name}"] = [float(x) for x in s]
    if k["spec"]:
        for lab, b in (mb.get("bands") or {}).items():
            d = (b.get("decode") or {}) if isinstance(b, dict) else {}
            s = d.get("samples")
            if s and len(s) >= 2:
                metrics[f"bands.{lab}.decode.tok_s"] = [float(x) for x in s]
        for kind, labs in (mb.get("spec_cell") or {}).items():
            for lab, d in (labs or {}).items():
                s = d.get("samples") if isinstance(d, dict) else None
                if s and len(s) >= 2:
                    metrics[f"spec_cell.{kind}.{lab}.tok_s"] = [float(x) for x in s]
    out_m, worst = {}, None
    for name, vals in metrics.items():
        med = statistics.median(vals)
        mn, mx = min(vals), max(vals)
        sp = 100.0 * (mx - mn) / med if med > 0 else None
        m = {"median": round(med, 2), "min": round(mn, 2), "max": round(mx, 2), "spread_pct": round(sp, 1) if sp is not None else None,
             "reads": len(vals), "values": [round(v, 2) for v in vals], "unstable": sp is not None and sp > UNSTABLE_SPREAD_PCT}
        out_m[name] = m
        if m["unstable"] and (worst is None or sp > worst[1]):
            worst = (name, sp, m)
    rep = {"rule": f"multi-user/spec = {MULTI_SPEC_READS} reads, median + min-max, spread > {UNSTABLE_SPREAD_PCT:g} pct = UNSTABLE",
           "reads": max((m["reads"] for m in out_m.values()), default=0), "metrics": out_m,
           "verdict": "UNSTABLE" if worst else ("OK" if out_m else "NO_READS")}
    if worst:
        name, sp, m = worst
        rep["cause"] = (f"{name}: median {m['median']} min {m['min']} max {m['max']} = {sp:.1f} pct > {UNSTABLE_SPREAD_PCT:g} pct "
                        f"over {m['reads']} reads {m['values']}")
    return rep


def smoke_argv(cell: dict, base: str, model: str) -> list:
    pk = min(8192, max(0, int(cell["ctx"]) - 2048))
    return [sys.executable, os.path.join(HERE, "client_smoke.py"), "--base", base, "--model", model, "--passkey-tokens", str(pk)] + \
        shlex.split(str(cell.get("smoke_args") or ""))


def run_step(name: str, argv: list, log_path: str, timeout: float) -> dict:
    t0 = time.monotonic()
    with open(log_path, "w") as log:
        try:
            r = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
            code = r.returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    return {"step": name, "exit": code, "s": round(time.monotonic() - t0, 1), "log": os.path.basename(log_path)}


def run_cell(cell: dict, out_root: str, log=print) -> dict:
    d = os.path.join(out_root, cell["name"])
    os.makedirs(d, exist_ok=True)
    base = f"http://127.0.0.1:{cell['port']}"
    rec = {"schema": SCHEMA, "cell": {k: v for k, v in cell.items()}, "argv": None if cell.get("skip") else argv_of(cell), "date": dt.datetime.now().isoformat(timespec="seconds"),
           "status": "?", "steps": []}
    from matrix_bench import DENY_PORTS                                # same refusal list as the bench
    lock = expand(cell["lock"]) if cell.get("lock") else None
    miss = unresolved(cell)
    if cell.get("skip"):
        rec.update(status="skip", why=str(cell["skip"]))
    elif int(cell["port"]) in DENY_PORTS:
        rec.update(status="refused", why=f"port {cell['port']} is a family lane / reserved port")
    elif miss:
        rec.update(status="failed: env", why=f"set {', '.join(miss)} (pack paths come from the machine's environment)")
    elif port_busy(cell["port"]):
        rec.update(status="skipped", why=f"port {cell['port']} already answers: someone else's server, left running")
    elif lock and os.path.exists(lock):
        rec.update(status="skipped", why=f"machine lock {lock} held: {_tail(lock, 1)}")
    else:
        if lock:
            os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)
            open(lock, "w").write(f"owner=sweep pid={os.getpid()} start={dt.datetime.now().isoformat(timespec='seconds')} cell={cell['name']}\n")
        try:
            rec.update(_serve_and_measure(cell, d, base, log))
            drafted = _drafted(d)
            if cell.get("spec_arm") and rec["status"] == "ok" and drafted is False:      # the server never speculated: it IS the plain run
                rec["agreement"] = {"label": "no drafts (plain server)", "verified": False, "why": ["the spec pass reported no drafts"]}
                _stamp(os.path.join(d, "matrix_bench.json"), {"server_env": dict(PLAIN_ENV)})
            elif cell.get("spec_arm") and rec["status"] == "ok":
                rec["plain"] = _serve_and_measure(cell, os.path.join(d, "plain"), base, log, plain=True)
                rec["agreement"] = _agreement(d)
                if rec["plain"]["status"] != "ok":
                    rec["status"] = "failed: plain twin"
            if cell.get("vision_gate") and rec["status"] != "failed: start":   # the servers are down: the tower gets the device to itself
                rec["vision_gate"] = _vision_gate(cell, d)
                if rec["status"] == "ok" and rec["vision_gate"].get("ok") is False:
                    rec["status"] = "failed: vision gate"
        finally:
            if lock:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
    json.dump(rec, open(os.path.join(d, "sweep_cell.json"), "w"), indent=1, default=str)
    return rec


def _gate_device(cell: dict) -> str:
    """the cell's own server device (the tower must be gated where it serves); rocm = torch's cuda device on a ROCm build"""
    vg = cell.get("vision_gate") or {}
    if vg.get("device"):
        return str(vg["device"])
    sv = shlex.split(str(cell.get("serve") or ""))
    dev = sv[sv.index("--device") + 1] if "--device" in sv[:-1] else "cpu"
    return "cuda" if dev == "rocm" else dev


def _vision_gate(cell: dict, d: str) -> dict:
    """optional: tools/vision_truth.py --gate on the cell's pack (fp64 truth; exit 1 unless V2 >= the V1 rows of the npz on cos min / p1 / mean
    per image). In-process: it loads the tower itself, so it runs after the cell's servers stopped."""
    vg = cell.get("vision_gate") or {}
    tool = os.path.join(ROOT, str(vg.get("tool") or os.path.join("tools", "vision_truth.py")))
    if not os.path.exists(tool):
        return {"ok": None, "why": f"{os.path.relpath(tool, ROOT)} is not in this tree"}
    out = os.path.join(d, "vision_truth.jsonl")
    py = expand(cell["python"]) if cell.get("python") else sys.executable
    argv = [py, tool, "--pack", expand(cell.get("pack") or ""), "--device", _gate_device(cell), "--gate", "--out", out]
    if vg.get("npz"):
        argv += ["--npz", expand(str(vg["npz"]))]
    if vg.get("modes"):
        argv += ["--modes", str(vg["modes"])]
    r = run_step("vision gate", argv, os.path.join(d, "vision_gate.log"), float(vg.get("timeout_s") or 1800))
    lines = open(out).read().splitlines() if os.path.exists(out) else []
    try:
        result = json.loads(lines[-1]) if lines else None
    except ValueError:
        result = None
    return {**r, "argv": argv, "ok": r["exit"] == 0, "result": result}


def _agreement(d: str) -> dict:
    import spec_agree
    try:
        return spec_agree.compare(json.load(open(os.path.join(d, "spec_agree.json"))), json.load(open(os.path.join(d, "plain", "spec_agree.json"))))
    except (OSError, ValueError, KeyError) as e:
        return {"label": "error", "why": [f"{type(e).__name__}: {e}"], "verified": False}


def _drafted(d: str):
    """True / False: the spec pass's agreement replies drafted / did not; None: no agreement file"""
    try:
        return any(r.get("draft_n") for r in json.load(open(os.path.join(d, "spec_agree.json")))["replies"])
    except (OSError, ValueError, KeyError):
        return None


def _collect_agree(cell, base, model, d) -> dict:
    """the greedy replies of tools/spec_agree.py on this server (spec pass or plain twin) -> d/spec_agree.json"""
    import spec_agree
    t0 = time.monotonic()
    try:
        r = spec_agree.collect(base, model, long_tokens=int(cell.get("agree_long_tokens") or min(6000, int(cell["ctx"]) // 2)))
        json.dump(r, open(os.path.join(d, "spec_agree.json"), "w"), indent=1)
        return {"step": "spec_agree", "exit": 0, "s": round(time.monotonic() - t0, 1)}
    except (urllib.error.URLError, OSError, ValueError, KeyError, IndexError) as e:
        return {"step": "spec_agree", "exit": f"{type(e).__name__}: {e}"[:200], "s": round(time.monotonic() - t0, 1)}


def _stamp(path: str, extra: dict):
    try:
        rep = json.load(open(path))
    except (OSError, ValueError):
        return
    if isinstance(extra.get("server_env"), dict):                   # merge: the bench already recorded the server's reasoning default there
        extra = {**extra, "server_env": {**(rep.get("server_env") or {}), **extra["server_env"]}}
    rep.update(extra)
    json.dump(rep, open(path, "w"), indent=1)


def _serve_and_measure(cell, d, base, log, plain: bool = False) -> dict:
    os.makedirs(d, exist_ok=True)
    env = {**os.environ, **server_env(cell, plain)}
    res: dict = {"steps": []}
    srv_log = open(os.path.join(d, "server.log"), "w")
    t0 = time.monotonic()
    proc = subprocess.Popen(argv_of(cell), env=env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)
    mem = MemSampler(proc.pid, gpu=cell.get("gpu_mem", True))
    mem.start()
    try:
        model, ready_s = wait_ready(base, proc, float(cell["health_timeout_s"]), cell.get("model"))
        res.update(model=model, ready_s=round(ready_s, 1), rss_ready_gb=round(mem.last_rss_kb / 2 ** 20, 2))
        log(f"[sweep] {cell['name']}{' (plain twin, KYOJIN_SPEC=0)' if plain else ''}: ready in {ready_s:.1f} s (model {model})")
        res.update(_measure(cell, d, base, model, log, plain))
    except RuntimeError as e:
        res.update(status="failed: start", why=str(e))
    finally:
        mem.stop()
        res["stop"] = stop_server(proc, float(cell["stop_timeout_s"]))
        srv_log.close()
        res.update(wall_s=round(time.monotonic() - t0, 1), peak_rss_gb=round(mem.peak_rss_kb / 2 ** 20, 2),
                   peak_gpu_mib=mem.peak_gpu_mib)
    if res["status"] != "ok":
        res["server_log_tail"] = _tail(os.path.join(d, "server.log"))
    return res


def _measure(cell, d, base, model, log, plain: bool = False) -> dict:
    """the measurement steps on a server answering at base (bench, spec agreement, client smoke, metrics, health) -> {steps, status, ...}"""
    res: dict = {"steps": []}
    res["steps"].append(run_step("matrix_bench", bench_argv(cell, base, model, d, plain), os.path.join(d, "matrix_bench.log"),
                                 float(cell["budget_s"]) * 3 + 600))
    if res["steps"][-1]["exit"] == 0:                              # cell rule + pf cold contract from one matrix_bench.json
        try:
            mbj = json.load(open(os.path.join(d, "matrix_bench.json")))
        except (OSError, ValueError):
            mbj = None
        if isinstance(mbj, dict) and not plain:
            rep = reads_report(mbj, cell)
            if rep:
                res["reads"] = rep
                _stamp(os.path.join(d, "matrix_bench.json"), {"reads": rep})
        if isinstance(mbj, dict):
            res["pf_cold"] = mbj.get("pf_cold") or {}                  # verdict INVALID -> the cell status below becomes INVALID
    if cell.get("spec_arm"):
        res["steps"].append(_collect_agree(cell, base, model, d))
    if plain:                                                      # filed plain only when its replies really drafted nothing
        if _drafted(d) is False:
            _stamp(os.path.join(d, "matrix_bench.json"), {"server_env": dict(PLAIN_ENV)})
        else:
            res["steps"].append({"step": "plain check", "exit": "the twin still drafts (or its replies are missing) with "
                                 + " ".join(f"{k}={v}" for k, v in PLAIN_ENV.items()), "s": 0.0})
    if cell.get("smoke") and not plain:
        res["steps"].append(run_step("client_smoke", smoke_argv(cell, base, model), os.path.join(d, "client_smoke.log"), 3600))
    try:
        res["metrics"] = {k: v for k, v in parse_metrics(http("GET", base + "/metrics", timeout=30)[1].decode()).items()
                          if k.startswith(("llamacpp:", "kyojin:"))}
    except (urllib.error.URLError, OSError) as e:
        res["metrics_error"] = str(e)
    try:
        h = json.loads(http("GET", base + "/health", timeout=30)[1])
        res["health"] = {k: h.get(k) for k in ("peak_gb", "sampling_defaults", "mem_admit", "decoder", "drafter", "engine", "engine_sha",
                                               "engine_backend") if k in h}
    except (urllib.error.URLError, OSError, ValueError) as e:
        res["health_error"] = str(e)
    bad = [s["step"] for s in res["steps"] if s["exit"] != 0]
    res["status"] = "ok" if not bad else "failed: " + ", ".join(bad)
    pc = res.get("pf_cold") or {}
    if pc.get("verdict") == "INVALID":
        res["status"] = "INVALID: cold prefill cached tokens (" + ", ".join(l for l, v in pc["bands"].items() if v["verdict"] == "INVALID") + ")"
    return res


def server_key(cell: dict) -> str:
    """cells with the same key can share one resident server: same serve argv, same server env, same port"""
    return json.dumps({"argv": argv_of(cell), "env": server_env(cell), "port": cell["port"]}, sort_keys=True, default=str)


def _blocked(cell: dict):
    """the run_cell pre-checks: (status, why) when the cell cannot run here, else None"""
    from matrix_bench import DENY_PORTS
    if cell.get("skip"):
        return "skip", str(cell["skip"])
    if int(cell["port"]) in DENY_PORTS:
        return "refused", f"port {cell['port']} is a family lane / reserved port"
    miss = unresolved(cell)
    if miss:
        return "failed: env", f"set {', '.join(miss)} (pack paths come from the machine's environment)"
    if port_busy(cell["port"]):
        return "skipped", f"port {cell['port']} already answers: someone else's server, left running"
    lock = expand(cell["lock"]) if cell.get("lock") else None
    if lock and os.path.exists(lock):
        return "skipped", f"machine lock {lock} held: {_tail(lock, 1)}"
    return None


def _start_resident(cell: dict, d: str, log) -> dict:
    os.makedirs(d, exist_ok=True)
    env = {**os.environ, **server_env(cell)}
    srv_log = open(os.path.join(d, "server.log"), "w")
    proc = subprocess.Popen(argv_of(cell), env=env, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)
    mem = MemSampler(proc.pid, gpu=cell.get("gpu_mem", True))
    mem.start()
    t0 = time.monotonic()
    try:
        model, ready_s = wait_ready(f"http://127.0.0.1:{cell['port']}", proc, float(cell["health_timeout_s"]), cell.get("model"))
    except RuntimeError:
        mem.stop()
        stop_server(proc, float(cell["stop_timeout_s"]))
        srv_log.close()
        raise
    log(f"[sweep] resident server {os.path.basename(d)} ({cell['name']}): ready in {ready_s:.1f} s (model {model})")
    return {"proc": proc, "mem": mem, "srv_log": srv_log, "t0": t0, "model": model, "ready_s": round(ready_s, 1), "d": d,
            "cell": cell["name"], "cells_run": []}


def _stop_resident(srv: dict, cell: dict) -> dict:
    srv["mem"].stop()
    stop = stop_server(srv["proc"], float(cell["stop_timeout_s"]))
    srv["srv_log"].close()
    return {"stop": stop, "wall_s": round(time.monotonic() - srv["t0"], 1), "peak_rss_gb": round(srv["mem"].peak_rss_kb / 2 ** 20, 2),
            "peak_gpu_mib": srv["mem"].peak_gpu_mib, "ready_s": srv["ready_s"], "model": srv["model"], "cells": srv["cells_run"]}


def _resident_cell(cell: dict, srv: dict, out_root: str, log) -> dict:
    """one cell's measurement on an already-running server; the plain twin (its own launch config) is deferred to finish_arms"""
    d = os.path.join(out_root, cell["name"])
    os.makedirs(d, exist_ok=True)
    rec = {"schema": SCHEMA, "cell": dict(cell), "argv": argv_of(cell), "date": dt.datetime.now().isoformat(timespec="seconds"),
           "status": "?", "steps": [], "resident": {"server": os.path.basename(srv["d"]), "ready_s": srv["ready_s"],
                                                   "prior_cells_on_server": list(srv["cells_run"])}}
    base = f"http://127.0.0.1:{cell['port']}"
    res = _measure(cell, d, base, srv["model"], log)
    rec.update(res, model=srv["model"])
    drafted = _drafted(d)
    if cell.get("spec_arm") and rec["status"] == "ok" and drafted is False:
        rec["agreement"] = {"label": "no drafts (plain server)", "verified": False, "why": ["the spec pass reported no drafts"]}
        _stamp(os.path.join(d, "matrix_bench.json"), {"server_env": dict(PLAIN_ENV)})
    rec["_defer_arms"] = bool(cell.get("spec_arm") and rec["status"] == "ok" and drafted is not False)
    srv["cells_run"].append(cell["name"])
    if rec["status"] != "ok":
        rec["server_log_tail"] = _tail(os.path.join(srv["d"], "server.log"))
    return rec


def run_resident(cells: list, out_root: str, log=print) -> dict:
    """one resident server per server key, in first-appearance order; every cell of a key runs against it. -> {name: rec}"""
    groups: dict = {}
    for c in cells:
        groups.setdefault(server_key(c), []).append(c)
    recs: dict = {}
    for i, (key, group) in enumerate(groups.items()):
        block = _blocked(group[0])
        if block:                                                  # not runnable here: run_cell writes the same status it always wrote
            for c in group:
                recs[c["name"]] = run_cell(c, out_root, log)
            continue
        lead = group[0]
        lock = expand(lead["lock"]) if lead.get("lock") else None
        if lock:
            os.makedirs(os.path.dirname(lock) or ".", exist_ok=True)
            open(lock, "w").write(f"owner=sweep-resident pid={os.getpid()} start={dt.datetime.now().isoformat(timespec='seconds')} cells={','.join(c['name'] for c in group)}\n")
        srv = None
        try:
            srv = _start_resident(lead, os.path.join(out_root, f"_resident_{i:02d}_{lead['name']}"), log)
            for c in group:
                recs[c["name"]] = _resident_cell(c, srv, out_root, log)
                log(f"[sweep] {c['name']}: {recs[c['name']]['status']} (resident)")
        except RuntimeError as e:
            for c in group:
                if c["name"] not in recs:
                    d = os.path.join(out_root, c["name"])
                    os.makedirs(d, exist_ok=True)
                    recs[c["name"]] = {"schema": SCHEMA, "cell": dict(c), "argv": argv_of(c), "status": "failed: start", "why": str(e), "steps": []}
        finally:
            if srv:
                stats = _stop_resident(srv, lead)
                json.dump(stats, open(os.path.join(srv["d"], "resident.json"), "w"), indent=1, default=str)
            if lock:
                try:
                    os.unlink(lock)
                except OSError:
                    pass
    return recs


def finish_arms(cells: list, recs: dict, out_root: str, log=print) -> None:
    """after every resident server is down: the plain twins (their own launch config), the vision gates, then each cell's JSON"""
    for c in cells:
        rec = recs.get(c["name"])
        if rec is None or rec.get("cell", {}).get("skip"):
            continue
        d = os.path.join(out_root, c["name"])
        base = f"http://127.0.0.1:{c['port']}"
        if rec.pop("_defer_arms", False):
            if port_busy(c["port"]):
                rec["plain"] = {"status": "skipped", "why": f"port {c['port']} answers: plain twin not run"}
            else:
                rec["plain"] = _serve_and_measure(c, os.path.join(d, "plain"), base, log, plain=True)
                rec["agreement"] = _agreement(d)
                if rec["plain"]["status"] != "ok":
                    rec["status"] = "failed: plain twin"
        if c.get("vision_gate") and rec.get("status") != "failed: start":
            rec["vision_gate"] = _vision_gate(c, d)
            if rec.get("status") == "ok" and rec["vision_gate"].get("ok") is False:
                rec["status"] = "failed: vision gate"
        rec.pop("_defer_arms", None)
        json.dump(rec, open(os.path.join(d, "sweep_cell.json"), "w"), indent=1, default=str)


def _tail(path: str, n: int = 20) -> list:
    try:
        return open(path, errors="replace").read().splitlines()[-n:]
    except OSError:
        return []


# ---------------------------------------------------------------------------------------------------------------- report
def summary(recs: list) -> str:
    rows = ["| cell | machine | backend | status | spec = plain (greedy 128) | ready s | peak RSS GB | peak GPU MiB | server peak GB | wall s |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        c = r["cell"]
        st = f"skip: {r['why']}" if r["status"] == "skip" else r["status"]
        rows.append(f"| {c['name']} | {c['machine']} | {(r.get('health') or {}).get('engine_backend', '-')} | {st} | "
                    f"{(r.get('agreement') or {}).get('label', '-')} | {r.get('ready_s', '-')} | {r.get('peak_rss_gb', '-')} | "
                    f"{r.get('peak_gpu_mib') if r.get('peak_gpu_mib') is not None else '-'} | {(r.get('health') or {}).get('peak_gb', '-')} | {r.get('wall_s', '-')} |")
    return "\n".join(rows)


def _split_models(m: str) -> list:
    out, cur, depth = [], "", 0
    for ch in m:
        depth += (ch == "(") - (ch == ")")
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return [x for x in out + [cur.strip()] if x]


def target_pairs(md: str) -> list:
    """every (machine heading, model) of a V1 targets file, parsed or not, as matrix_table reads it (it resolves a short name to the section's
    full name: 'GLM' after 'GLM-5.3-Flash EXL3'); a comma list of models is split"""
    import matrix_table as T
    t, unparsed = T.parse_targets(md)
    out = []
    for h, m in [(k[0], k[1]) for k in t] + [(u[0], m) for u in unparsed for m in _split_models(u[1])]:
        if (h, m) not in out:
            out.append((h, m))
    return out


def coverage(cells: list, md: str) -> list:
    """-> [(machine heading, model, how)]: how = 'cell a, b' / 'skip: reason' / 'MISSING' (no cell names it: the matrix shows the gap)"""
    import matrix_table as T
    rows = []
    for h, m in target_pairs(md):
        hit = [c for c in cells if c.get("target_machine") and T._machine_ok(h, str(c["target_machine"]))
               and T.norm(m) in {T.norm(x) for x in [c.get("target_model") or ""] + list(c.get("covers") or [])}]
        run = [c["name"] for c in hit if not c.get("skip")]
        skip = [f"skip: {c['skip']}" for c in hit if c.get("skip")]
        how = "; ".join(([f"cell {', '.join(run)}"] if run else []) + skip)
        rows.append((h, m, how or "MISSING"))
    return rows


def coverage_md(rows: list) -> str:
    out = ["## V1 targets coverage", "| Machine | Model | Sweep |", "|---|---|---|"]
    return "\n".join(out + [f"| {h} | {m} | {how} |" for h, m, how in rows])


def matrix(recs: list, out: str, targets: list, cells_all: list | None = None, targets_json: list = ()) -> str | None:
    groups: dict = {}
    for r in recs:
        c = r["cell"]
        for p in (os.path.join(out, c["name"], "matrix_bench.json"), os.path.join(out, c["name"], "plain", "matrix_bench.json")):
            if os.path.exists(p):
                groups.setdefault((c.get("target_model"), c.get("target_machine")), []).append(p)
    if not targets or (not groups and cells_all is None):
        return None
    parts = []
    for (tm, tmach), files in groups.items():
        a = [sys.executable, os.path.join(HERE, "matrix_table.py"), *files]
        for t in targets:
            a += ["--targets", t]
        for t in targets_json:
            a += ["--targets-json", t]
        if tm:
            a += ["--target-model", str(tm)]
        if tmach:
            a += ["--target-machine", str(tmach)]
        r = subprocess.run(a, capture_output=True, text=True)
        parts.append(r.stdout if r.returncode == 0 else f"matrix_table failed ({r.returncode}): {r.stderr.strip()[-400:]}")
    if cells_all is not None:
        for t in targets:
            parts.append(coverage_md(coverage(cells_all, open(t).read())))
    path = os.path.join(out, "MATRIX.md")
    open(path, "w").write("\n\n".join(parts))
    return path


def _unwind(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cells", default=os.path.join(HERE, "sweep_cells.yaml"))
    ap.add_argument("--machine", default=None, help="run the cells of this machine (required unless --dry-run)")
    ap.add_argument("--cell", action="append", default=[], help="only these cell names (repeatable)")
    ap.add_argument("--out", default="sweep_out")
    ap.add_argument("--targets", action="append", default=[], help="V1 targets Markdown for matrix_table (repeatable)")
    ap.add_argument("--targets-json", action="append", default=[], help="more V1 targets for matrix_table (rows the Markdown cannot parse)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, start nothing")
    ap.add_argument("--resident", action="store_true", help="one server per server key (argv + env + port), every cell of that key runs against it; plain twins run after all servers stop")
    ap.add_argument("--coverage", metavar="TARGETS_MD", help="list every V1 target row with its cell, its skip reason or MISSING (exit 1 if any is missing)")
    a = ap.parse_args(argv)
    cells = load_cells(a.cells)
    sys.path.insert(0, HERE)
    if a.coverage:
        rows = coverage(cells, open(a.coverage).read())
        print(coverage_md(rows))
        return 1 if any(how == "MISSING" for _, _, how in rows) else 0
    every = cells
    if a.machine:
        cells = [c for c in cells if str(c["machine"]) == a.machine]
    if a.cell:
        unknown = set(a.cell) - {c["name"] for c in cells}
        if unknown:
            raise SystemExit(f"no such cell for this machine: {', '.join(sorted(unknown))}")
        cells = [c for c in cells if c["name"] in a.cell]
    if a.dry_run:
        for c in cells:
            if c.get("skip"):
                print(f"== {c['name']} ({c['machine']}) SKIP: {c['skip']}")
                continue
            print(f"== {c['name']} ({c['machine']}) port {c['port']} ctx {c['ctx']}")
            print("   env  :", " ".join(f"{k}={v}" for k, v in server_env(c).items()) or "-")
            if unresolved(c):
                print("   UNSET:", ", ".join(unresolved(c)), "(export them on this machine before the run)")
            print("   serve:", shlex.join(argv_of(c)))
            print("   bench:", shlex.join(bench_argv(c, f"http://127.0.0.1:{c['port']}", "<model>", os.path.join(a.out, c["name"]))))
            if c.get("smoke"):
                print("   smoke:", shlex.join(smoke_argv(c, f"http://127.0.0.1:{c['port']}", "<model>")))
            if c.get("spec_arm"):
                print("   plain twin: the same serve line with KYOJIN_SPEC=0, then")
                print("   bench:", shlex.join(bench_argv(c, f"http://127.0.0.1:{c['port']}", "<model>", os.path.join(a.out, c["name"], "plain"), plain=True)))
                print("   agreement: tools/spec_agree.py collect on both servers, then compare")
        for t in a.targets:                                             # the gaps before anything runs
            print(coverage_md(coverage(every, open(t).read())))
        return 0
    if not a.machine:
        raise SystemExit("--machine is required to run cells (or --dry-run)")
    if not cells:
        raise SystemExit(f"no cell for machine {a.machine!r}")
    os.makedirs(a.out, exist_ok=True)
    for sig in (signal.SIGTERM, signal.SIGHUP):                        # killed from outside: unwind, so the running cell stops its server
        signal.signal(sig, _unwind)
    recs, stopped = [], None
    try:
        if a.resident:
            by_name = run_resident(cells, a.out, print)
            finish_arms(cells, by_name, a.out, print)
            recs = [by_name[c["name"]] for c in cells]
        else:
            for c in cells:                                            # strictly one at a time
                print(f"[sweep] {c['name']}: start", flush=True)
                recs.append(run_cell(c, a.out))
                print(f"[sweep] {c['name']}: {recs[-1]['status']}", flush=True)
    except KeyboardInterrupt as e:                                     # the running cell's finally has stopped its server
        stopped = str(e) or "interrupted"
        print(f"[sweep] interrupted ({stopped}): the running cell's server was stopped", flush=True)
    json.dump({"schema": SCHEMA, "date": dt.datetime.now().isoformat(timespec="seconds"), "machine": a.machine, "cells": recs,
               **({"interrupted": stopped} if stopped else {})}, open(os.path.join(a.out, "sweep.json"), "w"), indent=1, default=str)
    if stopped:
        return 130
    print(summary(recs))
    m = matrix(recs, a.out, a.targets, every, a.targets_json)
    if m:
        print(f"matrix: {m}")
    return 0 if all(r["status"] in ("ok", "skipped") for r in recs) else 1


if __name__ == "__main__":
    sys.exit(main())
