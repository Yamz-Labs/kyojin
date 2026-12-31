#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""quick_bench: one short run per model, every machine at once, with a verdict per cell. Client, corpus and statistics are matrix_bench's.

  python3 tools/quick_bench.py drive --config machines.json --objectives OBJECTIVES.md --out DIR [--cap 600] [--machines a,b] [--models x] [--dry-run]
  python3 tools/quick_bench.py report DIR/results.jsonl

drive: one thread per machine; per model one hold of that machine's lock and ONE server start (`run`), inside which: load, warm-up, cold prefill + decode at
8K and 32K, 4 / 16 / 100 users with short answers, one pass key at the largest context the time left allows. The cap (seconds, lock wait not
counted) covers everything from the server start to its stop. Each step appends its rows at once, so a cut run keeps what it measured.
A step runs once; it is repeated once only when a cell is more than 3 % under its target and the repeat costs at most a fifth of the time left
(both reads are kept in `samples`, the better one is the value). A miss on a loaded host, or while another machine of the config runs on the same
host, says so: run that machine alone (--machines) before believing it.

Targets: the V2 reference of tests/data/targets_v2.json, else the config's `best` ({cell: [value, source]}), and two rules of the objectives:
flat curves (32K >= (1 - flat) x 8K) and an aggregate that rises with the users. Verdicts: OK, MISS, NO TARGET, SKIP, FAIL, INVALID, CUT.

config: {"machines": {name: {"python", "port", "server": [argv; {python} {pack} {port}], "env": {}, "lock": [argv], "expect": {health fields},
                             "ssh": host, "tree": dir on that host}},
         "models": {name: {machine: {"pack", "args": [], "env": {}, "best": {}, "max_ctx"}}}}
An env value may use $VARS, and "newest:<glob>" = the newest matching file. Standard library only."""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matrix_bench as mb  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 0.03                    # under target by more than this = a miss
STOP_S = 15                   # kept at the end of the cap for the server stop
REPEAT_SHARE = 0.2            # a repeat may take this share of the time left
DECODE_TOKENS = 128
USERS, USER_PROMPT, USER_TOKENS = (4, 16, 100), 200, 48
PASSKEY_TOKENS = 256
NORMAL_HOLD_S = 450           # gpulock preempts a normal job at 480 s, a low one at 1200 s
CORE = {"engine": mb.CORE_ENGINE, "native": True}


class Cut(BaseException):
    """the cap, a SIGTERM or a dead parent; not an Exception, so no `except Exception` on the way swallows it"""


# ---------------------------------------------------------------------------------------------------------------------- targets and verdicts
def flat_rule(text: str) -> float:
    m = re.search(r"FLAT curves \(within (\d+(?:\.\d+)?) ?%\)", text)
    if not m:
        sys.exit("quick_bench: the objectives file has no 'FLAT curves (within N %)' rule")
    return float(m[1]) / 100


def target_of(spec: dict, cell: str, done: dict) -> tuple:
    """(target, source) of a cell: the highest of its reference and the rules that bind it to the cells already measured"""
    kind, _, size = cell.partition("_")
    cands = [tuple(spec["targets"][cell])] if cell in spec["targets"] else []
    prev = [(c, v) for c, v in done.items() if v and c.startswith(kind + "_") and c != cell]
    if kind in ("prefill", "decode") and prev:
        cands.append((round(prev[0][1] * (1 - spec["flat"]), 2), f"flat within {spec['flat']:.0%} of {prev[0][0]}"))
    elif kind == "users":
        base = prev or [(c, v) for c, v in done.items() if v and c.startswith("decode_")][:1]
        if base:
            cands.append((base[-1][1], f"aggregate rises from {base[-1][0]}"))
    return max(cands, key=lambda t: t[0], default=(None, ""))


def judge(value, target) -> str:
    if value is None:
        return "INVALID"
    if target is None:
        return "NO TARGET"
    return "OK" if value >= target * (1 - TOL) else "MISS"


# ---------------------------------------------------------------------------------------------------------------------- one model on one machine
def expand(v: str) -> str:
    if v.startswith("newest:"):
        hits = glob.glob(os.path.expanduser(v[7:]))
        if not hits:
            raise RuntimeError(f"nothing matches {v}")
        return max(hits, key=os.path.getmtime)
    return os.path.expandvars(v)


class Run:
    def __init__(self, spec: dict):
        self.s, self.t0 = spec, time.time()
        self.deadline = self.t0 + spec["cap"] - STOP_S
        self.done: dict = {}                                 # cell -> value
        self.rows: dict = {}                                 # cell -> last row
        self.proc = None
        self.ident: dict = {}
        self.ctx = 0
        os.makedirs(spec["out"], exist_ok=True)
        self.base = os.path.join(spec["out"], f"{spec['tag']}-{spec['machine']}-{spec['model']}")

    def left(self) -> float:
        return self.deadline - time.time()

    def row(self, cell: str, verdict: str, load0=None, **kw):
        now = round(os.getloadavg()[0], 1)
        r = {"tag": self.s["tag"], "machine": self.s["machine"], "model": self.s["model"], "cell": cell, "verdict": verdict,
             "load": [now if load0 is None else load0, now], "ncpu": os.cpu_count(), "sha": self.s["sha"], **self.ident,
             "at": time.strftime("%m-%d %H:%M:%S"), "elapsed_s": round(time.time() - self.t0, 1), **kw}
        slow = verdict == "MISS" and r.get("target")         # a rate: load explains it; it never explains a wrong pass key
        if slow and max(r["load"]) > r["ncpu"] / 2:
            r["verdict"] = "MISS (busy host)"
        elif slow and self.s.get("peers"):      # two cards of one host share its CPU, RAM and PCIe: read the miss again alone
            r["verdict"] = "MISS (shared host)"
        self.rows[cell] = r
        line = json.dumps(r)
        with open(self.base + ".jsonl", "a") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            print("ROW " + line, flush=True)
        except OSError:                                      # the driver is gone: the file still has the row
            pass

    # ------------------------------------------------------------------ server
    def start(self):
        m, port = self.s, self.s["port"]
        mb.check_port(f"http://127.0.0.1:{port}/v1")
        with socket.socket() as k:
            if k.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"port {port} already answers: another server would be measured")
        env = {**os.environ, "KYOJIN_KV_DISK_OFF": "1", "PYTHONPATH": ROOT}
        for k_, v in m["env"].items():
            env[k_] = expand(v)
        cmd = [a.format(python=m["python"], pack=m["pack"], port=port) for a in m["server"]] + m["args"]
        load0 = round(os.getloadavg()[0], 1)
        t0 = time.time()
        with open(self.base + ".log", "w") as log:
            self.proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        c = mb.Client(f"http://127.0.0.1:{port}/v1", "")
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode}: " + open(self.base + ".log", errors="replace").read()[-1200:])
            try:
                k = c._conn()
                k.timeout = 5
                k.request("GET", "/v1/models")
                info = json.loads(k.getresponse().read())["data"][0]
                k.close()
                break
            except (OSError, ValueError, KeyError, mb.http.client.HTTPException):
                time.sleep(0.25)
        ready = time.time() - t0
        c.model, self.ctx, h = info["id"], int(info["max_model_len"]), c.health()
        self.ident = {"engine": h.get("engine"), "engine_sha": h.get("engine_sha"), "backend": h.get("engine_backend"), "native": h.get("native")}
        bad = [f"{k}={h.get(k)!r} (want {v!r})" for k, v in m["expect"].items() if h.get(k) != v]
        if bad:
            raise RuntimeError("wrong engine: " + ", ".join(bad))
        self.b = mb.Bench(c, SimpleNamespace(corpus_dir="", max_ctx=self.ctx, budget_s=m["cap"], passkey_tokens=PASSKEY_TOKENS), log=lambda *_: None)
        plan = h.get("ctx_plan") or {}
        self.row("load", "NO TARGET", load0, value=round(ready, 1), unit="s", ctx=self.ctx,
                 slots=h.get("slots") or h.get("sessions"), kv_format=h.get("kv_format") or plan.get("kv_format"), drafter=h.get("drafter"), cmd=shlex.join(cmd))

    def warm(self):
        """chars per token, then a short decode: a first band without it read low"""
        load0, t0 = round(os.getloadavg()[0], 1), time.time()
        self.b.calibrate()
        self.b.c.stream(self.prompt(min(2048, self.ctx // 2)), 32)
        self.row("warm", "NO TARGET", load0, value=round(time.time() - t0, 1), unit="s")

    def stop(self):
        if not self.proc:
            return
        for sig, wait in ((signal.SIGTERM, 8), (signal.SIGKILL, 5)):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(wait)
            except (ProcessLookupError, PermissionError, subprocess.TimeoutExpired):
                continue

    # ------------------------------------------------------------------ steps: each returns {cell: (value, unit, extra)}
    def prompt(self, tokens: int) -> str:
        return f"[{uuid.uuid4().hex}]\n" + self.b.prompt_for(tokens)                          # a unique first line: never a cached prefix

    def ctx_step(self, tokens: int, name: str) -> dict:
        r = self.b.c.stream(self.prompt(tokens), DECODE_TOKENS)
        pf, dec = mb.prefill_stats(r, cold=True), mb.decode_stats(r)
        return {f"prefill_{name}": (pf["tok_s"], "tok/s", {k: pf[k] for k in ("prompt_tokens", "ttft_s", "error") if k in pf}),
                f"decode_{name}": (dec["tok_s"], "tok/s", {k: dec[k] for k in ("tokens", "ms_p90", "spec", "invalid") if dec.get(k)})}

    def users_step(self, n: int) -> dict:
        hay, salt = mb.Haystack(seed=n, include_passkey=False), uuid.uuid4().hex
        bar = threading.Barrier(n)
        res: list = [None] * n
        prompts = [f"[{salt} user {k}]\n" + hay.take(USER_PROMPT * self.b.cpt)[:int(USER_PROMPT * self.b.cpt)] for k in range(n)]

        def one(k):
            try:
                bar.wait(15)
                res[k] = self.b.c.stream(prompts[k], USER_TOKENS)
            except Exception as e:                                                          # noqa: BLE001  (a failed user is counted, not a crash)
                res[k] = {"error": f"{type(e).__name__}: {e}"[:200]}
        th = [threading.Thread(target=one, args=(k,), daemon=True) for k in range(n)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        ok, info = mb.Bench._sort_users(res, n)
        if not ok:
            return {f"users_{n}": (None, "tok/s", info)}
        first, last = min(r["t0_abs"] + r["t"][0] for r in ok), max(r["t0_abs"] + r["t"][-1] for r in ok)
        toks, ttft = sum(r.get("completion_tokens") or len(r["t"]) for r in ok), [r["t"][0] for r in ok]
        info.update(wall_tok_s=round(toks / (last - min(r["t0_abs"] for r in ok)), 1), ttft_p50=round(mb.percentile(ttft, .5), 2),
                    ttft_p95=round(mb.percentile(ttft, .95), 2))
        return {f"users_{n}": (round((toks - 1) / (last - first), 1) if last > first else None, "tok/s", info)}

    def measure(self, fn, *a):
        """one step, its rows, and the single repeat of a miss"""
        load0, t0 = round(os.getloadavg()[0], 1), time.time()
        got = fn(*a)
        dt = time.time() - t0
        seen = dict(self.done)
        self.publish(got, seen, load0, {})
        if any(self.rows[c]["verdict"].startswith("MISS") for c in got):
            if dt > REPEAT_SHARE * self.left():
                print(f"no repeat of {', '.join(got)}: it takes {dt:.0f} s and {self.left():.0f} s are left", flush=True)
                return
            load0, first = round(os.getloadavg()[0], 1), {c: v[0] for c, v in got.items()}
            again = fn(*a)
            self.publish({c: (v if (v[0] or 0) >= (first[c] or 0) else got[c]) for c, v in again.items()}, seen, load0,
                         {c: [first[c], again[c][0]] for c in got})

    def publish(self, got: dict, seen: dict, load0: float, samples: dict):
        for cell, (v, unit, extra) in got.items():
            tgt, src = target_of(self.s, cell, seen)
            verdict = "FAIL" if extra.get("errors") or extra.get("users_ok", 1) < extra.get("users", 1) else judge(v, tgt)
            self.done[cell] = v
            self.row(cell, verdict, load0, value=v, unit=unit, target=tgt, target_src=src, ratio=round(v / tgt, 3) if v and tgt else None,
                     samples=samples.get(cell, [v]), **extra)

    def passkey(self):
        rate = lambda k: next((v for c, v in reversed(self.done.items()) if c.startswith(k) and v), None)   # noqa: E731
        pf, dec = rate("prefill_"), rate("decode_")
        room = int(0.95 * self.ctx) - PASSKEY_TOKENS
        fits = int(0.7 * pf * (self.left() - PASSKEY_TOKENS / dec)) if pf and dec else 0      # 0.7: a slower prefill at depth and the reading of the key
        tokens = min(room, fits)
        if tokens < 1024:
            return self.row("passkey", "SKIP", note=f"room for {tokens} tokens only ({self.left():.0f} s left, ctx {self.ctx})")
        load0 = round(os.getloadavg()[0], 1)
        prompt = self.prompt(tokens) + mb.QUESTION
        t0 = time.time()
        pk = self.b.passkey(prompt)
        n = int(len(prompt) / self.b.cpt)
        note = f"limited by the {'served context' if room <= fits else 'time cap'}"
        if self.s.get("max_ctx") and n < 0.9 * self.s["max_ctx"]:
            note += f"; the model's own maximum is {self.s['max_ctx']}"
        good = pk["correct"] or pk.get("key_in_think")
        self.row("passkey", "OK" if good else "FAIL" if pk["status"] == "ABORTED" else "MISS", load0, value=n, unit="ctx", prompt_tokens=n,
                 seconds=round(time.time() - t0, 1), answer=pk["answer"], error=pk.get("error"), note=note)

    # ------------------------------------------------------------------ the whole run
    def go(self) -> int:
        parent, cut_by = os.getppid(), []

        def cut(why):
            """raised again at every tick until `go` has it: C code that clears errors (open(), a __del__) can swallow what a signal handler raises"""
            cut_by.append(why)
            signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)
            raise Cut(cut_by[0])

        def tick(*_):
            if cut_by:
                raise Cut(cut_by[0])
            if self.left() <= 0:
                cut(f"cap of {self.s['cap']:.0f} s")
            if os.getppid() != parent:
                cut("the lock holder is gone")
        signal.signal(signal.SIGALRM, tick)
        signal.signal(signal.SIGTERM, lambda *_: None if cut_by else cut("SIGTERM"))
        signal.setitimer(signal.ITIMER_REAL, 0.5, 0.5)
        verdict, note, step = "DONE", "", "load"
        try:
            self.start()
            step = "warm"
            self.warm()
            for tokens in self.s["ctx_steps"]:
                name = step = f"{tokens // 1024}K"
                if 1.05 * tokens + DECODE_TOKENS > self.ctx:                                  # 1.05: the calibration is an average
                    for c in ("prefill", "decode"):
                        self.row(f"{c}_{name}", "SKIP", note=f"served context {self.ctx}")
                    continue
                self.measure(self.ctx_step, tokens, name)
            for n in USERS:
                step = f"users_{n}"
                self.measure(self.users_step, n)
            step = "passkey"
            self.passkey()
        except Cut as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            verdict, note = "CUT", f"{e}, during {step}"
        except Exception as e:                                                              # noqa: BLE001  (every failure ends as a row)
            verdict, note = "FAIL", f"{step}: {type(e).__name__}: {e}"[:1500]
            if step == "load":
                self.row("load", "FAIL", note=note)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self.stop()
            self.row("end", verdict, note=note, value=round(time.time() - self.t0, 1), unit="s")
        return 0 if verdict == "DONE" else 1


# ---------------------------------------------------------------------------------------------------------------------- driver
def build_spec(cfg, machine, model, *, targets_v2, flat, cap, tag, sha, out, ctx_steps=(8192, 32768)) -> dict:
    """everything `run` needs, in one JSON: the remote side reads no config and no objectives"""
    m, p = cfg["machines"][machine], cfg["models"][model][machine]
    targets = {k: list(v) for k, v in (p.get("best") or {}).items()}
    for r in targets_v2:
        if (r["machine"], r["model"]) == (machine, model) and r["metric"] in ("prefill", "decode") and r.get("target"):
            targets[f"{r['metric']}_{r['ctx']}"] = [r["target"], r.get("rule") or "targets_v2"]
    return {"machine": machine, "model": model, "python": m["python"], "port": m["port"], "server": m["server"], "pack": p.get("pack", ""),
            "args": p.get("args") or [], "env": {**(m.get("env") or {}), **(p.get("env") or {})}, "expect": m.get("expect") or CORE,
            "max_ctx": p.get("max_ctx"), "targets": targets, "flat": flat, "cap": cap, "tag": tag, "sha": sha, "out": out, "ctx_steps": list(ctx_steps)}


def prio_for(cap: float) -> str:
    return "normal" if cap <= NORMAL_HOLD_S else "low"


def command(m: dict, spec: dict, prio: str) -> list:
    cmd = ["env", f"GPULOCK_PRIO={prio}", *(m.get("lock") or []), m["python"], "tools/quick_bench.py", "run", "--spec", json.dumps(spec)]
    return ["ssh", "-o", "BatchMode=yes", m["ssh"], f"cd {shlex.quote(m['tree'])} && {shlex.join(cmd)}"] if m.get("ssh") else cmd


def latest(rows) -> dict:
    """(machine, model, cell) -> its last row, in the order the cells first came"""
    out: dict = {}
    for r in rows:
        out[(r["machine"], r["model"], r["cell"])] = r
    return out


def short(r: dict) -> str:
    v = "" if r.get("value") is None else f"{r['value']:g} {r.get('unit', '')}"
    t = f" / target {r['target']:g} ({r['target_src']})" if r.get("target") else ""
    return f"{r['machine']:6} {r['model']:10} {r['cell']:12} {r['verdict']:10} {v}{t} load {r['load'][0]}>{r['load'][1]} {(r.get('note') or '')[:160]}".rstrip()


def table(rows) -> str:
    L = ["| machine | model | cell | verdict | value | target | ratio | reads | load | commit | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in latest(rows).values():
        val = "-" if r.get("value") is None else f"{r['value']:g} {r.get('unit', '')}"
        tgt = f"{r['target']:g} ({r['target_src']})" if r.get("target") else "-"
        note = " ".join(str(r.get("note") or r.get("error") or r.get("errors") or "").replace("|", "/").split())[:200]
        L.append(f"| {r['machine']} | {r['model']} | {r['cell']} | {r['verdict']} | {val} | {tgt} | {r.get('ratio') or '-'} | "
                 f"{len(r.get('samples') or [1])} | {r['load'][0]} > {r['load'][1]} | {r['sha']} | {note} |")
    return "\n".join(L)


def is_red(r: dict) -> bool:
    return r["verdict"].split()[0] in ("MISS", "FAIL", "INVALID", "CUT")


def git(*a) -> str:
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()


def drive(a) -> int:
    cfg = json.load(open(a.config))
    flat = flat_rule(open(a.objectives).read()) if a.objectives else 0.15
    t2 = json.load(open(os.path.join(ROOT, "tests", "data", "targets_v2.json")))
    tag, sha = time.strftime("qb%m%d-%H%M%S"), git("rev-parse", "--short=9", "HEAD") + ("+" if git("status", "--porcelain", "-uno") else "")
    keep = lambda names, sel: [n for n in names if not sel or n in sel.split(",")]            # noqa: E731
    machines, models, prio = keep(cfg["machines"], a.machines), keep(cfg["models"], a.models), a.prio or prio_for(a.cap)
    out = os.path.abspath(a.out)
    jobs = {}
    for n in machines:
        m = cfg["machines"][n]
        where = os.path.join(m.get("results") or "quick_bench_out", tag) if m.get("ssh") else os.path.join(out, "raw")
        specs = [build_spec(cfg, n, x, targets_v2=t2, flat=flat, cap=a.cap, tag=tag, sha=sha, out=where) for x in models if n in cfg["models"][x]]
        peers = [p for p in machines if p != n and m.get("ssh") and cfg["machines"][p].get("ssh") == m["ssh"] and any(p in cfg["models"][x] for x in models)]
        jobs[n] = [(s, command(m, s, prio)) for s in ({**s, "peers": peers} for s in specs)]
    if not any(jobs.values()):
        sys.exit("quick_bench: no model on these machines")
    if a.dry_run:
        for n, js in jobs.items():
            for s, c in js:
                print(f"# {n} {s['model']}\n{shlex.join(c)}")
        return 0
    os.makedirs(out, exist_ok=True)
    for host, tree in sorted({(m["ssh"], m["tree"]) for n, m in cfg["machines"].items() if jobs.get(n) and m.get("ssh")}):
        subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"mkdir -p {shlex.quote(tree)}"], check=True)
        subprocess.run(["rsync", "-a", "--delete", *(f"--exclude={x}" for x in (".git", ".env*", "_build", "__pycache__", ".pytest_cache", "quick_bench_out")),
                        ROOT + "/", f"{host}:{tree}/"], check=True)
    rows, mu, live, halt = [], threading.Lock(), {}, threading.Event()

    def add(r):
        with mu, open(os.path.join(out, "results.jsonl"), "a") as f:
            rows.append(r)
            f.write(json.dumps(r) + "\n")
            print(short(r), flush=True)

    def lane(n):
        for s, c in jobs[n]:
            if halt.is_set():
                return
            p = live[n] = subprocess.Popen(c, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
            ended, tail = False, []
            for ln in p.stdout or ():
                if ln.startswith("ROW "):
                    r = json.loads(ln[4:])
                    ended |= r["cell"] == "end"
                    add(r)
                elif ln.strip():
                    tail = (tail + [ln.strip()])[-5:]
                    print(f"{n}: {ln.strip()[:200]}", flush=True)
            if p.wait() is not None and not ended:                                            # refused by the lock, no ssh, killed: never silent
                add({"tag": tag, "machine": n, "model": s["model"], "cell": "end", "verdict": "FAIL", "load": ["?", "?"], "sha": sha,
                     "note": f"no end row, rc={p.returncode}: " + " / ".join(tail)[-600:]})
    th = [threading.Thread(target=lane, args=(n,), daemon=True) for n in jobs]
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for t in th:
            t.start()
        for t in th:
            t.join()
    except KeyboardInterrupt:
        halt.set()
        for n, p in live.items():                                                             # SIGTERM reaches the lock and the run: each stops its server
            m = cfg["machines"][n]
            if m.get("ssh"):
                subprocess.run(["ssh", "-o", "BatchMode=yes", m["ssh"], f"pkill -TERM -f '[q]uick_bench.py run.*\"machine\": \"{n}\".*{tag}'"])
            elif p.poll() is None:
                subprocess.run(["pkill", "-TERM", "-f", f"[q]uick_bench.py run.*\"machine\": \"{n}\".*{tag}"])
        for t in th:
            t.join(STOP_S + 10)
    text = f"# quick_bench {tag}, commit {sha}, cap {a.cap:.0f} s per model\n\n{table(rows)}\n"
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(text)
    red = [r for r in latest(rows).values() if is_red(r)]
    print(f"\n{text}\n{len(red)} red of {len(latest(rows))} cells")
    return 1 if red or halt.is_set() else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="quick_bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--config", required=True)
    d.add_argument("--objectives", default="", help="the objectives file holding the flat-curve rule (default: 15 %%)")
    d.add_argument("--out", required=True)
    d.add_argument("--cap", type=float, default=600, help="seconds per model, server start and stop included")
    d.add_argument("--machines", default="")
    d.add_argument("--models", default="")
    d.add_argument("--prio", default="", choices=("", "normal", "low"), help=f"lock class (default: normal up to {NORMAL_HOLD_S} s, low above: a longer normal hold is preempted)")
    d.add_argument("--dry-run", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--spec", required=True)
    p = sub.add_parser("report")
    p.add_argument("jsonl")
    a = ap.parse_args(argv)
    if a.cmd == "drive":
        return drive(a)
    if a.cmd == "run":
        return Run(json.loads(a.spec)).go()
    print(table([json.loads(x) for x in open(a.jsonl)]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
