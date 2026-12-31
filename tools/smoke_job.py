#!/usr/bin/env python3
"""Smoke a runner job before it is queued (SPEED RULES 2): run its command for at most --seconds (default 60) and say whether it dies of an env / import / path / compile
problem (those must be fixed before the job is queued) or is alive / done (queue it).

    python tools/smoke_job.py -- python tools/op_profile.py --pack /models/x --device cuda --modes decode     # command after --
    python tools/smoke_job.py --file job.sh [--seconds 45] [--no-gpu] [--env KYOJIN_X=1]                      # a shell script (the job file)

Verdict (exit code): OK 0 = exited 0, or still running without an env-class error when the time ran out; FAIL-ENV 1 = import / path / permission / syntax /
compile / missing-binary error (the class tags below); FAIL-RUN 3 = another non-zero exit (read the tail); usage 2.
--no-gpu hides the GPUs (CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES / ROCR_VISIBLE_DEVICES empty): imports, paths and syntax are checked without disturbing a job that runs.
The command runs in its own process group; the whole group is killed at the deadline. Output is kept in a file next to the script's cwd (--log) and its tail is printed."""
from __future__ import annotations

import argparse
import os
import re
import shlex
import signal
import subprocess
import sys
import time

CLASSES = [
    ("import", re.compile(r"ModuleNotFoundError|ImportError|cannot import name|No module named|undefined symbol|cannot open shared object")),
    ("path", re.compile(r"FileNotFoundError|No such file or directory|NotADirectoryError|can't open file|not found: |does not exist")),
    ("perm", re.compile(r"PermissionError|Permission denied|Operation not permitted")),
    ("syntax", re.compile(r"SyntaxError|IndentationError|TabError|NameError: name|unrecognized arguments|error: the following arguments are required|usage: ")),
    ("compile", re.compile(r"CompilationError|triton.*(Error|error)|nvcc fatal|hipcc.*error|error: .*\.(cu|hip|cpp)|Failed to compile|JIT.*(fail|error)|ninja: build stopped")),
    ("binary", re.compile(r"command not found|: not found$|exec format error|No such file or directory: ['\"]")),
    ("venv", re.compile(r"externally-managed-environment|bad interpreter|ensurepip|ldd: |GLIBC_[0-9.]+' not found")),
]


def classify(text: str) -> list:
    return sorted({n for n, p in CLASSES if any(p.search(ln) for ln in text.splitlines())})


def build_cmd(a) -> list:
    if a.file:
        return ["bash", "-e", os.path.abspath(a.file)]
    if not a.cmd:
        return []
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    return ["bash", "-c", cmd[0]] if len(cmd) == 1 and " " in cmd[0] else cmd


def precheck(cmd: list) -> list:
    """cheap static findings before anything runs: the interpreter / binary exists, a python script argument exists"""
    out = []
    argv = cmd[3:] if cmd[:2] == ["bash", "-c"] and False else cmd
    if cmd[:2] == ["bash", "-c"]:
        try:
            argv = shlex.split(cmd[2])
        except ValueError as e:
            return [f"syntax: unbalanced quotes ({e})"]
    elif cmd[:2] == ["bash", "-e"]:
        argv = [cmd[2]]
        if not os.path.isfile(cmd[2]):
            return [f"path: job file {cmd[2]} missing"]
        return out
    i = 0
    while i < len(argv) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", argv[i]):         # leading VAR=value
        i += 1
    if i >= len(argv):
        return ["syntax: empty command"]
    exe = argv[i]
    if os.sep in exe:
        if not os.path.exists(os.path.expanduser(exe)):
            out.append(f"path: interpreter {exe} missing")
    elif subprocess.call(["bash", "-c", f"command -v {shlex.quote(exe)} >/dev/null"]) != 0:
        out.append(f"binary: {exe} not on PATH")
    for t in argv[i + 1:i + 3]:
        if t.endswith(".py") and not os.path.exists(os.path.expanduser(t)):
            out.append(f"path: script {t} missing (cwd {os.getcwd()})")
    return out


def run(cmd: list, seconds: float, env: dict, log: str) -> tuple:
    """(status, returncode or None, text) status: exited | alive"""
    t0 = time.time()
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            rc = p.wait(timeout=seconds)
            status = "exited"
        except subprocess.TimeoutExpired:
            status, rc = "alive", None
            try:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait(timeout=5)
            except ProcessLookupError:
                pass
    return status, rc, open(log, errors="replace").read(), time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", help="job script (bash)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--log", default="smoke_job.log")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command ...")
    a = ap.parse_args(argv)
    cmd = build_cmd(a)
    if not cmd:
        ap.print_usage(sys.stderr)
        return 2
    pre = precheck(cmd)
    if pre:
        print("SMOKE FAIL-ENV (static): " + "; ".join(pre))
        return 1
    env = dict(os.environ, KYOJIN_SMOKE="1")
    if a.no_gpu:
        env.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    for kv in a.env:
        k, _, v = kv.partition("=")
        env[k] = v
    status, rc, text, dt = run(cmd, a.seconds, env, a.log)
    tail = "\n".join(text.splitlines()[-12:])
    cls = classify(text)
    if status == "exited" and rc == 0:
        print(f"SMOKE OK: exited 0 in {dt:.1f}s")
        return 0
    if cls and (status == "exited" or "Traceback" in text):
        print(f"SMOKE FAIL-ENV [{','.join(cls)}] ({'rc=%s' % rc if rc is not None else 'alive'}, {dt:.1f}s) fix before queueing:\n{tail}")
        return 1
    if status == "alive":
        print(f"SMOKE OK: alive after {a.seconds:.0f}s, no env-class error (imports / paths / compile passed); log {a.log}")
        return 0
    print(f"SMOKE FAIL-RUN rc={rc} in {dt:.1f}s:\n{tail}")
    return 3


if __name__ == "__main__":
    sys.exit(main())
