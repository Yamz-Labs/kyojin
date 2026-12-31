# SPDX-License-Identifier: MIT
"""Served time-to-ready: spawn `python -m kyojin_core.server`, poll /health, report process start -> ready (the number a release table
quotes), with every server log line timestamped from the spawn and the load / warm-up / capture lines pulled out.

python tools/ready_time.py out.json [--port 18312] [--timeout 1800] [--probe] -- --model PACK --device cuda -c 16384 [server args...]
  --probe   after ready, one 8-token greedy completion: time to its first byte and to its end (first-request cost after ready)
  --md5 F   after ready, one greedy completion of the prompt in file F (--md5-tokens, default 256): md5 of the text = the byte-identity
            check across arms; /v1/stats is read at ready and after it (MLX: active_gb / peak_gb)
  --cmd     run this shell command instead of the server (it must listen on --port); tests use it. The host memory is then sampled on
            the heaviest process of the command's session (the server the shell started), not on the shell's own pid
The server binds its port only after load + warm-up (server/__main__.py), so the first /health 200 is the ready time. The server is
stopped at the end (SIGINT, then SIGKILL after 30 s). Run it from the repo root on an idle lane."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request

KEY = re.compile(r"weight|warm|captur|graph|load|bound|profile|native=|kyojin core server|ready|compile|tune|error|Traceback", re.I)


def proc_mem(pid):
    """macOS: (phys_footprint, resident, lifetime_max_phys_footprint) bytes of `pid` (libproc proc_pid_rusage, RUSAGE_INFO_V4); the
    footprint counts the process's unified-memory (Metal) buffers too. Elsewhere: (None, VmRSS, VmHWM) from /proc. None if unreadable"""
    try:
        if sys.platform == "darwin":
            import ctypes
            import struct
            buf = ctypes.create_string_buffer(512)
            if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(int(pid), 4, buf) != 0:
                return None
            u = lambda off: struct.unpack_from("<Q", buf.raw, off)[0]      # noqa: E731  (rusage_info_v4 offsets)
            return u(72), u(64), u(240)
        kv = dict(ln.split(":", 1) for ln in open(f"/proc/{int(pid)}/status") if ":" in ln)
        kb = lambda k: int(kv[k].split()[0]) * 1024 if k in kv else None    # noqa: E731
        return None, kb("VmRSS"), kb("VmHWM")
    except (OSError, ValueError, AttributeError):
        return None


def group_pids(pgid) -> list[int]:
    """pids of the process group pgid (ps -A -o pid=,pgid=; the spawn starts a new session, so the group = the command and its children)"""
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,pgid="], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(a) for a, b in (ln.split() for ln in out.splitlines() if len(ln.split()) == 2) if b == str(pgid)]


def server_pid(p, cmd_mode: bool) -> int:
    """the pid whose memory is the server's: the spawned process itself, or with --cmd the group member with the largest footprint /
    resident (a shell wrapping the server is a few MB)"""
    if not cmd_mode:
        return p.pid
    best, key = p.pid, -1
    for pid in group_pids(p.pid) or [p.pid]:
        m = proc_mem(pid)
        k = (m[0] or m[1] or 0) if m else -1
        if k > key:
            best, key = pid, k
    return best


def get(url, timeout=2.0, data=None):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def run(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="ready_time.py")
    ap.add_argument("out")
    ap.add_argument("--port", type=int, default=18312)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--poll", type=float, default=0.25)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--md5", default=None)
    ap.add_argument("--md5-tokens", type=int, default=256)
    ap.add_argument("--cmd", default=None)
    ap.add_argument("--python", default=sys.executable)
    argv = list(sys.argv[1:] if argv is None else argv)
    srv = argv[argv.index("--") + 1:] if "--" in argv else []         # everything after "--" goes to the server unchanged
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if a.cmd:
        cmd, shell = a.cmd, True
    else:
        cmd, shell = [a.python, "-u", "-m", "kyojin_core.server", "--port", str(a.port)] + srv, False
    base = f"http://127.0.0.1:{a.port}"
    try:
        get(base + "/health", timeout=0.5)
        raise SystemExit(f"something already answers on :{a.port}")
    except OSError:
        pass
    lines, t0 = [], time.perf_counter()
    p = subprocess.Popen(cmd, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         env=dict(os.environ, PYTHONUNBUFFERED="1"), start_new_session=True)

    def pump():
        for ln in p.stdout or ():
            lines.append((round(time.perf_counter() - t0, 3), ln.rstrip("\n")))
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    mem = {"samples": 0, "max_footprint": 0, "max_resident": 0, "lifetime_max_footprint": 0}
    who = {"pid": p.pid}
    stop = threading.Event()

    def sample():                                                      # every 1 s while the server lives: the host memory of the load
        while not stop.is_set() and p.poll() is None:
            who["pid"] = server_pid(p, bool(a.cmd))
            m = proc_mem(who["pid"])
            if m:
                mem["samples"] += 1
                mem["max_footprint"] = max(mem["max_footprint"], m[0] or 0)
                mem["max_resident"] = max(mem["max_resident"], m[1] or 0)
                mem["lifetime_max_footprint"] = max(mem["lifetime_max_footprint"], m[2] or 0)
            stop.wait(1.0)
    sm = threading.Thread(target=sample, daemon=True)
    sm.start()
    rep = {"tool": "ready_time", "cmd": cmd if isinstance(cmd, str) else " ".join(shlex.quote(x) for x in cmd), "port": a.port,
           "ready_s": None, "exit_code": None, "health": None}
    try:
        while time.perf_counter() - t0 < a.timeout:
            if p.poll() is not None:
                rep["exit_code"] = p.returncode
                break
            try:
                st, body = get(base + "/health")
                if st == 200:
                    rep["ready_s"] = round(time.perf_counter() - t0, 3)
                    try:
                        rep["health"] = json.loads(body)
                    except ValueError:
                        rep["health"] = body.decode(errors="replace")[:500]
                    break
            except OSError:
                pass
            time.sleep(a.poll)
        if rep["ready_s"] is not None and a.probe:
            body = json.dumps({"prompt": "Hello", "max_tokens": 8, "temperature": 0, "stream": False}).encode()
            t1 = time.perf_counter()
            try:
                st, out = get(base + "/v1/completions", timeout=600, data=body)
                rep["probe"] = {"status": st, "s": round(time.perf_counter() - t1, 3), "text": json.loads(out)["choices"][0].get("text", "")[:80]}
            except Exception as e:                                     # noqa: BLE001
                rep["probe"] = {"error": repr(e)[:300]}
        if rep["ready_s"] is not None:
            try:
                rep["stats_ready"] = json.loads(get(base + "/v1/stats", timeout=10)[1])
            except Exception as e:                                     # noqa: BLE001
                rep["stats_ready"] = {"error": repr(e)[:200]}
        if rep["ready_s"] is not None and a.md5:
            body = json.dumps({"prompt": open(a.md5).read(), "max_tokens": a.md5_tokens, "temperature": 0, "stream": False}).encode()
            t1 = time.perf_counter()
            try:
                st, out = get(base + "/v1/completions", timeout=1800, data=body)
                j = json.loads(out)
                c = j["choices"][0]
                rep["md5"] = {"md5": hashlib.md5(c.get("text", "").encode()).hexdigest(), "s": round(time.perf_counter() - t1, 3),
                              "finish": c.get("finish_reason"), "usage": j.get("usage"), "head": c.get("text", "")[:120]}
            except Exception as e:                                     # noqa: BLE001
                rep["md5"] = {"error": repr(e)[:300]}
            try:
                rep["stats_after"] = json.loads(get(base + "/v1/stats", timeout=10)[1])
            except Exception as e:                                     # noqa: BLE001
                rep["stats_after"] = {"error": repr(e)[:200]}
        if p.poll() is None:                                            # one last sample before the stop (the kernel's own peak included)
            who["pid"] = server_pid(p, bool(a.cmd))
            m = proc_mem(who["pid"])
            if m:
                mem["samples"] += 1
                mem["max_footprint"] = max(mem["max_footprint"], m[0] or 0)
                mem["max_resident"] = max(mem["max_resident"], m[1] or 0)
                mem["lifetime_max_footprint"] = max(mem["lifetime_max_footprint"], m[2] or 0)
    finally:
        stop.set()
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
                p.wait(30)
            except (subprocess.TimeoutExpired, ProcessLookupError):
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        th.join(5)
    if rep["exit_code"] is None and rep["ready_s"] is None:
        rep["exit_code"] = p.returncode
        rep["timeout"] = True
    try:                                                               # the server's max RSS (host buffers of the load included), after wait()
        import resource
        mr = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rep["child_maxrss_gb"] = round(mr / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), 3)
    except (ImportError, OSError):
        pass
    rep["host_mem_gb"] = {k: (round(v / 2 ** 30, 3) if k != "samples" else v) for k, v in mem.items()}
    rep["host_mem_pid"] = {"spawned": p.pid, "sampled": who["pid"]}
    rep["listen_line_s"] = next((t for t, ln in lines if "kyojin core server" in ln and "http://" in ln), None)
    rep["key_lines"] = [[t, ln[:300]] for t, ln in lines if KEY.search(ln)][:200]
    rep["log_lines"] = len(lines)
    rep["log_tail"] = [[t, ln[:300]] for t, ln in lines[-15:]]
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print(f"ready {rep['ready_s']} s (listen line {rep['listen_line_s']} s), exit {rep['exit_code']}, {len(lines)} log lines -> {a.out}")
    return rep


if __name__ == "__main__":
    r = run()
    sys.exit(0 if r["ready_s"] is not None else 1)
