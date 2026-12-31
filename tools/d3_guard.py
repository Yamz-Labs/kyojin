#!/usr/bin/env python3
"""Host RAM / swap abort guard for long-context legs (glm 512K on a unified-memory box): run a command in its own process group and kill the
whole group when the host starts to swap. Pure rule in Guard.step() (CPU-testable with fake samples), thin /proc/meminfo + /health runner.
Rules (swap / MemAvailable rules only once /health answered; the load phase legitimately dips MemAvailable):
  * swap grew > --swap-up-mb (2048) over the start value AND MemAvailable < --avail-low-mb (16384)
  * MemAvailable < --avail-hard-mb (4096) in --hard-samples (2) consecutive samples
  * swap grew > --swap-hard-mb (8192) over the start value, at any time (also during load)
    tools/d3_guard.py [--health-url URL] [--out DIR] [--interval 5] [--tag NAME] [--note FILE] -- cmd args...
Exit code: the job's, or 98 on abort (reason in OUT/GUARD_ABORT and, with --note, one 'HH:MM <tag> GUARD ABORT: <reason>' line)."""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request


class Guard:
    def __init__(self, swap0_mb, swap_up_mb=2048, avail_low_mb=16384, avail_hard_mb=4096, swap_hard_mb=8192, hard_samples=2):
        self.swap0, self.up, self.low, self.hard, self.shard, self.n = swap0_mb, swap_up_mb, avail_low_mb, avail_hard_mb, swap_hard_mb, hard_samples
        self.hard_run = 0

    def step(self, swap_mb, avail_mb, healthy):
        """one sample -> abort reason or None"""
        grow = swap_mb - self.swap0
        if grow > self.shard:
            return f"swap +{grow} MB > {self.shard} MB (avail {avail_mb} MB)"
        if not healthy:
            self.hard_run = 0
            return None
        if grow > self.up and avail_mb < self.low:
            return f"swap +{grow} MB > {self.up} MB and MemAvailable {avail_mb} MB < {self.low} MB"
        self.hard_run = self.hard_run + 1 if avail_mb < self.hard else 0
        if self.hard_run >= self.n:
            return f"MemAvailable {avail_mb} MB < {self.hard} MB x{self.hard_run} samples"
        return None


def read_mem(path="/proc/meminfo"):
    """(swap_used_mb, mem_available_mb); macOS has no /proc: (0, huge) so the guard never fires there"""
    m = {}
    try:
        for ln in open(path):
            k, _, v = ln.partition(":")
            m[k] = int(v.split()[0])
    except (OSError, ValueError, IndexError):
        return 0, 1 << 30
    return (m.get("SwapTotal", 0) - m.get("SwapFree", 0)) // 1024, m.get("MemAvailable", 1 << 40) // 1024


def healthy(url):
    if not url:
        return True
    try:
        urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=3).close()      # no proxy: 127.0.0.1 health
        return True
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--health-url"); ap.add_argument("--out"); ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--tag", default="d3_guard"); ap.add_argument("--note")
    ap.add_argument("--swap-up-mb", type=int, default=2048); ap.add_argument("--avail-low-mb", type=int, default=16384)
    ap.add_argument("--avail-hard-mb", type=int, default=4096); ap.add_argument("--swap-hard-mb", type=int, default=8192)
    ap.add_argument("--hard-samples", type=int, default=2); ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    g = Guard(read_mem()[0], a.swap_up_mb, a.avail_low_mb, a.avail_hard_mb, a.swap_hard_mb, a.hard_samples)
    p = subprocess.Popen(cmd, start_new_session=True)
    seen = False
    while p.poll() is None:
        time.sleep(a.interval)
        seen = seen or healthy(a.health_url)                 # without --health-url the rules apply from the start
        sw, av = read_mem()
        why = g.step(sw, av, seen)
        if why:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            if a.out:
                os.makedirs(a.out, exist_ok=True)
                open(os.path.join(a.out, "GUARD_ABORT"), "w").write(why + "\n")
            if a.note:
                open(a.note, "a").write(f"{time.strftime('%H:%M')} {a.tag} GUARD ABORT: {why}\n")
            print(f"[d3_guard] ABORT {why}", file=sys.stderr)
            return 98
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
