#!/usr/bin/env python3
"""Swap / stall watchdog for low-priority GPU jobs: run a command in its own process group and kill the whole group when
  * swap-in is sustained: pages swapped in per second >= --swap-rate for --swap-secs seconds in a row (Linux /proc/vmstat pswpin, macOS vm_stat Swapins), or
  * the job is silent: neither its stdout/stderr nor any --watch FILE grew for --stall-min minutes.
So a job that pushes the box into swap (or hangs) never freezes the machine for the agent lanes. Exit code: the job's, or 124 (stall) / 125 (swap).
    tools/job_watchdog.py [--swap-rate 2000] [--swap-secs 20] [--stall-min 10] [--watch FILE ...] [--note FILE] [--tag NAME] -- cmd args...
--note FILE appends one line 'HH:MM <tag> WATCHDOG killed: <reason>' (e.g. state/agents/LOG.md)."""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time


def swapin_pages() -> int | None:
    """cumulative pages swapped in since boot, None when the platform exposes no counter"""
    try:
        with open("/proc/vmstat") as f:
            for ln in f:
                if ln.startswith("pswpin "):
                    return int(ln.split()[1])
    except OSError:
        pass
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"Swapins:\s+(\d+)", out)
        return int(m.group(1)) if m else None
    except (OSError, subprocess.SubprocessError):
        return None


class Watch:
    """pure decision logic (unit-tested): feed it (now, swap counter, bytes seen) and it returns a kill reason or None"""

    def __init__(self, swap_rate, swap_secs, stall_s, t0):
        self.rate, self.secs, self.stall = float(swap_rate), float(swap_secs), float(stall_s)
        self.last_swap = None
        self.hot_since = None
        self.last_t = t0
        self.last_out = t0
        self.last_size = None

    def step(self, now, swap, size):
        if self.last_size is None or size != self.last_size:
            self.last_size, self.last_out = size, now
        if swap is not None and self.last_swap is not None and now > self.last_t:
            rate = (swap - self.last_swap[0]) / (now - self.last_swap[1])
            if rate >= self.rate:
                self.hot_since = self.hot_since if self.hot_since is not None else now
                if now - self.hot_since >= self.secs:
                    return f"swap-in {rate:.0f} pages/s sustained >= {self.secs:.0f}s"
            else:
                self.hot_since = None
        if swap is not None:
            self.last_swap = (swap, now)
        self.last_t = now
        if self.stall > 0 and now - self.last_out >= self.stall:
            return f"no output for {self.stall / 60:.1f} min"
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--swap-rate", type=float, default=2000.0, help="pages/s of swap-in that counts as hot (default 2000)")
    ap.add_argument("--swap-secs", type=float, default=20.0, help="seconds the rate must stay hot (default 20)")
    ap.add_argument("--stall-min", type=float, default=10.0, help="minutes without any output / watched-file growth (0 = off)")
    ap.add_argument("--watch", action="append", default=[], help="extra file whose growth counts as progress (a server log)")
    ap.add_argument("--note", help="file to append one 'HH:MM tag WATCHDOG killed: reason' line to")
    ap.add_argument("--tag", default="job")
    ap.add_argument("--poll", type=float, default=2.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    seen = [0]

    def pump():
        for chunk in iter(lambda: p.stdout.read1(65536), b""):
            seen[0] += len(chunk)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()

    threading.Thread(target=pump, daemon=True).start()
    w = Watch(a.swap_rate, a.swap_secs, a.stall_min * 60, time.monotonic())
    reason = None
    while p.poll() is None:
        time.sleep(a.poll)
        size = seen[0]
        for f in a.watch:
            try:
                size += os.path.getsize(f)
            except OSError:
                pass
        reason = w.step(time.monotonic(), swap_in := swapin_pages(), size)
        if reason:
            break
    if reason:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            for _ in range(10):
                if p.poll() is not None:
                    break
                time.sleep(0.5)
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        msg = f"{time.strftime('%H:%M')} {a.tag} WATCHDOG killed: {reason}: {' '.join(cmd)[:120]}"
        print(msg, file=sys.stderr, flush=True)
        if a.note:
            with open(a.note, "a") as f:
                f.write(msg + "\n")
        return 125 if reason.startswith("swap") else 124
    time.sleep(0.2)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main())
