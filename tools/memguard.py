"""Userspace kill guard for unified-memory boxes (cgroup MemoryMax does not bound GTT/VRAM).
usage: memguard.py [--min-avail-gb 6] [--max-gpu-gb 112] [--interval 1] -- cmd args...
Runs cmd in its own process group; checks every `interval` s: MemAvailable < min-avail or (GTT+VRAM used) > max-gpu -> SIGKILL the group, exit 99.
Log: one line per kill reason / peak on stderr."""
import argparse, glob, os, signal, subprocess, sys, time

def avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable:"):
            return int(l.split()[1]) / 2**20
    return 1e9

def gpu_gb():
    t = 0
    for d in glob.glob("/sys/class/drm/card*/device"):
        for f in ("mem_info_gtt_used", "mem_info_vram_used"):
            try: t += int(open(os.path.join(d, f)).read())
            except (OSError, ValueError): pass
    return t / 2**30

ap = argparse.ArgumentParser()
ap.add_argument("--min-avail-gb", type=float, default=6); ap.add_argument("--max-gpu-gb", type=float, default=112)
ap.add_argument("--interval", type=float, default=1.0); ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
p = subprocess.Popen(cmd, start_new_session=True)
lo, hi = 1e9, 0
while p.poll() is None:
    av, g = avail_gb(), gpu_gb()
    lo, hi = min(lo, av), max(hi, g)
    why = "MemAvailable %.1f < %.1f GB" % (av, a.min_avail_gb) if av < a.min_avail_gb else ("GTT+VRAM %.1f > %.1f GB" % (g, a.max_gpu_gb) if g > a.max_gpu_gb else None)
    if why:
        os.killpg(p.pid, signal.SIGKILL); p.wait()
        print("memguard: KILLED (%s); min avail %.1f, max gpu %.1f" % (why, lo, hi), file=sys.stderr); sys.exit(99)
    time.sleep(a.interval)
print("memguard: ok exit %d; min avail %.1f GB, max GTT+VRAM %.1f GB" % (p.returncode, lo, hi), file=sys.stderr)
sys.exit(p.returncode)
